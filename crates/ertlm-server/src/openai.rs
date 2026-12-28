//! The OpenAI-compatible API: `POST /v1/chat/completions`,
//! `POST /v1/completions` and `GET /v1/models`.

use serde_json::{Map, Value, json};

use ertlm::{FinishReason, GenerationResult, SamplerConfig};
use ertlm_chat::{ChatEvent, ContentPart, Conversation, Message, ReasoningEffort, Role, Tool, ToolCall};

use crate::errors::{APIError, Dialect};
use crate::params::Params;
use crate::runner::{GenerationOptions, Outcome, Runner, SSE, StreamFormat};
use crate::statistics::Timings;

/// A chat completion request, parsed.
pub struct OpenAIChatRequest {
    pub conversation: Conversation,
    pub options: GenerationOptions,
    pub stream: bool,
    pub include_usage: bool,
}

/// A legacy text completion request, parsed.
pub struct OpenAICompletionRequest {
    pub prompt: String,
    pub options: GenerationOptions,
    pub stream: bool,
    pub include_usage: bool,
}

/// Translation between the OpenAI wire format and ErtLM's types.
pub struct OpenAI;

/// The streaming form of a chat completion (`chat.completion.chunk`).
pub struct OpenAIChatStream {
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
    tool_calls: usize,
}

/// The streaming form of a text completion.
pub struct OpenAICompletionStream {
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
}

impl OpenAI {
    pub const DIALECT: Dialect = Dialect::OpenAI;

    fn common(p: &Params<'_>, sampler: &SamplerConfig) -> Result<(GenerationOptions, bool, bool), APIError> {
        if let Some(n) = p.u64("n")?
            && n != 1
        {
            return Err(APIError::invalid("only n = 1 is supported"));
        }
        if p.bool("logprobs")? == Some(true) || p.get("top_logprobs").is_some() {
            return Err(APIError::invalid("logprobs are not supported"));
        }
        if p.u64("best_of")?.is_some_and(|n| n != 1) {
            return Err(APIError::invalid("only best_of = 1 is supported"));
        }
        for old in ["functions", "function_call"] {
            if p.get(old).is_some() {
                return Err(APIError::invalid(format!("{old} is not supported: use tools")));
            }
        }
        // Output of a given form and biased tokens need decoding ErtLM does
        // not have: refusing is better than free text where JSON was asked.
        if let Some(format) = p.object("response_format")?
            && Params::new(format).string("type")? != Some("text")
        {
            return Err(APIError::invalid("response_format other than text is not supported"));
        }
        if p.object("logit_bias")?.is_some_and(|bias| !bias.is_empty()) {
            return Err(APIError::invalid("logit_bias is not supported"));
        }
        let max_tokens: Option<usize> = match p.usize("max_completion_tokens")? {
            Some(v) => Some(v),
            None => p.usize("max_tokens")?,
        };
        let stream: bool = p.bool("stream")?.unwrap_or(false);
        let include_usage: bool = match p.object("stream_options")? {
            Some(o) => Params::new(o).bool("include_usage")?.unwrap_or(false),
            None => false,
        };
        let options: GenerationOptions = GenerationOptions {
            max_tokens,
            sampler: p.sampler(sampler)?,
            stop: p.strings("stop")?,
            single_call: p.bool("parallel_tool_calls")? == Some(false),
            cache_scope: 0,
        };
        Ok((options, stream, include_usage))
    }

    fn text_of(value: Option<&Value>, what: &str) -> Result<Vec<ContentPart>, APIError> {
        match value {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::String(s)) => Ok(vec![ContentPart::Text(s.clone())]),
            Some(Value::Array(parts)) => parts
                .iter()
                .map(|part| match part.get("type").and_then(Value::as_str) {
                    Some("text") => part
                        .get("text")
                        .and_then(Value::as_str)
                        .map(|t| ContentPart::Text(t.to_string()))
                        .ok_or_else(|| APIError::invalid(format!("{what}: a text part needs text"))),
                    Some(other) => {
                        Err(APIError::invalid(format!("{what}: content parts of type {other:?} are not supported")))
                    }
                    None => Err(APIError::invalid(format!("{what}: a content part needs a type"))),
                })
                .collect(),
            Some(_) => Err(APIError::invalid(format!("{what}: content must be a string or an array"))),
        }
    }

    /// A message. `values` is how many JSON values the arguments of tool
    /// calls given as text may still hold (see [`Params::values`]): what
    /// they hold is taken from it.
    fn message(value: &Value, index: usize, values: &mut usize) -> Result<Message, APIError> {
        let what: String = format!("messages[{index}]");
        let object: &Map<String, Value> =
            value.as_object().ok_or_else(|| APIError::invalid(format!("{what} must be an object")))?;
        let p: Params<'_> = Params::new(object);
        let role: Role = match p.string("role")? {
            Some("system") => Role::System,
            Some("developer") => Role::Developer,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            other => return Err(APIError::invalid(format!("{what}: unsupported role {other:?}"))),
        };
        let mut message: Message = Message {
            role,
            content: OpenAI::text_of(p.get("content"), &what)?,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: p.string("tool_call_id")?.map(str::to_string),
            name: p.string("name")?.map(str::to_string),
        };
        if role == Role::Assistant {
            message.reasoning = match p.string("reasoning_content")? {
                Some(r) => Some(r.to_string()),
                None => p.string("reasoning")?.map(str::to_string),
            };
            for (k, call) in p.array("tool_calls")?.into_iter().flatten().enumerate() {
                let function: &Value = call
                    .get("function")
                    .ok_or_else(|| APIError::invalid(format!("{what}.tool_calls[{k}] has no function")))?;
                let name: &str = function
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| APIError::invalid(format!("{what}.tool_calls[{k}] has no name")))?;
                let arguments: Map<String, Value> = match function.get("arguments") {
                    None | Some(Value::Null) => Map::new(),
                    Some(Value::String(s)) if s.trim().is_empty() => Map::new(),
                    Some(Value::String(s)) => {
                        // JSON inside a string is not among the values the
                        // body was counted to hold: counted here, against
                        // the same bound for all such strings together.
                        *values = values.checked_sub(Params::values(s.as_bytes())).ok_or_else(|| {
                            APIError::invalid(
                                "the arguments of the tool calls hold more JSON values than a request may",
                            )
                        })?;
                        match serde_json::from_str::<Value>(s) {
                            Ok(Value::Object(m)) => m,
                            _ => {
                                return Err(APIError::invalid(format!(
                                    "{what}.tool_calls[{k}].arguments is not a JSON object"
                                )));
                            }
                        }
                    }
                    Some(Value::Object(m)) => m.clone(),
                    Some(_) => {
                        return Err(APIError::invalid(format!("{what}.tool_calls[{k}].arguments must be a string")));
                    }
                };
                message.tool_calls.push(ToolCall {
                    id: call.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                    name: name.to_string(),
                    arguments,
                });
            }
        }
        Ok(message)
    }

    fn tools(p: &Params<'_>) -> Result<Vec<Tool>, APIError> {
        let mut tools: Vec<Tool> = Vec::new();
        for (i, tool) in p.array("tools")?.into_iter().flatten().enumerate() {
            let kind: Option<&str> = tool.get("type").and_then(Value::as_str);
            if kind != Some("function") {
                return Err(APIError::invalid(format!("tools[{i}]: only function tools are supported")));
            }
            let f: &Value =
                tool.get("function").ok_or_else(|| APIError::invalid(format!("tools[{i}] has no function")))?;
            tools.push(Tool {
                name: f
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| APIError::invalid(format!("tools[{i}] has no name")))?
                    .to_string(),
                description: f.get("description").and_then(Value::as_str).map(str::to_string),
                parameters: f.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            });
        }
        match p.get("tool_choice") {
            None => {}
            Some(Value::String(s)) if s == "none" => tools.clear(),
            Some(Value::String(s)) if s == "auto" => {}
            // Forcing a tool call needs constrained decoding, which ErtLM
            // does not have; refusing is better than silently not forcing.
            Some(Value::String(s)) if s == "required" => {
                return Err(APIError::invalid("tool_choice \"required\" is not supported (use \"auto\")"));
            }
            Some(Value::Object(_)) => {
                return Err(APIError::invalid("forcing a named tool is not supported (use \"auto\")"));
            }
            Some(_) => return Err(APIError::invalid("tool_choice must be none or auto")),
        }
        Ok(tools)
    }

    /// The request of `body`. The arguments of tool calls given as text
    /// (JSON in a string, which the bound on the body's values did not
    /// count) may hold `max_values` JSON values together.
    pub fn chat_request(
        body: &Map<String, Value>,
        sampler: &SamplerConfig,
        max_values: usize,
    ) -> Result<OpenAIChatRequest, APIError> {
        let p: Params<'_> = Params::new(body);
        let mut values: usize = max_values;
        let messages: Vec<Message> = p
            .array("messages")?
            .ok_or_else(|| APIError::invalid("messages is required"))?
            .iter()
            .enumerate()
            .map(|(i, m)| OpenAI::message(m, i, &mut values))
            .collect::<Result<_, _>>()?;
        let mut extra: Map<String, Value> = p.object("chat_template_kwargs")?.cloned().unwrap_or_default();
        let thinking: Option<bool> = match extra.remove("enable_thinking") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(b),
            Some(_) => return Err(APIError::invalid("chat_template_kwargs.enable_thinking must be a boolean")),
        };
        let preserve_thinking: Option<bool> = match extra.remove("preserve_thinking") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(b)) => Some(b),
            Some(_) => return Err(APIError::invalid("chat_template_kwargs.preserve_thinking must be a boolean")),
        };
        let reasoning_effort: Option<ReasoningEffort> = match p.string("reasoning_effort")? {
            None => None,
            Some(s) => Some(
                ReasoningEffort::parse(s)
                    .ok_or_else(|| APIError::invalid(format!("unknown reasoning_effort {s:?}")))?,
            ),
        };
        let (options, stream, include_usage) = OpenAI::common(&p, sampler)?;
        Ok(OpenAIChatRequest {
            conversation: Conversation {
                messages,
                tools: OpenAI::tools(&p)?,
                thinking,
                reasoning_effort,
                preserve_thinking,
                add_generation_prompt: true,
                extra,
            },
            options,
            stream,
            include_usage,
        })
    }

    pub fn completion_request(
        body: &Map<String, Value>,
        sampler: &SamplerConfig,
    ) -> Result<OpenAICompletionRequest, APIError> {
        let p: Params<'_> = Params::new(body);
        let prompt: String = match p.get("prompt") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap_or_default().to_string(),
            _ => return Err(APIError::invalid("prompt must be a string (one prompt per request)")),
        };
        if p.get("suffix").is_some() || p.get("echo").and_then(Value::as_bool) == Some(true) {
            return Err(APIError::invalid("suffix and echo are not supported"));
        }
        let (mut options, stream, include_usage) = OpenAI::common(&p, sampler)?;
        // The legacy API's documented default.
        options.max_tokens = Some(options.max_tokens.unwrap_or(16));
        Ok(OpenAICompletionRequest { prompt, options, stream, include_usage })
    }

    pub fn finish_reason(result: &GenerationResult, tool_calls: bool) -> &'static str {
        match result.finish_reason {
            FinishReason::Length => "length",
            _ if tool_calls => "tool_calls",
            _ => "stop",
        }
    }

    pub fn usage(result: &GenerationResult) -> Value {
        let u = &result.usage;
        json!({
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "total_tokens": u.prompt_tokens + u.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": u.cached_tokens},
        })
    }

    fn tool_call_json(call: &ToolCall, index: Option<usize>) -> Value {
        let mut v: Value = json!({
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": Value::Object(call.arguments.clone()).to_string()},
        });
        if let Some(i) = index {
            v["index"] = json!(i);
        }
        v
    }

    pub fn chat_response(model: &str, outcome: &Outcome, result: &GenerationResult) -> Value {
        // With tool calls and no text, content is null, as in OpenAI's API.
        let content: Value = if outcome.content.is_empty() && !outcome.tool_calls.is_empty() {
            Value::Null
        } else {
            json!(outcome.content)
        };
        let mut message: Value = json!({"role": "assistant", "content": content});
        if !outcome.reasoning.is_empty() {
            message["reasoning_content"] = json!(outcome.reasoning);
        }
        if !outcome.tool_calls.is_empty() {
            message["tool_calls"] =
                Value::Array(outcome.tool_calls.iter().map(|c| OpenAI::tool_call_json(c, None)).collect());
        }
        json!({
            "id": Runner::id("chatcmpl-"),
            "object": "chat.completion",
            "created": Runner::now(),
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "logprobs": null,
                "finish_reason": OpenAI::finish_reason(result, !outcome.tool_calls.is_empty()),
            }],
            "usage": OpenAI::usage(result),
            "timings": Timings::json(&result.usage),
        })
    }

    pub fn completion_response(model: &str, text: &str, result: &GenerationResult) -> Value {
        json!({
            "id": Runner::id("cmpl-"),
            "object": "text_completion",
            "created": Runner::now(),
            "model": model,
            "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": OpenAI::finish_reason(result, false)}],
            "usage": OpenAI::usage(result),
            "timings": Timings::json(&result.usage),
        })
    }

    pub fn models(model: &str, created: u64) -> Value {
        json!({"object": "list", "data": [OpenAI::model(model, created)]})
    }

    pub fn model(model: &str, created: u64) -> Value {
        json!({"id": model, "object": "model", "created": created, "owned_by": "ertlm"})
    }
}

impl OpenAIChatStream {
    pub fn new(model: &str, include_usage: bool) -> OpenAIChatStream {
        OpenAIChatStream {
            id: Runner::id("chatcmpl-"),
            model: model.to_string(),
            created: Runner::now(),
            include_usage,
            tool_calls: 0,
        }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>, timings: Option<Value>) -> String {
        let mut data: Value = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}],
        });
        // With include_usage, every chunk but the last carries "usage": null.
        if self.include_usage {
            data["usage"] = Value::Null;
        }
        if let Some(timings) = timings {
            data["timings"] = timings;
        }
        SSE::frame(None, &data.to_string())
    }
}

impl StreamFormat for OpenAIChatStream {
    fn start(&mut self, _prompt_tokens: usize) -> String {
        self.chunk(json!({"role": "assistant", "content": ""}), None, None)
    }

    fn event(&mut self, event: &ChatEvent, _tokens: usize) -> String {
        match event {
            ChatEvent::Content(t) => self.chunk(json!({"content": t}), None, None),
            ChatEvent::Reasoning(t) => self.chunk(json!({"reasoning_content": t}), None, None),
            ChatEvent::ToolCall(c) => {
                let index: usize = self.tool_calls;
                self.tool_calls += 1;
                self.chunk(json!({"tool_calls": [OpenAI::tool_call_json(c, Some(index))]}), None, None)
            }
        }
    }

    fn finish(&mut self, result: &GenerationResult) -> String {
        let reason: &str = OpenAI::finish_reason(result, self.tool_calls > 0);
        let mut out: String = self.chunk(json!({}), Some(reason), Some(Timings::json(&result.usage)));
        if self.include_usage {
            let data: Value = json!({
                "id": self.id, "object": "chat.completion.chunk", "created": self.created,
                "model": self.model, "choices": [], "usage": OpenAI::usage(result),
            });
            out.push_str(&SSE::frame(None, &data.to_string()));
        }
        out.push_str(&SSE::frame(None, "[DONE]"));
        out
    }

    fn error(&mut self, error: &APIError) -> String {
        SSE::frame(None, &error.body(Dialect::OpenAI).to_string())
    }
}

impl OpenAICompletionStream {
    pub fn new(model: &str, include_usage: bool) -> OpenAICompletionStream {
        OpenAICompletionStream {
            id: Runner::id("cmpl-"),
            model: model.to_string(),
            created: Runner::now(),
            include_usage,
        }
    }

    fn chunk(&self, text: &str, finish: Option<&str>, timings: Option<Value>) -> String {
        let mut data: Value = json!({
            "id": self.id, "object": "text_completion", "created": self.created, "model": self.model,
            "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
        });
        if self.include_usage {
            data["usage"] = Value::Null;
        }
        if let Some(timings) = timings {
            data["timings"] = timings;
        }
        SSE::frame(None, &data.to_string())
    }
}

impl StreamFormat for OpenAICompletionStream {
    fn start(&mut self, _prompt_tokens: usize) -> String {
        String::new()
    }

    fn event(&mut self, event: &ChatEvent, _tokens: usize) -> String {
        match event {
            ChatEvent::Content(t) | ChatEvent::Reasoning(t) => self.chunk(t, None, None),
            ChatEvent::ToolCall(_) => String::new(),
        }
    }

    fn finish(&mut self, result: &GenerationResult) -> String {
        let reason: &str = OpenAI::finish_reason(result, false);
        let mut out: String = self.chunk("", Some(reason), Some(Timings::json(&result.usage)));
        if self.include_usage {
            let data: Value = json!({
                "id": self.id, "object": "text_completion", "created": self.created,
                "model": self.model, "choices": [], "usage": OpenAI::usage(result),
            });
            out.push_str(&SSE::frame(None, &data.to_string()));
        }
        out.push_str(&SSE::frame(None, "[DONE]"));
        out
    }

    fn error(&mut self, error: &APIError) -> String {
        SSE::frame(None, &error.body(Dialect::OpenAI).to_string())
    }
}
