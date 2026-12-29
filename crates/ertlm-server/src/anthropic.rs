//! The Anthropic-compatible API: `POST /v1/messages`,
//! `POST /v1/messages/count_tokens` and `GET /v1/models`.

use serde_json::{Map, Value, json};

use ertlm::{FinishReason, GenerationResult, SamplerConfig};
use ertlm_chat::{ChatEvent, ContentPart, Conversation, Message, Role, Tool, ToolCall};

use crate::errors::{APIError, Dialect};
use crate::params::Params;
use crate::runner::{GenerationOptions, Outcome, Runner, SSE, StreamFormat};
use crate::statistics::Timings;

/// A Messages API request, parsed.
pub struct AnthropicRequest {
    pub conversation: Conversation,
    pub options: GenerationOptions,
    pub stream: bool,
}

/// Translation between the Anthropic wire format and ErtLM's types.
pub struct Anthropic;

/// Which content block is open in a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    Thinking,
    Text,
}

/// The streaming form of a message (`message_start` … `message_stop`).
pub struct AnthropicStream {
    id: String,
    model: String,
    open: Option<Block>,
    index: usize,
    tool_use: bool,
}

impl Anthropic {
    pub const DIALECT: Dialect = Dialect::Anthropic;

    fn text(value: &Value, what: &str) -> Result<String, APIError> {
        match value {
            Value::String(s) => Ok(s.clone()),
            Value::Array(blocks) => {
                let mut out: String = String::new();
                for (i, block) in blocks.iter().enumerate() {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => out.push_str(
                            block
                                .get("text")
                                .and_then(Value::as_str)
                                .ok_or_else(|| APIError::invalid(format!("{what}[{i}].text must be a string")))?,
                        ),
                        Some(other) => {
                            return Err(APIError::invalid(format!(
                                "{what}: blocks of type {other:?} are not supported here"
                            )));
                        }
                        None => return Err(APIError::invalid(format!("{what}: a block needs a type"))),
                    }
                }
                Ok(out)
            }
            _ => Err(APIError::invalid(format!("{what} must be a string or an array of blocks"))),
        }
    }

    /// Add a message to a conversation. Consecutive ones of the user, or of
    /// the assistant, are one turn, as in Anthropic's API; an empty line
    /// keeps the texts of two apart.
    fn add(out: &mut Vec<Message>, message: Message) {
        let last: &mut Message = match out.last_mut() {
            Some(last) if last.role == message.role && matches!(message.role, Role::User | Role::Assistant) => last,
            _ => return out.push(message),
        };
        if !last.content.is_empty() && !message.content.is_empty() {
            last.content.push(ContentPart::Text("\n\n".into()));
        }
        last.content.extend(message.content);
        last.tool_calls.extend(message.tool_calls);
        last.reasoning = match (last.reasoning.take(), message.reasoning) {
            (Some(first), Some(second)) => Some(format!("{first}\n\n{second}")),
            (first, second) => first.or(second),
        };
    }

    /// One API message, which may become several conversation messages
    /// (each `tool_result` block is a message of its own).
    fn messages(value: &Value, index: usize, out: &mut Vec<Message>) -> Result<(), APIError> {
        let what: String = format!("messages[{index}]");
        let role: Role = match value.get("role").and_then(Value::as_str) {
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            // (Instructions in the middle of a conversation.)
            Some("system") => Role::System,
            other => return Err(APIError::invalid(format!("{what}: unsupported role {other:?}"))),
        };
        let blocks: &[Value] = match value.get("content") {
            Some(Value::String(s)) => {
                Anthropic::add(out, Message::text(role, s));
                return Ok(());
            }
            Some(Value::Array(a)) => a,
            _ => return Err(APIError::invalid(format!("{what}: content must be a string or an array"))),
        };
        let mut message: Message = Message::text(role, "");
        message.content.clear();
        let flush = |message: &mut Message, out: &mut Vec<Message>| {
            if !message.content.is_empty() || !message.tool_calls.is_empty() || message.reasoning.is_some() {
                let empty: Message = Message { content: Vec::new(), ..Message::text(role, "") };
                Anthropic::add(out, std::mem::replace(message, empty));
            }
        };
        for (k, block) in blocks.iter().enumerate() {
            let at: String = format!("{what}.content[{k}]");
            match block.get("type").and_then(Value::as_str) {
                Some("text") => message.content.push(ContentPart::Text(
                    block
                        .get("text")
                        .and_then(Value::as_str)
                        .ok_or_else(|| APIError::invalid(format!("{at} needs text")))?
                        .to_string(),
                )),
                Some("thinking") if role == Role::Assistant => {
                    let thinking: &str = block
                        .get("thinking")
                        .and_then(Value::as_str)
                        .ok_or_else(|| APIError::invalid(format!("{at}.thinking must be a string")))?;
                    message.reasoning.get_or_insert_with(String::new).push_str(thinking);
                }
                Some("redacted_thinking") => {}
                Some("tool_use") if role == Role::Assistant => {
                    let input: Map<String, Value> = match block.get("input") {
                        Some(Value::Object(m)) => m.clone(),
                        None | Some(Value::Null) => Map::new(),
                        Some(_) => return Err(APIError::invalid(format!("{at}.input must be an object"))),
                    };
                    message.tool_calls.push(ToolCall {
                        id: block.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                        name: block
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or_else(|| APIError::invalid(format!("{at} needs a name")))?
                            .to_string(),
                        arguments: input,
                    });
                }
                Some("tool_result") if role == Role::User => {
                    flush(&mut message, out);
                    let mut text: String = match block.get("content") {
                        None | Some(Value::Null) => String::new(),
                        Some(v) => Anthropic::text(v, &at)?,
                    };
                    if block.get("is_error").and_then(Value::as_bool) == Some(true) {
                        text = format!("Error: {text}");
                    }
                    let mut result: Message = Message::text(Role::Tool, &text);
                    result.tool_call_id = block.get("tool_use_id").and_then(Value::as_str).map(str::to_string);
                    out.push(result);
                }
                Some(other) => {
                    return Err(APIError::invalid(format!("{at}: blocks of type {other:?} are not supported")));
                }
                None => return Err(APIError::invalid(format!("{at} needs a type"))),
            }
        }
        flush(&mut message, out);
        Ok(())
    }

    fn conversation(p: &Params<'_>) -> Result<Conversation, APIError> {
        let mut messages: Vec<Message> = Vec::new();
        if let Some(system) = p.get("system") {
            messages.push(Message::text(Role::System, &Anthropic::text(system, "system")?));
        }
        for (i, m) in p.array("messages")?.ok_or_else(|| APIError::invalid("messages is required"))?.iter().enumerate()
        {
            Anthropic::messages(m, i, &mut messages)?;
        }
        // An answer that is begun would have to be continued. Newer models of Anthropic refuse
        // it as well.
        if messages.last().is_some_and(|message| message.role == Role::Assistant) {
            return Err(APIError::invalid("the last message must not be the assistant's: prefilling is not supported"));
        }
        // (`effort` is a wish, as `budget_tokens` is. A form would be a promise.)
        if let Some(config) = p.object("output_config")?
            && Params::new(config).get("format").is_some()
        {
            return Err(APIError::invalid("output_config.format is not supported"));
        }
        let mut tools: Vec<Tool> = Vec::new();
        for (i, tool) in p.array("tools")?.into_iter().flatten().enumerate() {
            if let Some(kind) = tool.get("type").and_then(Value::as_str)
                && kind != "custom"
            {
                return Err(APIError::invalid(format!("tools[{i}]: tools of type {kind:?} are not supported")));
            }
            tools.push(Tool {
                name: tool
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| APIError::invalid(format!("tools[{i}] needs a name")))?
                    .to_string(),
                description: tool.get("description").and_then(Value::as_str).map(str::to_string),
                parameters: tool
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            });
        }
        if let Some(choice) = p.object("tool_choice")? {
            match choice.get("type").and_then(Value::as_str) {
                Some("none") => tools.clear(),
                Some("auto") => {}
                // Forcing a tool call needs constrained decoding, which ErtLM
                // does not have; refusing is better than silently not forcing.
                Some("any") | Some("tool") => {
                    return Err(APIError::invalid("tool_choice any and tool are not supported (use auto)"));
                }
                other => return Err(APIError::invalid(format!("unknown tool_choice type {other:?}"))),
            }
        }
        // The Messages API thinks only when asked to.
        let thinking: Option<bool> = match p.object("thinking")? {
            None => Some(false),
            Some(t) => match t.get("type").and_then(Value::as_str) {
                Some("enabled") | Some("adaptive") => Some(true),
                Some("disabled") => Some(false),
                other => return Err(APIError::invalid(format!("unknown thinking type {other:?}"))),
            },
        };
        Ok(Conversation {
            messages,
            tools,
            thinking,
            reasoning_effort: None,
            preserve_thinking: None,
            add_generation_prompt: true,
            extra: Map::new(),
        })
    }

    pub fn request(body: &Map<String, Value>, sampler: &SamplerConfig) -> Result<AnthropicRequest, APIError> {
        let p: Params<'_> = Params::new(body);
        let max_tokens: usize = p.usize("max_tokens")?.ok_or_else(|| APIError::invalid("max_tokens is required"))?;
        Ok(AnthropicRequest {
            conversation: Anthropic::conversation(&p)?,
            options: GenerationOptions {
                max_tokens: Some(max_tokens),
                sampler: p.sampler(sampler)?,
                stop: p.strings("stop_sequences")?,
                single_call: match p.object("tool_choice")? {
                    Some(choice) => Params::new(choice).bool("disable_parallel_tool_use")? == Some(true),
                    None => false,
                },
                cache_scope: 0,
            },
            stream: p.bool("stream")?.unwrap_or(false),
        })
    }

    /// The conversation of a `count_tokens` request.
    pub fn count_request(body: &Map<String, Value>) -> Result<Conversation, APIError> {
        Anthropic::conversation(&Params::new(body))
    }

    pub fn stop_reason(result: &GenerationResult, tool_use: bool) -> &'static str {
        match result.finish_reason {
            FinishReason::Length => "max_tokens",
            FinishReason::Stop => "stop_sequence",
            _ if tool_use => "tool_use",
            _ => "end_turn",
        }
    }

    pub fn usage(result: &GenerationResult) -> Value {
        let u = &result.usage;
        json!({
            "input_tokens": u.prompt_tokens - u.cached_tokens,
            "cache_read_input_tokens": u.cached_tokens,
            "cache_creation_input_tokens": 0,
            "output_tokens": u.completion_tokens,
        })
    }

    pub fn response(model: &str, outcome: &Outcome, result: &GenerationResult) -> Value {
        let mut content: Vec<Value> = Vec::new();
        if !outcome.reasoning.is_empty() {
            content.push(json!({"type": "thinking", "thinking": outcome.reasoning, "signature": ""}));
        }
        if !outcome.content.is_empty() {
            content.push(json!({"type": "text", "text": outcome.content}));
        }
        for call in &outcome.tool_calls {
            content.push(json!({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}));
        }
        json!({
            "id": Runner::id("msg_"),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": Anthropic::stop_reason(result, !outcome.tool_calls.is_empty()),
            "stop_sequence": result.stop,
            "usage": Anthropic::usage(result),
            "timings": Timings::json(&result.usage),
        })
    }

    pub fn models(model: &str, created: u64) -> Value {
        json!({"data": [Anthropic::model(model, created)], "has_more": false, "first_id": model, "last_id": model})
    }

    pub fn model(model: &str, created: u64) -> Value {
        json!({"type": "model", "id": model, "display_name": model, "created_at": Anthropic::rfc3339(created)})
    }

    /// `seconds` since the epoch as an RFC 3339 UTC time.
    pub fn rfc3339(seconds: u64) -> String {
        let days: i64 = (seconds / 86400) as i64;
        let rest: u64 = seconds % 86400;
        // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
        let z: i64 = days + 719468;
        let era: i64 = z.div_euclid(146097);
        let doe: i64 = z - era * 146097;
        let yoe: i64 = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let doy: i64 = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp: i64 = (5 * doy + 2) / 153;
        let day: i64 = doy - (153 * mp + 2) / 5 + 1;
        let month: i64 = if mp < 10 { mp + 3 } else { mp - 9 };
        let year: i64 = yoe + era * 400 + i64::from(month <= 2);
        format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest / 60 % 60, rest % 60)
    }
}

impl AnthropicStream {
    pub fn new(model: &str) -> AnthropicStream {
        AnthropicStream { id: Runner::id("msg_"), model: model.to_string(), open: None, index: 0, tool_use: false }
    }

    fn frame(data: Value) -> String {
        let name: String = data["type"].as_str().unwrap_or_default().to_string();
        SSE::frame(Some(&name), &data.to_string())
    }

    fn close(&mut self) -> String {
        match self.open.take() {
            Some(block) => {
                let mut out: String = String::new();
                if block == Block::Thinking {
                    out.push_str(&AnthropicStream::frame(json!({
                        "type": "content_block_delta", "index": self.index,
                        "delta": {"type": "signature_delta", "signature": ""},
                    })));
                }
                out.push_str(&AnthropicStream::frame(json!({"type": "content_block_stop", "index": self.index})));
                self.index += 1;
                out
            }
            None => String::new(),
        }
    }

    fn delta(&mut self, block: Block, text: &str) -> String {
        let mut out: String = String::new();
        if self.open != Some(block) {
            out.push_str(&self.close());
            let start: Value = match block {
                Block::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
                Block::Text => json!({"type": "text", "text": ""}),
            };
            out.push_str(&AnthropicStream::frame(
                json!({"type": "content_block_start", "index": self.index, "content_block": start}),
            ));
            self.open = Some(block);
        }
        let delta: Value = match block {
            Block::Thinking => json!({"type": "thinking_delta", "thinking": text}),
            Block::Text => json!({"type": "text_delta", "text": text}),
        };
        out.push_str(&AnthropicStream::frame(
            json!({"type": "content_block_delta", "index": self.index, "delta": delta}),
        ));
        out
    }
}

impl StreamFormat for AnthropicStream {
    fn start(&mut self, prompt_tokens: usize) -> String {
        AnthropicStream::frame(json!({
            "type": "message_start",
            "message": {
                "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
                "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
            },
        }))
    }

    fn event(&mut self, event: &ChatEvent, _tokens: usize) -> String {
        match event {
            ChatEvent::Reasoning(t) => self.delta(Block::Thinking, t),
            ChatEvent::Content(t) => self.delta(Block::Text, t),
            ChatEvent::ToolCall(call) => {
                self.tool_use = true;
                let mut out: String = self.close();
                out.push_str(&AnthropicStream::frame(json!({
                    "type": "content_block_start", "index": self.index,
                    "content_block": {"type": "tool_use", "id": call.id, "name": call.name, "input": {}},
                })));
                out.push_str(&AnthropicStream::frame(json!({
                    "type": "content_block_delta", "index": self.index,
                    "delta": {"type": "input_json_delta", "partial_json": Value::Object(call.arguments.clone()).to_string()},
                })));
                out.push_str(&AnthropicStream::frame(json!({"type": "content_block_stop", "index": self.index})));
                self.index += 1;
                out
            }
        }
    }

    fn finish(&mut self, result: &GenerationResult) -> String {
        let mut out: String = self.close();
        out.push_str(&AnthropicStream::frame(json!({
            "type": "message_delta",
            "delta": {"stop_reason": Anthropic::stop_reason(result, self.tool_use), "stop_sequence": result.stop},
            // The final counts; message_start could only give the prompt length.
            "usage": Anthropic::usage(result),
            "timings": Timings::json(&result.usage),
        })));
        out.push_str(&AnthropicStream::frame(json!({"type": "message_stop"})));
        out
    }

    fn error(&mut self, error: &APIError) -> String {
        AnthropicStream::frame(error.body(Dialect::Anthropic))
    }
}
