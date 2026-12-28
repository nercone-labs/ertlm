//! ErtLM's own REST API, under `/api/v1/`.
//!
//! - `GET  /api/v1/health`
//! - `GET  /api/v1/model`
//! - `GET  /api/v1/status`
//! - `POST /api/v1/tokenize`   `{"text", "specials"}` → `{"tokens"}`
//! - `POST /api/v1/detokenize` `{"tokens"}` → `{"text"}`
//! - `POST /api/v1/generate`   a raw prompt (text or tokens)
//! - `POST /api/v1/chat`       a conversation in ErtLM's message format
//!
//! Streams are server-sent events named after what they carry (`start`, `progress`,
//! `reasoning`, `content`, `tool_call`, `done`, `error`).

use serde_json::{Map, Value, json};

use ertlm::{Engine, GenerationResult, ModelInfo, SamplerConfig};
use ertlm_chat::{ChatEvent, ContentPart, Conversation, Message, ReasoningEffort, Role, Tool, ToolCall};

use crate::errors::{APIError, Dialect};
use crate::params::Params;
use crate::runner::{GenerationOptions, Outcome, SSE, StreamFormat};
use crate::statistics::Timings;

/// What `/api/v1/generate` should run.
pub enum NativePrompt {
    /// Text; with `specials`, special-token texts in it are recognised.
    Text {
        text: String,
        specials: bool,
    },
    Tokens(Vec<u32>),
}

pub struct NativeGenerateRequest {
    pub prompt: NativePrompt,
    pub options: GenerationOptions,
    pub stream: bool,
}

pub struct NativeChatRequest {
    pub conversation: Conversation,
    pub options: GenerationOptions,
    pub stream: bool,
}

/// Translation between ErtLM's REST format and its types.
pub struct Native;

/// Server-sent events of `/api/v1/generate` and `/api/v1/chat`.
pub struct NativeStream;

impl Native {
    pub const DIALECT: Dialect = Dialect::ErtLM;

    fn options(p: &Params<'_>, sampler: &SamplerConfig) -> Result<GenerationOptions, APIError> {
        let sampler: SamplerConfig = match p.object("sampler")? {
            Some(s) => Params::new(s).sampler(sampler)?,
            None => sampler.clone(),
        };
        let single_call = p.bool("parallel_tool_calls")? == Some(false);
        let (max_tokens, stop) = (p.usize("max_tokens")?, p.strings("stop")?);
        Ok(GenerationOptions { max_tokens, sampler, stop, single_call, cache_scope: 0 })
    }

    pub fn tokens(value: &Value, key: &str) -> Result<Vec<u32>, APIError> {
        value
            .as_array()
            .ok_or_else(|| APIError::invalid(format!("{key} must be an array of token ids")))?
            .iter()
            .map(|t| t.as_u64().filter(|t| *t <= u32::MAX as u64).map(|t| t as u32))
            .collect::<Option<Vec<u32>>>()
            .ok_or_else(|| APIError::invalid(format!("{key} must hold token ids")))
    }

    pub fn generate_request(
        body: &Map<String, Value>,
        sampler: &SamplerConfig,
    ) -> Result<NativeGenerateRequest, APIError> {
        let p: Params<'_> = Params::new(body);
        let prompt: NativePrompt = match (p.get("prompt"), p.get("tokens")) {
            (Some(Value::String(text)), None) => {
                NativePrompt::Text { text: text.clone(), specials: p.bool("specials")?.unwrap_or(true) }
            }
            (None, Some(tokens)) => NativePrompt::Tokens(Native::tokens(tokens, "tokens")?),
            _ => return Err(APIError::invalid("give either prompt (a string) or tokens")),
        };
        Ok(NativeGenerateRequest {
            prompt,
            options: Native::options(&p, sampler)?,
            stream: p.bool("stream")?.unwrap_or(false),
        })
    }

    fn message(value: &Value, index: usize) -> Result<Message, APIError> {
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
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        for (k, call) in p.array("tool_calls")?.into_iter().flatten().enumerate() {
            let c: Params<'_> = Params::new(
                call.as_object()
                    .ok_or_else(|| APIError::invalid(format!("{what}.tool_calls[{k}] must be an object")))?,
            );
            tool_calls.push(ToolCall {
                id: c.string("id")?.unwrap_or_default().to_string(),
                name: c
                    .string("name")?
                    .ok_or_else(|| APIError::invalid(format!("{what}.tool_calls[{k}] needs a name")))?
                    .to_string(),
                arguments: c.object("arguments")?.cloned().unwrap_or_default(),
            });
        }
        Ok(Message {
            role,
            content: p.string("content")?.map(|t| vec![ContentPart::Text(t.to_string())]).unwrap_or_default(),
            reasoning: p.string("reasoning")?.map(str::to_string),
            tool_calls,
            tool_call_id: p.string("tool_call_id")?.map(str::to_string),
            name: p.string("name")?.map(str::to_string),
        })
    }

    pub fn chat_request(body: &Map<String, Value>, sampler: &SamplerConfig) -> Result<NativeChatRequest, APIError> {
        let p: Params<'_> = Params::new(body);
        let messages: Vec<Message> = p
            .array("messages")?
            .ok_or_else(|| APIError::invalid("messages is required"))?
            .iter()
            .enumerate()
            .map(|(i, m)| Native::message(m, i))
            .collect::<Result<_, _>>()?;
        let mut tools: Vec<Tool> = Vec::new();
        for (i, tool) in p.array("tools")?.into_iter().flatten().enumerate() {
            let t: Params<'_> = Params::new(
                tool.as_object().ok_or_else(|| APIError::invalid(format!("tools[{i}] must be an object")))?,
            );
            tools.push(Tool {
                name: t
                    .string("name")?
                    .ok_or_else(|| APIError::invalid(format!("tools[{i}] needs a name")))?
                    .to_string(),
                description: t.string("description")?.map(str::to_string),
                parameters: t.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            });
        }
        let reasoning_effort: Option<ReasoningEffort> = match p.string("reasoning_effort")? {
            None => None,
            Some(s) => Some(
                ReasoningEffort::parse(s)
                    .ok_or_else(|| APIError::invalid(format!("unknown reasoning_effort {s:?}")))?,
            ),
        };
        Ok(NativeChatRequest {
            conversation: Conversation {
                messages,
                tools,
                thinking: p.bool("thinking")?,
                reasoning_effort,
                preserve_thinking: p.bool("preserve_thinking")?,
                add_generation_prompt: true,
                extra: p.object("template_variables")?.cloned().unwrap_or_default(),
            },
            options: Native::options(&p, sampler)?,
            stream: p.bool("stream")?.unwrap_or(false),
        })
    }

    pub fn info(model_id: &str, info: &ModelInfo, engine: &Engine, sampler: &SamplerConfig) -> Value {
        json!({
            "id": model_id,
            "architecture": info.architecture,
            "name": info.name,
            "context_length": engine.context_length(),
            "trained_context_length": info.context_length,
            "vocabulary_size": info.vocabulary_size,
            "tensor_bytes": info.tensor_bytes,
            "chat": engine.has_chat(),
            "tool_calls": engine.reads_tool_calls(),
            "device": engine.device(),
            "sampler": sampler,
            "server_version": env!("CARGO_PKG_VERSION"),
        })
    }

    pub fn tool_call(call: &ToolCall) -> Value {
        json!({"id": call.id, "name": call.name, "arguments": call.arguments})
    }

    pub fn response(outcome: &Outcome, result: &GenerationResult) -> Value {
        json!({
            "reasoning": outcome.reasoning,
            "content": outcome.content,
            "tool_calls": outcome.tool_calls.iter().map(Native::tool_call).collect::<Vec<Value>>(),
            "finish_reason": result.finish_reason,
            "stop": result.stop,
            "usage": result.usage,
            "timings": Timings::json(&result.usage),
        })
    }
}

impl StreamFormat for NativeStream {
    fn start(&mut self, prompt_tokens: usize) -> String {
        SSE::frame(Some("start"), &json!({"prompt_tokens": prompt_tokens}).to_string())
    }

    fn progress(&mut self, total: usize, cached: usize, processed: usize) -> String {
        let data = json!({"prompt_tokens": total, "cached_tokens": cached, "processed_tokens": processed});
        SSE::frame(Some("progress"), &data.to_string())
    }

    fn event(&mut self, event: &ChatEvent, tokens: usize) -> String {
        let text = |t: &str| json!({"text": t, "tokens": tokens}).to_string();
        match event {
            ChatEvent::Reasoning(t) => SSE::frame(Some("reasoning"), &text(t)),
            ChatEvent::Content(t) => SSE::frame(Some("content"), &text(t)),
            ChatEvent::ToolCall(c) => SSE::frame(Some("tool_call"), &Native::tool_call(c).to_string()),
        }
    }

    fn finish(&mut self, result: &GenerationResult) -> String {
        SSE::frame(
            Some("done"),
            &json!({
                "finish_reason": result.finish_reason,
                "stop": result.stop,
                "usage": result.usage,
                "timings": Timings::json(&result.usage),
            })
            .to_string(),
        )
    }

    fn error(&mut self, error: &APIError) -> String {
        SSE::frame(Some("error"), &error.body(Dialect::ErtLM).to_string())
    }
}
