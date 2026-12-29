//! Chat formats: conversations (messages, tools, reasoning options) into
//! prompts, and generated text back into reasoning, content and tool calls.

pub mod errors;
pub mod format;
pub mod jinja;
pub mod json;
pub mod messages;
pub mod parsers;

pub use errors::ChatError;
pub use format::{ChatFormat, OutputSyntax, Prompt};
pub use jinja::{Alphabet, JinjaFormat, PythonJSON};
pub use json::{ExactJSON, JSONScanner};
pub use messages::{ContentPart, Conversation, Message, ReasoningEffort, Role, Tool, ToolCall};
pub use parsers::{ChatEvent, MistralParser, OutputParser, PlainParser, QwenParser};
