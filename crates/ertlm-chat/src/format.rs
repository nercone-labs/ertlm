use ertlm_tokenizer::Segment;

use crate::errors::ChatError;
use crate::jinja::JinjaFormat;
use crate::messages::{ContentPart, Conversation, Message, Role};
use crate::parsers::{MistralParser, OutputParser, PlainParser, QwenParser};

/// How a model writes reasoning and tool calls in its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputSyntax {
    /// Everything is content.
    Plain,
    /// `<think>…</think>`; tool calls are not read (DeepSeek V4).
    Thinking,
    /// `<think>…</think>`, and tool calls in `<tool_call>` tags: as
    /// `<function=…>` XML (Qwen 3.5 and later, Qwen4) or as a JSON object
    /// (Qwen 2.5, Qwen 3).
    Qwen,
    /// Mistral V15 bracketed reasoning and tool call markers.
    Mistral,
}

impl OutputSyntax {
    /// The output syntax of a tokenizer family (GGUF `tokenizer.ggml.pre`).
    pub fn for_gguf_pre(pre: &str) -> OutputSyntax {
        match pre {
            "qwen2" | "qwen35" | "qwen4" => OutputSyntax::Qwen,
            "tekken-num3" => OutputSyntax::Mistral,
            "deepseek-v3" | "joyai-llm" => OutputSyntax::Thinking,
            _ => OutputSyntax::Plain,
        }
    }

    /// Whether the tool calls of a model are found in its output.
    pub fn reads_tool_calls(self) -> bool {
        matches!(self, OutputSyntax::Qwen | OutputSyntax::Mistral)
    }

    /// The reasoning and the answer of an assistant's `text` that holds
    /// both, as a model of this syntax writes them: the reasoning is what
    /// stands before the first closing tag (after an opening tag, if there
    /// is one), the answer what follows the last; the newlines between
    /// them and the tags belong to neither. `None` for text without
    /// reasoning in it, and for a syntax whose reasoning is not written in
    /// a message's text.
    ///
    /// This is how the templates of Qwen 3 and Qwen 3.6 read an earlier
    /// answer back
    /// (`content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')`
    /// and `content.split('</think>')[-1].lstrip('\n')`).
    pub fn split_reasoning(self, text: &str) -> Option<(String, String)> {
        if self != OutputSyntax::Qwen {
            return None;
        }
        let (before, _) = text.split_once(QwenParser::THINK_CLOSE)?;
        let reasoning: &str = before.trim_end_matches('\n').rsplit(QwenParser::THINK_OPEN).next().unwrap_or("");
        let answer: &str = text.rsplit(QwenParser::THINK_CLOSE).next().unwrap_or("");
        Some((reasoning.trim_start_matches('\n').to_string(), answer.trim_start_matches('\n').to_string()))
    }

    /// `conversation` with the reasoning that assistant messages hold in
    /// their text ([`OutputSyntax::split_reasoning`]) apart, as
    /// [`Message::reasoning`]; `None` if no message holds any.
    ///
    /// A template that takes it apart itself does so by looking for the
    /// tags in the text, which it cannot do with message text here (see
    /// [`JinjaFormat`]): the reasoning of an earlier turn would stay in
    /// the prompt as text, where the template drops it or writes it as
    /// reasoning. A template that does not (Qwen 3.8's) is given what it
    /// is given by a client that sends the reasoning apart; left in the
    /// text, the tags would be text here and not the tokens they are in
    /// the model's own output. (White space other than newlines between
    /// the reasoning and the answer goes where the template trims the
    /// answer.)
    pub fn reasoning_apart(self, conversation: &Conversation) -> Option<Conversation> {
        let split = |m: &Message| -> Option<(String, String)> {
            let inline: bool = m.role == Role::Assistant && m.reasoning.is_none() && !m.has_images();
            if inline { self.split_reasoning(&m.joined_text()) } else { None }
        };
        let splits: Vec<Option<(String, String)>> = conversation.messages.iter().map(split).collect();
        if splits.iter().all(Option::is_none) {
            return None;
        }
        let mut apart: Conversation = conversation.clone();
        for (message, split) in apart.messages.iter_mut().zip(splits) {
            if let Some((reasoning, answer)) = split {
                message.reasoning = Some(reasoning);
                message.content = vec![ContentPart::Text(answer)];
            }
        }
        Some(apart)
    }
}

/// A prompt ready to tokenize.
#[derive(Clone, Debug, PartialEq)]
pub struct Prompt {
    pub segments: Vec<Segment>,
    /// The prompt ends inside an open reasoning block, so the output begins
    /// with reasoning.
    pub starts_in_reasoning: bool,
}

/// A model's chat format: how conversations become prompts and how output
/// becomes messages.
pub struct ChatFormat {
    template: JinjaFormat,
    syntax: OutputSyntax,
}

impl ChatFormat {
    pub fn new(template: JinjaFormat, syntax: OutputSyntax) -> ChatFormat {
        ChatFormat { template, syntax }
    }

    pub fn syntax(&self) -> OutputSyntax {
        self.syntax
    }

    pub fn render(&self, conversation: &Conversation) -> Result<Prompt, ChatError> {
        let apart: Option<Conversation> = self.syntax.reasoning_apart(conversation);
        let segments: Vec<Segment> = self.template.render(apart.as_ref().unwrap_or(conversation))?;
        let starts_in_reasoning: bool = match (self.syntax, segments.last()) {
            (OutputSyntax::Qwen | OutputSyntax::Thinking, Some(Segment::Scaffold(s))) => {
                let tail: &str = s.trim_end_matches('\n');
                tail.ends_with("<think>")
            }
            (OutputSyntax::Mistral, Some(Segment::Scaffold(s))) => s.trim_end().ends_with(MistralParser::THINK_OPEN),
            _ => false,
        };
        Ok(Prompt { segments, starts_in_reasoning })
    }

    /// A parser for the output that follows `prompt`. Tool calls are only looked for if
    /// the conversation has tools.
    pub fn parser(&self, prompt: &Prompt, conversation: &Conversation, id_prefix: &str) -> Box<dyn OutputParser> {
        let offered: bool = !conversation.tools.is_empty();
        let qwen = || QwenParser::new(prompt.starts_in_reasoning, conversation.tools.clone(), id_prefix);
        let mistral = || MistralParser::new(prompt.starts_in_reasoning, id_prefix);
        match self.syntax {
            OutputSyntax::Plain => Box::new(PlainParser),
            OutputSyntax::Thinking => Box::new(qwen().without_calls()),
            OutputSyntax::Mistral if offered => Box::new(mistral()),
            OutputSyntax::Mistral => Box::new(mistral().without_calls()),
            OutputSyntax::Qwen if offered => Box::new(qwen()),
            OutputSyntax::Qwen => Box::new(qwen().without_calls()),
        }
    }
}
