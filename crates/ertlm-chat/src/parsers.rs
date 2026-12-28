use serde_json::{Map, Value};

use crate::messages::{Tool, ToolCall};

/// What generated text turned out to be.
#[derive(Clone, Debug, PartialEq)]
pub enum ChatEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
}

/// Splits a model's generated text, as it streams in, into reasoning, content
/// and tool calls. Text that may be the start of a tag is held until it is
/// known not to be, so no partial tag ever reaches a client.
pub trait OutputParser: Send {
    fn push(&mut self, text: &str) -> Vec<ChatEvent>;
    /// End of generation: whatever is held, as the state it was in.
    fn finish(&mut self) -> Vec<ChatEvent>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// The start of reasoning: an opening tag the model repeats carries no
    /// text, nor do the newlines after one. `true` once a tag was read.
    ReasoningStart(bool),
    Reasoning,
    /// The start of content: of output that does not begin in reasoning,
    /// after `</think>` and after a tool call. Leading newlines are dropped.
    ContentStart,
    Content,
    ToolCall,
}

/// The output syntax of Qwen: `<think>…</think>` then content, with tool
/// calls as Qwen 3.5 and later (and Qwen4) write them,
///
/// ```text
/// <tool_call>
/// <function=NAME>
/// <parameter=KEY>
/// VALUE
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// or as Qwen 2.5 and Qwen 3 do (the Hermes form):
///
/// ```text
/// <tool_call>
/// {"name": "NAME", "arguments": {"KEY": VALUE}}
/// </tool_call>
/// ```
///
/// What stands between the tags and is neither is not a call: it is passed
/// on as the text it is. So is a call that the output ends in the middle
/// of (a length limit): whoever is given a call runs it, and half a call
/// is another call (a command without its last words, without the
/// parameter that was still to come).
pub struct QwenParser {
    state: State,
    /// The output not yet decided: `held` from `taken` on.
    held: String,
    /// The bytes of `held` that are dealt with. They go when they are most
    /// of it, so that text is moved a bounded number of times however many
    /// tags one piece holds.
    taken: usize,
    /// In a tool call: the bytes of the held text already searched for its
    /// end.
    searched: usize,
    /// In reasoning and in content: the bytes at the start of the held
    /// text that are blank text held back (newlines that may end the
    /// reasoning, white space that may come before a tool call). No tag
    /// starts in them, and they are not read again: a model that writes
    /// nothing but white space for a long time costs time in proportion to
    /// it.
    blank: usize,
    /// In a tool call: the white space that stood before it, which is
    /// content if what follows turns out not to be a call.
    before: String,
    tools: Vec<Tool>,
    /// Whether tool calls are looked for.
    reads_calls: bool,
    calls: usize,
    id_prefix: String,
}

impl QwenParser {
    pub const THINK_OPEN: &'static str = "<think>";
    pub const THINK_CLOSE: &'static str = "</think>";
    pub const CALL_OPEN: &'static str = "<tool_call>";
    pub const CALL_CLOSE: &'static str = "</tool_call>";
    /// The bytes dealt with from which the held text is moved up.
    const COMPACT: usize = 4096;

    /// A parser for output that starts inside reasoning (the prompt ended with
    /// `<think>`) or not. `tools` give argument types; call ids are
    /// `id_prefix` followed by a counter.
    pub fn new(starts_in_reasoning: bool, tools: Vec<Tool>, id_prefix: &str) -> QwenParser {
        QwenParser {
            state: if starts_in_reasoning { State::ReasoningStart(false) } else { State::ContentStart },
            held: String::new(),
            taken: 0,
            searched: 0,
            blank: 0,
            before: String::new(),
            tools,
            reads_calls: true,
            calls: 0,
            id_prefix: id_prefix.to_string(),
        }
    }

    /// Reasoning only: what looks like a tool call is the text it is, as in an answer
    /// to somebody who offered no tools.
    pub fn without_calls(self) -> QwenParser {
        QwenParser { reads_calls: false, ..self }
    }

    /// The output not yet decided.
    fn text(&self) -> &str {
        &self.held[self.taken..]
    }

    /// Let go of the first `count` bytes of the held text.
    fn take(&mut self, count: usize) {
        self.taken += count;
        if self.taken == self.held.len() {
            self.held.clear();
            self.taken = 0;
        } else if self.taken >= QwenParser::COMPACT && self.taken >= self.held.len() / 2 {
            self.held.drain(..self.taken);
            self.taken = 0;
        }
    }

    /// The longest suffix of `text` that is a proper prefix of `tag`.
    fn partial_suffix(text: &str, tag: &str) -> usize {
        let max: usize = tag.len().saturating_sub(1).min(text.len());
        (1..=max)
            .rev()
            .find(|&n: &usize| text.is_char_boundary(text.len() - n) && tag.starts_with(&text[text.len() - n..]))
            .unwrap_or(0)
    }

    fn emit(events: &mut Vec<ChatEvent>, state: State, text: &str) {
        if text.is_empty() {
            return;
        }
        let event: ChatEvent = match state {
            State::Reasoning => ChatEvent::Reasoning(text.to_string()),
            _ => ChatEvent::Content(text.to_string()),
        };
        match (events.last_mut(), event) {
            (Some(ChatEvent::Reasoning(a)), ChatEvent::Reasoning(b)) => a.push_str(&b),
            (Some(ChatEvent::Content(a)), ChatEvent::Content(b)) => a.push_str(&b),
            (_, e) => events.push(e),
        }
    }

    fn step(&mut self, events: &mut Vec<ChatEvent>, last: bool) -> bool {
        match self.state {
            // Decided on the text itself, however it arrives: what may still
            // become the tag is held until it is known.
            State::ReasoningStart(false) => {
                if self.text().starts_with(QwenParser::THINK_OPEN) {
                    self.take(QwenParser::THINK_OPEN.len());
                    self.state = State::ReasoningStart(true);
                    return true;
                }
                if !last && QwenParser::THINK_OPEN.starts_with(self.text()) {
                    return false;
                }
                self.state = State::Reasoning;
                true
            }
            State::ReasoningStart(true) => {
                let newlines: usize = self.text().len() - self.text().trim_start_matches('\n').len();
                self.take(newlines);
                if self.text().is_empty() && !last {
                    return false;
                }
                self.state = State::Reasoning;
                true
            }
            State::Reasoning => {
                if let Some(at) = self.text()[self.blank..].find(QwenParser::THINK_CLOSE).map(|at| self.blank + at) {
                    QwenParser::emit(events, State::Reasoning, self.text()[..at].trim_end_matches('\n'));
                    self.take(at + QwenParser::THINK_CLOSE.len());
                    self.blank = 0;
                    self.state = State::ContentStart;
                    return true;
                }
                let keep: usize =
                    if last { 0 } else { QwenParser::partial_suffix(self.text(), QwenParser::THINK_CLOSE) };
                // Trailing newlines may end the reasoning: hold them too.
                let cut: usize = self.cut(keep, last, |c: char| c != '\n');
                QwenParser::emit(events, State::Reasoning, &self.text()[..cut]);
                self.take(cut);
                false
            }
            State::ContentStart => {
                // (The newlines go at once: nothing waits for them.)
                let newlines: usize = self.text().len() - self.text().trim_start_matches('\n').len();
                self.take(newlines);
                if self.text().is_empty() {
                    return false;
                }
                // Output that starts with `<think>` though the prompt did not
                // open one: the model chose to think.
                if self.text().starts_with(QwenParser::THINK_OPEN) {
                    self.take(QwenParser::THINK_OPEN.len());
                    self.state = State::ReasoningStart(true);
                    return true;
                }
                if !last && QwenParser::THINK_OPEN.starts_with(self.text()) {
                    return false;
                }
                self.blank = 0;
                self.state = State::Content;
                true
            }
            State::Content if !self.reads_calls => {
                let all: usize = self.text().len();
                QwenParser::emit(events, State::Content, self.text());
                self.take(all);
                false
            }
            State::Content => {
                if let Some(at) = self.text()[self.blank..].find(QwenParser::CALL_OPEN).map(|at| self.blank + at) {
                    // White space before a tool call is not content (it is
                    // kept: it is content if this is no call after all).
                    let solid: usize = self.text()[..at].trim_end().len();
                    QwenParser::emit(events, State::Content, &self.text()[..solid]);
                    self.before = self.text()[solid..at].to_string();
                    self.take(at + QwenParser::CALL_OPEN.len());
                    self.blank = 0;
                    self.state = State::ToolCall;
                    self.searched = 0;
                    return true;
                }
                let keep: usize = if last { 0 } else { QwenParser::partial_suffix(self.text(), QwenParser::CALL_OPEN) };
                // Whitespace before a tool call is not content: hold it.
                let cut: usize = self.cut(keep, last, |c: char| !c.is_whitespace());
                QwenParser::emit(events, State::Content, &self.text()[..cut]);
                self.take(cut);
                false
            }
            State::ToolCall => {
                // Only what the last search did not see (and a tag's length
                // before it): a long call arrives in many small pieces.
                let mut from: usize = self.searched.saturating_sub(QwenParser::CALL_CLOSE.len() - 1);
                while !self.text().is_char_boundary(from) {
                    from -= 1;
                }
                self.searched = self.text().len();
                let end: Option<usize> = self.text()[from..].find(QwenParser::CALL_CLOSE).map(|at| from + at);
                if end.is_none() && !last {
                    return false;
                }
                // The call: up to its end tag. Without one (the output
                // ended in the call), all that is there but what may be
                // the start of that tag: a call only if it is whole so.
                let (length, through): (usize, usize) = match end {
                    Some(at) => (at, at + QwenParser::CALL_CLOSE.len()),
                    None => {
                        let all: usize = self.text().len();
                        (all - QwenParser::partial_suffix(self.text(), QwenParser::CALL_CLOSE), all)
                    }
                };
                let before: String = std::mem::take(&mut self.before);
                match self.call_of(&self.text()[..length], end.is_some()) {
                    Some((name, arguments)) => {
                        let id: String = format!("{}{}", self.id_prefix, self.calls);
                        self.calls += 1;
                        events.push(ChatEvent::ToolCall(ToolCall { id, name, arguments }));
                        self.state = State::ContentStart;
                    }
                    None => {
                        // Not a call: the text it is, after the white space
                        // that stood before it, and before text like any
                        // other.
                        let text: String = format!("{before}{}{}", QwenParser::CALL_OPEN, &self.text()[..through]);
                        QwenParser::emit(events, State::Content, &text);
                        self.blank = 0;
                        self.state = State::Content;
                    }
                }
                self.take(through);
                end.is_some()
            }
        }
    }

    /// How much of the held text can be emitted, when its last `keep`
    /// bytes may start a tag: all before them at the `last` step, and
    /// otherwise up to the last character that is `solid` (the blank text
    /// after it is held back, and counted in `blank` for the next step).
    fn cut(&mut self, keep: usize, last: bool, solid: impl Fn(char) -> bool) -> usize {
        let end: usize = self.text().len() - keep;
        let cut: usize = if last {
            end
        } else {
            // (Looked for after the blank start only, which holds none.)
            match self.text()[self.blank..end].char_indices().rfind(|(_, c)| solid(*c)) {
                Some((at, c)) => self.blank + at + c.len_utf8(),
                None => 0,
            }
        };
        self.blank = end - cut;
        cut
    }

    /// The name and arguments of the call written between the tags, in
    /// either form. `closed`: its end tag was there; a call the output
    /// ended in must be whole without it.
    fn call_of(&self, body: &str, closed: bool) -> Option<(String, Map<String, Value>)> {
        let body: &str = body.trim();
        if body.starts_with('{') { QwenParser::json_call(body) } else { self.xml_call(body, closed) }
    }

    /// The name and arguments of a call written as a JSON object with
    /// `name` and `arguments` (an object; none is no argument).
    pub fn json_call(body: &str) -> Option<(String, Map<String, Value>)> {
        let mut call: Map<String, Value> = serde_json::from_str::<Map<String, Value>>(body).ok()?;
        let name: String = match call.remove("name")? {
            Value::String(name) if !name.trim().is_empty() => name.trim().to_string(),
            _ => return None,
        };
        let arguments: Map<String, Value> = match call.remove("arguments") {
            Some(Value::Object(arguments)) => arguments,
            None | Some(Value::Null) => Map::new(),
            Some(_) => return None,
        };
        Some((name, arguments))
    }

    /// The name and arguments of a call written as `<function=NAME>`, then
    /// `<parameter=KEY>` values that each end in `</parameter>`, then
    /// `</function>` (which a call with its end tag may leave out), with
    /// nothing but white space between them. Without its end tag
    /// (`closed`), a call is whole only once its function has ended:
    /// another parameter may have been to come.
    fn xml_call(&self, body: &str, closed: bool) -> Option<(String, Map<String, Value>)> {
        let named =
            |text: &str| -> bool { !text.is_empty() && !text.contains(|c: char| c.is_whitespace() || c == '<') };
        let (name, mut rest) = body.strip_prefix("<function=")?.split_once('>')?;
        let name: &str = name.trim();
        if !named(name) {
            return None;
        }
        let mut arguments: Map<String, Value> = Map::new();
        let mut ended: bool = false;
        loop {
            rest = rest.trim_start();
            if rest.is_empty() {
                break;
            }
            if let Some(after) = rest.strip_prefix("</function>") {
                if !after.trim().is_empty() {
                    return None;
                }
                ended = true;
                break;
            }
            let (key, value) = rest.strip_prefix("<parameter=")?.split_once('>')?;
            let key: &str = key.trim();
            if !named(key) {
                return None;
            }
            let (raw, after) = value.split_once("</parameter>")?;
            let raw: &str = raw.strip_prefix('\n').unwrap_or(raw);
            let raw: &str = raw.strip_suffix('\n').unwrap_or(raw);
            arguments.insert(key.to_string(), self.convert(name, key, raw));
            rest = after;
        }
        (closed || ended).then(|| (name.to_string(), arguments))
    }

    /// Whether `value` is of the JSON Schema type `name`.
    fn is_type(value: &Value, name: &str) -> bool {
        match name {
            "null" => value.is_null(),
            "boolean" => value.is_boolean(),
            "integer" => value.is_i64() || value.is_u64(),
            "number" => value.is_number(),
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            _ => false,
        }
    }

    /// A parameter value by the schema types of the argument. A string
    /// stays the text it is. Where a string is one of several types
    /// (`["string", "null"]`), the text is a value of another of them if it
    /// is written as one, and a string otherwise. Other types, and an
    /// argument the schema says nothing of, are read as JSON when they
    /// parse (without a schema, text in quotes stays as it is written).
    fn convert(&self, tool: &str, key: &str, raw: &str) -> Value {
        let declared: Vec<&str> =
            self.tools.iter().find(|t: &&Tool| t.name == tool).map(|t| t.argument_types(key)).unwrap_or_default();
        let text = || Value::String(raw.to_string());
        if declared == ["string"] {
            return text();
        }
        let Ok(value) = serde_json::from_str::<Value>(raw) else { return text() };
        if declared.contains(&"string") {
            let other: bool = !value.is_string() && declared.iter().any(|name| QwenParser::is_type(&value, name));
            return if other { value } else { text() };
        }
        if declared.is_empty() && value.is_string() { text() } else { value }
    }
}

impl OutputParser for QwenParser {
    fn push(&mut self, text: &str) -> Vec<ChatEvent> {
        self.held.push_str(text);
        let mut events: Vec<ChatEvent> = Vec::new();
        while self.step(&mut events, false) {}
        events
    }

    fn finish(&mut self) -> Vec<ChatEvent> {
        let mut events: Vec<ChatEvent> = Vec::new();
        while self.step(&mut events, true) {}
        events
    }
}

/// Mistral V15 reasoning and tool calls, using the Tekken control delimiters.
pub struct MistralParser {
    held: String,
    state: MistralState,
    /// Whether tool calls are looked for.
    reads_calls: bool,
    calls: usize,
    id_prefix: String,
}

enum MistralState {
    Text(bool),
    ToolName,
    Arguments { name: String, cursor: usize, depth: usize, quoted: bool, escaped: bool },
}

impl MistralParser {
    pub(crate) const THINK_OPEN: &'static str = "[THINK]";
    const THINK_CLOSE: &'static str = "[/THINK]";
    const CALL: &'static str = "[TOOL_CALLS]";
    const ARGS: &'static str = "[ARGS]";

    pub fn new(starts_in_reasoning: bool, id_prefix: &str) -> Self {
        Self {
            held: String::new(),
            state: MistralState::Text(starts_in_reasoning),
            reads_calls: true,
            calls: 0,
            id_prefix: id_prefix.into(),
        }
    }

    /// As [`QwenParser::without_calls`].
    pub fn without_calls(self) -> Self {
        Self { reads_calls: false, ..self }
    }

    fn step(&mut self, events: &mut Vec<ChatEvent>, last: bool) -> bool {
        match &mut self.state {
            MistralState::Text(reasoning) => {
                let state: State = if *reasoning { State::Reasoning } else { State::Content };
                let markers: &[&str] = match (*reasoning, self.reads_calls) {
                    (true, _) => &[Self::THINK_CLOSE, Self::THINK_OPEN],
                    (false, true) => &[Self::THINK_OPEN, Self::CALL],
                    (false, false) => &[Self::THINK_OPEN],
                };
                if let Some((at, tag)) = markers.iter().filter_map(|tag| self.held.find(tag).map(|at| (at, *tag))).min()
                {
                    QwenParser::emit(events, state, &self.held[..at]);
                    self.held.drain(..at + tag.len());
                    self.state = if tag == Self::CALL {
                        MistralState::ToolName
                    } else {
                        MistralState::Text(tag == Self::THINK_OPEN)
                    };
                    return true;
                }
                let keep: usize = if last {
                    0
                } else {
                    markers.iter().map(|tag| QwenParser::partial_suffix(&self.held, tag)).max().unwrap_or(0)
                };
                let end: usize = self.held.len() - keep;
                QwenParser::emit(events, state, &self.held[..end]);
                self.held.drain(..end);
                false
            }
            MistralState::ToolName => {
                // (The limit is on everything before the arguments, as the
                // text that waits for them is limited below: the same call
                // is then read the same however it arrives.)
                if let Some(at) = self.held.find(Self::ARGS) {
                    let name: &str = self.held[..at].trim();
                    if at <= 256 && !name.is_empty() && !name.contains(char::is_whitespace) {
                        self.state = MistralState::Arguments {
                            name: name.to_string(),
                            cursor: 0,
                            depth: 0,
                            quoted: false,
                            escaped: false,
                        };
                        self.held.drain(..at + Self::ARGS.len());
                        return true;
                    }
                } else if !last && self.held.len() <= 256 + Self::ARGS.len() {
                    return false;
                }
                QwenParser::emit(events, State::Content, Self::CALL);
                self.state = MistralState::Text(false);
                true
            }
            MistralState::Arguments { name, cursor, depth, quoted, escaped } => {
                if *cursor == self.held.len() && !last {
                    return false;
                }
                while let Some(&byte) = self.held.as_bytes().get(*cursor) {
                    *cursor += 1;
                    if *quoted {
                        if *escaped {
                            *escaped = false;
                        } else if byte == b'\\' {
                            *escaped = true;
                        } else if byte == b'"' {
                            *quoted = false;
                        }
                    } else if *depth == 0 {
                        if byte == b'{' {
                            *depth = 1;
                        } else if !matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                            break;
                        }
                    } else {
                        match byte {
                            b'"' => *quoted = true,
                            b'{' | b'[' => *depth += 1,
                            b'}' | b']' => {
                                *depth -= 1;
                                if *depth == 0 {
                                    if let Ok(arguments) =
                                        serde_json::from_str::<Map<String, Value>>(&self.held[..*cursor])
                                    {
                                        events.push(ChatEvent::ToolCall(ToolCall {
                                            id: format!("{}{}", self.id_prefix, self.calls),
                                            name: std::mem::take(name),
                                            arguments,
                                        }));
                                        self.calls += 1;
                                        self.held.drain(..*cursor);
                                        self.state = MistralState::Text(false);
                                        return true;
                                    }
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    if *cursor == self.held.len() && !last {
                        return false;
                    }
                }
                QwenParser::emit(events, State::Content, &format!("{}{name}{}", Self::CALL, Self::ARGS));
                self.state = MistralState::Text(false);
                true
            }
        }
    }
}

impl OutputParser for MistralParser {
    fn push(&mut self, text: &str) -> Vec<ChatEvent> {
        self.held.push_str(text);
        let mut events: Vec<ChatEvent> = Vec::new();
        while self.step(&mut events, false) {}
        events
    }

    fn finish(&mut self) -> Vec<ChatEvent> {
        let mut events: Vec<ChatEvent> = Vec::new();
        while self.step(&mut events, true) {}
        events
    }
}

/// Output with no structure: everything is content.
pub struct PlainParser;

impl OutputParser for PlainParser {
    fn push(&mut self, text: &str) -> Vec<ChatEvent> {
        if text.is_empty() { Vec::new() } else { vec![ChatEvent::Content(text.to_string())] }
    }

    fn finish(&mut self) -> Vec<ChatEvent> {
        Vec::new()
    }
}
