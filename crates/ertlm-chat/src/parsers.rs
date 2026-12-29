use serde_json::{Map, Value};

use crate::json::{ExactJSON, JSONScanner};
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

/// Text that is taken from its start as it is dealt with, while more arrives
/// at its end.
#[derive(Default)]
struct Held {
    text: String,
    /// The bytes of `text` that are dealt with. They go when they are most
    /// of it, so that text is moved a bounded number of times however many
    /// tags one piece holds.
    taken: usize,
}

impl Held {
    /// The bytes dealt with from which the text is moved up.
    const COMPACT: usize = 4096;

    fn push(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// The text not yet dealt with.
    fn text(&self) -> &str {
        &self.text[self.taken..]
    }

    /// Let go of the first `count` bytes of it.
    fn take(&mut self, count: usize) {
        self.taken += count;
        if self.taken == self.text.len() {
            self.text.clear();
            self.taken = 0;
        } else if self.taken >= Held::COMPACT && self.taken >= self.text.len() / 2 {
            self.text.drain(..self.taken);
            self.taken = 0;
        }
    }
}

/// How the text of a call goes on, as far as it was read.
#[derive(Clone, Copy, Debug, Default)]
enum CallForm {
    /// Nothing but white space yet.
    #[default]
    Unknown,
    Object(JSONScanner),
    /// `<function=…>`, and whether in the value of a parameter.
    Function(bool),
    /// Neither: any end tag ends it.
    Other,
}

/// Looks for the end tag of a call in its text as it arrives, reading each
/// byte once.
///
/// An end tag inside a value is part of the value: a call may write a file
/// that holds one. A value that never ends had none inside, so that a broken
/// call does not take what follows it for its value: the tag was the end if
/// a JSON string goes on past its line, if what ends as a JSON object is none, if
/// another call begins before the value or the object ends, or if the output ends.
#[derive(Default)]
struct CallEnd {
    /// The bytes read.
    at: usize,
    form: CallForm,
    /// The last end tag in the value being read.
    passed: Option<usize>,
}

impl CallEnd {
    const FUNCTION: &'static str = "<function=";
    const VALUE_OPEN: &'static str = "<parameter=";
    const VALUE_CLOSE: &'static str = "</parameter>";

    /// Where the end tag stands in `text`, the call's text so far; `None`
    /// while it is not there or not known to be the end.
    fn find(&mut self, text: &str) -> Option<usize> {
        let bytes: &[u8] = text.as_bytes();
        while let Some(&byte) = bytes.get(self.at) {
            let (at, rest): (usize, &[u8]) = (self.at, &bytes[self.at..]);
            let tags: &[&str] = match self.form {
                CallForm::Unknown => &[CallEnd::FUNCTION, QwenParser::CALL_CLOSE],
                CallForm::Function(false) => &[CallEnd::VALUE_OPEN, QwenParser::CALL_CLOSE],
                CallForm::Function(true) => &[CallEnd::VALUE_CLOSE, QwenParser::CALL_CLOSE, QwenParser::CALL_OPEN],
                CallForm::Object(_) => &[QwenParser::CALL_CLOSE, QwenParser::CALL_OPEN],
                CallForm::Other => &[QwenParser::CALL_CLOSE],
            };
            let mut tag: Option<&str> = None;
            if byte == b'<' {
                tag = tags.iter().copied().find(|tag| rest.starts_with(tag.as_bytes()));
                if tag.is_none() && tags.iter().any(|tag| tag.as_bytes().starts_with(rest)) {
                    // It may become one.
                    return None;
                }
            }
            if tag == Some(QwenParser::CALL_OPEN) && self.passed.is_some() {
                return self.passed;
            }
            let ends: bool = tag == Some(QwenParser::CALL_CLOSE);
            self.form = match self.form {
                CallForm::Unknown if byte.is_ascii_whitespace() => CallForm::Unknown,
                CallForm::Unknown if tag == Some(CallEnd::FUNCTION) => CallForm::Function(false),
                CallForm::Unknown if byte != b'{' => CallForm::Other,
                CallForm::Object(json) if json.quoted && byte < b' ' => {
                    if self.passed.is_some() {
                        return self.passed;
                    }
                    CallForm::Other
                }
                CallForm::Unknown | CallForm::Object(_) => {
                    let mut json: JSONScanner = match self.form {
                        CallForm::Object(json) => json,
                        _ => JSONScanner::default(),
                    };
                    json.read(byte);
                    CallForm::Object(json)
                }
                CallForm::Function(false) if tag == Some(CallEnd::VALUE_OPEN) => CallForm::Function(true),
                CallForm::Function(true) if tag == Some(CallEnd::VALUE_CLOSE) => CallForm::Function(false),
                form => form,
            };
            let in_value: bool = match self.form {
                CallForm::Object(json) => json.quoted,
                CallForm::Function(in_value) => in_value,
                CallForm::Unknown | CallForm::Other => false,
            };
            if ends && !in_value {
                return self.passed.or(Some(at));
            }
            if ends {
                self.passed = Some(at);
            } else if self.passed.is_some() && !in_value {
                // The value is over. (A quote in later text ends a JSON string as well: only
                // the whole object tells whether the tag was in one.)
                match self.form {
                    CallForm::Object(json) if json.depth > 0 => {}
                    CallForm::Object(_) if ExactJSON::read(&text[..=at]).is_none() => return self.passed,
                    _ => self.passed = None,
                }
            }
            self.at += 1;
        }
        None
    }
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
    /// The output not yet decided.
    held: Held,
    /// In a tool call: the search for its end in the held text.
    end: CallEnd,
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

    /// A parser for output that starts inside reasoning (the prompt ended with
    /// `<think>`) or not. `tools` give argument types; call ids are
    /// `id_prefix` followed by a counter.
    pub fn new(starts_in_reasoning: bool, tools: Vec<Tool>, id_prefix: &str) -> QwenParser {
        QwenParser {
            state: if starts_in_reasoning { State::ReasoningStart(false) } else { State::ContentStart },
            held: Held::default(),
            end: CallEnd::default(),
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
                if self.held.text().starts_with(QwenParser::THINK_OPEN) {
                    self.held.take(QwenParser::THINK_OPEN.len());
                    self.state = State::ReasoningStart(true);
                    return true;
                }
                if !last && QwenParser::THINK_OPEN.starts_with(self.held.text()) {
                    return false;
                }
                self.state = State::Reasoning;
                true
            }
            State::ReasoningStart(true) => {
                let newlines: usize = self.held.text().len() - self.held.text().trim_start_matches('\n').len();
                self.held.take(newlines);
                if self.held.text().is_empty() && !last {
                    return false;
                }
                self.state = State::Reasoning;
                true
            }
            State::Reasoning => {
                if let Some(at) = self.held.text()[self.blank..].find(QwenParser::THINK_CLOSE).map(|at| self.blank + at)
                {
                    QwenParser::emit(events, State::Reasoning, self.held.text()[..at].trim_end_matches('\n'));
                    self.held.take(at + QwenParser::THINK_CLOSE.len());
                    self.blank = 0;
                    self.state = State::ContentStart;
                    return true;
                }
                let keep: usize =
                    if last { 0 } else { QwenParser::partial_suffix(self.held.text(), QwenParser::THINK_CLOSE) };
                // Trailing newlines may end the reasoning: hold them too.
                let cut: usize = self.cut(keep, last, |c: char| c != '\n');
                QwenParser::emit(events, State::Reasoning, &self.held.text()[..cut]);
                self.held.take(cut);
                false
            }
            State::ContentStart => {
                // (The newlines go at once: nothing waits for them.)
                let newlines: usize = self.held.text().len() - self.held.text().trim_start_matches('\n').len();
                self.held.take(newlines);
                if self.held.text().is_empty() {
                    return false;
                }
                // Output that starts with `<think>` though the prompt did not
                // open one: the model chose to think.
                if self.held.text().starts_with(QwenParser::THINK_OPEN) {
                    self.held.take(QwenParser::THINK_OPEN.len());
                    self.state = State::ReasoningStart(true);
                    return true;
                }
                if !last && QwenParser::THINK_OPEN.starts_with(self.held.text()) {
                    return false;
                }
                self.blank = 0;
                self.state = State::Content;
                true
            }
            State::Content if !self.reads_calls => {
                let all: usize = self.held.text().len();
                QwenParser::emit(events, State::Content, self.held.text());
                self.held.take(all);
                false
            }
            State::Content => {
                if let Some(at) = self.held.text()[self.blank..].find(QwenParser::CALL_OPEN).map(|at| self.blank + at) {
                    // White space before a tool call is not content (it is
                    // kept: it is content if this is no call after all).
                    let solid: usize = self.held.text()[..at].trim_end().len();
                    QwenParser::emit(events, State::Content, &self.held.text()[..solid]);
                    self.before = self.held.text()[solid..at].to_string();
                    self.held.take(at + QwenParser::CALL_OPEN.len());
                    self.blank = 0;
                    self.state = State::ToolCall;
                    self.end = CallEnd::default();
                    return true;
                }
                let keep: usize =
                    if last { 0 } else { QwenParser::partial_suffix(self.held.text(), QwenParser::CALL_OPEN) };
                // Whitespace before a tool call is not content: hold it.
                let cut: usize = self.cut(keep, last, |c: char| !c.is_whitespace());
                QwenParser::emit(events, State::Content, &self.held.text()[..cut]);
                self.held.take(cut);
                false
            }
            State::ToolCall => {
                // (At the end of the output, a value it was in never ends.)
                let found: Option<usize> = self.end.find(self.held.text());
                let end: Option<usize> = found.or(if last { self.end.passed } else { None });
                if end.is_none() && !last {
                    return false;
                }
                // The call: up to its end tag. Without one (the output
                // ended in the call), all that is there but what may be
                // the start of that tag: a call only if it is whole so.
                let (length, through): (usize, usize) = match end {
                    Some(at) => (at, at + QwenParser::CALL_CLOSE.len()),
                    None => {
                        let all: usize = self.held.text().len();
                        (all - QwenParser::partial_suffix(self.held.text(), QwenParser::CALL_CLOSE), all)
                    }
                };
                let before: String = std::mem::take(&mut self.before);
                match self.call_of(&self.held.text()[..length], end.is_some()) {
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
                        let text: String = format!("{before}{}{}", QwenParser::CALL_OPEN, &self.held.text()[..through]);
                        QwenParser::emit(events, State::Content, &text);
                        self.blank = 0;
                        self.state = State::Content;
                    }
                }
                self.held.take(through);
                end.is_some()
            }
        }
    }

    /// How much of the held text can be emitted, when its last `keep`
    /// bytes may start a tag: all before them at the `last` step, and
    /// otherwise up to the last character that is `solid` (the blank text
    /// after it is held back, and counted in `blank` for the next step).
    fn cut(&mut self, keep: usize, last: bool, solid: impl Fn(char) -> bool) -> usize {
        let end: usize = self.held.text().len() - keep;
        let cut: usize = if last {
            end
        } else {
            // (Looked for after the blank start only, which holds none.)
            match self.held.text()[self.blank..end].char_indices().rfind(|(_, c)| solid(*c)) {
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
        let Some(Value::Object(mut call)) = ExactJSON::read(body) else { return None };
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
    /// another parameter may have been to come. Two values of one parameter
    /// are no call: which of them was meant is not known.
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
            if !named(key) || arguments.contains_key(key) {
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

    /// A parameter value by the schema types of the argument. A string
    /// stays the text it is. Where a string is one of several types
    /// (`["string", "null"]`), the text is a value of another of them if it
    /// is written as one, and a string otherwise. Other types, and an
    /// argument the schema gives no type, are read as JSON when they parse
    /// (without a type, text in quotes stays as it is written).
    ///
    /// Nothing is lost by that: a number that no JSON value holds stays
    /// text ([`ExactJSON`]), and so does one that would be written another
    /// way (`1.10`, `1234567e10`) unless the schema asks for a number: it
    /// may be a version or a hash.
    fn convert(&self, tool: &str, key: &str, raw: &str) -> Value {
        let declared: Vec<&str> =
            self.tools.iter().find(|t: &&Tool| t.name == tool).map(|t| t.argument_types(key)).unwrap_or_default();
        let text = || Value::String(raw.to_string());
        if declared == ["string"] {
            return text();
        }
        let Some(value) = ExactJSON::read(raw) else { return text() };
        let maybe_text: bool = declared.is_empty() || declared.contains(&"string");
        let respelled: bool = value.as_number().is_some_and(|number| number.to_string() != raw);
        if maybe_text && (value.is_string() || respelled) {
            return text();
        }
        let read_as: &str = Tool::type_of(&value);
        let fits: bool = declared.contains(&read_as) || read_as == "integer" && declared.contains(&"number");
        if maybe_text && !declared.is_empty() && !fits { text() } else { value }
    }
}

impl OutputParser for QwenParser {
    fn push(&mut self, text: &str) -> Vec<ChatEvent> {
        self.held.push(text);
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
///
/// As in [`QwenParser`], what is not written as a call, or cut off in the
/// middle of one, is passed on as the text it is.
pub struct MistralParser {
    held: Held,
    state: MistralState,
    /// Whether tool calls are looked for.
    reads_calls: bool,
    calls: usize,
    id_prefix: String,
}

enum MistralState {
    Text(bool),
    ToolName,
    /// The arguments of a call: the bytes of them read, and what is open there.
    Arguments {
        name: String,
        read: usize,
        json: JSONScanner,
    },
}

impl MistralParser {
    pub(crate) const THINK_OPEN: &'static str = "[THINK]";
    const THINK_CLOSE: &'static str = "[/THINK]";
    const CALL: &'static str = "[TOOL_CALLS]";
    const ARGS: &'static str = "[ARGS]";
    /// The longest name of a tool, with the white space around it.
    const MAX_NAME: usize = 256;

    pub fn new(starts_in_reasoning: bool, id_prefix: &str) -> Self {
        Self {
            held: Held::default(),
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

    /// The first of `markers` in `text`, and where.
    fn marker(text: &str, markers: &[&'static str]) -> Option<(usize, &'static str)> {
        text.match_indices('[').find_map(|(at, _)| {
            markers.iter().find(|marker| text[at..].starts_with(**marker)).map(|marker| (at, *marker))
        })
    }

    /// The name before the arguments, if it can be one.
    fn name_of(text: &str) -> Option<String> {
        let name: &str = text.trim();
        let markers: [&str; 4] = [Self::THINK_OPEN, Self::THINK_CLOSE, Self::CALL, Self::ARGS];
        let valid: bool =
            !name.is_empty() && !name.contains(char::is_whitespace) && Self::marker(name, &markers).is_none();
        valid.then(|| name.to_string())
    }

    fn step(&mut self, events: &mut Vec<ChatEvent>, last: bool) -> bool {
        let text: &str = self.held.text();
        match &mut self.state {
            MistralState::Text(reasoning) => {
                let state: State = if *reasoning { State::Reasoning } else { State::Content };
                let markers: &[&str] = match (*reasoning, self.reads_calls) {
                    (true, _) => &[Self::THINK_CLOSE, Self::THINK_OPEN],
                    (false, true) => &[Self::THINK_OPEN, Self::CALL],
                    (false, false) => &[Self::THINK_OPEN],
                };
                if let Some((at, marker)) = Self::marker(text, markers) {
                    QwenParser::emit(events, state, &text[..at]);
                    self.held.take(at + marker.len());
                    self.state = if marker == Self::CALL {
                        MistralState::ToolName
                    } else {
                        MistralState::Text(marker == Self::THINK_OPEN)
                    };
                    return true;
                }
                let keep: usize = if last {
                    0
                } else {
                    markers.iter().map(|marker| QwenParser::partial_suffix(text, marker)).max().unwrap_or(0)
                };
                let end: usize = text.len() - keep;
                QwenParser::emit(events, state, &text[..end]);
                self.held.take(end);
                false
            }
            MistralState::ToolName => {
                // (Looked for as far as a name may reach and no further: the
                // same call is then read the same however it arrives.)
                let reach: usize = Self::MAX_NAME + Self::ARGS.len();
                match text[..text.floor_char_boundary(reach)].find(Self::ARGS) {
                    Some(at) => {
                        if let Some(name) = Self::name_of(&text[..at]) {
                            self.held.take(at + Self::ARGS.len());
                            self.state = MistralState::Arguments { name, read: 0, json: JSONScanner::default() };
                            return true;
                        }
                    }
                    None if !last && text.len() < reach => return false,
                    None => {}
                }
                QwenParser::emit(events, State::Content, Self::CALL);
                self.state = MistralState::Text(false);
                true
            }
            MistralState::Arguments { name, read, json } => {
                // An object, after white space at most.
                let mut object: bool = true;
                let mut ended: bool = false;
                while let Some(&byte) = text.as_bytes().get(*read)
                    && !ended
                {
                    let before: usize = json.depth;
                    if before == 0 && byte != b'{' {
                        object = matches!(byte, b' ' | b'\t' | b'\n' | b'\r');
                        if !object {
                            break;
                        }
                    }
                    json.read(byte);
                    ended = before == 1 && json.depth == 0;
                    *read += 1;
                }
                if object && !ended && !last {
                    return false;
                }
                // What was read of arguments that are none is not looked
                // through for further calls (nor then is what they hold).
                let arguments: &str = &text[..*read];
                match ExactJSON::read(arguments) {
                    Some(Value::Object(arguments)) if ended => {
                        events.push(ChatEvent::ToolCall(ToolCall {
                            id: format!("{}{}", self.id_prefix, self.calls),
                            name: std::mem::take(name),
                            arguments,
                        }));
                        self.calls += 1;
                    }
                    _ => {
                        let text: String = format!("{}{name}{}{arguments}", Self::CALL, Self::ARGS);
                        QwenParser::emit(events, State::Content, &text);
                    }
                }
                self.held.take(*read);
                self.state = MistralState::Text(false);
                true
            }
        }
    }
}

impl OutputParser for MistralParser {
    fn push(&mut self, text: &str) -> Vec<ChatEvent> {
        self.held.push(text);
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
