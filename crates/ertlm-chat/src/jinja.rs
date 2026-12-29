mod limits;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;

use ertlm_tokenizer::{Segment, Trie};
use minijinja::value::{Kwargs, Value as JinjaValue};
use minijinja::{Environment, Error as JinjaError, ErrorKind};
use serde_json::{Map, Value};

use crate::errors::ChatError;
use crate::messages::{ContentPart, Conversation, Message, ReasoningEffort, Role, ToolCall};

/// A chat format given by a Jinja template, as Hugging Face models (and GGUF's
/// `tokenizer.chat_template`) carry them.
///
/// The template is run as `transformers.apply_chat_template` runs it
/// (`trim_blocks`, `lstrip_blocks`, Python string methods, `tojson` as
/// `json.dumps(ensure_ascii=False)`, `raise_exception`; the `{% generation %}`
/// marker is ignored).
///
/// **Data stays data.** A special token must come from the template alone:
/// not from a message, and not from a message's text put next to the
/// template's (a name ending in `<|im_end|` before the template's `>`).
/// So in everything a conversation's messages hold (content, reasoning, tool
/// calls and their arguments, names and ids), every character that some
/// special text is written with is replaced by a placeholder character
/// before rendering; afterwards each placeholder becomes its character again,
/// marked as data, and a tokenizer takes special tokens from the text
/// between data only. A user who writes `<|im_start|>` gets those
/// characters, never the control token, and the template renders as it
/// would otherwise, with these limits:
///
/// - To the template, the replaced characters of message text are opaque:
///   it can move, trim, split at white space, measure and print message
///   text, but a comparison of message text with a literal
///   (`name == 'python'`, `'</think>' in content`) does not hold, and what
///   works on single characters (`upper`, `replace`, `count`, a sort) sees
///   the placeholders. White space, quotes, backslashes and control
///   characters are never replaced, so trimming and JSON escaping work as
///   ever, and `tojson` reads placeholders as what they stand for (see
///   [`PythonJSON::alphabet`]). A special text that is written with any
///   of those characters is therefore not kept apart from data: message
///   text can supply that character of it, between the template's others.
///   (No vocabulary of the supported families has such a text.)
/// - Tool definitions and the template's own settings (`extra`) are the
///   application's configuration, which templates compute on: there, only
///   whole special texts are replaced, so a text that becomes special
///   only once the template has changed it (joined to its own, cut, in
///   another case) is not kept out.
/// - What a template computes from message text is its own text: the
///   digits of a number or of a length, the letters of a changed case.
///
/// A template cannot itself be written with the private-use characters
/// placeholders are taken from (it is refused): its text would be read as
/// message text.
///
/// The template runs in minijinja, which is not Jinja2 in every corner: a
/// float printed outside `tojson` is written as Rust writes it (`1e16` as
/// `10000000000000000.0`), U+001C to U+001F are not white space to `trim`
/// and `split`, and `tojson` writes an undefined value as `null`.
pub struct JinjaFormat {
    environment: Environment<'static>,
    /// Special-token texts to keep out of data.
    specials: Trie,
    /// The characters special texts are written with, and each one's
    /// placeholder.
    alphabet: Arc<Alphabet>,
    /// Whether the template names a developer role (else such a message is
    /// a system message).
    knows_developer: bool,
    bos: String,
    eos: String,
}

/// The template the environment is compiled under.
const TEMPLATE_NAME: &str = "chat";

/// Placeholders are taken from Unicode plane 15 (private use). Characters of
/// planes 15 and 16 in the input are replaced too, so no input can forge a
/// placeholder.
const PLACEHOLDER_BASE: u32 = 0xF0000;
const PLACEHOLDER_LIMIT: u32 = 0xFFFFD - PLACEHOLDER_BASE;

/// The characters a format's special texts are written with, each with the
/// placeholder that stands for it in message text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Alphabet {
    placeholders: HashMap<char, char>,
    /// The character of each placeholder, in the placeholders' order.
    characters: Vec<char>,
}

impl Alphabet {
    /// The alphabet of `characters`. Their placeholders are the first of
    /// the range, in the characters' order.
    pub fn new(characters: &BTreeSet<char>) -> Result<Alphabet, ChatError> {
        if characters.len() as u32 >= PLACEHOLDER_LIMIT {
            return Err(ChatError::Invalid("the special tokens are written with too many distinct characters".into()));
        }
        let characters: Vec<char> = characters.iter().copied().collect();
        let placeholders: HashMap<char, char> = characters
            .iter()
            .enumerate()
            .map(|(i, c)| (*c, char::from_u32(PLACEHOLDER_BASE + i as u32).expect("plane 15 is valid")))
            .collect();
        Ok(Alphabet { placeholders, characters })
    }

    /// Whether `c` is of the range placeholders are taken from.
    pub fn is_reserved(c: char) -> bool {
        c as u32 >= PLACEHOLDER_BASE
    }

    pub fn len(&self) -> usize {
        self.characters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.characters.is_empty()
    }

    /// The placeholder of `c`, if special texts are written with it.
    pub fn placeholder(&self, c: char) -> Option<char> {
        self.placeholders.get(&c).copied()
    }

    /// The character `placeholder` stands for, if it is one of this
    /// alphabet's.
    pub fn character(&self, placeholder: char) -> Option<char> {
        self.characters.get((placeholder as u32).checked_sub(PLACEHOLDER_BASE)? as usize).copied()
    }
}

/// The escaping of one render: placeholder → original character.
struct Escapes<'s> {
    specials: &'s Trie,
    alphabet: &'s Alphabet,
    /// The original of each placeholder: the alphabet's, then those of the
    /// reserved characters this input holds.
    originals: Vec<char>,
    reserved: HashMap<char, char>,
}

impl<'s> Escapes<'s> {
    fn new(format: &'s JinjaFormat) -> Escapes<'s> {
        Escapes {
            specials: &format.specials,
            alphabet: &format.alphabet,
            originals: format.alphabet.characters.clone(),
            reserved: HashMap::new(),
        }
    }

    fn is_reserved(c: char) -> bool {
        Alphabet::is_reserved(c)
    }

    /// Whether `c` is never replaced: templates trim and split at white
    /// space, and JSON escapes quotes, backslashes and control characters.
    fn is_exempt(c: char) -> bool {
        c.is_whitespace() || c.is_control() || c == '"' || c == '\\'
    }

    /// The placeholder of a character of the input.
    fn placeholder(&mut self, original: char) -> Result<char, ChatError> {
        if let Some(p) = self.alphabet.placeholder(original).or_else(|| self.reserved.get(&original).copied()) {
            return Ok(p);
        }
        let n: u32 = self.originals.len() as u32;
        if n >= PLACEHOLDER_LIMIT {
            return Err(ChatError::Invalid("too many distinct private-use characters in the input".into()));
        }
        let p: char = char::from_u32(PLACEHOLDER_BASE + n).expect("plane 15 is valid");
        self.originals.push(original);
        self.reserved.insert(original, p);
        Ok(p)
    }

    /// `text` of a message: every character a special text could be written
    /// with, and every reserved character, replaced.
    fn opaque(&mut self, text: &str) -> Result<String, ChatError> {
        let mut out: String = String::with_capacity(text.len() * 2);
        for c in text.chars() {
            let replace: bool = Escapes::is_reserved(c) || self.alphabet.placeholder(c).is_some();
            out.push(if replace { self.placeholder(c)? } else { c });
        }
        Ok(out)
    }

    /// `text` with every placeholder of this render as the character it
    /// stands for: what a template wrote with message text in it (an
    /// error's words), for a reader.
    fn plain(&self, text: &str) -> String {
        text.chars()
            .map(|c| {
                let n: usize = (c as u32).wrapping_sub(PLACEHOLDER_BASE) as usize;
                if Escapes::is_reserved(c) && n < self.originals.len() { self.originals[n] } else { c }
            })
            .collect()
    }

    /// `text` of the application's configuration: every whole special text
    /// and every reserved character replaced.
    fn guarded(&mut self, text: &str) -> Result<String, ChatError> {
        let mut out: String = String::with_capacity(text.len());
        let mut rest: &str = text;
        while let Some(c) = rest.chars().next() {
            let special: usize =
                self.specials.longest_prefix(rest.as_bytes(), |_| true).map_or(0, |(length, _)| length);
            if special > 0 {
                for c in rest[..special].chars() {
                    // (Exempt characters inside a special text stay: its
                    // other characters, where it has any, mark it.)
                    let replace: bool = Escapes::is_reserved(c) || self.alphabet.placeholder(c).is_some();
                    out.push(if replace { self.placeholder(c)? } else { c });
                }
                rest = &rest[special..];
                continue;
            }
            out.push(if Escapes::is_reserved(c) { self.placeholder(c)? } else { c });
            rest = &rest[c.len_utf8()..];
        }
        Ok(out)
    }

    /// `value` with its strings and keys made [`Escapes::opaque`] (or
    /// [`Escapes::guarded`]).
    fn escape_value(&mut self, value: &Value, opaque: bool) -> Result<Value, ChatError> {
        self.escape_at(value, opaque, 0)
    }
    fn escape_at(&mut self, value: &Value, opaque: bool, depth: usize) -> Result<Value, ChatError> {
        if depth > limits::DEPTH {
            return Err(ChatError::Template("chat data exceeds nesting limit".into()));
        }
        let text = |escapes: &mut Escapes<'s>, s: &str| -> Result<String, ChatError> {
            if opaque { escapes.opaque(s) } else { escapes.guarded(s) }
        };
        Ok(match value {
            Value::String(s) => Value::String(text(self, s)?),
            Value::Array(a) => {
                Value::Array(a.iter().map(|v| self.escape_at(v, opaque, depth + 1)).collect::<Result<_, _>>()?)
            }
            Value::Object(o) => {
                let mut m: Map<String, Value> = Map::new();
                for (k, v) in o {
                    m.insert(text(self, k)?, self.escape_at(v, opaque, depth + 1)?);
                }
                Value::Object(m)
            }
            other => other.clone(),
        })
    }

    /// Split rendered text into what the template wrote and the data
    /// placeholders stand for. A character no special text is written with
    /// stays in the segment it follows: where it came from changes nothing
    /// for the tokens special texts are.
    fn segments(&self, rendered: &str) -> Result<Vec<Segment>, ChatError> {
        let mut segments: Vec<Segment> = Vec::new();
        let mut append = |data: bool, text: String| -> Result<(), ChatError> {
            if segments.len() >= limits::SEGMENTS || segments.try_reserve(1).is_err() {
                return Err(ChatError::Template("too many segments in the rendered prompt".into()));
            }
            segments.push(if data { Segment::Data(text) } else { Segment::Scaffold(text) });
            Ok(())
        };
        let mut text: String = String::new();
        let mut data: bool = false;
        for c in rendered.chars() {
            let n: usize = (c as u32).wrapping_sub(PLACEHOLDER_BASE) as usize;
            let (c, kind): (char, Option<bool>) = if Escapes::is_reserved(c) && n < self.originals.len() {
                (self.originals[n], Some(true))
            } else if self.alphabet.placeholder(c).is_some() {
                (c, Some(false))
            } else {
                (c, None)
            };
            if let Some(kind) = kind
                && kind != data
            {
                if !text.is_empty() {
                    append(data, std::mem::take(&mut text))?;
                }
                data = kind;
            }
            text.push(c);
        }
        if !text.is_empty() {
            append(data, text)?;
        }
        Ok(segments)
    }
}

/// Python's `json.dumps`, as transformers' `tojson` calls it: by default
/// `ensure_ascii=False` and the separators `", "` and `": "`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PythonJSON {
    /// Spaces per level; `None` writes one line.
    pub indent: Option<usize>,
    /// Write characters beyond ASCII as `\uXXXX`.
    pub ensure_ascii: bool,
    /// The text between items and between a key and its value; `None` is
    /// Python's default (`", "`, or `","` when indenting, and `": "`).
    pub separators: Option<(String, String)>,
    /// Write an object's keys in their order as strings.
    pub sort_keys: bool,
    /// The placeholders some characters of the text are written with (see
    /// [`JinjaFormat`]), if any. A placeholder of the alphabet is then
    /// sorted, and written under `ensure_ascii`, as the character it
    /// stands for, and the letters of an escape are written as the text
    /// around them in their string is: as placeholders in message text
    /// (the `n` of a line break there is message text too), as they are
    /// in other text. A private-use character of a message has a
    /// placeholder that only its render knows: it is sorted by that
    /// placeholder and written as it is under `ensure_ascii`.
    pub alphabet: Option<Arc<Alphabet>>,
}

impl PythonJSON {
    /// `json.dumps(value, ensure_ascii=False, indent=indent)`.
    pub fn dumps(value: &Value, indent: Option<usize>) -> String {
        PythonJSON { indent, ..PythonJSON::default() }.render(value)
    }

    /// `json.dumps(value, ...)` with these options.
    pub fn render(&self, value: &Value) -> String {
        let mut out: String = String::new();
        self.write(value, 0, &mut out).expect("writing JSON to a String");
        out
    }

    fn write<W: fmt::Write>(&self, value: &Value, depth: usize, out: &mut W) -> fmt::Result {
        let newline = |out: &mut W, depth: usize| -> fmt::Result {
            if let Some(n) = self.indent {
                out.write_char('\n')?;
                const PAD: &str = "                                                                ";
                let count = n.checked_mul(depth).ok_or(fmt::Error)?;
                for _ in 0..count / PAD.len() {
                    out.write_str(PAD)?;
                }
                out.write_str(&PAD[..count % PAD.len()])?;
            }
            Ok(())
        };
        let (item_separator, key_separator): (&str, &str) = match &self.separators {
            Some((item, key)) => (item, key),
            None => (if self.indent.is_some() { "," } else { ", " }, ": "),
        };
        match value {
            Value::Null => out.write_str("null")?,
            Value::Bool(b) => out.write_str(if *b { "true" } else { "false" })?,
            Value::Number(n) => out.write_str(&PythonJSON::number(n))?,
            Value::String(s) => self.write_string(s, out)?,
            Value::Array(a) => {
                if a.is_empty() {
                    out.write_str("[]")?;
                    return Ok(());
                }
                out.write_char('[')?;
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.write_str(item_separator)?;
                    }
                    newline(out, depth + 1)?;
                    self.write(v, depth + 1, out)?;
                }
                newline(out, depth)?;
                out.write_char(']')?;
            }
            Value::Object(o) => {
                if o.is_empty() {
                    out.write_str("{}")?;
                    return Ok(());
                }
                let mut entries: Vec<(&String, &Value)> = o.iter().collect();
                if self.sort_keys {
                    // (By what a key's placeholders stand for.)
                    entries.sort_by_cached_key(|(key, _)| {
                        key.chars().map(|c| self.character(c).unwrap_or(c)).collect::<Vec<char>>()
                    });
                }
                out.write_char('{')?;
                for (i, (k, v)) in entries.into_iter().enumerate() {
                    if i > 0 {
                        out.write_str(item_separator)?;
                    }
                    newline(out, depth + 1)?;
                    self.write_string(k, out)?;
                    out.write_str(key_separator)?;
                    self.write(v, depth + 1, out)?;
                }
                newline(out, depth)?;
                out.write_char('}')?;
            }
        }
        Ok(())
    }

    /// The character `c` stands for, if it is a placeholder of the alphabet.
    fn character(&self, c: char) -> Option<char> {
        self.alphabet.as_ref().and_then(|a| a.character(c))
    }

    /// A number as Python's `repr` writes it. A float keeps the shortest
    /// digits that give it back (of several such forms, the nearest; of
    /// two as near, the one that ends in an even digit), in fixed notation
    /// (with `.0` when integral) while its exponent is from -4 to 15, and
    /// otherwise with an exponent that has a sign and at least two digits
    /// (`1e-05`, `1e+16`).
    ///
    /// An integer is written as it is. (One that 64 bits do not hold, and
    /// `-0`, reach this as floats, as the JSON reader took them, where
    /// Python keeps them integers.)
    pub fn number(n: &serde_json::Number) -> String {
        // serde_json keeps a float a float, so `1.0` does not become `1`.
        let Some(f) = n.as_f64().filter(|f| n.is_f64() && f.is_finite()) else {
            return n.to_string();
        };
        // The shortest form, and the float rounded to as many digits. The
        // two differ in two cases. A float that lies midway between two
        // forms: the rounded one is the one that ends in an even digit,
        // Python's, where the shortest here is the one away from zero.
        // And a power of two, below which floats lie twice as close as
        // above: the form nearest to it may be one that reads back as the
        // float below, and then only the shortest gives the float back.
        let shortest: String = format!("{:e}", f.abs());
        let count: usize = shortest.split('e').next().expect("a mantissa").chars().filter(char::is_ascii_digit).count();
        let rounded: String = format!("{:.*e}", count - 1, f.abs());
        let written: &str = if rounded.parse::<f64>() == Ok(f.abs()) { &rounded } else { &shortest };
        let (mantissa, exponent) = written.split_once('e').expect("an exponent");
        let exponent: i32 = exponent.parse().expect("an integer exponent");
        let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
        let digits: &str = match digits.trim_end_matches('0') {
            "" => "0",
            kept => kept,
        };
        let sign: &str = if f.is_sign_negative() { "-" } else { "" };
        if !(-4..16).contains(&exponent) {
            let point: &str = if digits.len() > 1 { "." } else { "" };
            let direction: char = if exponent < 0 { '-' } else { '+' };
            return format!("{sign}{}{point}{}e{direction}{:02}", &digits[..1], &digits[1..], exponent.abs());
        }
        if exponent < 0 {
            return format!("{sign}0.{}{digits}", "0".repeat((-exponent - 1) as usize));
        }
        let whole: usize = exponent as usize + 1;
        if digits.len() <= whole {
            return format!("{sign}{digits}{}.0", "0".repeat(whole - digits.len()));
        }
        format!("{sign}{}.{}", &digits[..whole], &digits[whole..])
    }

    /// A backslash and the `letters` of an escape: as placeholders (those
    /// the alphabet has) if `marked`, as they are otherwise.
    fn write_escape(&self, letters: &str, marked: bool, out: &mut impl fmt::Write) -> fmt::Result {
        out.write_char('\\')?;
        for c in letters.chars() {
            let placeholder: Option<char> = self.alphabet.as_ref().filter(|_| marked).and_then(|a| a.placeholder(c));
            out.write_char(placeholder.unwrap_or(c))?;
        }
        Ok(())
    }

    /// Whether `c` is written as message text is (a placeholder), or as
    /// other text is (a character special texts are written with, itself);
    /// `None` for a character that is the same in both.
    fn marked(&self, c: char) -> Option<bool> {
        let alphabet: &Alphabet = self.alphabet.as_deref()?;
        if Alphabet::is_reserved(c) {
            Some(true)
        } else if alphabet.placeholder(c).is_some() {
            Some(false)
        } else {
            None
        }
    }

    fn write_string(&self, s: &str, out: &mut impl fmt::Write) -> fmt::Result {
        out.write_char('"')?;
        // The letters of an escape are written as the text around them is:
        // as the last character before them that shows which, or, at the
        // start, the first after them. (In message text they are message
        // text; in the text of a tool's description they are not, and a
        // placeholder at each line break would cut that text in pieces.)
        let mut marked: bool = s.chars().find_map(|c| self.marked(c)).unwrap_or(false);
        for c in s.chars() {
            marked = self.marked(c).unwrap_or(marked);
            match c {
                '"' => out.write_str("\\\"")?,
                '\\' => out.write_str("\\\\")?,
                '\n' => self.write_escape("n", marked, out)?,
                '\r' => self.write_escape("r", marked, out)?,
                '\t' => self.write_escape("t", marked, out)?,
                '\u{08}' => self.write_escape("b", marked, out)?,
                '\u{0C}' => self.write_escape("f", marked, out)?,
                c if (c as u32) < 0x20 => self.write_escape(&format!("u{:04x}", c as u32), marked, out)?,
                c if self.ensure_ascii => {
                    // What is written is the character itself, or the one
                    // its placeholder stands for. A placeholder that is
                    // not the alphabet's (it stands for a private-use
                    // character of the message, known to the render alone)
                    // must reach the end of rendering as it is.
                    let plain: char = self.character(c).unwrap_or(c);
                    let own: bool = self.alphabet.is_some() && Alphabet::is_reserved(c) && plain == c;
                    if own || (plain.is_ascii() && plain != '\u{7f}') {
                        out.write_char(c)?;
                        continue;
                    }
                    let mut units: [u16; 2] = [0; 2];
                    for unit in plain.encode_utf16(&mut units) {
                        self.write_escape(&format!("u{unit:04x}"), marked, out)?;
                    }
                }
                c => out.write_char(c)?,
            }
        }
        out.write_char('"')?;
        Ok(())
    }
}

impl JinjaFormat {
    /// Maximum number of UTF-8 bytes in a template, before parsing (real
    /// ones have some ten thousand).
    pub const MAX_SOURCE_BYTES: usize = limits::SOURCE;

    /// Compile `template`. `specials` are the texts of the tokenizer's special
    /// tokens (to keep out of data); `bos` and `eos` are given to the template
    /// as `bos_token` and `eos_token`.
    pub fn new(template: &str, specials: Vec<String>, bos: &str, eos: &str) -> Result<JinjaFormat, ChatError> {
        if template.len() > Self::MAX_SOURCE_BYTES {
            return Err(ChatError::Template("chat template exceeds the source limit".into()));
        }
        let mut environment: Environment<'static> = Environment::new();
        environment.set_fuel(Some(limits::FUEL));
        environment.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| ChatError::Template(e.to_string()))?,
        );
        environment.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function("raise_exception", |message: String| -> Result<JinjaValue, JinjaError> {
            Err(JinjaError::new(ErrorKind::InvalidOperation, message))
        });
        environment.add_function("strftime_now", |_format: String| -> String {
            // Templates use it for a date line; a fixed value keeps prompts
            // (and their cache) stable. Set `date_string` to pass a date.
            String::new()
        });
        let mut trie: Trie = Trie::new();
        let mut characters: BTreeSet<char> = BTreeSet::new();
        for (i, special) in specials.iter().filter(|s: &&String| !s.is_empty()).enumerate() {
            trie.insert(special.as_bytes(), i as u32);
            characters.extend(special.chars().filter(|c| !Escapes::is_exempt(*c) && !Escapes::is_reserved(*c)));
        }
        let alphabet: Arc<Alphabet> = Arc::new(Alphabet::new(&characters)?);
        // (Characters as they are written in the template and in the
        // texts it is given as its own. One that a template computes, from
        // an escape in a string or a number, is read as message text.)
        if [template, bos, eos].iter().any(|text| text.chars().any(Alphabet::is_reserved)) {
            return Err(ChatError::Template(
                "the template, or its beginning or end token, is written with private-use characters of \
                 planes 15 and 16, which stand for message text while a prompt is rendered"
                    .into(),
            ));
        }
        let marks: Arc<Alphabet> = Arc::clone(&alphabet);
        environment.add_filter(
            "tojson",
            move |state: &minijinja::State<'_, '_>,
                  value: JinjaValue,
                  kwargs: Kwargs|
                  -> Result<JinjaValue, JinjaError> {
                // transformers' `tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
                let options: PythonJSON = PythonJSON {
                    indent: kwargs.get::<Option<usize>>("indent")?,
                    ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
                    separators: limits::separators(state, kwargs.get("separators")?)?,
                    sort_keys: kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
                    alphabet: Some(Arc::clone(&marks)),
                };
                kwargs.assert_all_used()?;
                let json = limits::json(state, &value, 0)?;
                let available = state.fuel_levels().map_or(limits::OUTPUT, |(_, left)| {
                    usize::try_from(left.saturating_mul(64)).unwrap_or(usize::MAX).min(limits::OUTPUT)
                });
                if options.indent.is_some_and(|spaces| spaces > available) {
                    return Err(limits::invalid("tojson indentation exceeds the output budget"));
                }
                let mut text = limits::Buffer::new(available);
                options.write(&json, 0, &mut text).map_err(|_| limits::invalid("tojson exceeds its output budget"))?;
                Ok(JinjaValue::from_safe_string(text.finish()?))
            },
        );
        let source: String = JinjaFormat::neutral_generation_tags(template);
        limits::on_deep_stack(|| {
            environment.add_template_owned(TEMPLATE_NAME, source).map_err(|e| ChatError::Template(e.to_string()))
        })??;
        Ok(JinjaFormat {
            environment,
            specials: trie,
            alphabet,
            knows_developer: template.contains("developer"),
            bos: bos.to_string(),
            eos: eos.to_string(),
        })
    }

    /// `template` with `{% generation %}` and `{% endgeneration %}` (a
    /// transformers extension that marks assistant tokens for training
    /// masks, and renders what it encloses) as a block that does the same
    /// and nothing else, `{% if true %}` and `{% endif %}`: the white
    /// space around the tags is then treated as around any block tag.
    ///
    /// The tags are found in the template's text as it is written: one
    /// written inside a comment, a string or a `raw` block is taken for a
    /// tag too, and a `{%` inside a comment or a string hides the tag
    /// after it.
    pub fn neutral_generation_tags(template: &str) -> String {
        let mut out: String = String::with_capacity(template.len());
        let mut rest: &str = template;
        while let Some(start) = rest.find("{%") {
            let Some(len) = rest[start..].find("%}") else { break };
            let tag: &str = &rest[start..start + len + 2];
            let name: &str = tag
                .trim_start_matches("{%")
                .trim_end_matches("%}")
                .trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
            out.push_str(&rest[..start]);
            match name {
                "generation" => out.push_str(&tag.replacen(name, "if true", 1)),
                "endgeneration" => out.push_str(&tag.replacen(name, "endif", 1)),
                _ => out.push_str(tag),
            }
            rest = &rest[start + len + 2..];
        }
        out.push_str(rest);
        out
    }

    /// The message as transformers' chat templates see it, its texts
    /// opaque to the template (its structure is the format's own).
    fn message_json(&self, message: &Message, escapes: &mut Escapes<'_>) -> Result<Value, ChatError> {
        let mut m: Map<String, Value> = Map::new();
        let role: &str = match message.role {
            Role::Developer if !self.knows_developer => Role::System.as_str(),
            role => role.as_str(),
        };
        m.insert("role".into(), Value::String(role.into()));
        let content: Value = if message.has_images() {
            Value::Array(
                message
                    .content
                    .iter()
                    .map(|p: &ContentPart| -> Result<Value, ChatError> {
                        Ok(match p {
                            ContentPart::Text(t) => serde_json::json!({"type": "text", "text": escapes.opaque(t)?}),
                            ContentPart::Image { .. } => serde_json::json!({"type": "image"}),
                        })
                    })
                    .collect::<Result<_, _>>()?,
            )
        } else {
            Value::String(escapes.opaque(&message.joined_text())?)
        };
        m.insert("content".into(), content);
        if let Some(r) = &message.reasoning {
            m.insert("reasoning_content".into(), Value::String(escapes.opaque(r)?));
        }
        if !message.tool_calls.is_empty() {
            let calls: Vec<Value> = message
                .tool_calls
                .iter()
                .map(|c: &ToolCall| -> Result<Value, ChatError> {
                    Ok(serde_json::json!({
                        "id": escapes.opaque(&c.id)?,
                        "type": "function",
                        "function": {
                            "name": escapes.opaque(&c.name)?,
                            "arguments": escapes.escape_value(&Value::Object(c.arguments.clone()), true)?,
                        },
                    }))
                })
                .collect::<Result<_, _>>()?;
            m.insert("tool_calls".into(), Value::Array(calls));
        }
        if let Some(id) = &message.tool_call_id {
            m.insert("tool_call_id".into(), Value::String(escapes.opaque(id)?));
        }
        if let Some(name) = &message.name {
            m.insert("name".into(), Value::String(escapes.opaque(name)?));
        }
        Ok(Value::Object(m))
    }

    /// Render the prompt of `conversation` as scaffolding and data segments.
    pub fn render(&self, conversation: &Conversation) -> Result<Vec<Segment>, ChatError> {
        let mut escapes: Escapes = Escapes::new(self);
        let messages: Vec<Value> = conversation
            .messages
            .iter()
            .map(|m: &Message| self.message_json(m, &mut escapes))
            .collect::<Result<_, _>>()?;
        let tools: Vec<Value> = conversation
            .tools
            .iter()
            .map(|t| escapes.escape_value(&t.to_openai_json(), false))
            .collect::<Result<_, _>>()?;
        let mut context: Map<String, Value> = Map::new();
        for (k, v) in &conversation.extra {
            context.insert(k.clone(), escapes.escape_value(v, false)?);
        }
        context.insert("messages".into(), Value::Array(messages));
        if !tools.is_empty() {
            context.insert("tools".into(), Value::Array(tools));
        }
        context.insert("add_generation_prompt".into(), Value::Bool(conversation.add_generation_prompt));
        context.insert("bos_token".into(), Value::String(self.bos.clone()));
        context.insert("eos_token".into(), Value::String(self.eos.clone()));
        // "No effort" is not one of the efforts templates know, but their switch.
        let effort = conversation.reasoning_effort.filter(|effort| *effort != ReasoningEffort::Off);
        let off: Option<bool> = conversation.reasoning_effort.filter(|e| *e == ReasoningEffort::Off).map(|_| false);
        if let Some(t) = conversation.thinking.or(off) {
            context.insert("enable_thinking".into(), Value::Bool(t));
        }
        if let Some(e) = effort {
            context.insert("reasoning_effort".into(), Value::String(e.as_str().into()));
        }
        if let Some(p) = conversation.preserve_thinking {
            context.insert("preserve_thinking".into(), Value::Bool(p));
        }
        let rendered: String = limits::on_deep_stack(|| {
            let fail = |e: JinjaError| ChatError::Template(escapes.plain(&JinjaFormat::describe(&e)));
            let mut output = limits::Buffer::new(limits::OUTPUT);
            self.environment
                .get_template(TEMPLATE_NAME)
                .map_err(fail)?
                .render_captured_to(JinjaValue::from(minijinja::value::Serde(Value::Object(context))), &mut output)
                .map_err(fail)?;
            output.finish().map_err(fail)
        })??;
        escapes.segments(&rendered)
    }

    fn describe(e: &JinjaError) -> String {
        match e.detail() {
            Some(detail) if e.kind() == ErrorKind::InvalidOperation => detail.to_string(),
            _ => e.to_string(),
        }
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;
    use crate::messages::Conversation;

    fn format(body: &str) -> JinjaFormat {
        JinjaFormat::new(body, Vec::new(), "", "").unwrap()
    }

    #[test]
    fn fuel_is_per_render_and_failed_output_is_not_reused() {
        let mut fmt = format("{{ label }}{% for item in items %}{{ item }}{% endfor %}");
        fmt.environment.set_fuel(Some(32));
        let mut conversation = Conversation::default();
        conversation.extra.insert("label".into(), Value::String("ok".into()));
        conversation.extra.insert("items".into(), serde_json::json!(vec![1; 100]));
        assert!(fmt.render(&conversation).is_err());
        conversation.extra.insert("items".into(), serde_json::json!([1]));
        for _ in 0..5 {
            assert_eq!(fmt.render(&conversation).unwrap(), vec![Segment::Scaffold("ok1".into())]);
        }
    }

    #[test]
    fn tojson_accounts_for_collections_and_spacing_before_publication() {
        let mut fmt = format("{{ items | tojson(indent=width) }}");
        fmt.environment.set_fuel(Some(64));
        let mut conversation = Conversation::default();
        conversation.extra.insert("items".into(), serde_json::json!([1, 2]));
        conversation.extra.insert("width".into(), Value::from(8192));
        assert!(fmt.render(&conversation).is_err());
        conversation.extra.insert("width".into(), Value::from(0));
        conversation.extra.insert("items".into(), serde_json::json!(vec![0; 128]));
        assert!(fmt.render(&conversation).is_err());
        conversation.extra.insert("items".into(), serde_json::json!([1]));
        assert_eq!(fmt.render(&conversation).unwrap(), vec![Segment::Scaffold("[\n1\n]".into())]);
    }

    #[test]
    fn tojson_retains_empty_values_lazy_sequences_and_scalar_map_keys() {
        for (value, expected) in [
            ("missing", "null"),
            ("none", "null"),
            ("[]", "[]"),
            ("{}", "{}"),
            ("range(3)", "[0, 1, 2]"),
            ("{2: 'two'}", "{\"2\": \"two\"}"),
            ("[false, -2, 3.5]", "[false, -2, 3.5]"),
        ] {
            let fmt = format(&format!("{{{{ {value} | tojson }}}}"));
            assert_eq!(fmt.render(&Conversation::default()).unwrap(), vec![Segment::Scaffold(expected.into())]);
        }
        for opts in ["separators=[]", "separators=[',',':','!']", "separators=[0,1]"] {
            let fmt = format(&format!("{{{{ [1,2] | tojson({opts}) }}}}"));
            assert!(fmt.render(&Conversation::default()).is_err());
        }
    }

    /// An overflow of the stack ends the process, so no walk over what a
    /// template nests may reach the end of it: here as deep as the fuel
    /// allows (a list costs least of all values), and a quarter deeper, to
    /// show that there is room left.
    #[test]
    fn values_nested_as_deep_as_the_fuel_allows_fit_the_stack() {
        const LISTS: u64 = 40;
        const FUEL: u64 = limits::FUEL + limits::FUEL / 4;
        let render = |names: &[&str], rounds: u64, work: &str| {
            let (open, close) = ("[".repeat(LISTS as usize), "]".repeat(LISTS as usize));
            let nest: String =
                names.iter().map(|name| format!("{{% set ns.{name} = {open}ns.{name}{close} %}}")).collect();
            let mut fmt = format(&format!(
                "{{% set ns = namespace(a=[], b=[]) %}}{{% for i in range({rounds}) %}}{nest}{{% endfor %}}{work}"
            ));
            fmt.environment.set_fuel(Some(FUEL));
            fmt.render(&Conversation::default())
        };
        let (one, two): (&[&str], &[&str]) = (&["a"], &["a", "b"]);
        std::thread::scope(|scope| {
            for (names, work) in [
                (one, &["{{ ns.a }}", "{{ (ns.a ~ '')|length }}", "{% set key = {ns.a: 1} %}"][..]),
                (two, &["{{ ns.a == ns.b }}", "{{ ns.a < ns.b }}"][..]),
            ] {
                scope.spawn(move || {
                    // The most rounds the fuel pays for.
                    let (mut paid, mut unpaid) = (0, 1 << 17);
                    while unpaid - paid > 32 {
                        let rounds = (paid + unpaid) / 2;
                        if render(names, rounds, "").is_ok() { paid = rounds } else { unpaid = rounds }
                    }
                    let levels = paid * LISTS * names.len() as u64;
                    assert!(levels * 7 > FUEL * 4, "{levels} levels for {FUEL} fuel");
                    for work in work {
                        // (The fuel may end after the walk, which it does not count.)
                        let _ = render(names, paid, work);
                    }
                });
            }
        });
    }

    #[test]
    fn expressions_nested_as_deep_as_the_source_allows_fit_the_stack() {
        // What the parser nests without a limit of its own, each link as
        // short as it can be written: a part of the longest source, on as
        // small a part of the stack.
        const PART: usize = 16;
        for (before, link, after) in [
            ("{{ ", "-", "x }}"),
            ("{{ ", "not ", "x }}"),
            ("{{ x", "~x", " }}"),
            ("{{ x", ".a", " }}"),
            ("{{ x", "()", " }}"),
            ("{{ x", "|e", " }}"),
            ("{{ x", "[1]", " }}"),
            ("{{ x", " or x", " }}"),
            ("{% if x %}", "{% elif x %}", "{% endif %}"),
        ] {
            let links = JinjaFormat::MAX_SOURCE_BYTES / PART / link.len();
            let source = format!("{before}{}{after}", link.repeat(links));
            let compile = move || Environment::new().add_template_owned(TEMPLATE_NAME, source).is_ok();
            let thread = std::thread::Builder::new().stack_size(limits::STACK / PART).spawn(compile).unwrap();
            assert!(thread.join().unwrap(), "{link:?}");
        }
        for (open, close) in [("[", "]"), ("(", ")"), ("{1:", "}")] {
            let source = format!("{{{{ {}1{} }}}}", open.repeat(1 << 16), close.repeat(1 << 16));
            assert!(JinjaFormat::new(&source, Vec::new(), "", "").is_err());
        }
    }

    #[test]
    fn source_and_nested_data_have_limits() {
        assert!(JinjaFormat::new(&" ".repeat(limits::SOURCE + 1), Vec::new(), "", "").is_err());
        let fmt = format("{{ value | tojson }}");
        let mut conversation = Conversation::default();
        let mut data = Value::Null;
        for _ in 0..=limits::DEPTH {
            data = Value::Array(vec![data]);
        }
        conversation.extra.insert("value".into(), data);
        assert!(fmt.render(&conversation).is_err());
    }
}
