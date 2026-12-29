mod merge;

use merge::{Merge, PieceCache};
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

use crate::errors::TokenizerError;
use crate::pretokenizer::PreTokenizer;
use crate::trie::Trie;

/// What a token is, as GGUF's `tokenizer.ggml.token_type` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Normal,
    Unknown,
    /// A control token (`<|im_start|>`, `<｜begin▁of▁sentence｜>`): never
    /// produced from ordinary text.
    Control,
    /// An added token that ordinary text may contain (`<think>`), matched
    /// before BPE when the model's tokenizer does so.
    UserDefined,
    Unused,
    Byte,
}

impl TokenKind {
    /// The kind GGUF numbers `t`, or `None` for a number that is not one
    /// (0, ggml's "undefined", is taken as llama.cpp takes it: as normal).
    pub fn from_gguf(t: i64) -> Option<TokenKind> {
        Some(match t {
            0 | 1 => TokenKind::Normal,
            2 => TokenKind::Unknown,
            3 => TokenKind::Control,
            4 => TokenKind::UserDefined,
            5 => TokenKind::Unused,
            6 => TokenKind::Byte,
            _ => return None,
        })
    }

    /// Whether the token's text is written literally (not byte-level encoded).
    pub fn is_literal(self) -> bool {
        matches!(self, TokenKind::Control | TokenKind::UserDefined | TokenKind::Unused)
    }
}

/// Options of a [`Tokenizer`] that differ between models.
#[derive(Clone, Debug)]
pub struct TokenizerOptions {
    /// Unicode NFC normalisation before splitting (Qwen's `tokenizer.json`).
    pub nfc: bool,
    /// A whole pre-token present in the vocabulary is taken as one token
    /// without running merges (tiktoken semantics; Qwen4).
    pub ignore_merges: bool,
    /// Whether user-defined added tokens (`<think>`) found in ordinary text are
    /// taken as those tokens. Qwen4's tiktoken encoder does not; Qwen 3.x's
    /// Hugging Face tokenizer does.
    pub added_tokens_in_text: bool,
    /// Prepend the BOS token when encoding a prompt.
    pub add_bos: bool,
}

/// A byte-level BPE tokenizer (GPT-2 family: Qwen, DeepSeek).
pub struct Tokenizer {
    /// The bytes each token stands for.
    tokens: Vec<Vec<u8>>,
    kinds: Vec<TokenKind>,
    /// Byte sequence → token, for normal tokens.
    by_bytes: HashMap<Vec<u8>, u32>,
    /// Literal text → token, for control and user-defined tokens.
    specials: HashMap<String, u32>,
    /// Special texts, longest first (for matching).
    special_texts: Vec<(String, u32)>,
    /// The same texts, for finding them in text.
    special_trie: Trie,
    /// (left, right) → (rank, merged token).
    merges: HashMap<(u32, u32), Merge>,
    /// The initial merge for each pair of bytes in the input.
    byte_pairs: Vec<Merge>,
    max_token_bytes: usize,
    byte_tokens: [u32; 256],
    pre: PreTokenizer,
    options: TokenizerOptions,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    /// Further tokens that end generation (`<|im_end|>` besides `<|endoftext|>`).
    pub end_tokens: Vec<u32>,
}

/// One unit of input to [`Tokenizer::encode_segments`].
///
/// A prompt is scaffolding (role markers, thinking tags, tool-call syntax)
/// interleaved with data (what users, tools and documents wrote). Only
/// scaffolding may produce control tokens, so data cannot inject them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Segment {
    /// Protocol text written by the chat format: special tokens recognised.
    Scaffold(String),
    /// Text from users, tools or documents: encoded as ordinary text, of
    /// which no part is a special token or a part of one.
    Data(String),
}

/// GPT-2's reversible map between bytes and printable characters.
pub struct ByteLevel;

impl ByteLevel {
    /// The character each byte is written as.
    pub fn byte_to_char() -> [char; 256] {
        let mut map: [char; 256] = ['\0'; 256];
        let mut next: u32 = 256;
        for b in 0..256u32 {
            let printable: bool = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            map[b as usize] = if printable {
                char::from_u32(b).unwrap()
            } else {
                let c: char = char::from_u32(next).unwrap();
                next += 1;
                c
            };
        }
        map
    }

    /// The byte each character stands for.
    pub fn char_to_byte() -> HashMap<char, u8> {
        ByteLevel::byte_to_char().iter().enumerate().map(|(b, c)| (*c, b as u8)).collect()
    }

    /// Decode byte-level text; `None` if a character is outside the map.
    pub fn decode(text: &str, map: &HashMap<char, u8>) -> Option<Vec<u8>> {
        text.chars().map(|c: char| map.get(&c).copied()).collect()
    }
}

impl Tokenizer {
    /// The longest text of a special token in bytes, and all of them together. Those of real
    /// vocabularies have some dozen bytes, and some ten thousand together.
    pub const MAX_SPECIAL: usize = 1024;
    pub const MAX_SPECIALS: usize = 4 << 20;

    /// Build a tokenizer from a vocabulary (byte-level token texts as in
    /// GGUF/`tokenizer.json`), token kinds and merges (`"left right"`).
    pub fn new(
        texts: &[String],
        kinds: Vec<TokenKind>,
        merges: &[String],
        pre: PreTokenizer,
        options: TokenizerOptions,
    ) -> Result<Tokenizer, TokenizerError> {
        if texts.len() != kinds.len() {
            return Err(TokenizerError::Invalid("token and token-type counts differ".into()));
        }
        if texts.len() > u32::MAX as usize {
            return Err(TokenizerError::Invalid("vocabulary too large".into()));
        }
        let char_to_byte: HashMap<char, u8> = ByteLevel::char_to_byte();
        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(texts.len());
        let mut by_bytes: HashMap<Vec<u8>, u32> = HashMap::with_capacity(texts.len());
        let mut specials: HashMap<String, u32> = HashMap::new();
        for (id, (text, kind)) in texts.iter().zip(&kinds).enumerate() {
            let id: u32 = id as u32;
            if kind.is_literal() {
                tokens.push(text.as_bytes().to_vec());
                if matches!(kind, TokenKind::Control | TokenKind::UserDefined) && !text.is_empty() {
                    specials.entry(text.clone()).or_insert(id);
                }
                continue;
            }
            let bytes: Vec<u8> = ByteLevel::decode(text, &char_to_byte).unwrap_or_else(|| text.as_bytes().to_vec());
            by_bytes.entry(bytes.clone()).or_insert(id);
            tokens.push(bytes);
        }
        let mut byte_tokens: [u32; 256] = [u32::MAX; 256];
        for (b, slot) in byte_tokens.iter_mut().enumerate() {
            *slot = *by_bytes
                .get(&vec![b as u8])
                .ok_or_else(|| TokenizerError::Invalid(format!("no token for byte {b:#04x}")))?;
        }
        if merges.len() > u32::MAX as usize {
            return Err(TokenizerError::Invalid("too many merge rules".into()));
        }
        let mut merge_map = HashMap::with_capacity(merges.len());
        let mut byte_pairs = vec![Merge::NONE; 256 * 256];
        for (rank, merge) in merges.iter().enumerate() {
            let (left, right) = merge
                .split_once(' ')
                .ok_or_else(|| TokenizerError::Invalid(format!("merge {merge:?} has no space")))?;
            let lookup = |t: &str| -> Option<u32> { by_bytes.get(&ByteLevel::decode(t, &char_to_byte)?).copied() };
            let (Some(l), Some(r)) = (lookup(left), lookup(right)) else {
                return Err(TokenizerError::Invalid(format!("merge {merge:?} names an unknown token")));
            };
            let mut joined: Vec<u8> = tokens[l as usize].clone();
            joined.extend_from_slice(&tokens[r as usize]);
            let Some(&merged) = by_bytes.get(&joined) else {
                return Err(TokenizerError::Invalid(format!("merge {merge:?} has no result token")));
            };
            let pair = *merge_map.entry((l, r)).or_insert(Merge { rank: rank as u32, token: merged });
            if let [a, b] = joined[..]
                && tokens[l as usize].len() == 1
            {
                byte_pairs[Merge::index(a, b)] = pair;
            }
        }
        // (The search for them keeps a node for each byte.)
        if specials.keys().any(|text| text.len() > Tokenizer::MAX_SPECIAL)
            || specials.keys().map(String::len).sum::<usize>() > Tokenizer::MAX_SPECIALS
        {
            return Err(TokenizerError::Invalid(format!(
                "special tokens of more than {} bytes, or {} together",
                Tokenizer::MAX_SPECIAL,
                Tokenizer::MAX_SPECIALS
            )));
        }
        let mut special_texts: Vec<(String, u32)> = specials.iter().map(|(t, i)| (t.clone(), *i)).collect();
        special_texts.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
        Ok(Tokenizer {
            max_token_bytes: by_bytes.keys().map(Vec::len).max().unwrap_or(1),
            byte_pairs,
            tokens,
            kinds,
            by_bytes,
            specials,
            special_trie: {
                let mut trie: Trie = Trie::new();
                for (text, id) in &special_texts {
                    trie.insert(text.as_bytes(), *id);
                }
                trie
            },
            special_texts,
            merges: merge_map,
            byte_tokens,
            pre,
            options,
            bos: None,
            eos: None,
            end_tokens: Vec::new(),
        })
    }

    pub fn vocabulary_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn options(&self) -> &TokenizerOptions {
        &self.options
    }

    pub fn pre_tokenizer(&self) -> &PreTokenizer {
        &self.pre
    }

    pub fn kind(&self, token: u32) -> Option<TokenKind> {
        self.kinds.get(token as usize).copied()
    }

    /// The token whose literal text is `text` (control or user-defined).
    pub fn special(&self, text: &str) -> Option<u32> {
        self.specials.get(text).copied()
    }

    /// The literal texts of control and user-defined tokens, longest first.
    pub fn special_texts(&self) -> impl Iterator<Item = &str> {
        self.special_texts.iter().map(|(text, _)| text.as_str())
    }

    /// The token that is exactly `bytes`, if one is.
    pub fn token_for_bytes(&self, bytes: &[u8]) -> Option<u32> {
        self.by_bytes.get(bytes).copied()
    }

    /// Whether `token` ends generation.
    pub fn is_end(&self, token: u32) -> bool {
        self.eos == Some(token) || self.end_tokens.contains(&token)
    }

    /// The texts of the control tokens that end a model's output in the
    /// tokenizer families read from GGUF (Qwen, DeepSeek, Mistral), besides
    /// the end token a file names.
    pub const END_TEXTS: [&'static str; 4] = ["<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "</s>"];

    /// The control token written `text`, if the vocabulary has one.
    pub fn control_token(&self, text: &str) -> Option<u32> {
        self.specials.get(text).copied().filter(|id| self.kinds[*id as usize] == TokenKind::Control)
    }

    /// Encode ordinary text. Control tokens written in it stay text;
    /// user-defined tokens are matched if the options say so.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_bounded(text, false, usize::MAX).expect("unlimited encoding")
    }

    /// Encode text in which every special token (control or user-defined)
    /// is recognised: for prompts rendered by a template that writes them
    /// as text.
    pub fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        self.encode_bounded(text, true, usize::MAX).expect("unlimited encoding")
    }

    /// Like [`Self::encode`] or, with `all_specials`, [`Self::encode_with_specials`].
    /// Stop and return `None` if the answer would exceed `limit` tokens.
    pub fn encode_bounded(&self, text: &str, all_specials: bool, limit: usize) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        self.encode_into(text, all_specials, &mut out, limit)?;
        Some(out)
    }

    /// Encode a prompt given as scaffolding and data segments.
    ///
    /// A special token (control or user-defined) is taken only where its
    /// whole text is scaffolding: no data is one, and data next to
    /// scaffolding cannot complete one. Everything else is ordinary text,
    /// encoded as a whole wherever the segments meet, as the prompt's text
    /// would be.
    pub fn encode_segments(&self, segments: &[Segment]) -> Vec<u32> {
        self.encode_segments_bounded(segments, usize::MAX).expect("unlimited encoding")
    }

    /// Like [`Self::encode_segments`], with a token limit. Overlong inputs
    /// return `None` so a caller cannot use a partial prompt by accident.
    pub fn encode_segments_bounded(&self, segments: &[Segment], limit: usize) -> Option<Vec<u32>> {
        let mut text: String = String::new();
        // The runs of scaffolding, each from one or more segments in a row.
        let mut scaffolding: Vec<std::ops::Range<usize>> = Vec::new();
        for segment in segments {
            match segment {
                Segment::Scaffold(t) => {
                    match scaffolding.last_mut() {
                        Some(run) if run.end == text.len() => run.end += t.len(),
                        _ => scaffolding.push(text.len()..text.len() + t.len()),
                    }
                    text.push_str(t);
                }
                Segment::Data(t) => text.push_str(t),
            }
        }
        let mut out: Vec<u32> = Vec::new();
        // The start of the ordinary text not yet encoded.
        let mut plain: usize = 0;
        for run in scaffolding {
            let mut from: usize = run.start;
            while let Some((at, length, id)) = self.special_trie.find(&text.as_bytes()[from..run.end], |_| true) {
                self.encode_plain(&text[plain..from + at], &mut out, limit)?;
                if out.len() == limit {
                    return None;
                }
                out.push(id);
                from += at + length;
                plain = from;
            }
        }
        self.encode_plain(&text[plain..], &mut out, limit)?;
        Some(out)
    }

    fn encode_into(&self, text: &str, all_specials: bool, out: &mut Vec<u32>, limit: usize) -> Option<()> {
        let match_specials: bool = all_specials || self.options.added_tokens_in_text;
        let mut rest: &str = text;
        while !rest.is_empty() {
            let found: Option<(usize, usize, u32)> =
                if match_specials { self.find_special(rest, all_specials) } else { None };
            match found {
                Some((at, length, id)) => {
                    self.encode_plain(&rest[..at], out, limit)?;
                    if out.len() == limit {
                        return None;
                    }
                    out.push(id);
                    rest = &rest[at + length..];
                }
                None => {
                    return self.encode_plain(rest, out, limit);
                }
            }
        }
        Some(())
    }

    /// The first special token in `text` (the longest at a position), with
    /// its byte offset. Without `all`, only user-defined tokens count.
    fn find_special(&self, text: &str, all: bool) -> Option<(usize, usize, u32)> {
        let kinds: &[TokenKind] = &self.kinds;
        self.special_trie.find(text.as_bytes(), |id| all || kinds[id as usize] == TokenKind::UserDefined)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>, limit: usize) -> Option<()> {
        if text.is_empty() {
            return Some(());
        }
        if out.len() == limit {
            return None;
        }
        let normalized: String;
        let text = if self.options.nfc
            && !text.is_ascii()
            && unicode_normalization::is_nfc_quick(text.chars()) != unicode_normalization::IsNormalized::Yes
        {
            normalized = text.nfc().collect();
            normalized.as_str()
        } else {
            text
        };
        let mut cache = PieceCache::new(text.len());
        self.pre.visit(text, |piece| {
            // Even a single pre-token can be many megabytes. After
            // normalization, no output token covers more than this
            // vocabulary's longest byte string.
            if piece.len() > (limit - out.len()).saturating_mul(self.max_token_bytes) {
                return None;
            }
            let mut rest = piece;
            while rest.len() > Self::MAX_PIECE {
                let (part, after) = rest.split_at(rest.floor_char_boundary(Self::MAX_PIECE));
                self.encode_piece(part.as_bytes(), out);
                if out.len() >= limit {
                    return None;
                }
                rest = after;
            }
            cache.encode(self, rest.as_bytes(), out);
            (out.len() <= limit).then_some(())
        })
    }

    /// Maximum byte length merged as a single piece by [`Self::encode`].
    /// Longer pieces are divided at UTF-8 character boundaries to bound
    /// the merge queue. Only merges across the cuts are lost.
    pub const MAX_PIECE: usize = 1 << 20;

    /// The bytes of a token (literal text for special tokens).
    pub fn token_bytes(&self, token: u32) -> &[u8] {
        self.tokens.get(token as usize).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Decode tokens to text. Invalid UTF-8 (a sequence cut mid-character)
    /// becomes U+FFFD.
    pub fn decode(&self, tokens: &[u32], skip_specials: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &t in tokens {
            if skip_specials && self.kind(t) == Some(TokenKind::Control) {
                continue;
            }
            bytes.extend_from_slice(self.token_bytes(t));
        }
        String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }
}

/// Turns a stream of tokens into text without splitting a character: bytes of
/// an incomplete UTF-8 sequence are held until the rest arrives.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> StreamDecoder {
        StreamDecoder::default()
    }

    /// Add a token's bytes; return the text that is now complete.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out: String = String::new();
        // How much of `pending` is done (taken away once, at the end: a
        // token of many invalid bytes would otherwise move the rest for
        // each of them).
        let mut done: usize = 0;
        loop {
            match std::str::from_utf8(&self.pending[done..]) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let valid: usize = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[done..done + valid]).expect("valid prefix"));
                    done += valid;
                    match e.error_len() {
                        // Invalid, not merely incomplete: U+FFFD, then go on.
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            done += bad;
                        }
                        None => {
                            self.pending.drain(..done);
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// Whatever is held, as text (U+FFFD for an incomplete character).
    pub fn finish(&mut self) -> String {
        let rest: Vec<u8> = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&rest).into_owned()
    }
}
