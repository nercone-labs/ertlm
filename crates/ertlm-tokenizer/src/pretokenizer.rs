use fancy_regex::Regex;

use crate::errors::TokenizerError;

/// Splits text into the pieces BPE runs on: a sequence of regex splits, each
/// applied to every piece the previous one produced ("Isolated" behaviour of
/// Hugging Face `Split`: matches and the text between them both become
/// pieces).
pub struct PreTokenizer {
    name: String,
    ascii_qwen: bool,
    steps: Vec<SplitPattern>,
    right_aligned_numbers: bool,
}

/// A pattern text is split by: its matches, one after another, are pieces
/// (and so is the text between them).
pub struct SplitPattern {
    /// The pattern, without its [`SplitPattern::SPACE_TAIL`].
    regex: Regex,
    /// Whether the pattern ended in [`SplitPattern::SPACE_TAIL`].
    space_tail: bool,
}

/// The matches of a [`SplitPattern`] in a text, in order: the ranges of
/// bytes they cover. None is empty, and none overlaps another.
pub struct SplitMatches<'p, 't> {
    pattern: &'p SplitPattern,
    text: &'t str,
    /// Where the next match is looked for.
    start: usize,
    /// The next match of the pattern's regex and the next run of white
    /// space, each found from an earlier `start` and kept while it is
    /// still ahead (`None`: not looked for; `Some(None)`: there is none).
    regex_ahead: Option<Option<(usize, usize)>>,
    space_ahead: Option<Option<(usize, usize)>>,
}

impl PreTokenizer {
    /// Qwen 2 / 2.5 / 3 — `tokenizer.json` of Qwen/Qwen2.5: as
    /// [`PreTokenizer::QWEN35`] without combining marks in words (llama.cpp
    /// keeps the two apart as well).
    pub const QWEN2: &'static [&'static str] = &[
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];

    /// Qwen 3.5 / 3.6 / 3.8 / 4 — `tokenizer.json` of Qwen/Qwen3.6-27B.
    pub const QWEN35: &'static [&'static str] = &[
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];

    /// DeepSeek V3 / V4 / V4.1 — `tokenizer.json` of
    /// deepseek-ai/DeepSeek-V4.1-Flash-1214 (llama.cpp names it `joyai-llm`).
    pub const DEEPSEEK: &'static [&'static str] = &[
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
    ];

    /// Mistral Tekken with the original split for a single numeric character.
    pub const TEKKEN: &'static [&'static str] = &[
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];
    /// The same pattern with numeric runs consumed in a single match.
    pub const TEKKEN_NUM3: &'static [&'static str] = &[
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ];

    /// Steps one search may take before it is given up (the rest of the
    /// text is then one piece): about a hundred per byte of the largest
    /// request a server takes by default.
    pub const BACKTRACK_LIMIT: usize = if usize::BITS >= 64 { 1 << 32 } else { usize::MAX };

    /// The pre-tokenizer GGUF names `pre` (`tokenizer.ggml.pre`). Unknown
    /// names are refused: a guessed split silently changes every prompt.
    pub fn from_gguf_name(pre: &str) -> Result<PreTokenizer, TokenizerError> {
        let patterns: &[&str] = match pre {
            "qwen2" => PreTokenizer::QWEN2,
            "qwen35" | "qwen4" => PreTokenizer::QWEN35,
            "deepseek-v3" | "joyai-llm" => PreTokenizer::DEEPSEEK,
            "tekken" | "pixtral" => PreTokenizer::TEKKEN,
            "tekken-num3" => PreTokenizer::TEKKEN_NUM3,
            other => return Err(TokenizerError::Unsupported(format!("pre-tokenizer {other:?}"))),
        };
        let mut tokenizer: PreTokenizer = PreTokenizer::new(pre, patterns)?;
        tokenizer.right_aligned_numbers = pre == "tekken-num3";
        Ok(tokenizer)
    }

    /// A pre-tokenizer from explicit split patterns, applied in order.
    pub fn new(name: &str, patterns: &[&str]) -> Result<PreTokenizer, TokenizerError> {
        let steps: Vec<SplitPattern> = patterns.iter().map(|p| SplitPattern::new(p)).collect::<Result<_, _>>()?;
        Ok(PreTokenizer {
            ascii_qwen: patterns == Self::QWEN2 || patterns == Self::QWEN35,
            name: name.to_string(),
            steps,
            right_aligned_numbers: false,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The pieces of `text`, in order. Their concatenation is `text`.
    pub fn split<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut pieces = Vec::new();
        self.visit(text, |piece| {
            pieces.push(piece);
            Some(())
        });
        pieces
    }

    /// Emit pieces as they become available. Returning `None` stops
    /// splitting as soon as the caller knows a prompt will not fit.
    pub(crate) fn visit<'t>(&self, text: &'t str, mut emit: impl FnMut(&'t str) -> Option<()>) -> Option<()> {
        if self.ascii_qwen && text.is_ascii() {
            let mut rest = text;
            while !rest.is_empty() {
                let (piece, after) = rest.split_at(Self::ascii_piece(rest.as_bytes()));
                emit(piece)?;
                rest = after;
            }
            return Some(());
        }
        match self.steps.as_slice() {
            [] => emit(text),
            [step] => {
                for (piece, matched) in step.pieces(text) {
                    if self.right_aligned_numbers && matched && piece.chars().next().is_some_and(char::is_numeric) {
                        Self::split_numbers(piece, &mut emit)?;
                    } else {
                        emit(piece)?;
                    }
                }
                Some(())
            }
            steps => {
                // Each step splits each piece in isolation. A stack of
                // iterators keeps only one pending piece per pattern,
                // even with multiple rules from a tokenizer.json file.
                let mut stack = vec![steps[0].pieces(text)];
                while let Some(top) = stack.last_mut() {
                    match top.next() {
                        Some((piece, _)) => match steps.get(stack.len()) {
                            Some(step) => stack.push(step.pieces(piece)),
                            None => emit(piece)?,
                        },
                        None => {
                            stack.pop();
                        }
                    }
                }
                Some(())
            }
        }
    }

    fn split_numbers<'t>(run: &'t str, emit: &mut impl FnMut(&'t str) -> Option<()>) -> Option<()> {
        // One pass to count avoids a look-ahead over the entire suffix
        // after each group of three.
        let first = (run.chars().count() - 1) % 3 + 1;
        let mut start = 0;
        for (i, (at, _)) in run.char_indices().enumerate() {
            if i >= first && (i - first).is_multiple_of(3) {
                emit(&run[start..at])?;
                start = at;
            }
        }
        emit(&run[start..])
    }

    /// On ASCII the two Qwen patterns coincide. Keep the alternatives
    /// in their original order, including the optional leading character
    /// and the greedy whitespace run through the final line ending.
    /// The fast path requires the entire pattern to match.
    fn ascii_piece(bytes: &[u8]) -> usize {
        let first = bytes[0];
        let space = |b: u8| matches!(b, b' ' | b'\t'..=b'\r');
        let crlf = |b: u8| matches!(b, b'\n' | b'\r');
        let punct = |b: u8| !b.is_ascii_alphanumeric() && !space(b);
        if first == b'\'' && bytes.len() > 1 {
            let a = bytes[1].to_ascii_lowercase();
            if matches!(a, b's' | b't' | b'm' | b'd') {
                return 2;
            }
            if bytes.len() > 2 && matches!((a, bytes[2].to_ascii_lowercase()), (b'r' | b'v', b'e') | (b'l', b'l')) {
                return 3;
            }
        }
        if first.is_ascii_digit() {
            return 1;
        }
        if first.is_ascii_alphabetic() || (!crlf(first) && bytes.get(1).is_some_and(u8::is_ascii_alphabetic)) {
            let mut n = 1;
            while n < bytes.len() && bytes[n].is_ascii_alphabetic() {
                n += 1;
            }
            return n;
        }
        if punct(first) || (first == b' ' && bytes.get(1).is_some_and(|&b| punct(b))) {
            let mut n = 1;
            while n < bytes.len() && punct(bytes[n]) {
                n += 1;
            }
            while n < bytes.len() && crlf(bytes[n]) {
                n += 1;
            }
            return n;
        }
        let mut end = 0;
        let mut line = 0;
        while end < bytes.len() && space(bytes[end]) {
            if crlf(bytes[end]) {
                line = end + 1;
            }
            end += 1;
        }
        if line > 0 {
            line
        } else if end > 1 && end < bytes.len() {
            end - 1
        } else {
            end
        }
    }
}

impl SplitPattern {
    /// Alternate gaps with matches. A step in a sequence must apply its
    /// pattern separately to both, so preserve their boundaries.
    fn pieces<'t>(&self, text: &'t str) -> impl Iterator<Item = (&'t str, bool)> {
        let mut matches = self.matches(text);
        let mut pending = None;
        let mut last = 0;
        std::iter::from_fn(move || {
            if let Some(piece) = pending.take() {
                return Some((piece, true));
            }
            if let Some(found) = matches.next() {
                let gap = &text[last..found.start];
                let matched = &text[found.clone()];
                last = found.end;
                if gap.is_empty() {
                    return Some((matched, true));
                }
                pending = Some(matched);
                return Some((gap, false));
            }
            let tail = &text[last..];
            last = text.len();
            (!tail.is_empty()).then_some((tail, false))
        })
    }

    /// How the patterns of the GPT-2 family end: a run of white space is a
    /// piece, without its last character where text follows (that one
    /// starts the next piece, as in `" word"`).
    ///
    /// This end is not given to the regex engine. With the look-ahead, a
    /// backtracking engine keeps a note per character of a run to step
    /// back through it, and gives up past a million of them: the rest of
    /// the text was then one piece, of any length. Without it, a pattern
    /// that has no other look-around runs in time proportional to the
    /// text and in constant memory, and [`SplitMatches`] finds the runs
    /// itself, to the same pieces.
    pub const SPACE_TAIL: &'static str = r"|\s+(?!\S)|\s+";

    /// Compile `pattern`.
    pub fn new(pattern: &str) -> Result<SplitPattern, TokenizerError> {
        let (source, space_tail): (&str, bool) = match pattern.strip_suffix(SplitPattern::SPACE_TAIL) {
            Some(rest) => (rest, true),
            None => (pattern, false),
        };
        // A search may run over a long stretch that matches nothing (a
        // megabyte of zero-width spaces under DeepSeek's patterns): where
        // a pattern needs backtracking at all, that costs steps in
        // proportion to its length, far past the default limit, which is
        // meant for patterns that blow up.
        let regex: Regex = fancy_regex::RegexBuilder::new(source)
            .backtrack_limit(PreTokenizer::BACKTRACK_LIMIT)
            .build()
            .map_err(|e| TokenizerError::Invalid(format!("pattern {pattern:?}: {e}")))?;
        Ok(SplitPattern { regex, space_tail })
    }

    /// The matches of the pattern in `text`.
    pub fn matches<'p, 't>(&'p self, text: &'t str) -> SplitMatches<'p, 't> {
        SplitMatches { pattern: self, text, start: 0, regex_ahead: None, space_ahead: None }
    }

    /// The first run of white space in `text` at or after `start`: where
    /// it begins and ends.
    pub fn space_run(text: &str, start: usize) -> Option<(usize, usize)> {
        let rest: &str = &text[start..];
        let begin: usize = rest.find(char::is_whitespace)?;
        let length: usize = rest[begin..].find(|c: char| !c.is_whitespace()).unwrap_or(rest.len() - begin);
        Some((start + begin, start + begin + length))
    }
}

impl SplitMatches<'_, '_> {
    /// `ahead` if it was found and does not begin before `start`, and
    /// otherwise what `search` finds from `start`, kept in `ahead`.
    fn next_of(
        ahead: &mut Option<Option<(usize, usize)>>,
        start: usize,
        search: impl FnOnce() -> Option<Option<(usize, usize)>>,
    ) -> Option<Option<(usize, usize)>> {
        match *ahead {
            Some(found) if found.is_none_or(|(begin, _)| begin >= start) => Some(found),
            _ => {
                *ahead = Some(search()?);
                *ahead
            }
        }
    }
}

impl Iterator for SplitMatches<'_, '_> {
    type Item = std::ops::Range<usize>;

    /// The next match. An error of the regex engine (a pattern that
    /// backtracks, on pathological input) ends the matches: the rest of
    /// the text is then left whole rather than the request failed.
    fn next(&mut self) -> Option<std::ops::Range<usize>> {
        let (pattern, text): (&SplitPattern, &str) = (self.pattern, self.text);
        while self.start < text.len() {
            let start: usize = self.start;
            // No match at all after an error.
            self.start = text.len();
            let regex: Option<(usize, usize)> = SplitMatches::next_of(&mut self.regex_ahead, start, || {
                Some(pattern.regex.find_from_pos(text, start).ok()?.map(|m| (m.start(), m.end())))
            })?;
            let space: Option<(usize, usize)> = match pattern.space_tail {
                true => {
                    SplitMatches::next_of(&mut self.space_ahead, start, || Some(SplitPattern::space_run(text, start)))?
                }
                false => None,
            };
            // The first of the two; where both begin, the regex's, whose
            // alternatives come before the tail's.
            let (begin, end): (usize, usize) = match (regex, space) {
                (None, None) => return None,
                (Some(found), None) => found,
                (Some(found), Some(run)) if found.0 <= run.0 => found,
                (_, Some((begin, end))) => {
                    // All of the run at the end of the text; before other
                    // text, the run without its last character (a run of
                    // one character is that character).
                    let last: usize = text[begin..end].char_indices().next_back().map_or(0, |(at, _)| at);
                    (begin, if end < text.len() && last > 0 { begin + last } else { end })
                }
            };
            if end > begin {
                self.start = end;
                return Some(begin..end);
            }
            // An empty match: one character forward.
            self.start = begin + text[begin..].chars().next().map_or(1, char::len_utf8);
        }
        None
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_ascii_scanner_agrees_with_the_complete_regex_split() {
        let fast = PreTokenizer::from_gguf_name("qwen35").unwrap();
        let mut slow = PreTokenizer::from_gguf_name("qwen2").unwrap();
        slow.ascii_qwen = false;
        let check = |s: &str| assert_eq!(fast.split(s), slow.split(s), "{s:?}");
        for s in
            ["", "'REally We're I'LL he'll JAMES'S I've Won'T 'D", "\r\n\t  abc-+\n\n  89\t\t ", "  's123foo_bar\n"]
        {
            check(s);
        }
        let cases = b"aB3'sTRel! \r\n\x0b\t";
        for &a in cases {
            for &b in cases {
                for &c in cases {
                    check(std::str::from_utf8(&[a, b, c]).unwrap());
                }
            }
        }
        let mut seed = 1u32;
        for _ in 0..128 {
            let text: String = (0..1024)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    char::from((seed >> 25) as u8)
                })
                .collect();
            check(&text);
        }
        let custom = PreTokenizer::new("qwen35", &["x+"]).unwrap();
        assert_eq!(custom.split("abxxz"), ["ab", "xx", "z"]);
    }

    #[test]
    fn visiting_can_stop_inside_a_split_or_an_aligned_number() {
        for name in ["qwen35", "qwen4", "deepseek-v3", "tekken", "tekken-num3"] {
            let pre = PreTokenizer::from_gguf_name(name).unwrap();
            for input in ["123456789123456789 abc", "一二三。\r\n foo १२३४५६७८९"] {
                let expected = pre.split(input);
                assert!(expected.len() > 2);
                let mut seen = Vec::new();
                assert!(
                    pre.visit(input, |p| {
                        seen.push(p);
                        (seen.len() < 2).then_some(())
                    })
                    .is_none()
                );
                assert_eq!(seen, &expected[..2]);
            }
        }
    }
}
