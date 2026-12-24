//! Byte pair encoding for one piece. A merge always replaces its left
//! symbol. Thus the original position breaks equal-rank ties in the same
//! order as positions in the remaining text.
use super::Tokenizer;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Merge {
    pub(super) rank: u32,
    pub(super) token: u32,
}

impl Merge {
    pub(super) const NONE: Merge = Merge { rank: u32::MAX, token: 0 };

    pub(super) fn index(left: u8, right: u8) -> usize {
        usize::from(u16::from_be_bytes([left, right]))
    }
}

impl Tokenizer {
    #[inline]
    fn adjacent(&self, left: u32, right: u32) -> Merge {
        self.merges.get(&(left, right)).copied().unwrap_or(Merge::NONE)
    }

    /// BPE over one pre-token. Callers that encode ordinary text should
    /// use [`Tokenizer::encode`], which also normalizes, splits and caps
    /// the size of each piece.
    pub fn encode_piece(&self, bytes: &[u8], out: &mut Vec<u32>) {
        match bytes {
            [] => return,
            [byte] => {
                out.push(self.byte_tokens[*byte as usize]);
                return;
            }
            _ => {}
        }
        if self.options.ignore_merges
            && bytes.len() <= self.max_token_bytes
            && let Some(&id) = self.by_bytes.get(bytes)
        {
            out.push(id);
        } else if bytes.len() <= Self::SHORT {
            self.short_piece(bytes, out);
        } else {
            // Ordinary text is already bounded at MAX_PIECE. Also keep
            // the 32-bit links valid for direct calls with huge slices.
            for part in bytes.chunks(u32::MAX as usize) {
                self.long_piece(part, out);
            }
        }
    }

    const SHORT: usize = 32;

    /// The usual case needs no heap allocation. Scan for the leftmost
    /// minimum and update only the two adjacencies changed by the merge.
    fn short_piece(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut symbols = [0; Self::SHORT];
        let mut pairs = [Merge::NONE; Self::SHORT];
        let mut n = bytes.len();
        for (symbol, &b) in symbols.iter_mut().zip(bytes) {
            *symbol = self.byte_tokens[b as usize];
        }
        for (pair, ab) in pairs.iter_mut().zip(bytes.windows(2)) {
            *pair = self.byte_pairs[Merge::index(ab[0], ab[1])];
        }
        while n > 1 {
            let mut best = Merge::NONE;
            let mut at = 0;
            for (i, &p) in pairs[..n - 1].iter().enumerate() {
                if p.rank < best.rank {
                    best = p;
                    at = i;
                }
            }
            if best == Merge::NONE {
                break;
            }
            symbols[at] = best.token;
            symbols.copy_within(at + 2..n, at + 1);
            if at + 2 < n {
                pairs.copy_within(at + 2..n - 1, at + 1);
            }
            n -= 1;
            if at > 0 {
                pairs[at - 1] = self.adjacent(symbols[at - 1], best.token);
            }
            if at + 1 < n {
                pairs[at] = self.adjacent(best.token, symbols[at + 1]);
            }
        }
        out.extend_from_slice(&symbols[..n]);
    }

    /// For long words keep the symbols linked in place. The priority
    /// queue stores only (rank, position). The pending merge in the node
    /// both invalidates stale entries and supplies the new token, so
    /// popping an entry requires no lookup in the vocabulary.
    fn long_piece(&self, bytes: &[u8], out: &mut Vec<u32>) {
        struct Symbol {
            prev: u32,
            next: u32,
            token: u32,
            pending: Merge,
        }
        let mut heap = BinaryHeap::new();
        let schedule = |heap: &mut BinaryHeap<Reverse<u64>>, at: u32, pair: Merge| {
            if pair != Merge::NONE {
                heap.push(Reverse((u64::from(pair.rank) << 32) | u64::from(at)));
            }
            pair
        };
        let n = bytes.len() as u32;
        let mut symbols = Vec::with_capacity(bytes.len());
        for (i, &b) in bytes.iter().enumerate() {
            let pending = match bytes.get(i + 1) {
                Some(&next) => schedule(&mut heap, i as u32, self.byte_pairs[Merge::index(b, next)]),
                None => Merge::NONE,
            };
            symbols.push(Symbol {
                prev: (i as u32).wrapping_sub(1),
                next: i as u32 + 1,
                token: self.byte_tokens[b as usize],
                pending,
            });
        }
        while let Some(Reverse(key)) = heap.pop() {
            let i = key as u32 as usize;
            let Symbol { prev, next, pending, .. } = symbols[i];
            if pending.rank != (key >> 32) as u32 {
                continue;
            }
            let j = next as usize;
            let after = symbols[j].next;
            symbols[j].pending = Merge::NONE;
            symbols[i].token = pending.token;
            symbols[i].next = after;
            if prev < n {
                let left = &mut symbols[prev as usize];
                left.pending = schedule(&mut heap, prev, self.adjacent(left.token, pending.token));
            }
            symbols[i].pending = if after < n {
                let right = &mut symbols[after as usize];
                right.prev = i as u32;
                schedule(&mut heap, i as u32, self.adjacent(pending.token, right.token))
            } else {
                Merge::NONE
            };
        }
        let mut i = 0;
        while i < n {
            let symbol = &symbols[i as usize];
            out.push(symbol.token);
            i = symbol.next;
        }
    }
}

/// A small per-span table. Its entries borrow the input bytes and refer
/// to previously emitted IDs by index. No text survives the encode call.
pub(super) struct PieceCache<'t> {
    entries: Vec<Option<(&'t [u8], Range<usize>)>>,
}

impl<'t> PieceCache<'t> {
    pub(super) fn new(bytes: usize) -> Self {
        let size = if bytes < 1024 { 0 } else { (bytes / 16).min(2048).next_power_of_two() };
        Self { entries: vec![None; size] }
    }

    pub(super) fn encode(&mut self, tokenizer: &Tokenizer, bytes: &'t [u8], out: &mut Vec<u32>) {
        if self.entries.is_empty() || !(3..=128).contains(&bytes.len()) {
            return tokenizer.encode_piece(bytes, out);
        }
        // The index is only a hint. Check every byte on a hit, and
        // replace the entry on a collision without walking a chain.
        let key = if bytes.len() >= 4 {
            let start = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            let end = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
            (u64::from(start) << 32) | u64::from(end)
        } else {
            bytes.iter().fold(0u64, |a, &b| a * 256 + u64::from(b))
        };
        let hash = (key ^ bytes.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
        let index = (hash >> (64 - self.entries.len().ilog2())) as usize;
        let entry = &mut self.entries[index];
        if let Some((old, range)) = entry
            && *old == bytes
        {
            out.extend_from_within(range.clone());
        } else {
            let start = out.len();
            tokenizer.encode_piece(bytes, out);
            *entry = Some((bytes, start..out.len()));
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ByteLevel, PreTokenizer, TokenKind, TokenizerOptions};

    fn build(ignore_merges: bool) -> Tokenizer {
        let mut texts: Vec<String> = ByteLevel::byte_to_char().into_iter().map(|c| c.to_string()).collect();
        let rules =
            ["a b", "aa a", "a a", "b b", "a aa", "bb aa", "ab a", "ab ab", "ba a", "b a", "a b", "aaa b", "ab b"];
        for rule in rules {
            let t = rule.replace(' ', "");
            if !texts.contains(&t) {
                texts.push(t);
            }
        }
        texts.push("abba".into());
        let mut kinds = vec![TokenKind::Normal; texts.len()];
        texts.push("<CTRL>".into());
        kinds.push(TokenKind::Control);
        texts.push("<added>".into());
        kinds.push(TokenKind::UserDefined);
        let options = TokenizerOptions { nfc: true, ignore_merges, added_tokens_in_text: true, add_bos: false };
        Tokenizer::new(
            &texts,
            kinds,
            &rules.map(str::to_owned),
            PreTokenizer::from_gguf_name("qwen35").unwrap(),
            options,
        )
        .unwrap()
    }

    // Rebuild every candidate from scratch after every single merge.
    fn reference(t: &Tokenizer, word: &[u8]) -> Vec<u32> {
        let mut ids = word.iter().map(|&b| t.byte_tokens[b as usize]).collect::<Vec<_>>();
        while let Some((_, at, merged)) = ids
            .windows(2)
            .enumerate()
            .filter_map(|(i, ab)| t.merges.get(&(ab[0], ab[1])).map(|m| (m.rank, i, m.token)))
            .min()
        {
            ids[at] = merged;
            ids.remove(at + 1);
        }
        ids
    }

    #[test]
    fn short_and_long_merges_match_repeated_leftmost_minimum() {
        let mut state = 7u32;
        for ignore in [false, true] {
            let t = build(ignore);
            for n in (0..=40).chain([63, 64, 65, 127, 256]) {
                for j in 0..12 {
                    let word: Vec<_> = (0..n)
                        .map(|i| {
                            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                            match j {
                                0 => b'a',
                                1 => b'b',
                                2 => b"aba"[i % 3],
                                _ => b'a' + (state >> 31) as u8,
                            }
                        })
                        .collect();
                    let expected = reference(&t, &word);
                    let mut out = vec![123];
                    t.encode_piece(&word, &mut out);
                    assert_eq!(out[0], 123);
                    // The public entry point may take a whole word from
                    // the vocabulary before it reaches either merge loop.
                    match t.token_for_bytes(&word) {
                        Some(id) if ignore => assert_eq!(&out[1..], [id]),
                        _ => assert_eq!(&out[1..], expected, "{word:?}"),
                    }
                    let mut long = Vec::new();
                    t.long_piece(&word, &mut long);
                    assert_eq!(long, expected);
                }
            }
        }
    }

    #[test]
    fn a_cache_hit_compares_the_full_piece_even_with_the_same_ends() {
        let t = build(false);
        let a = b"aaaaXbbbb";
        let b = b"aaaaYbbbb";
        let mut cache = PieceCache::new(4096);
        let mut out = Vec::new();
        let mut expected = Vec::new();
        for word in [a, a, b, b, a, b, b] {
            cache.encode(&t, word, &mut out);
            expected.extend(reference(&t, word));
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn bounded_encoding_never_returns_partial_text_or_adds_specials() {
        use crate::Segment::{Data, Scaffold};
        let t = build(true);
        for text in ["", "a", "abba", "aaaaa", "<CTRL>ab<added>", "e\u{301}<CTRL>あ", "a b aa b <CTRL>"] {
            for all in [false, true] {
                let ids = if all { t.encode_with_specials(text) } else { t.encode(text) };
                for limit in 0..=ids.len() + 1 {
                    assert_eq!(t.encode_bounded(text, all, limit).as_ref(), (limit >= ids.len()).then_some(&ids));
                }
            }
        }
        let segments = [Scaffold("<CTRL>aaa<".into()), Data("CTRL".into()), Scaffold(">abba<CTRL>".into())];
        let ids = t.encode_segments(&segments);
        assert_eq!(ids.iter().filter(|&&id| t.kind(id) == Some(TokenKind::Control)).count(), 2);
        for limit in 0..=ids.len() + 1 {
            assert_eq!(t.encode_segments_bounded(&segments, limit).as_ref(), (limit >= ids.len()).then_some(&ids));
        }
        assert!(t.encode_bounded(&"8".repeat(100_000), false, 63).is_none());
        assert!(t.encode_bounded(&"a".repeat(Tokenizer::MAX_PIECE + 1), false, 5).is_none());
    }
}
