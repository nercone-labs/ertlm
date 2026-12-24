use std::collections::HashMap;

/// A set of byte strings, each with a value, searched for the longest one
/// that starts at a given position.
///
/// Finding every key in a text costs one walk per position, bounded by the
/// length of the longest key, however many keys there are.
#[derive(Clone, Debug)]
pub struct Trie {
    /// Node 0 is the root. Each node maps a byte to its child.
    children: Vec<HashMap<u8, usize>>,
    values: Vec<Option<u32>>,
    /// The bytes some key starts with: most positions of a text start none.
    starts: [bool; 256],
}

impl Default for Trie {
    fn default() -> Trie {
        Trie::new()
    }
}

impl Trie {
    pub fn new() -> Trie {
        Trie { children: vec![HashMap::new()], values: vec![None], starts: [false; 256] }
    }

    /// Add `key` with `value`, replacing the value of an equal key.
    pub fn insert(&mut self, key: &[u8], value: u32) {
        if let Some(first) = key.first() {
            self.starts[*first as usize] = true;
        }
        let mut node: usize = 0;
        for byte in key {
            node = match self.children[node].get(byte) {
                Some(&child) => child,
                None => {
                    self.children.push(HashMap::new());
                    self.values.push(None);
                    let child: usize = self.children.len() - 1;
                    self.children[node].insert(*byte, child);
                    child
                }
            };
        }
        self.values[node] = Some(value);
    }

    /// The longest non-empty key that `text` starts with and whose value
    /// `accept` takes: its length and value.
    pub fn longest_prefix(&self, text: &[u8], accept: impl Fn(u32) -> bool) -> Option<(usize, u32)> {
        if !text.first().is_some_and(|first| self.starts[*first as usize]) {
            return None;
        }
        let mut node: usize = 0;
        let mut best: Option<(usize, u32)> = None;
        for (i, byte) in text.iter().enumerate() {
            match self.children[node].get(byte) {
                Some(&child) => node = child,
                None => break,
            }
            if let Some(value) = self.values[node]
                && accept(value)
            {
                best = Some((i + 1, value));
            }
        }
        best
    }

    /// The leftmost position of `text` where an accepted key starts, with the
    /// longest such key there: (offset, length, value).
    pub fn find(&self, text: &[u8], accept: impl Fn(u32) -> bool) -> Option<(usize, usize, u32)> {
        (0..text.len()).find_map(|at| self.longest_prefix(&text[at..], &accept).map(|(len, value)| (at, len, value)))
    }
}
