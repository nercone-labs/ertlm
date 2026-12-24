//! `Trie`: leftmost position first, then the longest accepted key there.

use std::time::{Duration, Instant};

use ertlm_tokenizer::Trie;

struct Keys;

impl Keys {
    fn trie() -> Trie {
        let mut t: Trie = Trie::new();
        for (key, value) in [("<a>", 1), ("<a>b", 2), ("<b>", 3), ("x", 4)] {
            t.insert(key.as_bytes(), value);
        }
        t
    }
}

#[test]
fn leftmost_then_longest() {
    let t: Trie = Keys::trie();
    assert_eq!(t.find(b"zz<a>bc", |_| true), Some((2, 4, 2)));
    assert_eq!(t.find(b"zz<a>c", |_| true), Some((2, 3, 1)));
    assert_eq!(t.find(b"<b><a>", |_| true), Some((0, 3, 3)));
    assert_eq!(t.find(b"zz<", |_| true), None);
    assert_eq!(t.find(b"", |_| true), None);
}

#[test]
fn rejected_values_are_skipped() {
    let t: Trie = Keys::trie();
    assert_eq!(t.find(b"<a>b", |v| v != 2), Some((0, 3, 1)));
    assert_eq!(t.find(b"<a>bx", |v| v == 4), Some((4, 1, 4)));
}

#[test]
fn many_matches_take_linear_time() {
    let t: Trie = Keys::trie();
    let text: Vec<u8> = b"<a>".repeat(1_000_000);
    let started: Instant = Instant::now();
    let mut rest: &[u8] = &text;
    let mut count: usize = 0;
    while let Some((at, length, _)) = t.find(rest, |_| true) {
        rest = &rest[at + length..];
        count += 1;
    }
    assert_eq!(count, 1_000_000);
    assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
}
