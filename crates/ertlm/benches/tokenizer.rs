//! The byte-level BPE tokenizer on a synthetic vocabulary (bytes, letter
//! pairs, and a few special tokens), over mixed English and Japanese text.

mod support;

use ertlm::tokenizer::{ByteLevel, PreTokenizer, TokenKind, Tokenizer, TokenizerOptions};

use support::{Bench, Work};

struct Vocabulary;

impl Vocabulary {
    fn tokenizer() -> Tokenizer {
        let map: [char; 256] = ByteLevel::byte_to_char();
        let mut texts: Vec<String> = map.iter().map(|c| c.to_string()).collect();
        let mut merges: Vec<String> = Vec::new();
        let letters: Vec<char> = ('a'..='z').collect();
        for a in &letters {
            merges.push(format!("{} {a}", map[b' ' as usize]));
            texts.push(format!("{}{a}", map[b' ' as usize]));
            for b in &letters {
                merges.push(format!("{a} {b}"));
                texts.push(format!("{a}{b}"));
            }
        }
        let mut kinds: Vec<TokenKind> = vec![TokenKind::Normal; texts.len()];
        for special in ["<|im_start|>", "<|im_end|>", "<|endoftext|>"] {
            texts.push(special.to_string());
            kinds.push(TokenKind::Control);
        }
        let pre: PreTokenizer = PreTokenizer::from_gguf_name("qwen35").unwrap();
        let options: TokenizerOptions = TokenizerOptions::for_gguf_pre("qwen35").unwrap();
        Tokenizer::new(&texts, kinds, &merges, pre, options).unwrap()
    }

    fn text() -> String {
        let part: &str = "The quick brown fox jumps over the lazy dog. 東京は日本の首都です。<|im_start|>user\n\
                          Numbers like 12345 and symbols (a+b)*c are split too.<|im_end|>\n";
        part.repeat(2000)
    }
}

fn main() {
    let bench: Bench = Bench::new("tokenizer");
    let tokenizer: Tokenizer = Vocabulary::tokenizer();
    let text: String = Vocabulary::text();
    let bytes: u64 = text.len() as u64;
    bench.run("encode", Work::Bytes(bytes), || tokenizer.encode(&text).len());
    bench.run("encode with specials", Work::Bytes(bytes), || tokenizer.encode_with_specials(&text).len());
    let tokens: Vec<u32> = tokenizer.encode(&text);
    bench.run("decode", Work::Bytes(bytes), || tokenizer.decode(&tokens, false).len());
}
