//! Token ids must equal Hugging Face `tokenizers` on the models' own
//! `tokenizer.json`.
//!
//! The expected ids are in `tests/data/<name>.json` (made by
//! `tools/tokenizer_reference.py`). The `tokenizer.json` files themselves are
//! large, so they are read from the directory `ERTLM_TOKENIZER_DIR` names, as
//! `<name>.tokenizer.json`; without it these tests say so and pass.

use ertlm_tokenizer::{StreamDecoder, Tokenizer};
use serde_json::Value;

struct Reference;

/// A text and the token ids Hugging Face gives it.
type Case = (String, Vec<u32>);

impl Reference {
    const NAMES: [&'static str; 2] = ["Qwen_Qwen3.6-27B", "deepseek-ai_DeepSeek-V4.1-Flash-1214"];

    fn load(name: &str) -> Option<(Tokenizer, Vec<Case>)> {
        let Some(directory) = std::env::var_os("ERTLM_TOKENIZER_DIR") else {
            eprintln!("ERTLM_TOKENIZER_DIR not set: skipping the {name} reference");
            return None;
        };
        let path = std::path::Path::new(&directory).join(format!("{name}.tokenizer.json"));
        let json: String = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let tokenizer: Tokenizer = Tokenizer::from_tokenizer_json(&json).unwrap();
        let data: String =
            std::fs::read_to_string(format!("{}/tests/data/{name}.json", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let data: Value = serde_json::from_str(&data).unwrap();
        let cases: Vec<(String, Vec<u32>)> = data["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c: &Value| {
                let ids: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect();
                (c["text"].as_str().unwrap().to_string(), ids)
            })
            .collect();
        Some((tokenizer, cases))
    }
}

#[test]
fn ids_equal_hugging_face() {
    for name in Reference::NAMES {
        let Some((tokenizer, cases)) = Reference::load(name) else { continue };
        for (text, want) in cases {
            let got: Vec<u32> = tokenizer.encode_with_specials(&text);
            assert_eq!(got, want, "{name}: {text:?}");
        }
    }
}

#[test]
fn data_cannot_produce_control_tokens() {
    for name in Reference::NAMES {
        let Some((tokenizer, cases)) = Reference::load(name) else { continue };
        for (text, _) in cases {
            for t in tokenizer.encode(&text) {
                assert_ne!(tokenizer.kind(t), Some(ertlm_tokenizer::TokenKind::Control), "{name}: {text:?}");
            }
        }
    }
}

#[test]
fn decoding_restores_the_text() {
    for name in Reference::NAMES {
        let Some((tokenizer, cases)) = Reference::load(name) else { continue };
        for (text, ids) in cases {
            let normalized: String = if tokenizer.options().nfc {
                unicode_normalization::UnicodeNormalization::nfc(text.as_str()).collect()
            } else {
                text.clone()
            };
            assert_eq!(tokenizer.decode(&ids, false), normalized, "{name}");
            // Token by token through the stream decoder gives the same text.
            let mut stream: StreamDecoder = StreamDecoder::new();
            let mut streamed: String = ids.iter().map(|t: &u32| stream.push(tokenizer.token_bytes(*t))).collect();
            streamed.push_str(&stream.finish());
            assert_eq!(streamed, normalized, "{name} streamed");
        }
    }
}

#[test]
fn tekken_numbers_are_grouped_from_the_right() {
    let pre: ertlm_tokenizer::PreTokenizer = ertlm_tokenizer::PreTokenizer::from_gguf_name("tekken-num3").unwrap();
    assert_eq!(
        pre.split("42 then 1234567 or １２３４５ and iPhone.\n"),
        ["42", " then", " ", "1", "234", "567", " or", " ", "１２", "３４５", " and", " i", "Phone", ".\n"]
    );
    let run: String = "123".repeat(12_000);
    let pieces: Vec<&str> = pre.split(&run);
    assert_eq!(pieces.len(), 12_000);
    assert!(pieces.iter().all(|piece| *piece == "123"));
}
