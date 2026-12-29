use serde_json::Value;

use crate::bpe::{TokenKind, Tokenizer, TokenizerOptions};
use crate::errors::TokenizerError;
use crate::pretokenizer::PreTokenizer;

impl Tokenizer {
    /// A tokenizer from a Hugging Face `tokenizer.json` of the byte-level BPE
    /// kind: an optional NFC normaliser, a sequence of `Split` (Isolated)
    /// pre-tokenizers followed by `ByteLevel` without its own regex, and a
    /// `BPE` model. Anything else that would change the tokens is refused:
    /// options of the model or of an added token, truncation and padding.
    ///
    /// The post-processor is not read: it adds tokens around a text for who
    /// asks for them (`add_special_tokens`), which here is a matter of
    /// [`TokenizerOptions::add_bos`].
    pub fn from_tokenizer_json(json: &str) -> Result<Tokenizer, TokenizerError> {
        let root: Value = serde_json::from_str(json).map_err(|e| TokenizerError::Invalid(e.to_string()))?;
        let invalid = |s: &str| TokenizerError::Invalid(s.to_string());
        let model: &Value = &root["model"];
        if model["type"] != "BPE" {
            return Err(TokenizerError::Unsupported(format!("model type {}", model["type"])));
        }
        // (The options a tokenizer has none of may be missing, null or neutral.)
        let unset = |v: &Value| v.is_null() || v == false || v == "" || v.as_f64() == Some(0.0);
        let refuse = |what: &str, v: &Value| Err(TokenizerError::Unsupported(format!("{what} {v}")));
        for key in ["dropout", "continuing_subword_prefix", "end_of_word_suffix"] {
            if !unset(&model[key]) {
                return refuse(key, &model[key]);
            }
        }
        for key in ["truncation", "padding"] {
            if !root[key].is_null() {
                return refuse(key, &root[key]);
            }
        }
        let vocab = model["vocab"].as_object().ok_or_else(|| invalid("model.vocab"))?;
        let mut size: usize = vocab.len();
        let added: Vec<&Value> = root["added_tokens"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
        // Ids number the tokens: one far beyond their count is no id, and
        // would size the vocabulary by itself.
        let most: usize = (vocab.len() + added.len()).saturating_mul(2).saturating_add(65536);
        for a in &added {
            let id: u64 = a["id"].as_u64().ok_or_else(|| invalid("added token id"))?;
            let id: usize = usize::try_from(id)
                .ok()
                .filter(|id| *id < most)
                .ok_or_else(|| invalid("added token id out of range"))?;
            size = size.max(id + 1);
            for key in ["lstrip", "rstrip", "single_word"] {
                if !unset(&a[key]) {
                    return refuse(&format!("added token with {key}:"), a);
                }
            }
        }
        let mut texts: Vec<String> = vec![String::new(); size];
        let mut kinds: Vec<TokenKind> = vec![TokenKind::Unused; size];
        for (text, id) in vocab {
            let id: usize = id.as_u64().ok_or_else(|| invalid("vocab id"))? as usize;
            if id >= size {
                return Err(invalid("vocab id out of range"));
            }
            texts[id] = text.clone();
            kinds[id] = TokenKind::Normal;
        }
        for a in &added {
            let id: usize = a["id"].as_u64().unwrap() as usize;
            texts[id] = a["content"].as_str().ok_or_else(|| invalid("added token content"))?.to_string();
            kinds[id] = if a["special"].as_bool() == Some(true) { TokenKind::Control } else { TokenKind::UserDefined };
        }
        let merges: Vec<String> = model["merges"]
            .as_array()
            .ok_or_else(|| invalid("model.merges"))?
            .iter()
            .map(|m: &Value| match m {
                Value::String(s) => Ok(s.clone()),
                Value::Array(pair) if pair.len() == 2 => {
                    Ok(format!("{} {}", pair[0].as_str().unwrap_or(""), pair[1].as_str().unwrap_or("")))
                }
                _ => Err(invalid("merge entry")),
            })
            .collect::<Result<Vec<String>, TokenizerError>>()?;

        let nfc: bool = match &root["normalizer"] {
            Value::Null => false,
            n if n["type"] == "NFC" => true,
            n if n["type"] == "Sequence" && n["normalizers"].as_array().is_some_and(Vec::is_empty) => false,
            other => return Err(TokenizerError::Unsupported(format!("normalizer {other}"))),
        };
        // Added tokens are found in the text as it was given: the same as in
        // the normalized text only where nothing normalizes it.
        if nfc && let Some(token) = added.iter().find(|a| !unset(&a["normalized"])) {
            return refuse("added token looked for in normalized text:", token);
        }
        let mut patterns: Vec<String> = Vec::new();
        let steps: Vec<&Value> = match &root["pre_tokenizer"] {
            p if p["type"] == "Sequence" => {
                p["pretokenizers"].as_array().ok_or_else(|| invalid("pretokenizers"))?.iter().collect()
            }
            p => vec![p],
        };
        for step in steps {
            match step["type"].as_str() {
                Some("Split") if step["behavior"] == "Isolated" && step["invert"] != true => {
                    let pattern: &str = step["pattern"]["Regex"].as_str().ok_or_else(|| invalid("split pattern"))?;
                    patterns.push(pattern.to_string());
                }
                Some("ByteLevel") if step["use_regex"] == false && unset(&step["add_prefix_space"]) => {}
                _ => return Err(TokenizerError::Unsupported(format!("pre-tokenizer step {step}"))),
            }
        }
        let refs: Vec<&str> = patterns.iter().map(String::as_str).collect();
        let pre: PreTokenizer = PreTokenizer::new("tokenizer.json", &refs)?;
        let options: TokenizerOptions = TokenizerOptions {
            nfc,
            ignore_merges: model["ignore_merges"].as_bool().unwrap_or(false),
            added_tokens_in_text: true,
            add_bos: false,
        };
        Tokenizer::new(&texts, kinds, &merges, pre, options)
    }
}
