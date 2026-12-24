use ertlm_gguf::{GGUFArray, GGUFSplit, GGUFValue};

use crate::bpe::{TokenKind, Tokenizer, TokenizerOptions};
use crate::errors::TokenizerError;
use crate::pretokenizer::PreTokenizer;

impl TokenizerOptions {
    /// The options a GGUF pre-tokenizer name implies, from the model's own
    /// reference tokenizer.
    pub fn for_gguf_pre(pre: &str) -> Result<TokenizerOptions, TokenizerError> {
        Ok(match pre {
            // Qwen 3.x tokenizer.json: NFC normaliser, merges always run,
            // added tokens (`<think>`) matched in text.
            "qwen2" | "qwen35" => {
                TokenizerOptions { nfc: true, ignore_merges: false, added_tokens_in_text: true, add_bos: false }
            }
            // Qwen4 tiktoken encoder: no normaliser, whole pieces win, special
            // texts in data stay text.
            "qwen4" => {
                TokenizerOptions { nfc: false, ignore_merges: true, added_tokens_in_text: false, add_bos: false }
            }
            "deepseek-v3" | "joyai-llm" => {
                TokenizerOptions { nfc: false, ignore_merges: false, added_tokens_in_text: true, add_bos: true }
            }
            "tekken" | "pixtral" | "tekken-num3" => {
                TokenizerOptions { nfc: false, ignore_merges: true, added_tokens_in_text: false, add_bos: true }
            }
            other => return Err(TokenizerError::Unsupported(format!("pre-tokenizer {other:?}"))),
        })
    }
}

impl Tokenizer {
    /// The tokenizer a GGUF model carries (`tokenizer.ggml.*`).
    pub fn from_gguf(model: &GGUFSplit) -> Result<Tokenizer, TokenizerError> {
        let text = |key: &str| -> Result<&str, TokenizerError> {
            model.get(key).and_then(GGUFValue::as_str).ok_or_else(|| TokenizerError::Invalid(format!("missing {key}")))
        };
        let array = |key: &str| -> Result<&GGUFArray, TokenizerError> {
            model
                .get(key)
                .and_then(GGUFValue::as_array)
                .ok_or_else(|| TokenizerError::Invalid(format!("missing {key}")))
        };
        let kind: &str = text("tokenizer.ggml.model")?;
        if kind != "gpt2" {
            return Err(TokenizerError::Unsupported(format!("tokenizer model {kind:?} (only byte-level BPE)")));
        }
        let pre_name: &str = text("tokenizer.ggml.pre")?;
        let tokens: &[String] = array("tokenizer.ggml.tokens")?
            .as_strings()
            .ok_or_else(|| TokenizerError::Invalid("tokenizer.ggml.tokens is not strings".into()))?;
        let kinds: Vec<TokenKind> = match model.get("tokenizer.ggml.token_type").and_then(GGUFValue::as_array) {
            Some(a) => a
                .to_i64s()
                .ok_or_else(|| TokenizerError::Invalid("tokenizer.ggml.token_type is not integers".into()))?
                .into_iter()
                .map(TokenKind::from_gguf)
                .collect(),
            None => vec![TokenKind::Normal; tokens.len()],
        };
        let merges: &[String] = array("tokenizer.ggml.merges")?
            .as_strings()
            .ok_or_else(|| TokenizerError::Invalid("tokenizer.ggml.merges is not strings".into()))?;
        let mut options: TokenizerOptions = TokenizerOptions::for_gguf_pre(pre_name)?;
        if let Some(add) = model.get("tokenizer.ggml.add_bos_token").and_then(GGUFValue::as_bool) {
            options.add_bos = add;
        }
        let pre: PreTokenizer = PreTokenizer::from_gguf_name(pre_name)?;
        let mut tokenizer: Tokenizer = Tokenizer::new(tokens, kinds, merges, pre, options)?;
        let id = |key: &str| -> Option<u32> {
            model.get(key).and_then(GGUFValue::as_u64).and_then(|v: u64| u32::try_from(v).ok())
        };
        let size: usize = tokenizer.vocabulary_size();
        let in_range = |t: Option<u32>| t.filter(|t: &u32| (*t as usize) < size);
        tokenizer.bos = in_range(id("tokenizer.ggml.bos_token_id"));
        tokenizer.eos = in_range(id("tokenizer.ggml.eos_token_id"));
        if let Some(eot) = in_range(id("tokenizer.ggml.eot_token_id")) {
            tokenizer.end_tokens.push(eot);
        }
        if let Some(eom) = in_range(id("tokenizer.ggml.eom_token_id")) {
            tokenizer.end_tokens.push(eom);
        }
        // A file names one end token; a model of these families ends its
        // output with others too (a Qwen model its turn with `<|im_end|>`
        // and a text with `<|endoftext|>`). llama.cpp finds them by their
        // texts as well.
        for text in Tokenizer::END_TEXTS {
            if let Some(token) = tokenizer.control_token(text)
                && !tokenizer.is_end(token)
            {
                tokenizer.end_tokens.push(token);
            }
        }
        Ok(tokenizer)
    }
}
