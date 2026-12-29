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
    /// The key of the kinds of tokens. A file without it does not say which
    /// tokens are control tokens, so no prompt with any can be made.
    pub const KINDS_KEY: &'static str = "tokenizer.ggml.token_type";

    /// The tokenizer a GGUF model carries (`tokenizer.ggml.*`).
    ///
    /// A value that is there but makes no sense is an error: what it was to
    /// say (which tokens are special, which one ends an answer) would
    /// otherwise be missing from every prompt and answer without a word.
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
        let invalid = |key: &str, why: &str| TokenizerError::Invalid(format!("{key} {why}"));
        let kinds: Vec<TokenKind> = match model.get(Tokenizer::KINDS_KEY) {
            Some(value) => value
                .as_array()
                .and_then(GGUFArray::to_i64s)
                .and_then(|kinds| kinds.into_iter().map(TokenKind::from_gguf).collect())
                .ok_or_else(|| invalid(Tokenizer::KINDS_KEY, "is not a list of token types"))?,
            // Its template writes control tokens that would be plain text.
            None if model.get("tokenizer.chat_template").is_some() => {
                return Err(invalid(Tokenizer::KINDS_KEY, "is missing, and the chat template needs it"));
            }
            None => vec![TokenKind::Normal; tokens.len()],
        };
        let merges: &[String] = array("tokenizer.ggml.merges")?
            .as_strings()
            .ok_or_else(|| TokenizerError::Invalid("tokenizer.ggml.merges is not strings".into()))?;
        let mut options: TokenizerOptions = TokenizerOptions::for_gguf_pre(pre_name)?;
        if let Some(add) = model.get("tokenizer.ggml.add_bos_token") {
            options.add_bos =
                add.as_bool().ok_or_else(|| invalid("tokenizer.ggml.add_bos_token", "is not true or false"))?;
        }
        let pre: PreTokenizer = PreTokenizer::from_gguf_name(pre_name)?;
        let mut tokenizer: Tokenizer = Tokenizer::new(tokens, kinds, merges, pre, options)?;
        let size: usize = tokenizer.vocabulary_size();
        let id = |key: &str| -> Result<Option<u32>, TokenizerError> {
            let Some(value) = model.get(key) else { return Ok(None) };
            let id: Option<u32> = value.as_u64().and_then(|v: u64| u32::try_from(v).ok());
            id.filter(|id: &u32| (*id as usize) < size)
                .map(Some)
                .ok_or_else(|| invalid(key, &format!("= {value} is not one of the {size} tokens")))
        };
        tokenizer.bos = id("tokenizer.ggml.bos_token_id")?;
        tokenizer.eos = id("tokenizer.ggml.eos_token_id")?;
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            tokenizer.end_tokens.extend(id(key)?);
        }
        if tokenizer.options().add_bos && tokenizer.bos.is_none() {
            return Err(invalid("tokenizer.ggml.bos_token_id", "is missing, and prompts are to begin with it"));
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
