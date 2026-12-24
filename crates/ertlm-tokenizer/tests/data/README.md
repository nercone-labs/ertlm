# Test data

`<model>.json`: texts and the token ids Hugging Face tokenizers gives them with
that model's `tokenizer.json`, made by `tools/tokenizer_reference.py`. The
tokenizers themselves are not stored here; `tests/reference.rs` reads them from
the directory in `ERTLM_TOKENIZER_DIR` (as `<model>.tokenizer.json`) and skips
without it.
