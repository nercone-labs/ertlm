# Test data

- `qwen3.6.jinja`, `qwen3.8.jinja`: the chat templates of the Hugging Face
  models Qwen/Qwen3.6-27B and Qwen/Qwen3.8-27B (`chat_template` of their
  `tokenizer_config.json`), unchanged. Copyright the Qwen team, Apache License
  2.0.
- `*.cases.json`: conversations and the prompts Hugging Face transformers
  renders for them with those templates, made by
  `tools/chat_template_reference.py`.
