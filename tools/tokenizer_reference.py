#!/usr/bin/env python3
"""Write the token ids Hugging Face `tokenizers` gives for a fixed corpus.

    python3 tools/tokenizer_reference.py NAME path/to/tokenizer.json \
        > crates/ertlm-tokenizer/tests/data/NAME.json

The corpus covers what tokenizers get wrong: contractions in any case,
digits, CJK and kana runs, combining marks, emoji, every kind of whitespace,
code, long punctuation runs, special-token text inside ordinary text, and
text that only NFC normalisation changes.
"""

import json
import sys
from typing import Dict, List

from tokenizers import Tokenizer

CORPUS: List[str] = [
    "Hello, world!",
    "I'M here, you'RE there, they'll've DON'T",
    "1234567890 3.14159 1,000,000 x2y3",
    "日本語のテキストです。漢字とひらがなとカタカナ。",
    "中文文本，包括标点符号！",
    "한국어 텍스트도 있습니다",
    "e\u0301 cafe\u0301 Å Å ﬁ",
    "emoji 👩‍💻🚀 and ZWJ 👨‍👩‍👧",
    "tabs\tand  double  spaces   and\n\nnewlines\r\n\r\nend   ",
    "    leading spaces\n\t\t  mixed\u3000ideographic\u00a0nbsp",
    "def f(x):\n    return {'a': [1, 2, 3]}  # comment\n",
    "<|im_start|>user\nnot a real token<|im_end|> <think>maybe</think>",
    "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!=====------>>>>",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "https://example.com/path?query=1&b=2#frag",
    "Ünïcödé façade naïve résumé Œuvre ß ẞ",
    "Ελληνικά Русский текст العربية עברית हिन्दी ไทย",
    "",
    " ",
    "\n",
    "a\u0000b\u0007c",
]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: tokenizer_reference.py NAME tokenizer.json")
    # tokenizers 1.0 encodes through a compiled tokenizer. Its default
    # recognises every added token in the text, as ErtLM's
    # `encode_with_specials` does.
    tokenizer = Tokenizer.from_file(sys.argv[2]).compile()
    cases: List[Dict[str, object]] = []
    for text in CORPUS:
        ids: List[int] = list(tokenizer.encode(text, add_special_tokens=False).ids)
        cases.append({"text": text, "ids": ids})
    json.dump({"name": sys.argv[1], "cases": cases}, sys.stdout, ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
