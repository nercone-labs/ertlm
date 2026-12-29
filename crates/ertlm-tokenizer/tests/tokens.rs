//! End tokens, pieces, streams of token bytes and vocabulary files.

use ertlm_gguf::{GGUFArray, GGUFSplit, GGUFValue, GGUFWriter};
use ertlm_tokenizer::{
    ByteLevel, PreTokenizer, SplitPattern, StreamDecoder, TokenKind, Tokenizer, TokenizerError, TokenizerOptions,
};
use serde_json::{Value, json};

/// A GGUF vocabulary: the 256 bytes, then `extra` (text, GGUF token type).
fn gguf_tokenizer(name: &str, extra: &[(&str, i32)], eos: u32) -> Tokenizer {
    gguf_tokenizer_with(name, extra, eos, &[])
}

/// A byte-level tokenizer with the tokens `extra` (text, GGUF token type)
/// after its 256 bytes, and `merges` in their order of priority.
fn gguf_tokenizer_with(name: &str, extra: &[(&str, i32)], eos: u32, merges: &[&str]) -> Tokenizer {
    let mut w: GGUFWriter = gguf_vocabulary(extra, merges);
    w.set("tokenizer.ggml.eos_token_id", GGUFValue::U32(eos));
    read_tokenizer(name, &w).unwrap()
}

/// A file with the vocabulary of [`gguf_tokenizer_with`], without an end token.
fn gguf_vocabulary(extra: &[(&str, i32)], merges: &[&str]) -> GGUFWriter {
    let map: [char; 256] = ByteLevel::byte_to_char();
    let mut tokens: Vec<String> = map.iter().map(|c| c.to_string()).collect();
    let mut kinds: Vec<i32> = vec![1; 256];
    for (text, kind) in extra {
        tokens.push(text.to_string());
        kinds.push(*kind);
    }
    let mut w: GGUFWriter = GGUFWriter::new();
    w.set("general.architecture", GGUFValue::String("test".into()))
        .set("tokenizer.ggml.model", GGUFValue::String("gpt2".into()))
        .set("tokenizer.ggml.pre", GGUFValue::String("qwen35".into()))
        .set("tokenizer.ggml.tokens", GGUFValue::Array(GGUFArray::String(tokens)))
        .set("tokenizer.ggml.token_type", GGUFValue::Array(GGUFArray::I32(kinds)))
        .set(
            "tokenizer.ggml.merges",
            GGUFValue::Array(GGUFArray::String(merges.iter().map(|m| m.to_string()).collect())),
        );
    w
}

fn read_tokenizer(name: &str, w: &GGUFWriter) -> Result<Tokenizer, TokenizerError> {
    let path: std::path::PathBuf =
        std::env::temp_dir().join(format!("ertlm-tokens-{}-{name}.gguf", std::process::id()));
    w.write_to(&mut std::fs::File::create(&path).unwrap()).unwrap();
    let tokenizer: Result<Tokenizer, TokenizerError> = Tokenizer::from_gguf(&GGUFSplit::open(&path).unwrap());
    std::fs::remove_file(&path).unwrap();
    tokenizer
}

#[test]
fn a_model_ends_with_the_end_tokens_of_its_family() {
    // GGUF token types: 3 is control, 4 user-defined. The file names
    // `<|im_end|>`; a Qwen model also ends a text with `<|endoftext|>`.
    let t: Tokenizer =
        gguf_tokenizer("ends", &[("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("</s>", 4)], 258);
    assert!(t.is_end(258), "the end token the file names");
    assert!(t.is_end(256), "<|endoftext|>");
    assert!(!t.is_end(257), "<|im_start|> ends nothing");
    assert!(!t.is_end(259), "an added token that is not a control token ends nothing");
    assert!(!t.is_end(b'a' as u32));
    assert_eq!(t.control_token("<|im_end|>"), Some(258));
    assert_eq!(t.control_token("</s>"), None);
}

/// GGUF's specification: `token_type` lists a type (1 to 6) for each token,
/// the ids are indices of tokens, and `add_bos_token` is a bool. A file that
/// says something else there is damaged, and none of it can be guessed.
#[test]
fn tokenizer_metadata_that_makes_no_sense_is_refused() {
    let file = || gguf_vocabulary(&[("<|im_start|>", 3), ("<|im_end|>", 3)], &[]);
    let read = |name: &str, key: &str, value: GGUFValue| -> Result<Tokenizer, TokenizerError> {
        let mut w: GGUFWriter = file();
        w.set(key, value);
        read_tokenizer(name, &w)
    };
    let integers = |values: Vec<i32>| GGUFValue::Array(GGUFArray::I32(values));
    let kinds: &str = Tokenizer::KINDS_KEY;
    for (name, key, value) in [
        ("scalar-kinds", kinds, GGUFValue::U32(3)),
        ("text-kinds", kinds, GGUFValue::Array(GGUFArray::String(vec!["control".into(); 258]))),
        ("few-kinds", kinds, integers(vec![1; 257])),
        ("unknown-kind", kinds, integers([vec![1; 257], vec![7]].concat())),
        ("negative-kind", kinds, integers([vec![1; 257], vec![-1]].concat())),
        ("far-eos", "tokenizer.ggml.eos_token_id", GGUFValue::U32(258)),
        ("negative-eos", "tokenizer.ggml.eos_token_id", GGUFValue::I32(-1)),
        ("huge-eot", "tokenizer.ggml.eot_token_id", GGUFValue::U64(1 << 32)),
        ("text-eom", "tokenizer.ggml.eom_token_id", GGUFValue::String("<|im_end|>".into())),
        ("float-bos", "tokenizer.ggml.bos_token_id", GGUFValue::F32(1.0)),
        ("number-add-bos", "tokenizer.ggml.add_bos_token", GGUFValue::U32(1)),
        ("no-bos", "tokenizer.ggml.add_bos_token", GGUFValue::Bool(true)),
    ] {
        let refused: Option<TokenizerError> = read(name, key, value).err();
        assert!(matches!(refused, Some(TokenizerError::Invalid(_))), "{name}: {refused:?}");
    }
    // What does make sense: ids of every integer type, and no beginning
    // token where none is asked for.
    let t: Tokenizer = read("ids", "tokenizer.ggml.eos_token_id", GGUFValue::I64(257)).unwrap();
    assert_eq!((t.eos, t.bos), (Some(257), None));
    let mut w: GGUFWriter = file();
    w.set("tokenizer.ggml.add_bos_token", GGUFValue::Bool(true)).set("tokenizer.ggml.bos_token_id", GGUFValue::U8(9));
    let t: Tokenizer = read_tokenizer("bos", &w).unwrap();
    assert!(t.bos == Some(9) && t.options().add_bos);
}

/// Without the kinds of its tokens a file does not say which are control
/// tokens: a template could not write any.
#[test]
fn a_chat_template_needs_the_kinds_of_tokens() {
    let tokens: Vec<String> = ByteLevel::byte_to_char().iter().map(|c| c.to_string()).collect();
    let mut w: GGUFWriter = GGUFWriter::new();
    w.set("tokenizer.ggml.model", GGUFValue::String("gpt2".into()))
        .set("tokenizer.ggml.pre", GGUFValue::String("qwen35".into()))
        .set("tokenizer.ggml.tokens", GGUFValue::Array(GGUFArray::String(tokens)))
        .set("tokenizer.ggml.merges", GGUFValue::Array(GGUFArray::String(Vec::new())));
    assert!(read_tokenizer("no-kinds", &w).is_ok(), "raw text needs none");
    w.set("tokenizer.chat_template", GGUFValue::String("{{ messages }}".into()));
    let refused: TokenizerError = read_tokenizer("no-kinds-chat", &w).err().expect("a template without kinds");
    assert!(refused.to_string().contains(Tokenizer::KINDS_KEY), "{refused}");
}

#[test]
fn a_stream_of_token_bytes_decodes_like_the_whole() {
    // Characters split across tokens, invalid bytes, and a cut-off end.
    let bytes: Vec<u8> =
        ["aé東京🎌".as_bytes(), &[0xFF, 0xFE, b'z', 0xC3], "ok".as_bytes(), &[0xE6, 0x9D], &[0xB1], &[0xF0, 0x9F]]
            .concat();
    let whole: String = String::from_utf8_lossy(&bytes).into_owned();
    for size in 1..=bytes.len() {
        let mut decoder: StreamDecoder = StreamDecoder::new();
        let mut text: String = String::new();
        for piece in bytes.chunks(size) {
            text.push_str(&decoder.push(piece));
        }
        text.push_str(&decoder.finish());
        assert_eq!(text, whole, "pieces of {size}");
    }
    // A long run of invalid bytes in one token: one replacement each.
    let mut decoder: StreamDecoder = StreamDecoder::new();
    let run: Vec<u8> = vec![0x80; 200_000];
    assert_eq!(decoder.push(&run).chars().filter(|c| *c == char::REPLACEMENT_CHARACTER).count(), 200_000);
}

#[test]
fn an_empty_piece_has_no_tokens() {
    let t: Tokenizer = gguf_tokenizer("empty", &[("<|im_end|>", 3)], 256);
    let mut out: Vec<u32> = Vec::new();
    t.encode_piece(&[], &mut out);
    assert!(out.is_empty());
    assert!(t.encode("").is_empty());
}

#[test]
fn qwen2_words_have_no_combining_marks() {
    // Qwen2's pattern takes letters, with one other character before them;
    // Qwen3.5's takes letters and marks. Devanagari has both.
    let pieces = |name: &str| -> Vec<String> {
        PreTokenizer::from_gguf_name(name).unwrap().split("हिन्दी").into_iter().map(str::to_string).collect()
    };
    assert_eq!(pieces("qwen2"), ["ह", "िन", "्द", "ी"]);
    assert_eq!(pieces("qwen35"), ["हिन्दी"]);
    assert_eq!(pieces("qwen2").concat(), "हिन्दी");
}

#[test]
fn a_long_stretch_that_matches_nothing_is_still_split_after_it() {
    // Zero-width spaces match none of DeepSeek's alternatives: the words
    // after them must still be found.
    let text: String = format!("{} hello world", "\u{200B}".repeat(300_000));
    let pieces: Vec<&str> = PreTokenizer::from_gguf_name("deepseek-v3").unwrap().split(&text);
    assert_eq!(pieces.concat(), text);
    assert_eq!(&pieces[pieces.len() - 2..], [" hello", " world"]);
}

#[test]
fn a_run_of_white_space_of_any_length_is_split_as_the_pattern_says() {
    // `\s+(?!\S)|\s+`: a run is a piece without its last character where
    // text follows, and that character starts the next piece. A run of
    // millions of characters as one of three (an engine that steps back
    // through the run keeps a note per character, and gave up here: the
    // rest of the text was then one piece).
    // (Pieces are compared without printing them: they are megabytes.)
    let lengths = |pieces: &[&str]| -> Vec<usize> { pieces.iter().map(|p| p.len()).collect() };
    for name in ["qwen2", "qwen35", "qwen4", "deepseek-v3", "joyai-llm", "tekken", "pixtral", "tekken-num3"] {
        let pre: PreTokenizer = PreTokenizer::from_gguf_name(name).unwrap();
        for length in [1, 2, 3, 999_998, 999_999, 1_000_000, 1_000_001, 3_000_000] {
            let run: String = " ".repeat(length);
            let text: String = format!("go{run}Hello world, again.\nnext line{run}");
            let pieces: Vec<&str> = pre.split(&text);
            let mut expected: Vec<&str> = vec!["go"];
            if length > 1 {
                expected.push(&run[1..]);
            }
            expected.extend([" Hello", " world", ",", " again", ".\n", "next", " line", run.as_str()]);
            assert!(pieces == expected, "{name}, a run of {length}: pieces of {:?}", lengths(&pieces));
        }
        // Other white space, and a run before what no word starts with: a
        // digit. (DeepSeek's first pattern takes numbers out, so there the
        // run ends the piece it is split in and stays whole.)
        let run: String = "\t\u{3000} ".repeat(400_000);
        let text: String = format!("a{run}1");
        let pieces: Vec<&str> = pre.split(&text);
        let expected: Vec<&str> = if matches!(name, "deepseek-v3" | "joyai-llm") {
            vec!["a", run.as_str(), "1"]
        } else {
            vec!["a", &run[..run.len() - 1], " ", "1"]
        };
        assert!(pieces == expected, "{name}, before a digit: pieces of {:?}", lengths(&pieces));
        // A line break inside a run ends a piece of its own.
        let text: String = format!("a{run}\n{run}b");
        let pieces: Vec<&str> = pre.split(&text);
        let before: String = format!("{run}\n");
        let expected: [&str; 4] = ["a", before.as_str(), &run[..run.len() - 1], " b"];
        assert!(pieces == expected, "{name}, around a line break: pieces of {:?}", lengths(&pieces));
    }
}

#[test]
fn the_split_is_what_the_patterns_give_an_engine_that_looks_ahead() {
    // The same patterns with the look-ahead written another way (`(?!\S)`
    // holds where white space or the end follows), which is given to the
    // regex engine as it is: the pieces are the same for any text.
    let alphabet: [&str; 26] = [
        " ", " ", " ", "\t", "\n", "\r", "a", "b", "B", "é", "1", "2", "٣", ".", ",", "'", "s", "t", "\u{200B}",
        "\u{301}", "漢", "ひ", "\u{3000}", "\u{A0}", "-", "/",
    ];
    let mut seed: u64 = 3;
    let mut random = move |n: usize| -> usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    let texts: Vec<String> = (0..20_000)
        .map(|_| {
            let length: usize = random(40);
            (0..length).map(|_| alphabet[random(alphabet.len())]).collect::<String>()
        })
        .collect();
    for (name, patterns) in [
        ("qwen2", PreTokenizer::QWEN2),
        ("qwen35", PreTokenizer::QWEN35),
        ("deepseek", PreTokenizer::DEEPSEEK),
        ("tekken", PreTokenizer::TEKKEN),
        ("tekken-num3", PreTokenizer::TEKKEN_NUM3),
    ] {
        let looking: Vec<String> = patterns.iter().map(|p| p.replace(r"\s+(?!\S)", r"\s+(?=\s|\z)")).collect();
        assert!(patterns.iter().zip(&looking).any(|(a, b)| a != b), "{name} has no such look-ahead");
        let looking: Vec<&str> = looking.iter().map(String::as_str).collect();
        let (pre, reference) = (PreTokenizer::new(name, patterns).unwrap(), PreTokenizer::new(name, &looking).unwrap());
        for text in &texts {
            assert_eq!(pre.split(text), reference.split(text), "{name}: {text:?}");
        }
    }
}

#[test]
fn a_piece_of_any_length_is_merged_in_bounded_parts() {
    // Letters without a space are one piece to the patterns, however many.
    // Merged in parts of at most MAX_PIECE bytes: each part as a piece of
    // its own, nothing lost, no character cut.
    let t: Tokenizer =
        gguf_tokenizer_with("long", &[("aa", 1), ("aaaa", 1), ("<|im_end|>", 3)], 258, &["a a", "aa aa"]);
    let (a, aa, aaaa): (u32, u32, u32) = (b'a' as u32, 256, 257);
    assert_eq!(t.encode("aaaaaaa"), [aaaa, aa, a]);
    let parts: usize = 3;
    let text: String = "a".repeat(parts * Tokenizer::MAX_PIECE + 7);
    let tokens: Vec<u32> = t.encode(&text);
    assert_eq!(tokens.len(), parts * Tokenizer::MAX_PIECE / 4 + 3);
    assert!(tokens[..tokens.len() - 3].iter().all(|id| *id == aaaa));
    assert_eq!(tokens[tokens.len() - 3..], [aaaa, aa, a]);
    assert!(t.decode(&tokens, false) == text);
    // Characters of several bytes across the places where a piece is cut.
    for lead in 0..4 {
        let text: String = format!("{}{}", "a".repeat(lead), "é漢".repeat(2 * Tokenizer::MAX_PIECE / 5 + 9));
        let tokens: Vec<u32> = t.encode(&text);
        assert!(t.decode(&tokens, false) == text, "{lead} letters first");
    }
}

#[test]
fn white_space_is_what_the_patterns_call_white_space() {
    // The runs of a pattern's tail are found by the characters' own
    // property: the same characters as the regex engine's `\s`, which the
    // rest of a pattern is written with.
    let space: SplitPattern = SplitPattern::new(r"\s").unwrap();
    let mut buffer: [u8; 4] = [0; 4];
    for c in (0..=char::MAX as u32).filter_map(char::from_u32) {
        let text: &str = c.encode_utf8(&mut buffer);
        assert_eq!(space.matches(text).next().is_some(), c.is_whitespace(), "U+{:04X}", c as u32);
        assert_eq!(SplitPattern::space_run(text, 0).is_some(), c.is_whitespace(), "U+{:04X}", c as u32);
    }
    assert_eq!(SplitPattern::space_run("ab \t\u{3000}c d", 0), Some((2, 7)));
    assert_eq!(SplitPattern::space_run("ab \t\u{3000}c d", 3), Some((3, 7)));
    assert_eq!(SplitPattern::space_run("ab \t\u{3000}c d", 7), Some((8, 9)));
    assert_eq!(SplitPattern::space_run("ab \t\u{3000}c d", 9), None);
    assert_eq!(SplitPattern::space_run("ab  ", 1), Some((2, 4)));
}

#[test]
fn the_matches_of_a_pattern_are_in_order_and_none_is_empty() {
    // A pattern that matches nothing at all in places, and the empty
    // string everywhere else.
    let pattern: SplitPattern = SplitPattern::new(r"b*").unwrap();
    assert_eq!(pattern.matches("abbacb").collect::<Vec<_>>(), [1..3, 5..6]);
    assert_eq!(pattern.matches("").count(), 0);
    assert_eq!(pattern.matches("aaa").count(), 0);
    // With the tail: runs of white space between the other matches, cut
    // before their last character where text follows.
    let pattern: SplitPattern = SplitPattern::new(r"x+|\s+(?!\S)|\s+").unwrap();
    assert_eq!(pattern.matches("xx   y z  ").collect::<Vec<_>>(), [0..2, 2..4, 4..5, 6..7, 8..10]);
    // An alternative before the tail wins where both begin.
    let pattern: SplitPattern = SplitPattern::new(r" x| \s|\s+(?!\S)|\s+").unwrap();
    assert_eq!(pattern.matches("   x  ").collect::<Vec<_>>(), [0..2, 2..4, 4..6]);
}

#[test]
fn a_vocabulary_file_cannot_size_itself_by_an_id() {
    let json = |id: u64| -> String {
        let vocab: String = (0..256)
            .map(|b| format!("{:?}: {b}", ByteLevel::byte_to_char()[b].to_string()))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            r#"{{"model": {{"type": "BPE", "vocab": {{{vocab}}}, "merges": []}},
                "added_tokens": [{{"id": {id}, "content": "<x>", "special": true}}],
                "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
                    {{"type": "Split", "pattern": {{"Regex": "\\s+"}}, "behavior": "Isolated", "invert": false}},
                    {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}}]}}}}"#
        )
    };
    for id in [u64::MAX, 1 << 40, 3_000_000] {
        assert!(Tokenizer::from_tokenizer_json(&json(id)).is_err(), "id {id}");
    }
    // The same file with the next id, and with a gap, loads.
    for id in [256, 300] {
        let t: Tokenizer = Tokenizer::from_tokenizer_json(&json(id)).unwrap_or_else(|e| panic!("id {id}: {e}"));
        assert_eq!(t.kind(id as u32), Some(TokenKind::Control));
        assert_eq!(t.vocabulary_size(), id as usize + 1);
    }
    let _ = TokenizerOptions::for_gguf_pre("qwen35");
}

/// What `tokenizers` does with an option, this crate does or refuses: read
/// without it, the file would give other tokens.
#[test]
fn a_vocabulary_file_with_options_of_another_kind_is_refused() {
    let vocab: serde_json::Map<String, Value> =
        ByteLevel::byte_to_char().iter().enumerate().map(|(b, c)| (c.to_string(), b.into())).collect();
    let file = json!({
        "truncation": null, "padding": null, "normalizer": {"type": "NFC"}, "post_processor": null,
        "model": {"type": "BPE", "dropout": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "vocab": vocab, "merges": []},
        "added_tokens": [{"id": 256, "content": "<x>", "special": true, "single_word": false, "lstrip": false,
                          "rstrip": false, "normalized": false}],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    });
    let read = |file: &Value| Tokenizer::from_tokenizer_json(&file.to_string());
    assert_eq!(read(&file).unwrap().encode_with_specials("a<x>"), [97, 256]);
    for (at, value) in [
        ("/truncation", json!({"max_length": 8, "strategy": "LongestFirst", "stride": 0, "direction": "Right"})),
        ("/padding", json!({"strategy": {"Fixed": 8}, "direction": "Right", "pad_id": 0})),
        ("/model/dropout", json!(0.1)),
        ("/model/continuing_subword_prefix", json!("##")),
        ("/model/end_of_word_suffix", json!("</w>")),
        ("/added_tokens/0/lstrip", json!(true)),
        ("/added_tokens/0/rstrip", json!(true)),
        ("/added_tokens/0/single_word", json!(true)),
        ("/added_tokens/0/normalized", json!(true)),
        ("/pre_tokenizer/add_prefix_space", json!(true)),
        ("/pre_tokenizer/use_regex", json!(true)),
    ] {
        let mut changed: Value = file.clone();
        *changed.pointer_mut(at).unwrap() = value;
        assert!(matches!(read(&changed), Err(TokenizerError::Unsupported(_))), "{at}");
    }
    // Where nothing normalizes the text, both ways to look are one.
    let mut plain: Value = file.clone();
    plain["normalizer"] = Value::Null;
    plain["added_tokens"][0]["normalized"] = json!(true);
    assert_eq!(read(&plain).unwrap().encode_with_specials("a<x>"), [97, 256]);
}
