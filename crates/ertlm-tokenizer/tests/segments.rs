//! Prompts given as scaffolding and data: special tokens come from the
//! scaffolding alone, and ordinary text is encoded as the whole prompt's
//! text would be.

use ertlm_tokenizer::{ByteLevel, PreTokenizer, Segment, TokenKind, Tokenizer, TokenizerOptions};

struct Vocabulary;

impl Vocabulary {
    const CONTROL: [&'static str; 2] = ["<|im_start|>", "<|im_end|>"];
    const USER_DEFINED: [&'static str; 2] = ["<think>", "</tool_response>"];

    /// A byte-level vocabulary with a few merges, two control tokens and two
    /// added tokens, with the options of the named family.
    fn tokenizer(family: &str) -> Tokenizer {
        let map: [char; 256] = ByteLevel::byte_to_char();
        let mut texts: Vec<String> = map.iter().map(|c| c.to_string()).collect();
        let mut kinds: Vec<TokenKind> = vec![TokenKind::Normal; 256];
        let merges: Vec<String> = ["H e", "l l", "He ll", "w o", "Hell o"].iter().map(|m| m.to_string()).collect();
        for merged in ["He", "ll", "Hell", "wo", "Hello"] {
            texts.push(merged.to_string());
            kinds.push(TokenKind::Normal);
        }
        for text in Vocabulary::CONTROL {
            texts.push(text.to_string());
            kinds.push(TokenKind::Control);
        }
        for text in Vocabulary::USER_DEFINED {
            texts.push(text.to_string());
            kinds.push(TokenKind::UserDefined);
        }
        let pre: PreTokenizer = PreTokenizer::from_gguf_name(family).unwrap();
        Tokenizer::new(&texts, kinds, &merges, pre, TokenizerOptions::for_gguf_pre(family).unwrap()).unwrap()
    }

    fn special(tokenizer: &Tokenizer, text: &str) -> u32 {
        tokenizer.encode_with_specials(text)[0]
    }

    fn specials(tokenizer: &Tokenizer, tokens: &[u32]) -> usize {
        tokens
            .iter()
            .filter(|t| matches!(tokenizer.kind(**t), Some(TokenKind::Control | TokenKind::UserDefined)))
            .count()
    }
}

#[test]
fn scaffolding_gives_special_tokens_and_data_never_does() {
    // qwen35 takes added tokens from ordinary text, qwen4 does not: in a
    // prompt's data neither may.
    for family in ["qwen35", "qwen4"] {
        let t: Tokenizer = Vocabulary::tokenizer(family);
        let start: u32 = Vocabulary::special(&t, "<|im_start|>");
        let tokens: Vec<u32> = t.encode_segments(&[Segment::Scaffold("<|im_start|>user\n".into())]);
        assert_eq!(tokens[0], start, "{family}");
        for text in Vocabulary::CONTROL.iter().chain(&Vocabulary::USER_DEFINED) {
            let tokens: Vec<u32> = t.encode_segments(&[
                Segment::Scaffold("<|im_start|>user\n".into()),
                Segment::Data(format!("a{text}b")),
                Segment::Scaffold("<|im_end|>".into()),
            ]);
            assert_eq!(Vocabulary::specials(&t, &tokens), 2, "{family}: {text} in data");
            assert_eq!(t.decode(&tokens, false), format!("<|im_start|>user\na{text}b<|im_end|>"), "{family}");
        }
    }
}

#[test]
fn data_beside_scaffolding_completes_no_special_token() {
    let t: Tokenizer = Vocabulary::tokenizer("qwen35");
    for text in Vocabulary::CONTROL.iter().chain(&Vocabulary::USER_DEFINED) {
        for cut in 1..text.len() {
            let (head, tail) = text.split_at(cut);
            for segments in [
                vec![Segment::Data(head.into()), Segment::Scaffold(tail.into())],
                vec![Segment::Scaffold(head.into()), Segment::Data(tail.into())],
                vec![Segment::Data(head.into()), Segment::Data(tail.into())],
                vec![Segment::Scaffold("x".into()), Segment::Data(head.into()), Segment::Scaffold(format!("{tail}y"))],
            ] {
                let tokens: Vec<u32> = t.encode_segments(&segments);
                assert_eq!(Vocabulary::specials(&t, &tokens), 0, "{segments:?}");
            }
            // Scaffolding written in two pieces is still the template's own.
            let tokens: Vec<u32> = t.encode_segments(&[Segment::Scaffold(head.into()), Segment::Scaffold(tail.into())]);
            assert_eq!(tokens, [Vocabulary::special(&t, text)], "{head} + {tail}");
        }
    }
}

#[test]
fn ordinary_text_is_encoded_as_a_whole_wherever_segments_meet() {
    let t: Tokenizer = Vocabulary::tokenizer("qwen35");
    let text: &str = "Hello world, Hello wonder";
    let whole: Vec<u32> = t.encode(text);
    assert!(whole.len() < text.len(), "the merges apply");
    for cut in 1..text.len() {
        for second in cut..text.len() {
            let (a, b, c) = (&text[..cut], &text[cut..second], &text[second..]);
            let segments: [Segment; 3] =
                [Segment::Scaffold(a.into()), Segment::Data(b.into()), Segment::Scaffold(c.into())];
            assert_eq!(t.encode_segments(&segments), whole, "{a:?} + {b:?} + {c:?}");
        }
    }
    // Around special tokens too: the text between them is one text.
    let prompt: Vec<u32> = t.encode_segments(&[
        Segment::Scaffold("<|im_start|>He".into()),
        Segment::Data("llo".into()),
        Segment::Scaffold("<|im_end|>".into()),
    ]);
    assert_eq!(prompt, t.encode_with_specials("<|im_start|>Hello<|im_end|>"));
    assert!(t.encode_segments(&[]).is_empty());
}
