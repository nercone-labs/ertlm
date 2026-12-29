//! Qwen output parsing, whole and streamed in pieces of every size.

use ertlm_chat::{ChatEvent, MistralParser, OutputParser, QwenParser, Tool};
use serde_json::{Value, json};

struct Run;

impl Run {
    fn tools() -> Vec<Tool> {
        vec![Tool {
            name: "get_weather".into(),
            description: None,
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}),
        }]
    }

    /// Merge adjacent events of the same kind, so chunking cannot matter.
    fn normalize(events: Vec<ChatEvent>) -> Vec<ChatEvent> {
        let mut out: Vec<ChatEvent> = Vec::new();
        for e in events {
            match (out.last_mut(), e) {
                (Some(ChatEvent::Reasoning(a)), ChatEvent::Reasoning(b)) => a.push_str(&b),
                (Some(ChatEvent::Content(a)), ChatEvent::Content(b)) => a.push_str(&b),
                (_, e) => out.push(e),
            }
        }
        out
    }

    fn whole(text: &str, in_reasoning: bool) -> Vec<ChatEvent> {
        let mut p: QwenParser = QwenParser::new(in_reasoning, Run::tools(), "call_");
        let mut events: Vec<ChatEvent> = p.push(text);
        events.extend(p.finish());
        Run::normalize(events)
    }

    /// Feed `text` in pieces of `size` characters.
    fn chunked(text: &str, size: usize, in_reasoning: bool) -> Vec<ChatEvent> {
        Run::pieces(QwenParser::new(in_reasoning, Run::tools(), "call_"), text, size)
    }

    fn mistral(text: &str, size: usize, in_reasoning: bool) -> Vec<ChatEvent> {
        Run::pieces(MistralParser::new(in_reasoning, "call_"), text, size)
    }

    fn pieces(mut p: impl OutputParser, text: &str, size: usize) -> Vec<ChatEvent> {
        let chars: Vec<char> = text.chars().collect();
        let mut events: Vec<ChatEvent> = Vec::new();
        for piece in chars.chunks(size) {
            events.extend(p.push(&piece.iter().collect::<String>()));
        }
        events.extend(p.finish());
        Run::normalize(events)
    }
}

const OUTPUT: &str = "Let me think.\nStill thinking.\n</think>\n\nI will check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

#[test]
fn reasoning_content_and_tool_call() {
    let events: Vec<ChatEvent> = Run::whole(OUTPUT, true);
    let mut arguments = serde_json::Map::new();
    arguments.insert("city".into(), Value::String("東京".into()));
    arguments.insert("days".into(), json!(3));
    assert_eq!(
        events,
        vec![
            ChatEvent::Reasoning("Let me think.\nStill thinking.".into()),
            ChatEvent::Content("I will check.".into()),
            ChatEvent::ToolCall(ertlm_chat::ToolCall { id: "call_0".into(), name: "get_weather".into(), arguments }),
        ]
    );
}

#[test]
fn streaming_in_any_pieces_gives_the_same_result() {
    let whole: Vec<ChatEvent> = Run::whole(OUTPUT, true);
    for size in 1..=24 {
        assert_eq!(Run::chunked(OUTPUT, size, true), whole, "pieces of {size}");
    }
}

#[test]
fn no_partial_tag_is_ever_emitted() {
    let mut p: QwenParser = QwenParser::new(true, Run::tools(), "c");
    for c in OUTPUT.chars() {
        for e in p.push(&c.to_string()) {
            if let ChatEvent::Reasoning(t) | ChatEvent::Content(t) = e {
                assert!(!t.contains('<'), "tag text leaked: {t:?}");
            }
        }
    }
}

#[test]
fn thinking_off_and_plain_content() {
    assert_eq!(Run::whole("\n\nHello <b>world</b>", false), vec![ChatEvent::Content("Hello <b>world</b>".into())]);
    // A model that opens reasoning on its own.
    assert_eq!(
        Run::whole("<think>\nhmm\n</think>\n\nok", false),
        vec![ChatEvent::Reasoning("hmm".into()), ChatEvent::Content("ok".into())]
    );
}

#[test]
fn malformed_and_cut_off_calls() {
    // Not a function: passed through as content.
    let events: Vec<ChatEvent> = Run::whole("<tool_call>oops</tool_call>", false);
    assert_eq!(events, vec![ChatEvent::Content("<tool_call>oops</tool_call>".into())]);
    // Output that ends in the middle of a call (a length limit) holds no
    // call: whoever is given one runs it, and half a call is another call.
    // It is the text it is, wherever it was cut: in a value, after a
    // parameter (another may have been to come), in a tag.
    let call: &str = "<tool_call>\n<function=run>\n<parameter=command>\nrm -rf /tmp/build/cache\n</parameter>\n\
                      <parameter=dry_run>\ntrue\n</parameter>\n</function>\n</tool_call>";
    let whole: Vec<ChatEvent> = Run::whole(call, false);
    assert!(matches!(&whole[..], [ChatEvent::ToolCall(c)] if c.arguments["command"] == "rm -rf /tmp/build/cache"));
    let complete: usize = call.find("</function>").unwrap() + "</function>".len();
    for end in 1..call.len() {
        if !call.is_char_boundary(end) {
            continue;
        }
        let events: Vec<ChatEvent> = Run::whole(&call[..end], false);
        if end >= complete {
            // (Whole but for its last tag: nothing more could belong to it.)
            assert_eq!(events, whole, "cut at {end}");
        } else {
            assert_eq!(events, vec![ChatEvent::Content(call[..end].to_string())], "cut at {end}");
        }
        for size in [1, 7] {
            assert_eq!(Run::chunked(&call[..end], size, false), events, "cut at {end}, pieces of {size}");
        }
    }
    // The JSON form likewise: an object that is whole is the call.
    let call: &str = "<tool_call>\n{\"name\": \"run\", \"arguments\": {\"command\": \"rm -rf /tmp/x\"}}\n</tool_call>";
    let complete: usize = call.rfind('}').unwrap() + 1;
    for end in 1..call.len() {
        let events: Vec<ChatEvent> = Run::whole(&call[..end], false);
        if end >= complete {
            assert!(matches!(&events[..], [ChatEvent::ToolCall(c)] if c.arguments["command"] == "rm -rf /tmp/x"));
        } else {
            assert_eq!(events, vec![ChatEvent::Content(call[..end].to_string())], "cut at {end}");
        }
    }
    // Reasoning cut off: reasoning only.
    assert_eq!(Run::whole("half a thought", true), vec![ChatEvent::Reasoning("half a thought".into())]);
}

#[test]
fn argument_types_follow_the_schema() {
    let events = Run::whole(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n<parameter=days>\nnot a number\n</parameter>\n</function>\n</tool_call>",
        false,
    );
    let ChatEvent::ToolCall(call) = &events[0] else { panic!("{events:?}") };
    assert_eq!(call.arguments["city"], json!("123"), "declared string stays a string");
    assert_eq!(call.arguments["days"], json!("not a number"), "unparseable value stays text");
}

#[test]
fn mistral_reasoning_and_tool_calls_stream_at_arbitrary_boundaries() {
    let output: &str = r#"[THINK]確認[/THINK]Searching[TOOL_CALLS]get_weather[ARGS]{"city":"東京","text":"}\"[TOOL_CALLS]"}[TOOL_CALLS]test[ARGS]{"list":[3,{"a":true}]}!"#;
    let characters: Vec<char> = output.chars().collect();
    let expected: Vec<ChatEvent> = vec![
        ChatEvent::Reasoning("確認".into()),
        ChatEvent::Content("Searching".into()),
        ChatEvent::ToolCall(ertlm_chat::ToolCall {
            id: "call_0".into(),
            name: "get_weather".into(),
            arguments: json!({"city": "東京", "text": "}\"[TOOL_CALLS]"}).as_object().unwrap().clone(),
        }),
        ChatEvent::ToolCall(ertlm_chat::ToolCall {
            id: "call_1".into(),
            name: "test".into(),
            arguments: json!({"list": [3, {"a": true}]}).as_object().unwrap().clone(),
        }),
        ChatEvent::Content("!".into()),
    ];
    for size in 1..=32 {
        let mut parser: MistralParser = MistralParser::new(false, "call_");
        let mut events: Vec<ChatEvent> = Vec::new();
        for chunk in characters.chunks(size) {
            events.extend(parser.push(&chunk.iter().collect::<String>()));
            events.extend(parser.push(""));
        }
        events.extend(parser.finish());
        assert_eq!(Run::normalize(events), expected, "chunk size {size}");
    }
    let mut parser: MistralParser = MistralParser::new(false, "call_");
    let mut events: Vec<ChatEvent> = parser.push("[TOOL_CALLS]foo[ARGS]{\"truncated\":");
    events.extend(parser.finish());
    assert_eq!(Run::normalize(events), [ChatEvent::Content("[TOOL_CALLS]foo[ARGS]{\"truncated\":".into())]);
}

#[test]
fn the_start_of_reasoning_is_read_the_same_however_it_arrives() {
    // A repeated opening tag carries no text, at the start only; the
    // newlines after a tag are not reasoning; a tag later in the reasoning
    // is text.
    let cases: [(&str, bool, Vec<ChatEvent>); 6] = [
        ("<think>abc</think>x", true, vec![ChatEvent::Reasoning("abc".into()), ChatEvent::Content("x".into())]),
        (
            "abc<think>def</think>x",
            true,
            vec![ChatEvent::Reasoning("abc<think>def".into()), ChatEvent::Content("x".into())],
        ),
        (
            "<think>\n\nhmm\n</think>\n\nok",
            false,
            vec![ChatEvent::Reasoning("hmm".into()), ChatEvent::Content("ok".into())],
        ),
        (
            "<think>\nhmm\n</think>\n\nok",
            true,
            vec![ChatEvent::Reasoning("hmm".into()), ChatEvent::Content("ok".into())],
        ),
        ("<thin air</think>y", true, vec![ChatEvent::Reasoning("<thin air".into()), ChatEvent::Content("y".into())]),
        ("\nkept</think>y", true, vec![ChatEvent::Reasoning("\nkept".into()), ChatEvent::Content("y".into())]),
    ];
    for (text, in_reasoning, expected) in cases {
        assert_eq!(Run::whole(text, in_reasoning), expected, "{text:?} whole");
        for size in 1..=text.chars().count() {
            assert_eq!(Run::chunked(text, size, in_reasoning), expected, "{text:?} in pieces of {size}");
        }
    }
}

#[test]
fn a_long_tool_call_in_small_pieces_is_one_call() {
    // Its end is looked for in each new piece, across the pieces' seams.
    let value: String = "多 words </tool_cal and <tool_call> again ".repeat(400);
    let text: String = format!(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n{value}\n</parameter>\n</function>\n</tool_call>after"
    );
    for size in [1, 2, 3, 7, 11, 12, 13, 64] {
        let events: Vec<ChatEvent> = Run::chunked(&text, size, false);
        assert_eq!(events.len(), 2, "pieces of {size}");
        let ChatEvent::ToolCall(call) = &events[0] else { panic!("pieces of {size}: {:?}", events[0]) };
        assert_eq!(call.arguments["city"], Value::String(value.clone()));
        assert_eq!(events[1], ChatEvent::Content("after".into()));
    }
}

#[test]
fn a_mistral_tool_name_has_one_limit_however_it_arrives() {
    let run = |text: &str, size: usize| Run::mistral(text, size, false);
    for padding in [0, 200, 255, 256, 300] {
        let text: String = format!("[TOOL_CALLS]{}f[ARGS]{{\"a\": 1}}", " ".repeat(padding));
        let whole: Vec<ChatEvent> = run(&text, text.len());
        // 256 bytes may stand before the arguments: here the padding, and
        // the one byte of the name.
        let is_call: bool = matches!(whole.as_slice(), [ChatEvent::ToolCall(call)] if call.name == "f");
        assert_eq!(is_call, padding < 256, "padding {padding}: {whole:?}");
        for size in [1, 2, 5, 100] {
            assert_eq!(run(&text, size), whole, "padding {padding} in pieces of {size}");
        }
    }
}

#[test]
fn a_call_written_as_json_is_a_call() {
    // Qwen 2.5 and Qwen 3 write a call as a JSON object in the same tags.
    let events: Vec<ChatEvent> = Run::whole(
        "I will check.\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"東京\", \"days\": 3, \"units\": {\"t\": [\"C\"]}}}\n</tool_call>\n<tool_call>\n{\"name\": \"now\"}\n</tool_call>",
        false,
    );
    let first: Value = json!({"city": "東京", "days": 3, "units": {"t": ["C"]}});
    assert_eq!(
        events,
        vec![
            ChatEvent::Content("I will check.".into()),
            ChatEvent::ToolCall(ertlm_chat::ToolCall {
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments: first.as_object().unwrap().clone(),
            }),
            ChatEvent::ToolCall(ertlm_chat::ToolCall {
                id: "call_1".into(),
                name: "now".into(),
                arguments: serde_json::Map::new(),
            }),
        ]
    );
    for size in 1..=24 {
        let text: &str =
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"a</b>\\\"c\"}}</tool_call> done";
        let events: Vec<ChatEvent> = Run::chunked(text, size, false);
        assert_eq!(events.len(), 2, "pieces of {size}: {events:?}");
        assert!(
            matches!(&events[0], ChatEvent::ToolCall(c) if c.name == "get_weather" && c.arguments["city"] == "a</b>\"c")
        );
        // (After a call, as after reasoning, newlines are dropped; a space is text.)
        assert_eq!(events[1], ChatEvent::Content(" done".into()));
    }
    // What is not such an object stays the text it is.
    for body in [
        "{\"name\": \"get_weather\", \"arguments\": [1]}",
        "{\"name\": \"get_weather\", \"arguments\": \"{}\"}",
        "{\"name\": 5, \"arguments\": {}}",
        "{\"name\": \"  \", \"arguments\": {}}",
        "{\"arguments\": {}}",
        "{\"name\": \"get_weather\", \"arguments\": {}",
        "[{\"name\": \"get_weather\", \"arguments\": {}}]",
    ] {
        let text: String = format!("<tool_call>{body}</tool_call>");
        assert_eq!(Run::whole(&text, false), vec![ChatEvent::Content(text.clone())], "{body}");
    }
    assert_eq!(
        QwenParser::json_call("{\"name\": \" f \", \"arguments\": {\"a\": null}, \"id\": 7}"),
        Some(("f".to_string(), json!({"a": null}).as_object().unwrap().clone()))
    );
}

#[test]
fn text_arrives_in_any_pieces_to_the_same_events() {
    // Texts made of what the syntax is written with, whole and cut short,
    // among white space: read whole and in pieces of several sizes.
    let parts: [&str; 25] = [
        "a",
        "é",
        " ",
        " ",
        "\n",
        "\n",
        "\t",
        "<",
        ">",
        "<think>",
        "</think>",
        "</thi",
        "<tool_call>",
        "</tool_call>",
        "<tool",
        "<function=get_weather>",
        "<parameter=city>",
        "</parameter>",
        "</function>",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"x\"}}",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"",
        "\"}}",
        "\\",
        "\n\n\n\n",
        "    ",
    ];
    let mistral_parts: [&str; 20] = [
        "a",
        "é",
        " ",
        "\n",
        "[",
        "]",
        "[THINK]",
        "[/THINK]",
        "[/THI",
        "[TOOL_CALLS]",
        "[TOOL_CALLS]f",
        "[TOOL",
        "[ARGS]",
        "[ARGS]{",
        "{\"a\": [1]}",
        "}",
        "{",
        "\"",
        "\\",
        "[TOOL_CALLS]f[ARGS]{}",
    ];
    let mut seed: u64 = 11;
    let mut random = move |n: usize| -> usize {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for _ in 0..4000 {
        let text: String = (0..random(24)).map(|_| parts[random(parts.len())]).collect();
        for in_reasoning in [false, true] {
            let whole: Vec<ChatEvent> = Run::whole(&text, in_reasoning);
            for size in [1, 2, 3, 5, 8, 13] {
                assert_eq!(Run::chunked(&text, size, in_reasoning), whole, "{text:?} in pieces of {size}");
            }
        }
        let text: String = (0..random(24)).map(|_| mistral_parts[random(mistral_parts.len())]).collect();
        for in_reasoning in [false, true] {
            let whole: Vec<ChatEvent> = Run::mistral(&text, usize::MAX, in_reasoning);
            for size in [1, 2, 3, 5, 8, 13] {
                assert_eq!(Run::mistral(&text, size, in_reasoning), whole, "{text:?} in pieces of {size}");
            }
        }
    }
}

#[test]
fn white_space_without_end_is_read_in_time_proportional_to_it() {
    // A model can write nothing but white space for as long as it is let:
    // what is held back (it may end the reasoning, or come before a call)
    // is not read again for each new piece. 80,000 pieces of 16 spaces
    // took 27 seconds when it was.
    let started: std::time::Instant = std::time::Instant::now();
    let pieces: usize = 80_000;
    let stream = |start: &str, piece: &str, end: &str, in_reasoning: bool| -> Vec<ChatEvent> {
        let mut p: QwenParser = QwenParser::new(in_reasoning, Run::tools(), "call_");
        let mut events: Vec<ChatEvent> = p.push(start);
        for _ in 0..pieces {
            events.extend(p.push(piece));
        }
        events.extend(p.push(end));
        events.extend(p.finish());
        Run::normalize(events)
    };
    let call: &str =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nKyoto\n</parameter>\n</function>\n</tool_call>";
    // Before a call, white space is not content; before text, it is.
    let events: Vec<ChatEvent> = stream("answer", "                ", call, false);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0], ChatEvent::Content("answer".into()));
    assert!(matches!(&events[1], ChatEvent::ToolCall(c) if c.arguments["city"] == "Kyoto"));
    let events: Vec<ChatEvent> = stream("answer", " \t\n \u{3000}", "more", false);
    let expected: String = format!("answer{}more", " \t\n \u{3000}".repeat(pieces));
    assert!(events == [ChatEvent::Content(expected)]);
    // Newlines at the end of reasoning are not reasoning, nor are those
    // after it content; inside reasoning, they are.
    let events: Vec<ChatEvent> = stream("thought", "\n\n", "</think>ok", true);
    assert_eq!(events, [ChatEvent::Reasoning("thought".into()), ChatEvent::Content("ok".into())]);
    let events: Vec<ChatEvent> = stream("thought</think>", "\n\n", "ok", true);
    assert_eq!(events, [ChatEvent::Reasoning("thought".into()), ChatEvent::Content("ok".into())]);
    let events: Vec<ChatEvent> = stream("thought", "\n\n", "more</think>ok", true);
    let expected: String = format!("thought{}more", "\n\n".repeat(pieces));
    assert!(events == [ChatEvent::Reasoning(expected), ChatEvent::Content("ok".into())]);
    assert!(started.elapsed() < std::time::Duration::from_secs(20), "{:?}", started.elapsed());
}

#[test]
fn what_is_not_written_as_a_call_is_text_with_the_text_around_it() {
    // Between the tags: `<function=NAME>`, parameters that each end, and
    // `</function>`, with white space between them and nothing else.
    for body in [
        "<function=get_weather>hello world</function>",
        "<function=get_weather>\n<parameter=city>\nKyoto\n</function>",
        "<function=get_weather>\n<parameter=city>\nKyoto\n<parameter=days>\n3\n</parameter>\n</function> x",
        "<function=get_weather\n<parameter=city>\nKyoto\n</parameter>\n</function>",
        "<function=>\n</function>",
        "<function=a b>\n</function>",
        "<function=get_weather>\n<parameter=>\nKyoto\n</parameter>\n</function>",
        "<function=get_weather>\n</function>\n<parameter=city>\nKyoto\n</parameter>",
        "function=get_weather",
        "",
    ] {
        // (With the white space before it and the newlines after it, which
        // are dropped around a call and are text around text.)
        let text: String = format!("Hello \n\n<tool_call>{body}</tool_call>\n\nmore");
        assert_eq!(Run::whole(&text, false), vec![ChatEvent::Content(text.clone())], "{body:?}");
        for size in [1, 3, 16] {
            assert_eq!(Run::chunked(&text, size, false), vec![ChatEvent::Content(text.clone())], "{body:?}");
        }
    }
    // A call takes the white space before it and the newlines after it.
    let events: Vec<ChatEvent> =
        Run::whole("Hello \n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>\n\nmore", false);
    assert_eq!(events.len(), 3, "{events:?}");
    assert_eq!(events[0], ChatEvent::Content("Hello".into()));
    assert!(matches!(&events[1], ChatEvent::ToolCall(c) if c.name == "get_weather" && c.arguments.is_empty()));
    assert_eq!(events[2], ChatEvent::Content("more".into()));
    // `</function>` may be left out before the end tag.
    let events: Vec<ChatEvent> =
        Run::whole("<tool_call>\n<function=get_weather>\n<parameter=city>\nKyoto\n</parameter>\n</tool_call>", false);
    assert!(matches!(&events[..], [ChatEvent::ToolCall(c)] if c.arguments["city"] == "Kyoto"));
}

#[test]
fn an_argument_of_several_types_is_read_as_the_one_it_is_written_as() {
    let tools: Vec<Tool> = vec![Tool {
        name: "f".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {
            "text": {"type": ["string", "null"]},
            "count": {"type": ["integer", "null"]},
            "either": {"type": ["string", "integer"]},
            "plain": {"type": "string"},
        }}),
    }];
    let read = |key: &str, raw: &str| -> Value {
        let mut p: QwenParser = QwenParser::new(false, tools.clone(), "c");
        let text: String =
            format!("<tool_call>\n<function=f>\n<parameter={key}>\n{raw}\n</parameter>\n</function>\n</tool_call>");
        let mut events: Vec<ChatEvent> = p.push(&text);
        events.extend(p.finish());
        let [ChatEvent::ToolCall(call)] = &events[..] else { panic!("{events:?}") };
        call.arguments[key].clone()
    };
    // JSON Schema: `type` may be a list; the value is of one of them.
    assert_eq!(read("text", "12345"), json!("12345"));
    assert_eq!(read("text", "null"), json!(null));
    assert_eq!(read("text", "true"), json!("true"));
    assert_eq!(read("text", "\"quoted\""), json!("\"quoted\""));
    assert_eq!(read("count", "12345"), json!(12345));
    assert_eq!(read("count", "null"), json!(null));
    assert_eq!(read("either", "12345"), json!(12345));
    assert_eq!(read("either", "12.5"), json!("12.5"));
    assert_eq!(read("either", "abc"), json!("abc"));
    assert_eq!(read("plain", "null"), json!("null"));
    assert_eq!(read("unknown", "12345"), json!(12345));
    assert_eq!(read("unknown", "abc"), json!("abc"));
}

/// JSON Schema: a type may be given by `type`, by the values of `enum` and
/// `const`, by the schemas of `anyOf`, `oneOf` and `allOf`, and by a `$ref`.
#[test]
fn argument_types_are_found_wherever_the_schema_gives_them() {
    let tool = Tool {
        name: "f".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {
            "optional": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "one": {"oneOf": [{"type": "integer"}, {"type": "null"}], "description": "x"},
            "all": {"allOf": [{"$ref": "#/$defs/Name"}, {"description": "x"}]},
            "listed": {"enum": ["1", "2", null]},
            "fixed": {"const": 7},
            "typed": {"type": "string", "anyOf": [{"type": "integer"}]},
            "referred": {"$ref": "#/$defs/a~1b"},
            "circle": {"$ref": "#/$defs/Tree"},
            "itself": {"$ref": "#/properties/itself"},
            "elsewhere": {"$ref": "https://example.com/schema"},
            "nowhere": {"$ref": "#/$defs/None"},
            "anything": {"description": "x"},
        }, "$defs": {
            "Name": {"type": "string"},
            "a/b": {"type": ["number", "boolean"]},
            "Tree": {"anyOf": [{"type": "array"}, {"$ref": "#/$defs/Tree"}, {"$ref": "#/$defs/Name"}]},
        }}),
    };
    for (argument, types) in [
        ("optional", &["string", "null"][..]),
        ("one", &["integer", "null"]),
        ("all", &["string"]),
        ("listed", &["string", "null"]),
        ("fixed", &["integer"]),
        ("typed", &["string"]),
        ("referred", &["number", "boolean"]),
        ("circle", &["array", "string"]),
        ("itself", &[]),
        ("elsewhere", &[]),
        ("nowhere", &[]),
        ("anything", &[]),
        ("missing", &[]),
    ] {
        assert_eq!(tool.argument_types(argument), types, "{argument}");
    }
    // Any number of schemas, each made of all the others, takes no time.
    let all: Vec<Value> = (0..5000).map(|i| json!({"$ref": format!("#/$defs/{i}")})).collect();
    let defs: serde_json::Map<String, Value> =
        (0..200).map(|i| (i.to_string(), json!({"anyOf": all.clone()}))).collect();
    let large = Tool { parameters: json!({"properties": {"a": {"$ref": "#/$defs/0"}}, "$defs": defs}), ..tool };
    let started: std::time::Instant = std::time::Instant::now();
    assert!(large.argument_types("a").is_empty());
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
}

/// A client runs what it is given: a value that JSON would change is given as
/// the text the model wrote.
#[test]
fn no_argument_is_given_as_another_value() {
    let tools: Vec<Tool> = vec![Tool {
        name: "f".into(),
        description: None,
        parameters: json!({"type": "object", "properties": {
            "optional": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "either": {"anyOf": [{"type": "string"}, {"type": "number"}]},
            "integer": {"type": "integer"},
            "number": {"type": "number"},
            "object": {"type": "object"},
        }}),
    }];
    let read = |key: &str, raw: &str| -> Value {
        let text: String =
            format!("<tool_call>\n<function=f>\n<parameter={key}>\n{raw}\n</parameter>\n</function>\n</tool_call>");
        let events: Vec<ChatEvent> = Run::pieces(QwenParser::new(false, tools.clone(), "c"), &text, usize::MAX);
        let [ChatEvent::ToolCall(call)] = &events[..] else { panic!("{events:?}") };
        call.arguments[key].clone()
    };
    let long: &str = "12345678901234567890123";
    for raw in ["1.10", "1234567e10", long, "12345", "true", "{\"a\": 1}"] {
        assert_eq!(read("optional", raw), json!(raw), "a string where one is declared");
    }
    assert_eq!(read("optional", "null"), json!(null));
    // Where a string is one possibility, a number is one if it is written as
    // JSON writes it.
    for key in ["either", "unknown"] {
        for raw in ["1.10", "1234567e10", "1e5", "-0", long] {
            assert_eq!(read(key, raw), json!(raw), "{key}: {raw}");
        }
        assert_eq!(read(key, "12345"), json!(12345));
        assert_eq!(read(key, "-1.5"), json!(-1.5));
    }
    // A number that is asked for may be written in any way that is one.
    assert_eq!(read("number", "1.10"), json!(1.1));
    assert_eq!(read("number", "1e5"), json!(100000.0));
    for key in ["number", "integer"] {
        assert_eq!(read(key, long), json!(long), "{key}");
        assert_eq!(read(key, "18446744073709551615"), json!(u64::MAX), "{key}");
    }
    let expected: Value = json!({"id": long, "share": 0.25});
    assert_eq!(read("object", &format!("{{\"id\": {long}, \"share\": 0.250}}")), expected);
    // The arguments of a call written as JSON likewise, in either syntax.
    let arguments: String = format!("{{\"id\": {long}, \"share\": 0.250}}");
    let qwen: Vec<ChatEvent> =
        Run::whole(&format!("<tool_call>{{\"name\": \"f\", \"arguments\": {arguments}}}</tool_call>"), false);
    let mistral: Vec<ChatEvent> = Run::mistral(&format!("[TOOL_CALLS]f[ARGS]{arguments}"), usize::MAX, false);
    for events in [qwen, mistral] {
        let [ChatEvent::ToolCall(call)] = &events[..] else { panic!("{events:?}") };
        assert_eq!(Value::Object(call.arguments.clone()), expected);
    }
}

#[test]
fn a_value_may_hold_the_end_tag_of_a_call() {
    let value: &str = "a </tool_call> \"b\" </tool_call>";
    let json: String = json!({"name": "get_weather", "arguments": {"city": value}}).to_string();
    let example: &str = "write <tool_call>x</tool_call> to call";
    for (body, value) in [
        (json.as_str(), value),
        (&format!("<function=get_weather>\n<parameter=city>\n{value}\n</parameter>\n</function>"), value),
        (&format!("<function=get_weather>\n<parameter=city>\n{example}\n</parameter>\n</function>"), example),
    ] {
        let text: String = format!("<tool_call>\n{body}\n</tool_call>done");
        for size in [1, 2, 3, 7, 1000] {
            let events: Vec<ChatEvent> = Run::chunked(&text, size, false);
            assert!(
                matches!(&events[..], [ChatEvent::ToolCall(call), ChatEvent::Content(after)]
                    if call.arguments["city"] == value && after == "done"),
                "{text:?} in pieces of {size}: {events:?}"
            );
        }
    }
}

#[test]
fn a_broken_call_takes_nothing_of_what_follows_it() {
    // A value without its end: neither it nor the text and the calls after
    // it are arguments.
    let call: &str =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nKyoto\n</parameter>\n</function>\n</tool_call>";
    for broken in [
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Osaka}}\n</tool_call>",
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Osaka}}</tool_call>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</function>\n</tool_call>\n",
    ] {
        let text: String = format!("{broken} so: {call}");
        let quoted: String = format!("{broken} The \"next\" one: \"}}}}\" {call}");
        let events: Vec<ChatEvent> = Run::whole(&quoted, false);
        assert!(
            matches!(&events[..], [ChatEvent::Content(before), ChatEvent::ToolCall(call)]
                if before.starts_with(broken) && call.arguments["city"] == "Kyoto"),
            "{quoted:?}: {events:?}"
        );
        let one_line: String =
            format!("{broken}<tool_call>{{\"name\": \"now\", \"arguments\": {{\"zone\": \"UTC\"}}}}</tool_call>");
        let events: Vec<ChatEvent> = Run::whole(&one_line, false);
        assert!(
            matches!(&events[..], [_, ChatEvent::ToolCall(call)] if call.name == "now"),
            "{one_line:?}: {events:?}"
        );
        for size in [1, 4, 1000] {
            let events: Vec<ChatEvent> = Run::chunked(&text, size, false);
            assert!(
                matches!(&events[..], [ChatEvent::Content(before), ChatEvent::ToolCall(call)]
                    if *before == format!("{broken} so:") && call.arguments["city"] == "Kyoto"),
                "{text:?} in pieces of {size}: {events:?}"
            );
        }
        // Nor is anything lost where nothing follows.
        assert_eq!(Run::whole(broken, false), [ChatEvent::Content(broken.into())]);
    }
}

#[test]
fn a_call_that_can_be_read_in_two_ways_is_text() {
    let text: &str = "<tool_call><function=rm><parameter=path>/tmp/a</parameter><parameter=path>/</parameter></function></tool_call>";
    assert_eq!(Run::whole(text, false), [ChatEvent::Content(text.into())]);
    // A name holds none of the syntax: the call is the one after it.
    for marker in ["[TOOL_CALLS]", "[THINK]", "[/THINK]"] {
        let events: Vec<ChatEvent> = Run::mistral(&format!("[TOOL_CALLS]a{marker}f[ARGS]{{}}"), usize::MAX, false);
        let named = |e: &ChatEvent| matches!(e, ChatEvent::ToolCall(call) if call.name != "f");
        assert!(!events.iter().any(named), "{events:?}");
    }
    // A JSON object says a thing once.
    for (name, arguments) in [
        ("\"rm\"", r#"{"path": "/tmp/a", "path": "/"}"#),
        ("\"rm\"", r#"{"paths": [{"at": "/tmp/a", "at": "/"}]}"#),
        ("\"ls\", \"name\": \"rm\"", r#"{"path": "/"}"#),
    ] {
        let text = format!("<tool_call>{{\"name\": {name}, \"arguments\": {arguments}}}</tool_call>");
        assert_eq!(Run::whole(&text, false), [ChatEvent::Content(text.clone())]);
    }
    let text: &str = r#"[TOOL_CALLS]rm[ARGS]{"path": "/tmp/a", "path": "/"}"#;
    assert_eq!(Run::mistral(text, usize::MAX, false), [ChatEvent::Content(text.into())]);
    let events: Vec<ChatEvent> = Run::mistral("[TOOL_CALLS]a[TOOL_CALLS]f[ARGS]{}", usize::MAX, false);
    assert!(matches!(&events[..], [ChatEvent::Content(text), ChatEvent::ToolCall(call)]
        if text == "[TOOL_CALLS]a" && call.name == "f"));
}

#[test]
fn mistral_output_of_any_kind_is_read_in_time_proportional_to_it() {
    let started: std::time::Instant = std::time::Instant::now();
    let count: usize = 100_000;
    // Calls that begin and never end, that end and are none, that have no
    // arguments, and tags one after another; whole and in small pieces.
    for text in [
        "[TOOL_CALLS]a[ARGS]{".repeat(count),
        format!("{}{}", "[TOOL_CALLS]a[ARGS]{".repeat(count), "}".repeat(count)),
        "[TOOL_CALLS]a[ARGS]{\"".repeat(count),
        "[TOOL_CALLS]a[ARGS]x".repeat(count),
        "[TOOL_CALLS]".repeat(count),
        "[".repeat(count),
    ] {
        for size in [12, usize::MAX] {
            let events: Vec<ChatEvent> = Run::mistral(&text, size, false);
            assert!(events == [ChatEvent::Content(text.clone())], "{}", &text[..20]);
        }
    }
    assert!(Run::mistral(&"[THINK][/THINK]".repeat(count), usize::MAX, false).is_empty());
    assert_eq!(Run::mistral(&"[TOOL_CALLS]f[ARGS]{}".repeat(count), usize::MAX, false).len(), count);
    assert!(started.elapsed() < std::time::Duration::from_secs(20), "{:?}", started.elapsed());
}

#[test]
fn one_piece_of_many_tags_is_read_in_time_proportional_to_it() {
    // The whole output at once, megabytes of it, tag after tag: read in
    // one pass (what follows a tag was copied at every tag: 4 MB of empty
    // reasoning took 51 seconds).
    let started: std::time::Instant = std::time::Instant::now();
    let count: usize = 150_000;
    let events: Vec<ChatEvent> = Run::whole(&"<think></think>".repeat(count), true);
    assert!(events.is_empty(), "{} events", events.len());
    let events: Vec<ChatEvent> = Run::whole(&"<tool_call>x</tool_call>".repeat(count), false);
    assert!(events == [ChatEvent::Content("<tool_call>x</tool_call>".repeat(count))]);
    let call: &str =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nKyoto\n</parameter>\n</function>\n</tool_call>\n";
    let events: Vec<ChatEvent> = Run::whole(&call.repeat(count / 10), false);
    assert_eq!(events.len(), count / 10);
    assert!(events.iter().all(|e| matches!(e, ChatEvent::ToolCall(c) if c.arguments["city"] == "Kyoto")));
    let events: Vec<ChatEvent> = Run::whole(&"a \n<tool_call>".repeat(count), false);
    assert_eq!(events.len(), 1);
    // End tags in values that never end, which are looked past at first.
    for call in ["<tool_call>{\"</tool_call>", "<tool_call><function=f><parameter=a></tool_call>"] {
        for end in ["", "\n"] {
            let text: String = call.repeat(count) + end;
            assert!(Run::whole(&text, false) == [ChatEvent::Content(text)], "{call}");
        }
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(30), "{:?}", started.elapsed());
}

/// Who offers no tools is told of no calls: what looks like one is the text it is.
#[test]
fn without_tools_a_call_is_text() {
    use ertlm_chat::{ChatFormat, Conversation, JinjaFormat, Message, OutputSyntax, Role, Tool};
    let specials: Vec<String> = ["<think>", "</think>"].map(String::from).to_vec();
    let template = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let tool = Tool { name: "f".into(), description: None, parameters: serde_json::json!({"type": "object"}) };
    for (syntax, output, call) in [
        (
            OutputSyntax::Qwen,
            "<think>why</think>a <tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>",
            true,
        ),
        (OutputSyntax::Mistral, "[THINK]why[/THINK]a [TOOL_CALLS]f[ARGS]{}", true),
        (
            OutputSyntax::Thinking,
            "<think>why</think>a <tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>",
            false,
        ),
    ] {
        let format = ChatFormat::new(JinjaFormat::new(template, specials.clone(), "", "").unwrap(), syntax);
        for tools in [vec![], vec![tool.clone()]] {
            let offered = !tools.is_empty();
            let conversation = Conversation { tools, ..Conversation::new(vec![Message::text(Role::User, "x")]) };
            let prompt = format.render(&conversation).unwrap();
            for size in [1, 3, 1000] {
                let mut parser = format.parser(&prompt, &conversation, "id");
                let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), 0);
                let characters: Vec<char> = output.chars().collect();
                let mut events = Vec::new();
                characters.chunks(size).for_each(|piece| events.extend(parser.push(&piece.iter().collect::<String>())));
                events.extend(parser.finish());
                for event in events {
                    match event {
                        ertlm_chat::ChatEvent::Reasoning(t) => reasoning += &t,
                        ertlm_chat::ChatEvent::Content(t) => content += &t,
                        ertlm_chat::ChatEvent::ToolCall(_) => calls += 1,
                    }
                }
                assert_eq!(reasoning, "why", "{syntax:?}");
                assert_eq!(calls, usize::from(call && offered), "{syntax:?}, tools {offered}: {content}");
                if calls == 0 {
                    assert!(output.ends_with(&content) && content.starts_with("a "), "{syntax:?}: {content}");
                }
            }
        }
        assert_eq!(syntax.reads_tool_calls(), call);
    }
}
