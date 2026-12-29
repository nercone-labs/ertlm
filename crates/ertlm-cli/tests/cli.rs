//! The command line: what `ertlm` refuses before it does anything, and what it does with a small
//! model whose output is noise.

#[allow(dead_code)]
#[path = "../../ertlm/tests/common/engine.rs"]
mod common;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::time::{Duration, Instant};

use common::Fixture;
use ertlm_gguf::{GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;

struct Cli;

impl Cli {
    /// `ertlm serve` on a model that does not exist, with `keys` as the
    /// environment's API keys (`None`: the variable is not set).
    fn serve(keys: Option<&str>) -> Output {
        let mut command: Command = Command::new(env!("CARGO_BIN_EXE_ertlm"));
        command.args(["serve", "/nonexistent/ertlm-test-model.gguf", "--port", "0"]).env_remove("ERTLM_API_KEYS");
        if let Some(keys) = keys {
            command.env("ERTLM_API_KEYS", keys);
        }
        command.output().unwrap()
    }

    /// `ertlm COMMAND MODEL` on the processor.
    fn on(command: &str, model: &Path) -> Command {
        let mut ertlm: Command = Command::new(env!("CARGO_BIN_EXE_ertlm"));
        ertlm.arg(command).arg(model).args(["--device", "cpu", "--threads", "1"]).env_remove("ERTLM_API_KEYS");
        ertlm
    }

    /// How a program that has to end by itself does.
    fn end(mut child: Child) -> ExitStatus {
        let deadline: Instant = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                return status;
            }
            if Instant::now() > deadline {
                child.kill().unwrap();
                panic!("the program did not end");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
fn keys_the_environment_names_are_never_quietly_none() {
    // A variable that is set says the server has keys. Serving without any
    // because the value was empty, or one of its keys was, would open what
    // was meant to be closed.
    for keys in ["", " ", ",", "a,,b", "a,", ",a", "a, ,b"] {
        let output: Output = Cli::serve(Some(keys));
        let message: String = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(!output.status.success(), "{keys:?}");
        assert!(message.contains("ERTLM_API_KEYS"), "{keys:?}: {message}");
    }
    // Given properly, or not at all, the keys are not what stops it: the
    // model that is not there is.
    for keys in [None, Some("a"), Some("a,b"), Some(" a , b ")] {
        let output: Output = Cli::serve(keys);
        let message: String = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(!output.status.success(), "{keys:?}");
        assert!(!message.contains("ERTLM_API_KEYS"), "{keys:?}: {message}");
        assert!(message.contains("ertlm-test-model.gguf"), "{keys:?}: {message}");
    }
}

#[test]
fn invalid_draft_options_fail_before_opening_either_model() {
    for (args, reason) in [
        (&["--draft-device", "cpu"][..], "--draft-model"),
        (&["--draft-model", "draft.gguf", "--draft", "0"], "greater than zero"),
        (&["--draft-model", "draft.gguf", "--draft", "65"], "at most 64"),
        (&["--draft-model", "draft.gguf", "--lookup-draft", "65"], "at most 64"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_ertlm"))
            .args(["bench", "/nonexistent/unused.gguf"])
            .args(args)
            .output()
            .unwrap();
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(message.contains(reason), "{args:?}: {message}");
    }
}

#[test]
fn a_server_whose_messages_nobody_reads_stops_as_any_other() {
    let model: PathBuf = Fixture::model();
    let mut child: Child = Cli::on("serve", &model).args(["--port", "0"]).stderr(Stdio::piped()).spawn().unwrap();
    let mut messages = BufReader::new(child.stderr.take().unwrap());
    let mut line: String = String::new();
    while !line.contains("serving on") {
        line.clear();
        assert!(messages.read_line(&mut line).unwrap() > 0, "the server did not start");
    }
    drop(messages);
    assert!(Command::new("kill").args(["-TERM", &child.id().to_string()]).status().unwrap().success());
    // (docs/cli.md: a termination signal ends it with status 0.)
    assert_eq!(Cli::end(child).code(), Some(0));
    std::fs::remove_file(model).unwrap();
}

#[test]
fn an_answer_does_not_need_a_reader_of_the_messages() {
    let model: PathBuf = Fixture::model();
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let mut command: Command = Cli::on("run", &model);
    let output: Output = command.args(["-p", "a", "--max-tokens", "8"]).stderr(writer).output().unwrap();
    assert!(output.status.success(), "{:?}", output.status);
    assert!(!output.stdout.is_empty());
    std::fs::remove_file(model).unwrap();
}

#[test]
fn a_chat_goes_on_after_a_message_that_is_refused() {
    let model: PathBuf = Fixture::model();
    let template: PathBuf = model.with_extension("jinja");
    std::fs::write(&template, "{% for m in messages %}{{ m.content }}\n{% endfor %}").unwrap();
    let mut command: Command = Cli::on("chat", &model);
    command.arg("--chat-template").arg(&template).args(["--max-tokens", "2", "--context", "128"]);
    let mut child: Child = command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
    // The second is longer than the context, the third is not UTF-8.
    let input: Vec<u8> = [b"first\n".to_vec(), vec![b'x'; 200], b"\n\xff\nlast\n".to_vec()].concat();
    child.stdin.take().unwrap().write_all(&input).unwrap();
    let output: Output = child.wait_with_output().unwrap();
    let messages: String = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{messages}");
    assert_eq!(messages.matches("error: ").count(), 2, "{messages}");
    assert_eq!(messages.matches(": prompt ").count(), 2, "{messages}");
    for file in [model, template] {
        std::fs::remove_file(file).unwrap();
    }
}

#[test]
fn names_of_a_model_file_are_shown_without_their_control_characters() {
    let mut writer: GGUFWriter = GGUFWriter::new();
    writer.set("key\u{1b}]2;title\u{7}\nfalse", GGUFValue::String("a\u{1b}b".into()));
    writer.tensor("tensor\u{9b}2J\r", &[1], GGMLType::F32, vec![0; 4]).unwrap();
    let mut bytes: Vec<u8> = Vec::new();
    writer.write_to(&mut bytes).unwrap();
    let path: PathBuf = std::env::temp_dir().join(format!("ertlm-cli-test-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let output: Output =
        Command::new(env!("CARGO_BIN_EXE_ertlm")).arg("info").arg(&path).arg("--tensors").output().unwrap();
    std::fs::remove_file(&path).unwrap();
    let text: String = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success());
    assert!(text.contains("title") && text.contains("tensor"), "{text:?}");
    assert!(!text.contains(|c: char| c.is_control() && c != '\n'), "{text:?}");
    assert!(!text.lines().any(|line| line.starts_with("false")), "{text:?}");
}
