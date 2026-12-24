//! The command line: what `ertlm` refuses before it does anything.

use std::process::{Command, Output};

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
fn cpu_precision_options_are_mutually_exclusive() {
    let output = Command::new(env!("CARGO_BIN_EXE_ertlm"))
        .args(["bench", "/nonexistent/unused.gguf", "--cpu-q16", "--exact"])
        .output()
        .unwrap();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(message.contains("--cpu-q16") && message.contains("--exact"), "{message}");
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
