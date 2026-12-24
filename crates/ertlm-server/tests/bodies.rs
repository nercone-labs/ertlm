//! The bodies of responses that wait: what they send while there is nothing
//! to send, and what ends them. Time here is the test's own: paused, and
//! moved on by whatever waits for it, so nothing depends on how fast
//! anything runs.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt, DuplexStream};
use tokio::sync::oneshot;
use tokio::time::Instant;

use ertlm_server::APIError;
use ertlm_server::runner::{CancelOnDrop, PendingBody, SSE, StreamBody};

struct Case;

impl Case {
    const HEARTBEAT: Duration = Duration::from_secs(2);
    const LONG: Duration = Duration::from_secs(3600);

    /// A cancel flag, and what sets it when dropped.
    fn cancel() -> (Arc<AtomicBool>, CancelOnDrop) {
        let flag: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        (Arc::clone(&flag), CancelOnDrop(flag))
    }

    /// The next bytes of `body`, and how long they took to come.
    async fn next(body: &mut (impl AsyncRead + Unpin)) -> (Vec<u8>, Duration) {
        let began: Instant = Instant::now();
        let mut piece: [u8; 256] = [0; 256];
        let read: usize = body.read(&mut piece).await.unwrap();
        (piece[..read].to_vec(), began.elapsed())
    }

    /// An event stream to write into, with [`Case::HEARTBEAT`] or none.
    fn stream(heartbeat: bool) -> (DuplexStream, StreamBody<DuplexStream>, Arc<AtomicBool>) {
        let (reader, writer): (DuplexStream, DuplexStream) = tokio::io::duplex(4096);
        let (flag, cancel) = Case::cancel();
        (writer, StreamBody::new(reader, heartbeat.then_some(Case::HEARTBEAT), cancel), flag)
    }

    /// An answer to give, and the body that waits for it.
    fn pending() -> (oneshot::Sender<Result<String, APIError>>, PendingBody, Arc<AtomicBool>) {
        let (sender, receiver) = oneshot::channel::<Result<String, APIError>>();
        let (flag, cancel) = Case::cancel();
        (sender, PendingBody::new(receiver, Case::HEARTBEAT, cancel), flag)
    }
}

#[tokio::test(start_paused = true)]
async fn a_silent_event_stream_sends_a_comment_at_each_heartbeat() {
    let (mut writer, mut body, _flag) = Case::stream(true);
    // The HTML standard, "Server-sent events": a line that starts with a
    // colon is ignored, and a blank line ends a block. The comment is a
    // block of its own.
    assert!(SSE::KEEP_ALIVE.starts_with(b":") && SSE::KEEP_ALIVE.ends_with(b"\n\n"));
    assert!(!SSE::KEEP_ALIVE[..SSE::KEEP_ALIVE.len() - 2].contains(&b'\n'));
    // Before the first event too: the prompt may take long.
    for _ in 0..3 {
        let (bytes, waited) = Case::next(&mut body).await;
        assert_eq!((bytes.as_slice(), waited), (SSE::KEEP_ALIVE, Case::HEARTBEAT));
    }
    // An event goes out as it is, at once.
    writer.write_all(b"event: a\ndata: 1\n\n").await.unwrap();
    let (bytes, waited) = Case::next(&mut body).await;
    assert_eq!((bytes.as_slice(), waited), (&b"event: a\ndata: 1\n\n"[..], Duration::ZERO));
    // The heartbeat counts from what was last sent, comment or event.
    for _ in 0..2 {
        let (bytes, waited) = Case::next(&mut body).await;
        assert_eq!((bytes.as_slice(), waited), (SSE::KEEP_ALIVE, Case::HEARTBEAT));
    }
    // Events that keep coming leave no room for one.
    for _ in 0..5 {
        tokio::time::sleep(Case::HEARTBEAT / 2).await;
        writer.write_all(b"data: 2\n\n").await.unwrap();
        let (bytes, waited) = Case::next(&mut body).await;
        assert_eq!((bytes.as_slice(), waited), (&b"data: 2\n\n"[..], Duration::ZERO));
    }
    // The stream ends where its source does, with nothing after.
    drop(writer);
    for _ in 0..2 {
        let (bytes, waited) = Case::next(&mut body).await;
        assert_eq!((bytes.as_slice(), waited), (&b""[..], Duration::ZERO));
    }
}

#[tokio::test(start_paused = true)]
async fn a_comment_never_goes_inside_an_event() {
    let (mut writer, mut body, _flag) = Case::stream(true);
    // Part of an event, and then nothing for long: a comment here would be
    // read as part of the event's block.
    for part in [&b"event: content\n"[..], &b"data: {\"te"[..], &b"xt\":\"a\"}"[..], &b"\n"[..]] {
        writer.write_all(part).await.unwrap();
        let (bytes, _) = Case::next(&mut body).await;
        assert_eq!(bytes, part);
        assert!(tokio::time::timeout(Case::LONG, Case::next(&mut body)).await.is_err(), "{part:?}");
    }
    // The blank line ends the event, however its bytes were split.
    writer.write_all(b"\n").await.unwrap();
    let (bytes, _) = Case::next(&mut body).await;
    assert_eq!(bytes, b"\n");
    let (bytes, waited) = Case::next(&mut body).await;
    assert_eq!((bytes.as_slice(), waited), (SSE::KEEP_ALIVE, Case::HEARTBEAT));
    // A line break that ends a line inside an event ends no event.
    writer.write_all(b"data: a\n").await.unwrap();
    writer.write_all(b"data: b\n").await.unwrap();
    let (bytes, _) = Case::next(&mut body).await;
    assert_eq!(bytes, b"data: a\ndata: b\n");
    assert!(tokio::time::timeout(Case::LONG, Case::next(&mut body)).await.is_err());
}

#[tokio::test(start_paused = true)]
async fn an_event_stream_without_a_heartbeat_sends_only_its_events() {
    let (mut writer, mut body, _flag) = Case::stream(false);
    assert!(tokio::time::timeout(Case::LONG, Case::next(&mut body)).await.is_err());
    writer.write_all(b"data: 1\n\n").await.unwrap();
    let (bytes, _) = Case::next(&mut body).await;
    assert_eq!(bytes, b"data: 1\n\n");
    assert!(tokio::time::timeout(Case::LONG, Case::next(&mut body)).await.is_err());
}

#[tokio::test(start_paused = true)]
async fn a_pending_answer_is_white_space_then_its_json() {
    let (sender, mut body, _flag) = Case::pending();
    let mut sent: Vec<u8> = Vec::new();
    for _ in 0..3 {
        let (bytes, waited) = Case::next(&mut body).await;
        assert_eq!((bytes.as_slice(), waited), (&b" "[..], Case::HEARTBEAT));
        sent.extend(bytes);
    }
    let answer: Value = json!({"answer": [1, "two", {"three": 3.5}], "text": " white space of its own "});
    sender.send(Ok(answer.to_string())).unwrap();
    // The JSON comes at once, in as many reads as the reader's buffer makes
    // it, and ends the body.
    let began: Instant = Instant::now();
    loop {
        let mut piece: [u8; 5] = [0; 5];
        let read: usize = body.read(&mut piece).await.unwrap();
        if read == 0 {
            break;
        }
        sent.extend(&piece[..read]);
    }
    assert_eq!(began.elapsed(), Duration::ZERO);
    assert_eq!(body.read(&mut [0u8; 8]).await.unwrap(), 0);
    // RFC 8259 section 2: `JSON-text = ws value ws`, where ws is any number
    // of spaces, tabs, line feeds and carriage returns. What was sent while
    // waiting is such white space, so the body is the answer's JSON text.
    assert_eq!(String::from_utf8(sent.clone()).unwrap(), format!("   {answer}"));
    assert_eq!(serde_json::from_slice::<Value>(&sent).unwrap(), answer);
}

#[tokio::test(start_paused = true)]
async fn an_answer_that_is_there_is_sent_without_waiting() {
    let (sender, mut body, _flag) = Case::pending();
    sender.send(Ok("{}".to_string())).unwrap();
    let (bytes, waited) = Case::next(&mut body).await;
    assert_eq!((bytes.as_slice(), waited), (&b"{}"[..], Duration::ZERO));
    assert_eq!(body.read(&mut [0u8; 8]).await.unwrap(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_pending_answer_that_fails_ends_in_an_error_and_stays_ended() {
    // The status went out with the first byte: a body that ends as if it
    // were whole would be read as an answer.
    let (sender, mut body, _flag) = Case::pending();
    let (bytes, _) = Case::next(&mut body).await;
    assert_eq!(bytes, b" ");
    sender.send(Err(APIError::internal("the device ran out of memory"))).unwrap();
    for _ in 0..3 {
        assert!(body.read(&mut [0u8; 8]).await.is_err());
    }
    // No answer at all, as when what was to give it is gone.
    let (sender, mut body, _flag) = Case::pending();
    drop(sender);
    for _ in 0..3 {
        assert!(body.read(&mut [0u8; 8]).await.is_err());
    }
}

#[tokio::test(start_paused = true)]
async fn dropping_a_body_sets_its_cancel_flag() {
    let (_writer, body, flag) = Case::stream(true);
    assert!(!flag.load(Ordering::Relaxed));
    drop(body);
    assert!(flag.load(Ordering::Relaxed));
    let (_sender, mut body, flag) = Case::pending();
    // (Also one that was read from.)
    let _ = Case::next(&mut body).await;
    assert!(!flag.load(Ordering::Relaxed));
    drop(body);
    assert!(flag.load(Ordering::Relaxed));
}
