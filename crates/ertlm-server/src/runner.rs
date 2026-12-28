use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;
use soyokaze::{Body, BodyStream, JSONResponse, Response};
use tokio::io::{AsyncRead, AsyncWriteExt, DuplexStream, ReadBuf};
use tokio::sync::{oneshot, watch};
use tokio::time::Instant;

use ertlm::{Engine, FinishReason, GenerationEvent, GenerationRequest, GenerationResult, Random, SamplerConfig};
use ertlm_chat::{ChatEvent, Conversation, OutputParser, PlainParser, ToolCall};

use crate::errors::APIError;
use crate::statistics::Statistics;

/// What to generate, as every API describes it after parsing.
#[derive(Clone, Debug)]
pub struct GenerationOptions {
    /// `None`: up to the end of the context.
    pub max_tokens: Option<usize>,
    pub sampler: SamplerConfig,
    pub stop: Vec<String>,
    /// End the answer after its first tool call.
    pub single_call: bool,
    /// See [`GenerationRequest::cache_scope`].
    pub cache_scope: u64,
}

/// A prepared generation: the request for the engine and the parser that
/// turns its text into events.
pub struct Prepared {
    pub request: GenerationRequest,
    pub parser: Box<dyn OutputParser>,
    /// See [`GenerationOptions::single_call`].
    pub single_call: bool,
}

/// Everything a finished generation produced.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Writes a generation as server-sent events, in one API's format.
pub trait StreamFormat: Send {
    /// Events sent before any text.
    fn start(&mut self, prompt_tokens: usize) -> String;
    /// `processed` of the prompt's `total` tokens are done, `cached` of them from
    /// before. An API without a word for it says nothing.
    fn progress(&mut self, total: usize, cached: usize, processed: usize) -> String {
        let _ = (total, cached, processed);
        String::new()
    }
    /// A part of the answer; `tokens` were generated so far.
    fn event(&mut self, event: &ChatEvent, tokens: usize) -> String;
    fn finish(&mut self, result: &GenerationResult) -> String;
    /// An error after the stream began (the HTTP status is already sent).
    fn error(&mut self, error: &APIError) -> String;
}

/// Runs generations on blocking threads for the async server.
pub struct Runner;

/// Server-sent event framing.
pub struct SSE;

impl SSE {
    /// A comment, which a client of server-sent events ignores: what a
    /// stream with nothing to say sends to learn whether its client is
    /// still there.
    pub const KEEP_ALIVE: &'static [u8] = b": keep-alive\n\n";

    /// One event; `name` is the `event:` field, if any.
    pub fn frame(name: Option<&str>, data: &str) -> String {
        let mut out: String = String::new();
        if let Some(name) = name {
            out.push_str("event: ");
            out.push_str(name);
            out.push('\n');
        }
        for line in data.split('\n') {
            out.push_str("data: ");
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
        out
    }
}

impl Outcome {
    pub fn apply(&mut self, event: ChatEvent) {
        match event {
            ChatEvent::Reasoning(t) => self.reasoning.push_str(&t),
            ChatEvent::Content(t) => self.content.push_str(&t),
            ChatEvent::ToolCall(c) => self.tool_calls.push(c),
        }
    }
}

/// Ends an answer after its first tool call, for clients that want no more.
struct FirstCall {
    wanted: bool,
    seen: bool,
}

impl FirstCall {
    /// `events` up to the first tool call.
    fn cut(&mut self, mut events: Vec<ChatEvent>) -> Vec<ChatEvent> {
        if self.seen {
            events.clear();
        } else if self.wanted
            && let Some(at) = events.iter().position(|event| matches!(event, ChatEvent::ToolCall(_)))
        {
            events.truncate(at + 1);
            self.seen = true;
        }
        events
    }

    /// The generation was stopped by this: the answer is complete.
    fn settle(&self, result: &mut GenerationResult) {
        if self.seen && result.finish_reason == FinishReason::Cancelled {
            result.finish_reason = FinishReason::End;
        }
    }
}

impl Runner {
    const STREAM_BUFFER_BYTES: usize = 64 * 1024;

    /// A random identifier with `prefix` (`chatcmpl-…`, `msg_…`).
    pub fn id(prefix: &str) -> String {
        let mut r: Random = Random::from_entropy();
        format!("{prefix}{:016x}{:08x}", r.next_u64(), r.next_u64() as u32)
    }

    /// Seconds since the Unix epoch.
    pub fn now() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
    }

    /// The generation request for `prompt`, checked (prompt length against
    /// the context, stop texts, sampling) so that a bad request is refused
    /// before any response starts.
    pub fn request(
        engine: &Engine,
        prompt: Vec<u32>,
        options: &GenerationOptions,
    ) -> Result<GenerationRequest, APIError> {
        let room: usize = engine.context_length().saturating_sub(prompt.len());
        if room == 0 || prompt.is_empty() {
            return Err(APIError::invalid(format!(
                "the prompt has {} tokens; the context length is {}",
                prompt.len(),
                engine.context_length()
            )));
        }
        let vocabulary: usize = engine.tokenizer().vocabulary_size();
        if let Some(bad) = prompt.iter().find(|t| **t as usize >= vocabulary) {
            return Err(APIError::invalid(format!("token {bad} is outside the vocabulary")));
        }
        let max_tokens: usize = options.max_tokens.unwrap_or(room).min(room);
        let mut request: GenerationRequest = GenerationRequest::new(prompt, max_tokens, options.sampler.clone());
        request.stop = options.stop.clone();
        request.cache_scope = options.cache_scope;
        if options.max_tokens == Some(0) {
            return Err(APIError::invalid("max_tokens must be at least 1"));
        }
        request.validate().map_err(APIError::invalid)?;
        Ok(request)
    }

    /// Render and tokenize a conversation (on a blocking thread).
    pub async fn prepare_chat(
        engine: &Arc<Engine>,
        conversation: Conversation,
        options: GenerationOptions,
        id_prefix: String,
    ) -> Result<Prepared, APIError> {
        tokio::task::spawn_blocking(Self::chat_task(Arc::clone(engine), conversation, options, id_prefix))
            .await
            .map_err(|_| APIError::panicked())?
    }

    pub(crate) fn chat_task(
        engine: Arc<Engine>,
        conversation: Conversation,
        options: GenerationOptions,
        id_prefix: String,
    ) -> impl FnOnce() -> Result<Prepared, APIError> {
        move || {
            if !engine.has_chat() {
                return Err(APIError::invalid(
                    "the served model has no chat template: give it a raw prompt (completions)",
                ));
            }
            if !conversation.tools.is_empty() && !engine.reads_tool_calls() {
                return Err(APIError::invalid("the tool calls of the served model are not supported: send no tools"));
            }
            let limit = engine.context_length().saturating_sub(1);
            let (prompt, parser) = engine.chat_prompt_bounded(&conversation, &id_prefix, limit)?;
            let request = Runner::request(&engine, prompt, &options)?;
            Ok(Prepared { request, parser, single_call: options.single_call })
        }
    }

    /// Tokenize a raw prompt written by the client (on a blocking thread).
    /// With `specials`, special-token texts in it are recognised.
    pub async fn prepare_raw(
        engine: &Arc<Engine>,
        text: String,
        specials: bool,
        options: GenerationOptions,
    ) -> Result<Prepared, APIError> {
        tokio::task::spawn_blocking(Self::raw_task(Arc::clone(engine), text, specials, options))
            .await
            .map_err(|_| APIError::panicked())?
    }

    pub(crate) fn raw_task(
        engine: Arc<Engine>,
        text: String,
        specials: bool,
        options: GenerationOptions,
    ) -> impl FnOnce() -> Result<Prepared, APIError> {
        move || {
            let tokenizer = engine.tokenizer();
            let bos = tokenizer.bos.filter(|_| tokenizer.options().add_bos);
            let limit = engine.context_length().saturating_sub(1);
            let mut tokens = limit
                .checked_sub(usize::from(bos.is_some()))
                .and_then(|room| tokenizer.encode_bounded(&text, specials, room))
                .ok_or_else(|| APIError::invalid(format!("the prompt exceeds the limit of {limit} tokens")))?;
            if let Some(id) = bos {
                tokens.insert(0, id);
            }
            let request = Runner::request(&engine, tokens, &options)?;
            Ok(Prepared { request, parser: Box::new(PlainParser), single_call: false })
        }
    }

    /// Run to the end and answer with `render`'s JSON of the result.
    ///
    /// A generation that ends within `heartbeat` is answered as a whole, an
    /// error with its status. A longer one is answered as it runs: a 200
    /// whose body is white space, then the JSON (white space before a JSON
    /// document changes nothing). The server writes to the connection only
    /// when it has something to send, so the white space, a byte per
    /// `heartbeat`, is how it learns that the client left: the write fails,
    /// the body is dropped, and the generation is cancelled instead of
    /// running to its end for nobody. An error after the 200 can only end
    /// the body short. Without a `heartbeat` every answer waits whole, and
    /// a client that leaves is not noticed.
    pub async fn respond(
        engine: &Arc<Engine>,
        prepared: Prepared,
        admission: Admission,
        generations: &Generations,
        heartbeat: Option<Duration>,
        render: impl FnOnce(&Outcome, &GenerationResult) -> Value + Send + 'static,
    ) -> Result<Response, APIError> {
        let engine: Arc<Engine> = Arc::clone(engine);
        generations.track(&prepared.request.cancel);
        // Dropped with this future (the server closing), or with the body.
        let cancel: CancelOnDrop = CancelOnDrop(Arc::clone(&prepared.request.cancel));
        let (sender, mut receiver) = oneshot::channel::<Result<String, APIError>>();
        let statistics = generations.statistics();
        tokio::task::spawn_blocking(move || {
            let _admission: Admission = admission;
            let Prepared { request, mut parser, single_call } = prepared;
            let mut outcome: Outcome = Outcome::default();
            let mut first: FirstCall = FirstCall { wanted: single_call, seen: false };
            let mut result = engine.generate(&request, &mut |text: &str| {
                first.cut(parser.push(text)).into_iter().for_each(|event| outcome.apply(event));
                !first.seen
            });
            result.iter_mut().for_each(|result| first.settle(result));
            statistics.record(&result);
            let answer: Result<String, APIError> = result.map_err(APIError::from).and_then(|result| {
                // Stopped from outside: by the client leaving (nobody reads
                // this) or by the server closing.
                if result.finish_reason == FinishReason::Cancelled {
                    return Err(APIError::unavailable());
                }
                first.cut(parser.finish()).into_iter().for_each(|event| outcome.apply(event));
                Ok(render(&outcome, &result).to_string())
            });
            let _ = sender.send(answer);
        });
        let lost = || APIError::internal("the generation ended without a result");
        let early: Option<Result<String, APIError>> = match heartbeat {
            Some(interval) => {
                tokio::time::timeout(interval, &mut receiver).await.ok().map(|r| r.unwrap_or_else(|_| Err(lost())))
            }
            None => Some((&mut receiver).await.unwrap_or_else(|_| Err(lost()))),
        };
        match (early, heartbeat) {
            (Some(answer), _) => Ok(JSONResponse::new(answer?)),
            (None, Some(interval)) => {
                let body: PendingBody = PendingBody::new(receiver, interval, cancel);
                Ok(Response::new(200)
                    .with_header("content-type", "application/json")
                    .with_header("cache-control", "no-cache")
                    .with_body(Body::Stream(BodyStream::new(body, None))))
            }
            (None, None) => unreachable!("without a heartbeat the answer is awaited"),
        }
    }

    /// Preserve backpressure for the full generation. Once the server
    /// closes, a reader that stops draining the pipe must also release
    /// the worker. Keep the same write future across the transition so
    /// that bytes already accepted by the pipe are never sent twice.
    async fn write_frame(
        writer: &mut DuplexStream,
        closing: &mut watch::Receiver<Option<Instant>>,
        frame: &[u8],
    ) -> io::Result<()> {
        let write = writer.write_all(frame);
        tokio::pin!(write);
        let deadline = tokio::select! {
            biased;
            result = &mut write => return result,
            end = closing.wait_for(Option::is_some) => end.ok().and_then(|time| *time),
        };
        match deadline {
            Some(end) => tokio::time::timeout_at(end, write).await.map_err(|_| io::ErrorKind::TimedOut)?,
            // A caller can drop its Generations without asking it to stop.
            None => write.await,
        }
    }

    /// Start the generation and answer with a stream of its events.
    ///
    /// A bounded byte buffer limits how far the engine runs ahead of the
    /// client. The response body cancels generation when dropped, including
    /// while the engine is still processing the prompt: with nothing to
    /// send for a `heartbeat`, it sends [`SSE::KEEP_ALIVE`] between events,
    /// and the write that fails once the client has left drops it.
    pub fn stream(
        engine: &Arc<Engine>,
        prepared: Prepared,
        mut format: Box<dyn StreamFormat>,
        admission: Admission,
        generations: &Generations,
        heartbeat: Option<Duration>,
    ) -> Response {
        let (reader, mut writer): (DuplexStream, DuplexStream) = tokio::io::duplex(Runner::STREAM_BUFFER_BYTES);
        generations.track(&prepared.request.cancel);
        let cancel: CancelOnDrop = CancelOnDrop(Arc::clone(&prepared.request.cancel));
        let body: StreamBody<DuplexStream> = StreamBody::new(reader, heartbeat, cancel);
        let failed = Arc::clone(&body.failed);
        let mut closing = generations.closing.subscribe();
        let runtime: tokio::runtime::Handle = tokio::runtime::Handle::current();
        let engine: Arc<Engine> = Arc::clone(engine);
        let statistics = generations.statistics();
        tokio::task::spawn_blocking(move || {
            let _admission: Admission = admission;
            let Prepared { request, mut parser, single_call } = prepared;
            let mut first: FirstCall = FirstCall { wanted: single_call, seen: false };
            let mut write = |frame: String| -> bool {
                // A failed write can leave a partial event. Appending an
                // error or a completion to it would corrupt the stream.
                if failed.load(Ordering::Relaxed) {
                    return false;
                }
                if !frame.is_empty()
                    && runtime.block_on(Self::write_frame(&mut writer, &mut closing, frame.as_bytes())).is_err()
                {
                    failed.store(true, Ordering::Release);
                    return false;
                }
                true
            };
            // A generation that panics (a fault of this program) must not
            // end the stream as an answer that is complete ends it.
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut send = |frame: String| -> bool { !request.cancelled() && write(frame) };
                if !send(format.start(request.prompt.len())) {
                    // Stopped before it began: the server is closing (this
                    // says so), or the client has left (the write fails).
                    write(format.error(&APIError::unavailable()));
                    return;
                }
                let mut generated: usize = 0;
                let mut result = engine.generate_events(&request, &mut |event| match event {
                    GenerationEvent::Prompt { total, cached, processed } => {
                        send(format.progress(total, cached, processed))
                    }
                    GenerationEvent::Text { text, tokens } => {
                        generated = tokens;
                        first.cut(parser.push(text)).iter().all(|e| send(format.event(e, tokens)))
                            && !first.seen
                            && !request.cancelled()
                    }
                });
                result.iter_mut().for_each(|result| first.settle(result));
                statistics.record(&result);
                // What ends the stream is written whatever was asked of the
                // generation since (a client that left reads nothing, and
                // the write fails): a stream ends with its last event or
                // with an error, never with neither.
                match result {
                    // Stopped from outside: by the client leaving, or by
                    // the server closing, which this says.
                    Ok(result) if result.finish_reason == FinishReason::Cancelled => {
                        write(format.error(&APIError::unavailable()));
                    }
                    Ok(result) => {
                        if first.cut(parser.finish()).iter().all(|e| write(format.event(e, generated))) {
                            write(format.finish(&result));
                        }
                    }
                    Err(e) => {
                        write(format.error(&APIError::from(e)));
                    }
                }
            }));
            if run.is_err() {
                write(format.error(&APIError::internal("the generation failed")));
            }
        });
        Response::new(200)
            .with_header("content-type", "text/event-stream")
            .with_header("cache-control", "no-cache")
            .with_body(Body::Stream(BodyStream::new(body, None)))
    }
}

/// The body of an answer that is whole, with the place its request holds:
/// the place stays taken until the answer is sent (or the client is gone),
/// so that answers nobody reads are as few as the places.
pub struct HeldBody {
    _admission: Admission,
    answer: String,
    sent: usize,
}

impl HeldBody {
    pub fn new(answer: String, admission: Admission) -> HeldBody {
        HeldBody { _admission: admission, answer, sent: 0 }
    }

    /// A 200 with the JSON `answer`, which holds `admission` while it is
    /// sent.
    pub fn response(answer: String, admission: Admission) -> Response {
        let length: u64 = answer.len() as u64;
        Response::new(200)
            .with_header("content-type", "application/json")
            .with_body(Body::Stream(BodyStream::new(HeldBody::new(answer, admission), Some(length))))
    }
}

impl AsyncRead for HeldBody {
    fn poll_read(mut self: Pin<&mut Self>, _cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        // (Nothing more to copy is the end of the body.)
        let count: usize = buf.remaining().min(self.answer.len() - self.sent);
        buf.put_slice(&self.answer.as_bytes()[self.sent..self.sent + count]);
        self.sent += count;
        Poll::Ready(Ok(()))
    }
}

/// The time since a waiting response last sent anything.
pub struct Idle {
    interval: Option<Duration>,
    sleep: Pin<Box<tokio::time::Sleep>>,
}

impl Idle {
    /// Counts from now, in intervals of `interval`; `None` never passes.
    pub fn new(interval: Option<Duration>) -> Idle {
        Idle { interval, sleep: Box::pin(tokio::time::sleep(interval.unwrap_or(Duration::ZERO))) }
    }

    /// Something was sent: the interval starts again.
    pub fn reset(&mut self) {
        // (An interval past the end of time never passes: the sleep stays
        // where `sleep` put it for such an interval.)
        if let Some(deadline) = self.interval.and_then(|interval| tokio::time::Instant::now().checked_add(interval)) {
            self.sleep.as_mut().reset(deadline);
        }
    }

    /// Whether the interval has passed with nothing sent; if not, `cx` is
    /// woken when it has.
    pub fn passed(&mut self, cx: &mut Context<'_>) -> bool {
        self.interval.is_some() && self.sleep.as_mut().poll(cx).is_ready()
    }
}

/// The body of an event stream: the events its source writes, and
/// [`SSE::KEEP_ALIVE`] between events while none comes.
pub struct StreamBody<R> {
    _cancel: CancelOnDrop,
    reader: R,
    /// The writer abandoned an incomplete response during shutdown.
    failed: Arc<AtomicBool>,
    idle: Idle,
    /// The last two bytes sent: an event ends with an empty line, and only
    /// after one may a comment go (at the start too).
    tail: [u8; 2],
}

impl<R: AsyncRead + Unpin> StreamBody<R> {
    /// What `reader` gives, with a comment after every `heartbeat` (if
    /// any) in which nothing was sent. `cancel` drops with the body.
    pub fn new(reader: R, heartbeat: Option<Duration>, cancel: CancelOnDrop) -> StreamBody<R> {
        StreamBody { _cancel: cancel, reader, failed: Arc::default(), idle: Idle::new(heartbeat), tail: *b"\n\n" }
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for StreamBody<R> {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let before: usize = buf.filled().len();
        if let Poll::Ready(result) = Pin::new(&mut self.reader).poll_read(cx, buf) {
            match buf.filled()[before..] {
                [] => {}
                [last] => self.tail = [self.tail[1], last],
                [.., a, b] => self.tail = [a, b],
            }
            if buf.filled().len() > before {
                self.idle.reset();
            } else if result.is_ok() && buf.remaining() > 0 && self.failed.load(Ordering::Acquire) {
                return Poll::Ready(Err(io::ErrorKind::UnexpectedEof.into()));
            }
            return Poll::Ready(result);
        }
        if self.tail == *b"\n\n" && buf.remaining() >= SSE::KEEP_ALIVE.len() && self.idle.passed(cx) {
            buf.put_slice(SSE::KEEP_ALIVE);
            self.idle.reset();
            return Poll::Ready(Ok(()));
        }
        Poll::Pending
    }
}

/// The body of an answer that is still being made: white space while it
/// is, then the JSON.
pub struct PendingBody {
    _cancel: CancelOnDrop,
    answer: oneshot::Receiver<Result<String, APIError>>,
    idle: Idle,
    /// The JSON, once there, and how much of it was sent.
    ready: Option<(String, usize)>,
    /// There will be no JSON: the body ended in an error, and stays ended.
    failed: bool,
}

impl PendingBody {
    /// A space after every `heartbeat` in which nothing was sent, until
    /// `answer` gives the JSON, which ends the body. An error instead of
    /// the JSON (or no answer at all) ends the body in an error: its status
    /// was sent long ago, and a body cut short is what is left to say that
    /// it is not an answer. `cancel` drops with the body.
    pub fn new(
        answer: oneshot::Receiver<Result<String, APIError>>,
        heartbeat: Duration,
        cancel: CancelOnDrop,
    ) -> PendingBody {
        PendingBody { _cancel: cancel, answer, idle: Idle::new(Some(heartbeat)), ready: None, failed: false }
    }
}

impl AsyncRead for PendingBody {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        if self.failed {
            return Poll::Ready(Err(io::Error::other("the generation failed")));
        }
        if self.ready.is_none() {
            match Pin::new(&mut self.answer).poll(cx) {
                Poll::Ready(Ok(Ok(json))) => self.ready = Some((json, 0)),
                Poll::Ready(Ok(Err(error))) => {
                    self.failed = true;
                    return Poll::Ready(Err(io::Error::other(error.message)));
                }
                Poll::Ready(Err(_)) => {
                    self.failed = true;
                    return Poll::Ready(Err(io::Error::other("the generation ended without a result")));
                }
                Poll::Pending => {
                    if buf.remaining() > 0 && self.idle.passed(cx) {
                        buf.put_slice(b" ");
                        self.idle.reset();
                        return Poll::Ready(Ok(()));
                    }
                    return Poll::Pending;
                }
            }
        }
        // (Nothing more to copy is the end of the body.)
        let (json, sent) = self.ready.as_mut().expect("set above");
        let count: usize = buf.remaining().min(json.len() - *sent);
        buf.put_slice(&json.as_bytes()[*sent..*sent + count]);
        *sent += count;
        Poll::Ready(Ok(()))
    }
}

/// Sets a cancel flag when dropped: tied to a request handler or to a
/// response body, it cancels the generation when the server drops either
/// (it closes, or the client left).
pub struct CancelOnDrop(pub Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// The generations a server runs, so that closing the server can stop them
/// rather than wait for answers nobody will read.
#[derive(Default)]
pub struct Generations {
    running: Mutex<Vec<Weak<AtomicBool>>>,
    /// The first shutdown deadline is shared by all streams, including
    /// those still starting as the server closes.
    closing: watch::Sender<Option<Instant>>,
    statistics: Arc<Statistics>,
}

impl Generations {
    /// Grace period for connections to drain their last bytes.
    pub const DRAIN_TIMEOUT: Duration = Duration::from_secs(10);

    pub fn new() -> Generations {
        Generations::default()
    }

    /// The sums over those that are over.
    pub fn statistics(&self) -> Arc<Statistics> {
        Arc::clone(&self.statistics)
    }

    /// Have a request stopped when the server closes.
    pub fn track(&self, cancel: &Arc<AtomicBool>) {
        let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if self.closing.borrow().is_some() {
            cancel.store(true, Ordering::Relaxed);
            return;
        }
        running.retain(|flag| flag.strong_count() > 0);
        running.push(Arc::downgrade(cancel));
    }

    /// Stop every generation, running or yet to start. Wake writers that
    /// were already blocked in the pipe when cancellation was requested.
    pub fn cancel(&self) {
        let mut running = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if self.closing.borrow().is_some() {
            return;
        }
        for flag in running.drain(..).filter_map(|flag| flag.upgrade()) {
            flag.store(true, Ordering::Relaxed);
        }
        self.closing.send_replace(Some(Instant::now() + Self::DRAIN_TIMEOUT));
    }
}

/// A place among the generations the server accepts at once (running or
/// waiting for the engine). Dropping it frees the place.
pub struct Admission {
    count: Arc<AtomicUsize>,
}

impl Admission {
    /// A blocking task can keep running after its async caller goes
    /// away. Move the place into the task and return it with the result
    /// so it covers both preparation and the rest of the request.
    pub(crate) async fn prepare<T: Send + 'static>(
        self,
        task: impl FnOnce() -> Result<T, APIError> + Send + 'static,
    ) -> Result<(T, Self), APIError> {
        tokio::task::spawn_blocking(move || Ok((task()?, self))).await.map_err(|_| APIError::panicked())?
    }

    /// Take a place if fewer than `limit` are taken.
    pub fn acquire(count: &Arc<AtomicUsize>, limit: usize) -> Result<Admission, APIError> {
        let mut taken: usize = count.load(Ordering::Acquire);
        loop {
            if taken >= limit {
                return Err(APIError::overloaded());
            }
            match count.compare_exchange_weak(taken, taken + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(Admission { count: Arc::clone(count) }),
                Err(now) => taken = now,
            }
        }
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::{Admission, Generations, Instant, Runner};
    use std::io;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn cancellation_keeps_a_place_until_blocking_preparation_exits() {
        use std::time::Duration;
        let count = Arc::new(AtomicUsize::new(0));
        let slot = Admission::acquire(&count, 1).unwrap();
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let requester = tokio::spawn(slot.prepare(move || {
            entered.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok(())
        }));
        started.await.unwrap();
        requester.abort();
        assert!(requester.await.is_err());
        assert!(Admission::acquire(&count, 1).is_err());
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while count.load(Ordering::Acquire) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let slot = Admission::acquire(&count, 1).unwrap();
        let (value, held) = slot.prepare(|| Ok(37)).await.unwrap();
        assert_eq!(value, 37);
        assert!(Admission::acquire(&count, 1).is_err());
        drop(held);
        let slot = Admission::acquire(&count, 1).unwrap();
        assert!(slot.prepare(|| Err::<(), _>(super::APIError::invalid("over limit"))).await.is_err());
        assert_eq!(count.load(Ordering::Acquire), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_wakes_writers_and_repeated_shutdown_does_not_reset_the_deadline() {
        let generations = Generations::new();
        let count = Arc::new(AtomicUsize::new(0));
        let admission = Admission::acquire(&count, 1).unwrap();
        let (mut reader, mut writer) = tokio::io::duplex(1);
        let mut closing = generations.closing.subscribe();
        let write = tokio::spawn(async move {
            let _admission = admission;
            Runner::write_frame(&mut writer, &mut closing, b"abc").await
        });
        // Observe a partial frame, then stop reading. Even a long period
        // of backpressure must not interrupt an open server's stream.
        assert_eq!(reader.read_u8().await.unwrap(), b'a');
        tokio::time::advance(Generations::DRAIN_TIMEOUT * 100).await;
        assert!(!write.is_finished());
        let start = Instant::now();
        generations.cancel();
        tokio::time::advance(Generations::DRAIN_TIMEOUT / 2).await;
        generations.cancel();
        assert_eq!(count.load(Ordering::Acquire), 1);
        let error = tokio::time::timeout(Generations::DRAIN_TIMEOUT, write).await.unwrap().unwrap().unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert_eq!(start.elapsed(), Generations::DRAIN_TIMEOUT);
        assert_eq!(count.load(Ordering::Acquire), 0);
        assert_eq!(reader.read_u8().await.unwrap(), b'b');
    }

    #[tokio::test(start_paused = true)]
    async fn shutdown_preserves_partial_writes_while_the_reader_drains() {
        let generations = Generations::new();
        let (mut reader, mut writer) = tokio::io::duplex(1);
        let mut closing = generations.closing.subscribe();
        let write = tokio::spawn(async move { Runner::write_frame(&mut writer, &mut closing, b"abcdef").await });
        assert_eq!(reader.read_u8().await.unwrap(), b'a');
        generations.cancel();
        tokio::time::advance(Generations::DRAIN_TIMEOUT / 2).await;
        let mut tail = String::new();
        reader.read_to_string(&mut tail).await.unwrap();
        write.await.unwrap().unwrap();
        assert_eq!(tail, "bcdef");

        // A late stream uses the server's original deadline.
        let (reader, mut writer) = tokio::io::duplex(1);
        let start = Instant::now();
        let error = Runner::write_frame(&mut writer, &mut generations.closing.subscribe(), b"xy").await.unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert_eq!(start.elapsed(), Generations::DRAIN_TIMEOUT / 2);
        drop(reader);
    }
}
