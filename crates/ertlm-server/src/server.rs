use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};
use soyokaze::{
    Body, Handler, Headers, JSONResponse, Method, Port, Request, Response, Server, ServerConfig, ServerHandle, Version,
};

use ertlm::{Engine, GenerationResult, SamplerConfig};
use ertlm_chat::{Conversation, PlainParser};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::anthropic::{Anthropic, AnthropicRequest, AnthropicStream};
use crate::errors::{APIError, Dialect};
use crate::native::{Native, NativeChatRequest, NativeGenerateRequest, NativePrompt, NativeStream};
use crate::openai::{OpenAI, OpenAIChatRequest, OpenAIChatStream, OpenAICompletionRequest, OpenAICompletionStream};
use crate::params::Params;
use crate::runner::{Admission, GenerationOptions, Generations, HeldBody, Outcome, Prepared, Runner, StreamFormat};
use crate::ui::UIFile;

/// How the API server behaves.
#[derive(Clone)]
pub struct ServerOptions {
    /// The model name clients see and may send.
    pub model_id: String,
    /// Keys accepted as `Authorization: Bearer <key>` or `x-api-key: <key>`.
    /// Empty: no key is required.
    pub api_keys: Vec<String>,
    /// Sampling used where a request does not say otherwise.
    pub sampler: SamplerConfig,
    /// The largest request body accepted, in bytes. Also bounds the
    /// sum of token byte lengths accepted by the detokenization API.
    pub max_body_bytes: usize,
    /// The most JSON values a request body may hold (see
    /// [`Params::parse`]); `None`: four per token of the context (a prompt
    /// given as token ids holds one per token), and at least 65536.
    pub max_body_values: Option<usize>,
    /// The address to listen on; the IPv4 loopback address by default, so
    /// nothing beyond this machine reaches the server unless asked.
    pub address: IpAddr,
    /// The most generations accepted at once, running or waiting for the
    /// engine; more are refused with 429 (Anthropic API: 529). As many
    /// other requests that take the engine's time or a body's memory
    /// (tokenizing, counting) are accepted beside them.
    pub max_pending: usize,
    /// Without API keys: the names, besides `localhost` and addresses, that
    /// a request's `Host` may give (`*`: any). A web page can make a browser
    /// send requests to this server, and by re-pointing its own name at the
    /// server's address read the answers; such requests carry the page's
    /// name. With API keys, which no page can send, nothing is checked.
    pub allowed_hosts: Vec<String>,
    /// Without API keys: the origins, besides the server's own, whose pages
    /// and browser extensions may send requests (`*`: any), each as a
    /// browser names it (`scheme://host[:port]`, or `null`). Their requests
    /// are answered; whether a page may read the answer stays the browser's
    /// decision, and this server sends nothing that allows it.
    pub allowed_origins: Vec<String>,
    /// Seconds after which a response with nothing to send sends a byte
    /// that changes nothing (see [`Runner::respond`] and [`Runner::stream`]):
    /// how the server notices a client that left and stops generating for
    /// it. 0 sends none.
    pub heartbeat: f64,
    /// Seconds a request's body has to arrive, from when the server turns
    /// to it: a request whose body takes longer is answered 408, and gives
    /// its place back. (A body may otherwise arrive as slowly as a few
    /// hundred bytes a second, for hours, while it holds one of the
    /// places.) 0 sets no limit: a body has only to keep coming (the
    /// library's bounds: 500 bytes a second, no pause of 30 s).
    pub body_timeout: f64,
    /// Seconds one write of a response, of up to 64 KiB, may wait for its
    /// client to take it. After that the client counts as gone: its
    /// connection is closed, and its generation stopped. 0 sets no limit.
    pub write_timeout: f64,
    /// Serve the web interface at `/`. Its files say nothing of the model, so they
    /// need no key: the page asks for one.
    pub web_ui: bool,
}

// Diagnostics must never print the credentials, even with alternate Debug.
impl std::fmt::Debug for ServerOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerOptions")
            .field("model_id", &self.model_id)
            .field("api_key_count", &self.api_keys.len())
            .field("sampler", &self.sampler)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("max_body_values", &self.max_body_values)
            .field("address", &self.address)
            .field("max_pending", &self.max_pending)
            .field("allowed_hosts", &self.allowed_hosts)
            .field("allowed_origins", &self.allowed_origins)
            .field("heartbeat", &self.heartbeat)
            .field("body_timeout", &self.body_timeout)
            .field("write_timeout", &self.write_timeout)
            .field("web_ui", &self.web_ui)
            .finish()
    }
}

/// The format of an answer that is sent as it is made, if one is asked for.
type Streaming = Option<Box<dyn StreamFormat>>;
/// A request to answer a conversation, as every API gives it.
type ChatRequest = (Conversation, GenerationOptions, Streaming);

/// The HTTP API: ErtLM's REST API, the OpenAI-compatible API and the
/// Anthropic-compatible API, over one engine.
pub struct APIServer {
    engine: Arc<Engine>,
    options: Arc<ServerOptions>,
    created: u64,
    pending: Arc<AtomicUsize>,
    /// Requests beside the generations that take a place too.
    auxiliary: Arc<AtomicUsize>,
    generations: Arc<Generations>,
    /// Conversations are turned into prompts by so many at once: the text of one can take
    /// thirty times the size of its request meanwhile.
    rendering: Arc<Semaphore>,
    max_values: usize,
}

impl ServerOptions {
    pub const DEFAULT_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
    pub const DEFAULT_MAX_PENDING: usize = 8;
    /// Seconds: a client that left is noticed within about two of these.
    pub const DEFAULT_HEARTBEAT: f64 = 2.0;
    /// The shortest heartbeat, in seconds (a shorter one would send bytes
    /// as fast as they can be written).
    pub const MIN_HEARTBEAT: f64 = 0.001;
    /// Seconds: 32 MiB at 5 Mbit/s take 54.
    pub const DEFAULT_BODY_TIMEOUT: f64 = 60.0;
    pub const DEFAULT_WRITE_TIMEOUT: f64 = 30.0;

    // Only an explicit zero disables short deadlines. A positive interval
    // can round to zero at nanosecond precision. As for heartbeats, an
    // interval beyond the range of the clock has no reachable deadline.
    fn body_deadline(&self, now: Instant) -> Option<Instant> {
        if self.body_timeout == 0.0 {
            return None;
        }
        let limit = Duration::try_from_secs_f64(self.body_timeout).ok()?;
        now.checked_add(limit.max(Duration::from_nanos(1)))
    }

    /// Check API keys, generation capacity and sampling defaults.
    pub fn validate(&self) -> Result<(), String> {
        // (A request's key is trimmed, so a key with spaces around it could
        // never be given.)
        if self.api_keys.iter().any(|k| k.is_empty() || k.trim() != k) {
            return Err("an API key must not be empty or begin or end with white space".into());
        }
        if self.max_pending == 0 {
            return Err("max_pending must be at least 1".into());
        }
        if !(self.heartbeat == 0.0 || (self.heartbeat.is_finite() && self.heartbeat >= ServerOptions::MIN_HEARTBEAT)) {
            return Err(format!(
                "heartbeat {} must be 0 or a finite number of seconds >= {}",
                self.heartbeat,
                ServerOptions::MIN_HEARTBEAT
            ));
        }
        if !(self.body_timeout.is_finite() && self.body_timeout >= 0.0) {
            return Err(format!("body_timeout {} must be a finite number of seconds >= 0", self.body_timeout));
        }
        if !(self.write_timeout.is_finite() && self.write_timeout >= 0.0) {
            return Err(format!("write_timeout {} must be a finite number of seconds >= 0", self.write_timeout));
        }
        // What could never be the name of a request's host, or the origin a
        // browser names, would allow nothing: a mistake, said here.
        for host in &self.allowed_hosts {
            if host != "*" && (host.is_empty() || host.contains(['/', '@', ' ', '\t']) || host.trim() != host) {
                return Err(format!("an allowed host is a name or an address (or *), not {host:?}"));
            }
        }
        for origin in &self.allowed_origins {
            let named: bool = match origin.split_once("://") {
                Some((scheme, authority)) => {
                    !scheme.is_empty()
                        && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
                        && !authority.is_empty()
                        && !authority.contains(['/', '@', ' ', '\t'])
                }
                None => origin == "*" || origin == "null",
            };
            if !named {
                return Err(format!("an allowed origin is scheme://host[:port], null or *, not {origin:?}"));
            }
        }
        self.sampler.validate()
    }

    pub fn new(model_id: impl Into<String>) -> ServerOptions {
        ServerOptions {
            model_id: model_id.into(),
            api_keys: Vec::new(),
            sampler: SamplerConfig::default(),
            max_body_bytes: ServerOptions::DEFAULT_MAX_BODY_BYTES,
            max_body_values: None,
            address: IpAddr::V4(Ipv4Addr::LOCALHOST),
            max_pending: ServerOptions::DEFAULT_MAX_PENDING,
            allowed_hosts: Vec::new(),
            allowed_origins: Vec::new(),
            heartbeat: ServerOptions::DEFAULT_HEARTBEAT,
            body_timeout: ServerOptions::DEFAULT_BODY_TIMEOUT,
            write_timeout: ServerOptions::DEFAULT_WRITE_TIMEOUT,
            web_ui: true,
        }
    }

    /// The name or address a `Host` field (or an origin's authority) gives,
    /// without its port, in lower case and without a trailing dot.
    pub fn host_name(authority: &str) -> String {
        let authority: &str = authority.trim();
        let name: &str = match authority.strip_prefix('[') {
            // An IPv6 address in brackets, then perhaps a port.
            Some(rest) => rest.split_once(']').map_or(rest, |(address, _)| address),
            None => match authority.rsplit_once(':') {
                Some((name, port)) if !name.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) => name,
                _ => authority,
            },
        };
        name.trim_end_matches('.').to_ascii_lowercase()
    }

    /// Whether a request sent to `host` (a `Host` field) is taken without
    /// API keys: an address, which no name can be made to mean; this
    /// machine's own name; or a name the options allow.
    pub fn host_allowed(&self, host: &str) -> bool {
        let name: String = ServerOptions::host_name(host);
        name.parse::<IpAddr>().is_ok()
            || name == "localhost"
            || name.ends_with(".localhost")
            || self.allowed_hosts.iter().any(|allowed| allowed == "*" || ServerOptions::host_name(allowed) == name)
    }

    /// Whether a request from `origin` (an `Origin` field), sent to `host`
    /// (its `Host` field, if it has one), is taken without API keys: from
    /// the server's own origin, or from one the options allow.
    ///
    /// The server's own origin is any whose host and port are the
    /// request's `Host`, under whatever scheme: behind a proxy that speaks
    /// TLS for it, the pages of this very host are `https` ones. (No other
    /// server answers under that host and port, and the `Host` itself was
    /// checked.)
    pub fn origin_allowed(&self, origin: &str, host: Option<&str>) -> bool {
        let origin: &str = origin.trim();
        // `scheme://host[:port]`; `null` for a page that hides its own.
        let own: bool = match (origin.split_once("://"), host) {
            (Some((_, authority)), Some(host)) => authority.eq_ignore_ascii_case(host.trim()),
            _ => false,
        };
        own || self.allowed_origins.iter().any(|allowed| allowed == "*" || allowed.trim().eq_ignore_ascii_case(origin))
    }

    /// Refuse a request for another model than the one served.
    fn check_model(&self, body: &Map<String, Value>) -> Result<(), APIError> {
        match body.get("model") {
            None | Some(Value::Null) => Ok(()),
            Some(Value::String(m)) if *m == self.model_id => Ok(()),
            Some(Value::String(m)) => {
                Err(APIError::not_found(format!("model {m:?} is not served here (serving {:?})", self.model_id)))
            }
            Some(_) => Err(APIError::invalid("model must be a string")),
        }
    }
}

impl Handler for APIServer {
    async fn on_request(&self, mut request: Request) -> Response {
        let path: String = request.path().to_string();
        let dialect: Dialect = APIServer::dialect(&path, &request.headers);
        let answer: Result<Response, APIError> = self.route(&mut request, &path).await;
        self.discard(&mut request).await;
        answer.unwrap_or_else(|error| error.response(dialect))
    }
}

impl APIServer {
    /// See `rendering`.
    const RENDERING: usize = 2;
    /// The library's limit for a body, which it refuses without a word and by closing the
    /// connection. This server refuses far smaller ones itself.
    const LIBRARY_BODY_BYTES: u64 = 1 << 50;

    pub fn new(engine: Arc<Engine>, options: ServerOptions) -> Result<APIServer, String> {
        options.validate()?;
        let max_values: usize =
            options.max_body_values.unwrap_or_else(|| engine.context_length().saturating_mul(4).max(65536));
        Ok(APIServer {
            engine,
            options: Arc::new(options),
            created: Runner::now(),
            pending: Arc::new(AtomicUsize::new(0)),
            auxiliary: Arc::new(AtomicUsize::new(0)),
            generations: Arc::new(Generations::new()),
            rendering: Arc::new(Semaphore::new(APIServer::RENDERING)),
            max_values,
        })
    }

    /// How many generations are admitted now.
    pub fn pending(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.pending)
    }

    /// Whether a server with these options can listen on a port, found before a model is
    /// loaded for minutes.
    pub fn check_port(options: &ServerOptions, port: u16) -> Result<(), soyokaze::Error> {
        let config: ServerConfig = ServerConfig { address: options.address, ..ServerConfig::default() };
        // (Not shared with a program that would share its own.)
        Server::new(config).open_with(&Port::TCP(port), false).map(drop)
    }

    /// The generations this server runs: [`Generations::cancel`] stops them
    /// when the server is about to close.
    pub fn generations(&self) -> Arc<Generations> {
        Arc::clone(&self.generations)
    }

    /// A place among the generations, taken before the request's body is
    /// read: what is refused for lack of one costs no memory.
    fn admit(&self) -> Result<Admission, APIError> {
        Admission::acquire(&self.pending, self.options.max_pending)
    }

    /// A place among the other requests that take time or memory.
    fn admit_auxiliary(&self) -> Result<Admission, APIError> {
        Admission::acquire(&self.auxiliary, self.options.max_pending)
    }

    fn heartbeat(&self) -> Option<Duration> {
        // (A number of seconds no `Duration` holds is no heartbeat either.)
        Duration::try_from_secs_f64(self.options.heartbeat).ok().filter(|interval| !interval.is_zero())
    }

    /// The heartbeat of an answer that is one JSON document, to a request
    /// of `version`: none over HTTP/1.0. Such an answer is sent as it is
    /// made once it takes longer than a heartbeat, and one that then fails
    /// ends short; HTTP/1.0 ends a body of unknown length by closing the
    /// connection, so its client could not tell the two apart.
    fn waiting_heartbeat(&self, version: Version) -> Option<Duration> {
        self.heartbeat().filter(|_| version != Version::V1_0)
    }

    /// Take, and let go of, what a client still sends of a body that was
    /// not read, before it is answered. The connection closes after such an
    /// answer; closed on what the client wrote meanwhile, it is reset,
    /// and the client may never read the answer. Held in no memory, for as long
    /// as a body has to arrive; a client that waits to be told to send
    /// (`Expect: 100-continue`) is not asked to.
    async fn discard(&self, request: &mut Request) {
        let expects: bool = request.headers.get_all("expect").any(|e| e.trim().eq_ignore_ascii_case("100-continue"));
        if expects || !matches!(request.body, Some(Body::Stream(_))) {
            return;
        }
        let Some(Body::Stream(stream)) = request.body.take() else { return };
        let Ok(mut incoming) = stream.into_incoming() else { return };
        // (Without a limit of the server's own, the library's slowest rate.)
        incoming.deadline(self.options.body_deadline(Instant::now()));
        while let Some(Ok(_)) = incoming.next().await {}
    }

    /// Serve on `ports` until the returned handle is closed.
    pub async fn serve(self, ports: &[Port]) -> Result<ServerHandle, soyokaze::Error> {
        let mut config: ServerConfig = ServerConfig { address: self.options.address, ..ServerConfig::default() };
        // A generation can stream for longer than any fixed limit.
        config.limits.message.send_timeout = 0.0;
        config.limits.message.write_timeout = self.options.write_timeout;
        // The library reads a body of up to this size before it asks the handler, and closes the
        // connection without a word when that takes too long. Now it does so only with one that is there already.
        config.limits.message.inline_body_size = 0;
        if self.options.body_timeout > 0.0 {
            // (The one limit, then: the library's own would end a body earlier.)
            config.limits.message.min_body_rate = 0;
            config.limits.message.read_timeout = config.limits.message.read_timeout.max(self.options.body_timeout);
        }
        // HTTP/2 has no time limit for a client that stops reading one of its streams: a few of them
        // would hold every place for hours. (Browsers do not speak it without TLS.)
        config.versions = vec![Version::V1_1];
        config.limits.message.max_message_body_size = APIServer::LIBRARY_BODY_BYTES;
        config.limits.message.max_message_size = APIServer::LIBRARY_BODY_BYTES;
        config.limits.message.max_decompressed_body_size = self.options.max_body_bytes as u64;
        Server::new(config).serve(self, ports).await
    }

    /// Which API's error format a path answers in.
    pub fn dialect(path: &str, headers: &Headers) -> Dialect {
        if path.starts_with("/api/") {
            Dialect::ErtLM
        } else if path.starts_with("/v1/messages")
            || (path.starts_with("/v1/models") && headers.get("anthropic-version").is_some())
        {
            Dialect::Anthropic
        } else {
            Dialect::OpenAI
        }
    }

    /// Which of the configured keys `offered` is. Each is compared in constant time, and all
    /// of them are: how long it takes tells nothing of a key.
    fn key_of(&self, offered: &str) -> Option<usize> {
        self.options.api_keys.iter().enumerate().fold(None, |found, (index, key)| {
            let same_length: bool = key.len() == offered.len();
            let difference: u8 = key.bytes().zip(offered.bytes()).fold(0, |d, (a, b)| d | (a ^ b));
            if same_length && difference == 0 && !offered.is_empty() { Some(index) } else { found }
        })
    }

    /// The configured key that the request carries, if it carries one.
    fn key(&self, headers: &Headers) -> Option<usize> {
        let [bearer, header] = APIServer::keys_offered(headers).map(|key| key.and_then(|key| self.key_of(key)));
        bearer.or(header)
    }

    /// With API keys, refuse a request that carries none of them.
    fn check_key(&self, headers: &Headers) -> Result<(), APIError> {
        if self.options.api_keys.is_empty() || self.key(headers).is_some() {
            return Ok(());
        }
        let [bearer, _] = APIServer::keys_offered(headers);
        Err(APIError::unauthorized(bearer.is_some()))
    }

    /// What the sequences of a request's prompt are shared by: the clients that use the same key.
    /// (Without keys all clients are one.)
    fn cache_scope(&self, headers: &Headers) -> u64 {
        self.key(headers).map_or(0, |key| key as u64 + 1)
    }

    /// The keys a request offers, as a bearer token and as `x-api-key` (either is enough).
    fn keys_offered(headers: &Headers) -> [Option<&str>; 2] {
        // The scheme is case-insensitive (RFC 9110 section 11.1).
        let bearer: Option<&str> = headers
            .get("authorization")
            .and_then(|v| v.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, credentials)| credentials.trim());
        let header: Option<&str> = headers.get("x-api-key").map(str::trim);
        [bearer, header]
    }

    /// Without API keys, refuse what a web page may have made a browser
    /// send: a request from another origin (browsers name it), and one for
    /// a host name this server does not go by (a page that re-pointed its
    /// own name at this address).
    fn check_browser(&self, headers: &Headers) -> Result<(), APIError> {
        // Every field of the name is read: one that is not text, or a
        // second one, is not what a browser sends, and is no way around
        // the first.
        let unreadable = |name: &str| {
            APIError::forbidden(format!(
                "this server has no API keys and does not answer a request whose {name} is not text"
            ))
        };
        let hosts: Vec<&str> = headers.get_all_utf8("host").ok_or_else(|| unreadable("Host"))?.collect();
        if let Some(host) = hosts.iter().find(|host| !self.options.host_allowed(host)) {
            return Err(APIError::forbidden(format!(
                "this server has no API keys and is not known as {:?}; reach it by its address, or start it with \
                 that name as an allowed host",
                ServerOptions::host_name(host)
            )));
        }
        let host: Option<&str> = hosts.first().copied();
        let origins = headers.get_all_utf8("origin").ok_or_else(|| unreadable("Origin"))?;
        for origin in origins {
            if !self.options.origin_allowed(origin, host) {
                return Err(APIError::forbidden(format!(
                    "this server has no API keys and does not answer requests from the origin {:?}; start it with \
                     that origin allowed",
                    origin.trim()
                )));
            }
        }
        Ok(())
    }

    /// The bytes of a request's body.
    async fn body(&self, request: &mut Request) -> Result<Vec<u8>, APIError> {
        let limit: usize = self.options.max_body_bytes;
        // (One that says it is too long is let go of by `discard`.)
        if request.body.as_ref().and_then(Body::len).is_some_and(|bytes| bytes > limit) {
            return Err(APIError::too_large(limit));
        }
        let failed = |error: soyokaze::Error| match error {
            soyokaze::Error::Limit(_) => APIError::too_large(limit),
            soyokaze::Error::Timeout(_) => APIError::timeout(),
            other => APIError::invalid(format!("the request body could not be read: {other}")),
        };
        // Taken out of the request, so that it is gone once it is parsed.
        let mut body: Body = match request.body.take() {
            None => return Ok(Vec::new()),
            Some(Body::Stream(stream)) => match stream.into_incoming() {
                Ok(mut incoming) => {
                    incoming.deadline(self.options.body_deadline(Instant::now()));
                    let mut bytes: Vec<u8> = Vec::new();
                    while let Some(piece) = incoming.next().await {
                        let piece = piece.map_err(failed)?;
                        if bytes.len() + piece.len() > limit {
                            drop(bytes);
                            // As in `discard`: a client that still sends would not read why.
                            while let Some(Ok(_)) = incoming.next().await {}
                            return Err(APIError::too_large(limit));
                        }
                        bytes.extend_from_slice(&piece);
                    }
                    return Ok(bytes);
                }
                Err(stream) => Body::Stream(stream),
            },
            Some(body) => body,
        };
        body.read_in(limit as u64).await.map_err(failed)?;
        let bytes =
            body.bytes().await.map_err(|e| APIError::invalid(format!("the request body could not be read: {e}")))?;
        if bytes.len() > limit {
            return Err(APIError::too_large(limit));
        }
        Ok(bytes.into())
    }

    /// Read a request's body and make something of it, on a blocking thread, which holds the place
    /// meanwhile: many megabytes of JSON take long to read, and the streams of others wait for no thread then.
    async fn prepare<T: Send + 'static>(
        &self,
        request: &mut Request,
        admission: Admission,
        task: impl FnOnce(Map<String, Value>) -> Result<T, APIError> + Send + 'static,
    ) -> Result<(T, Admission), APIError> {
        let bytes: Vec<u8> = self.body(request).await?;
        let max_values: usize = self.max_values;
        admission
            .prepare(move || {
                let body: Map<String, Value> = Params::parse(&bytes, max_values)?;
                drop(bytes);
                task(body)
            })
            .await
    }

    fn json(value: Value) -> Response {
        JSONResponse::new(value.to_string())
    }

    /// A path segment with its percent-encoding undone, if it is valid
    /// (RFC 3986 section 2.1) and UTF-8.
    fn decoded(segment: &str) -> Option<String> {
        let mut bytes: Vec<u8> = Vec::with_capacity(segment.len());
        let mut rest: &[u8] = segment.as_bytes();
        while let Some((first, tail)) = rest.split_first() {
            if *first == b'%' {
                let digits: &str = std::str::from_utf8(tail.get(..2)?).ok()?;
                bytes.push(
                    u8::from_str_radix(digits, 16).ok().filter(|_| digits.bytes().all(|b| b.is_ascii_hexdigit()))?,
                );
                rest = &tail[2..];
            } else {
                bytes.push(*first);
                rest = tail;
            }
        }
        String::from_utf8(bytes).ok()
    }

    /// The method a path takes, for the paths there are.
    fn method_of(path: &str) -> Option<Method> {
        match path {
            "/api/v1/health" | "/api/v1/model" | "/api/v1/status" | "/v1/models" => Some(Method::GET),
            "/api/v1/tokenize"
            | "/api/v1/detokenize"
            | "/api/v1/generate"
            | "/api/v1/chat"
            | "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/messages"
            | "/v1/messages/count_tokens" => Some(Method::POST),
            _ if path.starts_with("/v1/models/") => Some(Method::GET),
            _ => None,
        }
    }

    async fn route(&self, request: &mut Request, path: &str) -> Result<Response, APIError> {
        if let Method::Other(_) = request.method {
            return Err(APIError::method_not_implemented(request.method));
        }
        let file: Option<UIFile> = if self.options.web_ui { UIFile::at(path) } else { None };
        let Some(method) = APIServer::method_of(path).or(file.as_ref().map(|_| Method::GET)) else {
            // (Not before the key is checked: what paths exist is the
            // server's to tell those it serves.)
            self.check_key(&request.headers)?;
            return Err(APIError::not_found(format!("no endpoint at {path}")));
        };
        // What takes GET takes HEAD (RFC 9110 section 9.3.2): the same
        // answer, which goes out without its content.
        let takes = |method: Method, asked: Method| -> bool {
            asked == method || (method == Method::GET && asked == Method::HEAD)
        };
        let allow = |method: Method| -> &'static str { if method == Method::GET { "GET, HEAD" } else { "POST" } };
        if path == "/api/v1/health" || file.is_some() {
            if !takes(Method::GET, request.method) {
                return Err(APIError::method_not_allowed(allow(Method::GET)));
            }
            if let Some(file) = file {
                return Ok(file.response());
            }
            // A device that failed does not come back: whoever watches the server
            // has to start it again.
            let (status, word) = if self.engine.failure().is_some() { (503, "failed") } else { (200, "ok") };
            let mut response: Response = APIServer::json(json!({"status": word}));
            response.status_code = status;
            return Ok(response);
        }
        self.check_key(&request.headers)?;
        if self.options.api_keys.is_empty() {
            self.check_browser(&request.headers)?;
        }
        if !takes(method, request.method) {
            return Err(APIError::method_not_allowed(allow(method)));
        }
        let id: &str = &self.options.model_id;
        let anthropic: bool = request.headers.get("anthropic-version").is_some();
        match path {
            "/api/v1/model" => {
                Ok(APIServer::json(Native::info(id, self.engine.info(), &self.engine, &self.options.sampler)))
            }
            "/api/v1/status" => {
                let mut status: Value = self.generations.statistics().json();
                status["pending"] = json!(self.pending.load(Ordering::Relaxed));
                status["max_pending"] = json!(self.options.max_pending);
                Ok(APIServer::json(status))
            }
            "/api/v1/tokenize" => self.tokenize(request).await,
            "/api/v1/detokenize" => self.detokenize(request).await,
            "/api/v1/generate" => self.native_generate(request).await,
            "/api/v1/chat" => self.native_chat(request).await,
            "/v1/models" => Ok(APIServer::json(if anthropic {
                Anthropic::models(id, self.created)
            } else {
                OpenAI::models(id, self.created)
            })),
            "/v1/chat/completions" => self.openai_chat(request).await,
            "/v1/completions" => self.openai_completion(request).await,
            "/v1/messages" => self.anthropic_messages(request).await,
            "/v1/messages/count_tokens" => self.count_tokens(request).await,
            _ => {
                // `/v1/models/{id}`, the id percent-encoded as a path segment is.
                let wanted: &str = &path["/v1/models/".len()..];
                if APIServer::decoded(wanted).as_deref() != Some(id) {
                    return Err(APIError::not_found(format!("model {wanted:?} is not served here")));
                }
                Ok(APIServer::json(if anthropic {
                    Anthropic::model(id, self.created)
                } else {
                    OpenAI::model(id, self.created)
                }))
            }
        }
    }

    async fn tokenize(&self, request: &mut Request) -> Result<Response, APIError> {
        // Serialize directly into the response string to avoid a
        // second copy of the token array or its JSON representation.
        #[derive(serde::Serialize)]
        struct Tokenized {
            tokens: Vec<u32>,
        }
        let engine: Arc<Engine> = Arc::clone(&self.engine);
        let task = move |mut body: Map<String, Value>| {
            let text = match body.remove("text") {
                Some(Value::String(s)) => s,
                None | Some(Value::Null) => return Err(APIError::invalid("text is required")),
                _ => return Err(APIError::invalid("text must be a string")),
            };
            let specials = Params::new(&body).bool("specials")?.unwrap_or(false);
            let tokenizer = engine.tokenizer();
            let tokens = if specials { tokenizer.encode_with_specials(&text) } else { tokenizer.encode(&text) };
            serde_json::to_string(&Tokenized { tokens }).map_err(|e| APIError::internal(e.to_string()))
        };
        let (answer, admission) = self.prepare(request, self.admit_auxiliary()?, task).await?;
        Ok(HeldBody::response(answer, admission))
    }

    async fn detokenize(&self, request: &mut Request) -> Result<Response, APIError> {
        #[derive(serde::Serialize)]
        struct Detokenized {
            text: String,
        }
        let engine: Arc<Engine> = Arc::clone(&self.engine);
        let limit: usize = self.options.max_body_bytes;
        let task = move |body: Map<String, Value>| {
            let tokens: Vec<u32> = Native::tokens(body.get("tokens").unwrap_or(&Value::Null), "tokens")?;
            drop(body);
            // A short array of IDs can name large literal tokens repeatedly.
            // Validate the expanded size before allocating the byte buffer.
            let tokenizer = engine.tokenizer();
            let mut remaining = limit;
            for &id in &tokens {
                if id as usize >= tokenizer.vocabulary_size() {
                    return Err(APIError::invalid(format!("token {id} is outside the vocabulary")));
                }
                remaining = remaining
                    .checked_sub(tokenizer.token_bytes(id).len())
                    .ok_or_else(|| APIError::invalid("decoded token bytes exceed the server's body limit"))?;
            }
            let text = tokenizer.decode(&tokens, false);
            serde_json::to_string(&Detokenized { text }).map_err(|e| APIError::internal(e.to_string()))
        };
        let (answer, admission) = self.prepare(request, self.admit_auxiliary()?, task).await?;
        Ok(HeldBody::response(answer, admission))
    }

    /// See `rendering`.
    async fn render_turn(&self) -> Option<OwnedSemaphorePermit> {
        // (The semaphore is never closed.)
        Arc::clone(&self.rendering).acquire_owned().await.ok()
    }

    async fn count_tokens(&self, request: &mut Request) -> Result<Response, APIError> {
        let admission: Admission = self.admit_auxiliary()?;
        let bytes: Vec<u8> = self.body(request).await?;
        let turn = self.render_turn().await;
        let (engine, options, max_values) = (Arc::clone(&self.engine), Arc::clone(&self.options), self.max_values);
        let (count, _admission) = admission
            .prepare(move || {
                let _turn = turn;
                let body: Map<String, Value> = Params::parse(&bytes, max_values)?;
                drop(bytes);
                options.check_model(&body)?;
                let conversation: Conversation = Anthropic::count_request(&body)?;
                drop(body);
                if !engine.has_chat() {
                    return Err(APIError::invalid("the served model has no chat template"));
                }
                Ok(engine.chat_prompt(&conversation, "")?.0.len())
            })
            .await?;
        Ok(APIServer::json(json!({"input_tokens": count})))
    }

    /// Turn a request with a conversation into a prompt: `read` finds in its body the conversation,
    /// how to answer it, and the format of a stream if one is asked for. The ids of its tool calls
    /// begin with `kind`, and are like those of no other answer: a conversation holds the calls of many.
    async fn prepare_chat(
        &self,
        request: &mut Request,
        kind: &str,
        read: impl FnOnce(&Map<String, Value>, &ServerOptions) -> Result<ChatRequest, APIError> + Send + 'static,
    ) -> Result<((Prepared, Streaming), Admission), APIError> {
        let admission: Admission = self.admit()?;
        let bytes: Vec<u8> = self.body(request).await?;
        // (Not before the body is there: a slow client would hold the turn. And not after it is read:
        // what waits is smaller as it was sent.)
        let turn = self.render_turn().await;
        let scope: u64 = self.cache_scope(&request.headers);
        let prefix: String = format!("{}_", Runner::id(kind));
        let (engine, options, max_values) = (Arc::clone(&self.engine), Arc::clone(&self.options), self.max_values);
        admission
            .prepare(move || {
                let _turn = turn;
                let body: Map<String, Value> = Params::parse(&bytes, max_values)?;
                drop(bytes);
                let (conversation, mut generation, streaming) = read(&body, &options)?;
                drop(body);
                generation.cache_scope = scope;
                Ok((Runner::chat_task(engine, conversation, generation, prefix)()?, streaming))
            })
            .await
    }

    /// Run what was prepared: answer as `streaming` says, or with `render`'s JSON of the whole.
    async fn answer(
        &self,
        request: &Request,
        ((prepared, streaming), admission): ((Prepared, Streaming), Admission),
        render: impl FnOnce(&Outcome, &GenerationResult) -> Value + Send + 'static,
    ) -> Result<Response, APIError> {
        let (engine, generations) = (&self.engine, &self.generations);
        match streaming {
            Some(format) => Ok(Runner::stream(engine, prepared, format, admission, generations, self.heartbeat())),
            None => {
                let waiting: Option<Duration> = self.waiting_heartbeat(request.version);
                Runner::respond(engine, prepared, admission, generations, waiting, render).await
            }
        }
    }

    async fn native_generate(&self, request: &mut Request) -> Result<Response, APIError> {
        let (engine, options) = (Arc::clone(&self.engine), Arc::clone(&self.options));
        let scope: u64 = self.cache_scope(&request.headers);
        let task = move |body: Map<String, Value>| {
            let mut r: NativeGenerateRequest = Native::generate_request(&body, &options.sampler)?;
            drop(body);
            r.options.cache_scope = scope;
            let prepared: Prepared = match r.prompt {
                NativePrompt::Text { text, specials } => Runner::raw_task(engine, text, specials, r.options)()?,
                NativePrompt::Tokens(tokens) => Prepared {
                    request: Runner::request(&engine, tokens, &r.options)?,
                    parser: Box::new(PlainParser),
                    single_call: false,
                },
            };
            Ok((prepared, r.stream.then(|| Box::new(NativeStream) as Box<dyn StreamFormat>)))
        };
        let prepared = self.prepare(request, self.admit()?, task).await?;
        self.answer(request, prepared, Native::response).await
    }

    async fn native_chat(&self, request: &mut Request) -> Result<Response, APIError> {
        let read = |body: &Map<String, Value>, options: &ServerOptions| -> Result<ChatRequest, APIError> {
            let r: NativeChatRequest = Native::chat_request(body, &options.sampler)?;
            Ok((r.conversation, r.options, r.stream.then(|| Box::new(NativeStream) as Box<dyn StreamFormat>)))
        };
        let prepared = self.prepare_chat(request, "call_", read).await?;
        self.answer(request, prepared, Native::response).await
    }

    async fn openai_chat(&self, request: &mut Request) -> Result<Response, APIError> {
        let max_values: usize = self.max_values;
        let read = move |body: &Map<String, Value>, options: &ServerOptions| -> Result<ChatRequest, APIError> {
            options.check_model(body)?;
            let r: OpenAIChatRequest = OpenAI::chat_request(body, &options.sampler, max_values)?;
            let format =
                || Box::new(OpenAIChatStream::new(&options.model_id, r.include_usage)) as Box<dyn StreamFormat>;
            Ok((r.conversation, r.options, r.stream.then(format)))
        };
        let prepared = self.prepare_chat(request, "call_", read).await?;
        let model: String = self.options.model_id.clone();
        self.answer(request, prepared, move |outcome, result| OpenAI::chat_response(&model, outcome, result)).await
    }

    async fn openai_completion(&self, request: &mut Request) -> Result<Response, APIError> {
        let (engine, options) = (Arc::clone(&self.engine), Arc::clone(&self.options));
        let scope: u64 = self.cache_scope(&request.headers);
        let task = move |body: Map<String, Value>| {
            options.check_model(&body)?;
            let mut r: OpenAICompletionRequest = OpenAI::completion_request(&body, &options.sampler)?;
            drop(body);
            r.options.cache_scope = scope;
            let format =
                || Box::new(OpenAICompletionStream::new(&options.model_id, r.include_usage)) as Box<dyn StreamFormat>;
            Ok((Runner::raw_task(engine, r.prompt, true, r.options)()?, r.stream.then(format)))
        };
        let prepared = self.prepare(request, self.admit()?, task).await?;
        let model: String = self.options.model_id.clone();
        let render = move |outcome: &Outcome, result: &_| OpenAI::completion_response(&model, &outcome.content, result);
        self.answer(request, prepared, render).await
    }

    async fn anthropic_messages(&self, request: &mut Request) -> Result<Response, APIError> {
        let read = |body: &Map<String, Value>, options: &ServerOptions| -> Result<ChatRequest, APIError> {
            options.check_model(body)?;
            let r: AnthropicRequest = Anthropic::request(body, &options.sampler)?;
            let format = || Box::new(AnthropicStream::new(&options.model_id)) as Box<dyn StreamFormat>;
            Ok((r.conversation, r.options, r.stream.then(format)))
        };
        let prepared = self.prepare_chat(request, "toolu_", read).await?;
        let model: String = self.options.model_id.clone();
        self.answer(request, prepared, move |outcome, result| Anthropic::response(&model, outcome, result)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_exclude_api_keys() {
        let mut options = ServerOptions::new("fixture");
        options.api_keys = vec!["first-test-key".into(), "second-test-key".into()];
        for view in [format!("{options:?}"), format!("{options:#?}")] {
            assert!(view.contains("fixture"));
            assert!(view.contains("api_key_count: 2"));
            assert!(!view.contains("test-key"));
        }
    }

    #[test]
    fn positive_body_timeout_never_rounds_to_unlimited() {
        let mut options = ServerOptions::new("fixture");
        let now = Instant::now();
        for value in [f64::MIN_POSITIVE, 1e-10, 1e-9] {
            options.body_timeout = value;
            assert_eq!(options.body_deadline(now), Some(now + Duration::from_nanos(1)));
        }
        options.body_timeout = 0.25;
        assert_eq!(options.body_deadline(now), Some(now + Duration::from_millis(250)));
        for value in [0., -0., 1e300] {
            options.body_timeout = value;
            assert_eq!(options.body_deadline(now), None);
        }
    }
}
