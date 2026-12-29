use serde_json::{Value, json};
use soyokaze::{JSONResponse, Method, Response};

use ertlm::EngineError;

/// Which API a request came through; errors are shaped the way that API's
/// clients expect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    ErtLM,
    OpenAI,
    Anthropic,
}

/// A failed request: an HTTP status, a machine-readable kind, and a message.
#[derive(Clone, Debug)]
pub struct APIError {
    pub status: u16,
    pub kind: APIErrorKind,
    pub message: String,
    /// The field that its status asks for beside the body, name and value.
    pub field: Option<(&'static str, &'static str)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum APIErrorKind {
    InvalidRequest,
    Authentication,
    /// The request is not one this server answers (see [`APIError::forbidden`]).
    Forbidden,
    NotFound,
    MethodNotAllowed,
    /// The request's method is none this server knows.
    NotImplemented,
    /// The request's body did not arrive in the time it has.
    Timeout,
    TooLarge,
    /// Too many generations are running or waiting.
    Overloaded,
    Internal,
    /// The server is closing and no longer answers, or has no memory now.
    Unavailable,
}

impl APIErrorKind {
    /// The OpenAI `error.type`.
    pub fn openai(self) -> &'static str {
        match self {
            APIErrorKind::InvalidRequest
            | APIErrorKind::MethodNotAllowed
            | APIErrorKind::NotImplemented
            | APIErrorKind::Timeout
            | APIErrorKind::TooLarge => "invalid_request_error",
            APIErrorKind::Authentication => "authentication_error",
            APIErrorKind::Forbidden => "permission_error",
            APIErrorKind::NotFound => "not_found_error",
            APIErrorKind::Overloaded => "rate_limit_exceeded",
            APIErrorKind::Internal | APIErrorKind::Unavailable => "server_error",
        }
    }

    /// The Anthropic `error.type`.
    pub fn anthropic(self) -> &'static str {
        match self {
            APIErrorKind::InvalidRequest
            | APIErrorKind::MethodNotAllowed
            | APIErrorKind::NotImplemented
            | APIErrorKind::Timeout => "invalid_request_error",
            APIErrorKind::Authentication => "authentication_error",
            APIErrorKind::Forbidden => "permission_error",
            APIErrorKind::NotFound => "not_found_error",
            APIErrorKind::TooLarge => "request_too_large",
            APIErrorKind::Overloaded => "overloaded_error",
            APIErrorKind::Internal | APIErrorKind::Unavailable => "api_error",
        }
    }

    /// ErtLM's own `error.kind`.
    pub fn ertlm(self) -> &'static str {
        match self {
            APIErrorKind::InvalidRequest => "invalid_request",
            APIErrorKind::Authentication => "authentication",
            APIErrorKind::Forbidden => "forbidden",
            APIErrorKind::NotFound => "not_found",
            APIErrorKind::MethodNotAllowed => "method_not_allowed",
            APIErrorKind::NotImplemented => "not_implemented",
            APIErrorKind::Timeout => "timeout",
            APIErrorKind::TooLarge => "too_large",
            APIErrorKind::Overloaded => "overloaded",
            APIErrorKind::Internal => "internal",
            APIErrorKind::Unavailable => "unavailable",
        }
    }
}

impl APIError {
    fn new(status: u16, kind: APIErrorKind, message: impl Into<String>) -> APIError {
        APIError { status, kind, message: message.into(), field: None }
    }

    pub fn invalid(message: impl Into<String>) -> APIError {
        APIError::new(400, APIErrorKind::InvalidRequest, message)
    }

    pub fn not_found(message: impl Into<String>) -> APIError {
        APIError::new(404, APIErrorKind::NotFound, message)
    }

    /// The same error with `name: value` among the fields of its answer.
    fn with_field(self, name: &'static str, value: &'static str) -> APIError {
        APIError { field: Some((name, value)), ..self }
    }

    /// 405 for a path that takes `allow` (`"GET, HEAD"`, `"POST"`), which
    /// the answer says (RFC 9110 section 15.5.6).
    pub fn method_not_allowed(allow: &'static str) -> APIError {
        APIError::new(405, APIErrorKind::MethodNotAllowed, "method not allowed").with_field("allow", allow)
    }

    /// 501 for a method no path of the server takes and HTTP itself does not
    /// define (RFC 9110 section 9.1).
    pub fn method_not_implemented(method: Method) -> APIError {
        APIError::new(501, APIErrorKind::NotImplemented, format!("this server does not know the method {method}"))
    }

    /// 401, which says how to authenticate (RFC 9110 section 15.5.2).
    /// `rejected`: a bearer token was sent, and is none of the keys; a client
    /// that sent none is told of no error (RFC 6750 section 3.1).
    pub fn unauthorized(rejected: bool) -> APIError {
        let challenge: &str =
            if rejected { "Bearer realm=\"ertlm\", error=\"invalid_token\"" } else { "Bearer realm=\"ertlm\"" };
        APIError::new(401, APIErrorKind::Authentication, "a valid API key is required")
            .with_field("www-authenticate", challenge)
    }

    /// 403: a request a server without API keys does not answer, because a
    /// web page may have made a browser send it.
    pub fn forbidden(message: impl Into<String>) -> APIError {
        APIError::new(403, APIErrorKind::Forbidden, message)
    }

    /// 408: the request's body did not arrive in the time it has. The
    /// connection closes after it, and the answer says so (RFC 9112 section 9.6).
    pub fn timeout() -> APIError {
        APIError::new(408, APIErrorKind::Timeout, "the request body did not arrive in time")
            .with_field("connection", "close")
    }

    pub fn too_large(limit: usize) -> APIError {
        APIError::new(413, APIErrorKind::TooLarge, format!("the request body exceeds {limit} bytes"))
    }

    /// 429; [`APIError::response`] makes it Anthropic's 529 for that API.
    pub fn overloaded() -> APIError {
        APIError::new(429, APIErrorKind::Overloaded, "too many requests are running or waiting; try again later")
    }

    pub fn internal(message: impl Into<String>) -> APIError {
        APIError::new(500, APIErrorKind::Internal, message)
    }

    /// 500 for a fault of this program. (What went wrong is on its standard error,
    /// and is nothing to tell a client.)
    pub fn panicked() -> APIError {
        APIError::internal("the request failed inside of the server")
    }

    /// 503 for a generation stopped before its end because the server is
    /// closing: part of an answer is not the answer.
    pub fn unavailable() -> APIError {
        APIError::new(503, APIErrorKind::Unavailable, "the generation was stopped: the server is closing")
    }

    /// The error body in `dialect`'s shape.
    pub fn body(&self, dialect: Dialect) -> Value {
        match dialect {
            Dialect::OpenAI => json!({
                "error": {"message": self.message, "type": self.kind.openai(), "param": null, "code": null}
            }),
            Dialect::Anthropic => json!({
                "type": "error",
                "error": {"type": self.kind.anthropic(), "message": self.message}
            }),
            Dialect::ErtLM => json!({"error": {"kind": self.kind.ertlm(), "message": self.message}}),
        }
    }

    pub fn response(&self, dialect: Dialect) -> Response {
        let mut response: Response = JSONResponse::new(self.body(dialect).to_string());
        response.status_code = match (self.kind, dialect) {
            (APIErrorKind::Overloaded, Dialect::Anthropic) => 529,
            _ => self.status,
        };
        if let Some((name, value)) = self.field {
            response = response.with_header(name, value);
        }
        response
    }
}

impl From<EngineError> for APIError {
    fn from(e: EngineError) -> APIError {
        match e {
            EngineError::Request(m) => APIError::invalid(m),
            EngineError::Chat(e) => APIError::invalid(e.to_string()),
            // It may fit once other requests are done.
            EngineError::OutOfMemory(m) => APIError::new(503, APIErrorKind::Unavailable, m),
            // (Where the file lies is nothing to tell a client.)
            EngineError::GGUF(_) => APIError::internal("the model file was written to while it was in use"),
            other => APIError::internal(other.to_string()),
        }
    }
}
