//! ErtLM's HTTP API server, built on soyokaze: ErtLM's own REST API
//! (`/api/v1/…`), an OpenAI-compatible API (`/v1/chat/completions`,
//! `/v1/completions`, `/v1/models`) and an Anthropic-compatible API
//! (`/v1/messages`, `/v1/messages/count_tokens`).

pub mod anthropic;
pub mod errors;
pub mod native;
pub mod openai;
pub mod params;
pub mod runner;
pub mod server;
pub mod statistics;
pub mod ui;

pub use errors::{APIError, APIErrorKind, Dialect};
pub use runner::Generations;
pub use server::{APIServer, ServerOptions};
