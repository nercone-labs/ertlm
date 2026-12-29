//! The HTTP APIs end to end, on a small random `qwen35` model with a
//! byte-level vocabulary and a ChatML template. The model's output is noise;
//! what is checked is the protocol: status codes, response shapes, stream
//! framing and error formats, as the OpenAI and Anthropic API references
//! define them.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{Value, json};
use soyokaze::{Body, BodyStream, Client, Handler, Headers, Method, Port, Request, ServerHandle};

use ertlm::{DeviceChoice, Engine, EngineConfig, SamplerConfig};
use ertlm_gguf::{GGUFArray, GGUFValue, GGUFWriter};
use ertlm_quant::GGMLType;
use ertlm_server::{APIServer, ServerOptions};
use ertlm_tokenizer::ByteLevel;

struct Fixture;

impl Fixture {
    const HIDDEN: u64 = 64;
    const FFN: u64 = 96;
    const SPECIALS: [(&'static str, i32); 5] =
        [("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<think>", 4), ("</think>", 4)];
    const TEMPLATE: &'static str = "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\
{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}";

    fn model() -> PathBuf {
        Fixture::model_with(Some(Fixture::TEMPLATE))
    }

    /// The model, with `template` as its chat template or without one.
    fn model_with(template: Option<&str>) -> PathBuf {
        let mut seed: u64 = 7;
        let mut random = |n: u64| -> Vec<u8> {
            (0..n)
                .flat_map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5) as f32 * 0.4).to_le_bytes()
                })
                .collect()
        };
        let ones = |n: u64| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
        let map: [char; 256] = ByteLevel::byte_to_char();
        let mut tokens: Vec<String> = map.iter().map(|c| c.to_string()).collect();
        let mut kinds: Vec<i32> = vec![1; 256];
        for (text, kind) in Fixture::SPECIALS {
            tokens.push(text.to_string());
            kinds.push(kind);
        }
        let vocabulary: u64 = tokens.len() as u64;
        let (h, f) = (Fixture::HIDDEN, Fixture::FFN);
        let mut w: GGUFWriter = GGUFWriter::new();
        let u = |v: u64| GGUFValue::U32(v as u32);
        w.set("general.architecture", GGUFValue::String("qwen35".into()))
            .set("general.name", GGUFValue::String("fixture".into()))
            .set("qwen35.block_count", u(2))
            .set("qwen35.context_length", u(512))
            .set("qwen35.embedding_length", u(h))
            .set("qwen35.feed_forward_length", u(f))
            .set("qwen35.attention.head_count", u(4))
            .set("qwen35.attention.head_count_kv", u(2))
            .set("qwen35.attention.key_length", u(16))
            .set("qwen35.attention.value_length", u(16))
            .set("qwen35.attention.layer_norm_rms_epsilon", GGUFValue::F32(1e-6))
            .set("qwen35.rope.dimension_count", u(4))
            .set("qwen35.rope.freq_base", GGUFValue::F32(10000.0))
            .set("qwen35.ssm.conv_kernel", u(4))
            .set("qwen35.ssm.state_size", u(8))
            .set("qwen35.ssm.group_count", u(2))
            .set("qwen35.ssm.time_step_rank", u(4))
            .set("qwen35.ssm.inner_size", u(32))
            .set("qwen35.full_attention_interval", u(2))
            .set("tokenizer.ggml.model", GGUFValue::String("gpt2".into()))
            .set("tokenizer.ggml.pre", GGUFValue::String("qwen35".into()))
            .set("tokenizer.ggml.tokens", GGUFValue::Array(GGUFArray::String(tokens)))
            .set("tokenizer.ggml.token_type", GGUFValue::Array(GGUFArray::I32(kinds)))
            .set("tokenizer.ggml.merges", GGUFValue::Array(GGUFArray::String(Vec::new())))
            .set("tokenizer.ggml.eos_token_id", u(258));
        if let Some(template) = template {
            w.set("tokenizer.chat_template", GGUFValue::String(template.into()));
        }
        let mut put = |name: &str, dims: &[u64], data: Vec<u8>| {
            w.tensor(name, dims, GGMLType::F32, data).unwrap();
        };
        put("token_embd.weight", &[h, vocabulary], random(h * vocabulary));
        put("output_norm.weight", &[h], ones(h));
        for layer in 0..2 {
            let n = |s: &str| format!("blk.{layer}.{s}");
            put(&n("attn_norm.weight"), &[h], ones(h));
            put(&n("post_attention_norm.weight"), &[h], ones(h));
            put(&n("ffn_gate.weight"), &[h, f], random(h * f));
            put(&n("ffn_up.weight"), &[h, f], random(h * f));
            put(&n("ffn_down.weight"), &[f, h], random(h * f));
            if layer == 0 {
                put(&n("attn_qkv.weight"), &[h, 64], random(h * 64));
                put(&n("attn_gate.weight"), &[h, 32], random(h * 32));
                put(&n("ssm_alpha.weight"), &[h, 4], random(h * 4));
                put(&n("ssm_beta.weight"), &[h, 4], random(h * 4));
                put(&n("ssm_a"), &[4], (0..4).flat_map(|_| (-1.0f32).to_le_bytes()).collect());
                put(&n("ssm_dt.bias"), &[4], random(4));
                put(&n("ssm_conv1d.weight"), &[4, 64], random(4 * 64));
                put(&n("ssm_norm.weight"), &[8], ones(8));
                put(&n("ssm_out.weight"), &[32, h], random(32 * h));
            } else {
                put(&n("attn_q.weight"), &[h, 128], random(h * 128));
                put(&n("attn_k.weight"), &[h, 32], random(h * 32));
                put(&n("attn_v.weight"), &[h, 32], random(h * 32));
                put(&n("attn_output.weight"), &[64, h], random(64 * h));
                put(&n("attn_q_norm.weight"), &[16], ones(16));
                put(&n("attn_k_norm.weight"), &[16], ones(16));
            }
        }
        let mut bytes: Vec<u8> = Vec::new();
        w.write_to(&mut bytes).unwrap();
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path: PathBuf = std::env::temp_dir().join(format!("ertlm-api-test-{}-{n}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn engine() -> Arc<Engine> {
        Fixture::engine_of(Fixture::model())
    }

    fn engine_of(path: PathBuf) -> Arc<Engine> {
        let mut config: EngineConfig = EngineConfig::new(path.clone());
        config.device = DeviceChoice::CPU;
        config.device_options.threads = Some(2);
        let engine: Engine = Engine::load(&config).unwrap();
        std::fs::remove_file(&path).unwrap();
        Arc::new(engine)
    }

    async fn serve(api_keys: Vec<String>) -> (ServerHandle, String) {
        let mut options: ServerOptions = ServerOptions::new("fixture");
        options.api_keys = api_keys;
        options.sampler = SamplerConfig { seed: Some(1), ..SamplerConfig::default() };
        let handle: ServerHandle =
            APIServer::new(Fixture::engine(), options).unwrap().serve(&[Port::TCP(0)]).await.unwrap();
        let address: SocketAddr = handle.address().unwrap();
        (handle, format!("http://127.0.0.1:{}", address.port()))
    }

    async fn call(
        base: &str,
        method: &str,
        path: &str,
        body: Option<Value>,
        headers: &[(&str, &str)],
    ) -> (u16, String) {
        let client: Client = Client::default();
        let url: String = format!("{base}{path}");
        let mut request = match method {
            "GET" => client.get(&url),
            _ => client.post(&url, body.map(|b| b.to_string()).unwrap_or_default()),
        };
        request = request.header("content-type", "application/json");
        for (name, value) in headers {
            request = request.header(name.to_string(), value.to_string());
        }
        let mut response = request.timeout(60.0).await.unwrap();
        (response.status_code, response.text().await.unwrap())
    }

    /// Hand `server` a request as a connection would, and read its whole
    /// answer: status, fields and body.
    async fn ask(
        server: &APIServer,
        method: Method,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<Value>,
    ) -> (u16, Headers, String) {
        let mut request: Request = Request::new(method, path);
        for (name, value) in headers {
            request = request.with_header(name.to_string(), value.to_string());
        }
        if let Some(body) = body {
            request = request.with_body(body.to_string());
        }
        let mut response = server.on_request(request).await;
        let text: String = response.text().await.unwrap();
        (response.status_code, response.headers.clone(), text)
    }

    /// The `data:` payloads of a server-sent event stream, with their event
    /// names. Comments (lines that start with a colon) are not events.
    fn events(text: &str) -> Vec<(Option<String>, String)> {
        text.split("\n\n")
            .filter(|frame| !frame.trim().is_empty() && !frame.lines().all(|line| line.starts_with(':')))
            .map(|frame| {
                let mut name: Option<String> = None;
                let mut data: Vec<&str> = Vec::new();
                for line in frame.lines() {
                    if let Some(n) = line.strip_prefix("event: ") {
                        name = Some(n.to_string());
                    } else if let Some(d) = line.strip_prefix("data: ") {
                        data.push(d);
                    }
                }
                (name, data.join("\n"))
            })
            .collect()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn native_api() {
    let (handle, base) = Fixture::serve(Vec::new()).await;
    let (status, body) = Fixture::call(&base, "GET", "/api/v1/health", None, &[]).await;
    assert_eq!((status, serde_json::from_str::<Value>(&body).unwrap()), (200, json!({"status": "ok"})));
    let (status, body) = Fixture::call(&base, "GET", "/api/v1/model", None, &[]).await;
    let model: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(model["architecture"], "qwen35");
    assert_eq!(model["chat"], true);
    // Special texts are data unless asked for.
    let (_, body) = Fixture::call(&base, "POST", "/api/v1/tokenize", Some(json!({"text": "a<|im_end|>"})), &[]).await;
    let plain: Value = serde_json::from_str(&body).unwrap();
    assert!(!plain["tokens"].as_array().unwrap().contains(&json!(258)));
    let (_, body) =
        Fixture::call(&base, "POST", "/api/v1/tokenize", Some(json!({"text": "a<|im_end|>", "specials": true})), &[])
            .await;
    let special: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(special["tokens"], json!([97, 258]));
    let (_, body) = Fixture::call(&base, "POST", "/api/v1/detokenize", Some(special.clone()), &[]).await;
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["text"], "a<|im_end|>");
    let (status, body) =
        Fixture::call(&base, "POST", "/api/v1/generate", Some(json!({"prompt": "hello", "max_tokens": 4})), &[]).await;
    let generated: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert!(generated["usage"]["completion_tokens"].as_u64().unwrap() <= 4);
    let request: Value = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "stream": true});
    let (status, body) = Fixture::call(&base, "POST", "/api/v1/chat", Some(request), &[]).await;
    assert_eq!(status, 200);
    let events: Vec<(Option<String>, String)> = Fixture::events(&body);
    assert_eq!(events.first().unwrap().0.as_deref(), Some("start"));
    assert_eq!(events.last().unwrap().0.as_deref(), Some("done"));
    let (status, body) = Fixture::call(&base, "POST", "/api/v1/chat", Some(json!({"messages": "x"})), &[]).await;
    assert_eq!(status, 400);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["kind"], "invalid_request");
    let (status, _) = Fixture::call(&base, "GET", "/api/v1/chat", None, &[]).await;
    assert_eq!(status, 405);
    let (status, _) = Fixture::call(&base, "GET", "/nothing", None, &[]).await;
    assert_eq!(status, 404);
    handle.close(Some(1.0)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_api() {
    let (handle, base) = Fixture::serve(Vec::new()).await;
    let (status, body) = Fixture::call(&base, "GET", "/v1/models", None, &[]).await;
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "fixture");
    assert_eq!(models["data"][0]["object"], "model");
    let request: Value = json!({"model": "fixture", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5});
    let (status, body) = Fixture::call(&base, "POST", "/v1/chat/completions", Some(request.clone()), &[]).await;
    let completion: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(completion["object"], "chat.completion");
    assert!(completion["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(completion["choices"][0]["message"]["role"], "assistant");
    assert!(["stop", "length"].contains(&completion["choices"][0]["finish_reason"].as_str().unwrap()));
    let usage: &Value = &completion["usage"];
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap()
    );
    let mut streaming: Value = request.clone();
    streaming["stream"] = json!(true);
    streaming["stream_options"] = json!({"include_usage": true});
    let (status, body) = Fixture::call(&base, "POST", "/v1/chat/completions", Some(streaming), &[]).await;
    assert_eq!(status, 200);
    let events: Vec<(Option<String>, String)> = Fixture::events(&body);
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1].iter().map(|(_, d)| serde_json::from_str(d).unwrap()).collect();
    // With include_usage, every chunk but the last has "usage": null.
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c.get("usage") == Some(&Value::Null)));
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk"));
    assert!(chunks.iter().all(|c| c["id"] == chunks[0]["id"]));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let usage_chunk: &Value = chunks.last().unwrap();
    assert_eq!(usage_chunk["choices"], json!([]));
    assert!(usage_chunk["usage"]["completion_tokens"].is_u64());
    let finish: &Value = &chunks[chunks.len() - 2];
    assert!(finish["choices"][0]["finish_reason"].is_string());
    let (status, body) =
        Fixture::call(&base, "POST", "/v1/completions", Some(json!({"model": "fixture", "prompt": "x"})), &[]).await;
    let text: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(text["object"], "text_completion");
    assert!(text["usage"]["completion_tokens"].as_u64().unwrap() <= 16);
    let (status, body) =
        Fixture::call(&base, "POST", "/v1/chat/completions", Some(json!({"model": "fixture"})), &[]).await;
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 400);
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(error["error"]["message"].is_string());
    let mut other: Value = request.clone();
    other["model"] = json!("another");
    let (status, _) = Fixture::call(&base, "POST", "/v1/chat/completions", Some(other), &[]).await;
    assert_eq!(status, 404);
    for (field, value) in [
        ("temperature", json!(-1)),
        ("temperature", json!(1e40)),
        ("max_tokens", json!(0)),
        ("stop", json!(vec!["a"; 17])),
        ("stop", json!(["x".repeat(257)])),
        ("tool_choice", json!("required")),
        ("n", json!(2)),
    ] {
        let mut bad: Value = request.clone();
        bad[field] = value;
        let (status, body) = Fixture::call(&base, "POST", "/v1/chat/completions", Some(bad), &[]).await;
        assert_eq!(status, 400, "{field}: {body}");
    }
    handle.close(Some(1.0)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_api() {
    let (handle, base) = Fixture::serve(Vec::new()).await;
    let version: [(&str, &str); 1] = [("anthropic-version", "2023-06-01")];
    let request: Value = json!({
        "model": "fixture", "max_tokens": 5, "system": "be brief",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    });
    let (status, body) = Fixture::call(&base, "POST", "/v1/messages", Some(request.clone()), &version).await;
    let message: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert!(message["id"].as_str().unwrap().starts_with("msg_"));
    assert!(["end_turn", "max_tokens"].contains(&message["stop_reason"].as_str().unwrap()));
    assert!(message["usage"]["input_tokens"].is_u64() && message["usage"]["output_tokens"].is_u64());
    let mut malformed: Value = request.clone();
    malformed["system"] = json!([{"type": "text", "text": 42}]);
    let (status, _) = Fixture::call(&base, "POST", "/v1/messages", Some(malformed), &version).await;
    assert_eq!(status, 400);
    let mut streaming: Value = request.clone();
    streaming["stream"] = json!(true);
    let (status, body) = Fixture::call(&base, "POST", "/v1/messages", Some(streaming), &version).await;
    assert_eq!(status, 200);
    let events: Vec<(Option<String>, String)> = Fixture::events(&body);
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_deref().unwrap()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(&names[names.len() - 2..], &["message_delta", "message_stop"]);
    for (name, data) in &events {
        let value: Value = serde_json::from_str(data).unwrap();
        assert_eq!(value["type"].as_str(), name.as_deref(), "event name and type agree");
    }
    // Every block that starts stops, with matching indexes, in order.
    let mut open: Option<u64> = None;
    let mut next: u64 = 0;
    for (name, data) in &events {
        let value: Value = serde_json::from_str(data).unwrap();
        match name.as_deref() {
            Some("content_block_start") => {
                assert_eq!(open, None);
                assert_eq!(value["index"].as_u64(), Some(next));
                open = Some(next);
            }
            Some("content_block_delta") => assert_eq!(value["index"].as_u64(), open),
            Some("content_block_stop") => {
                assert_eq!(value["index"].as_u64(), open);
                open = None;
                next += 1;
            }
            _ => {}
        }
    }
    assert_eq!(open, None);
    let (status, body) =
        Fixture::call(&base, "POST", "/v1/messages/count_tokens", Some(request.clone()), &version).await;
    assert_eq!(status, 200);
    assert!(serde_json::from_str::<Value>(&body).unwrap()["input_tokens"].as_u64().unwrap() > 0);
    let mut missing: Value = request.clone();
    missing.as_object_mut().unwrap().remove("max_tokens");
    let (status, body) = Fixture::call(&base, "POST", "/v1/messages", Some(missing), &version).await;
    let error: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 400);
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["type"], "invalid_request_error");
    let mut forced: Value = request.clone();
    forced["tool_choice"] = json!({"type": "any"});
    let (status, _) = Fixture::call(&base, "POST", "/v1/messages", Some(forced), &version).await;
    assert_eq!(status, 400);
    let (status, body) = Fixture::call(&base, "GET", "/v1/models", None, &version).await;
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(models["data"][0]["type"], "model");
    assert_eq!(models["has_more"], false);
    // A tool round trip is accepted.
    let tools: Value = json!({
        "model": "fixture", "max_tokens": 2,
        "tools": [{"name": "weather", "description": "w", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Tokyo"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
        ],
    });
    let (status, body) = Fixture::call(&base, "POST", "/v1/messages", Some(tools), &version).await;
    assert_eq!(status, 200, "{body}");
    handle.close(Some(1.0)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn api_keys_are_required_when_set() {
    let (handle, base) = Fixture::serve(vec!["secret".into()]).await;
    let (status, _) = Fixture::call(&base, "GET", "/api/v1/health", None, &[]).await;
    assert_eq!(status, 200);
    let (status, body) = Fixture::call(&base, "GET", "/v1/models", None, &[]).await;
    assert_eq!(status, 401);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["type"], "authentication_error");
    let (status, _) = Fixture::call(&base, "GET", "/v1/models", None, &[("authorization", "Bearer wrong")]).await;
    assert_eq!(status, 401);
    let (status, _) = Fixture::call(&base, "GET", "/v1/models", None, &[("authorization", "Bearer secret")]).await;
    assert_eq!(status, 200);
    let (status, _) = Fixture::call(&base, "GET", "/v1/models", None, &[("x-api-key", "secret")]).await;
    assert_eq!(status, 200);
    // The scheme is case-insensitive.
    let (status, _) = Fixture::call(&base, "GET", "/v1/models", None, &[("authorization", "bearer secret")]).await;
    assert_eq!(status, 200);
    let (status, _) = Fixture::call(&base, "GET", "/v1/models", None, &[("x-api-key", "")]).await;
    assert_eq!(status, 401);
    handle.close(Some(1.0)).await;
}

#[test]
fn empty_api_keys_are_refused() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.api_keys = vec![String::new()];
    assert!(options.validate().is_err());
    options.api_keys = vec!["  ".into()];
    assert!(options.validate().is_err());
}

#[test]
fn admission_is_limited() {
    use ertlm_server::runner::Admission;
    let count: Arc<std::sync::atomic::AtomicUsize> = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let first: Admission = Admission::acquire(&count, 2).unwrap();
    let _second: Admission = Admission::acquire(&count, 2).unwrap();
    let refused = Admission::acquire(&count, 2).err().unwrap();
    assert_eq!(refused.status, 429);
    assert_eq!(refused.response(ertlm_server::Dialect::Anthropic).status_code, 529);
    drop(first);
    assert!(Admission::acquire(&count, 2).is_ok());
}

#[tokio::test]
async fn dropping_stream_body_cancels_generation() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ertlm_server::native::NativeStream;
    use ertlm_server::runner::{Admission, Generations, Prepared, Runner};

    let engine: Arc<Engine> = Fixture::engine();
    let prepared: Prepared = Prepared {
        request: ertlm::GenerationRequest::new(vec![97; 4], 64, SamplerConfig::greedy()),
        parser: Box::new(ertlm_chat::PlainParser),
        single_call: false,
    };
    let count: Arc<AtomicUsize> = Arc::new(AtomicUsize::new(0));
    let admission: Admission = Admission::acquire(&count, 1).unwrap();
    let cancel = Arc::clone(&prepared.request.cancel);
    let response = Runner::stream(&engine, prepared, Box::new(NativeStream), admission, &Generations::new(), None);
    assert!(!cancel.load(Ordering::Relaxed));
    drop(response);
    assert!(cancel.load(Ordering::Relaxed));
}

#[tokio::test(start_paused = true)]
async fn a_stream_unread_at_shutdown_releases_its_worker_and_ends_short() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use ertlm_server::APIError;
    use ertlm_server::runner::{Admission, Generations, Prepared, Runner, StreamFormat};

    // The opening event alone exceeds the entire pipe. Read its first
    // bytes to prove that the write has started, then stop draining.
    struct Oversize;
    impl StreamFormat for Oversize {
        fn start(&mut self, _prompt_tokens: usize) -> String {
            "a".repeat(128 * 1024)
        }
        fn event(&mut self, _event: &ertlm_chat::ChatEvent, _tokens: usize) -> String {
            "event".into()
        }
        fn finish(&mut self, _result: &ertlm::GenerationResult) -> String {
            "done".into()
        }
        fn error(&mut self, _error: &APIError) -> String {
            "error".into()
        }
    }

    let engine = Fixture::engine();
    let prepared = Prepared {
        request: ertlm::GenerationRequest::new(vec![97; 4], 2, SamplerConfig::greedy()),
        parser: Box::new(ertlm_chat::PlainParser),
        single_call: false,
    };
    let generations = Generations::new();
    let count = Arc::new(AtomicUsize::new(0));
    let admission = Admission::acquire(&count, 1).unwrap();
    let response = Runner::stream(&engine, prepared, Box::new(Oversize), admission, &generations, None);
    let Some(Body::Stream(body)) = response.body else { panic!("expected a stream") };
    let mut reader = soyokaze::BodyReader::new(body, 1024).unwrap();
    let soyokaze::Piece::Data(first) = reader.next(true).await.unwrap() else { panic!("missing first bytes") };
    assert_eq!(&first[..], &[b'a'; 1024]);
    assert_eq!(count.load(Ordering::Acquire), 1);
    generations.cancel();
    tokio::time::advance(Generations::DRAIN_TIMEOUT).await;
    // Let the blocking worker run, advancing the paused clock even when
    // it registered the timer after the first advance. Wall time only
    // guards against an indefinitely stuck worker if this regresses.
    let began = std::time::Instant::now();
    while count.load(Ordering::Acquire) != 0 {
        assert!(began.elapsed() < Duration::from_secs(5), "stream writer is still blocked");
        tokio::time::advance(Duration::from_millis(1)).await;
    }
    assert_eq!(reader.collect().await.unwrap_err().kind(), std::io::ErrorKind::UnexpectedEof);
}

#[tokio::test]
async fn oversized_body_without_length_returns_413() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.max_body_bytes = 16;
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    let source = std::io::Cursor::new(br#"{"text":"a reasonable word"}"#);
    let body: Body = Body::Stream(BodyStream::new(source, None));
    let request: Request = Request::new(Method::POST, "/api/v1/tokenize").with_body(body);
    assert_eq!(server.on_request(request).await.status_code, 413);
}

#[test]
fn a_cancelled_request_generates_nothing() {
    let path: PathBuf = Fixture::model();
    let engine: Engine = Engine::load(&EngineConfig::new(path.clone())).unwrap();
    std::fs::remove_file(&path).unwrap();
    let request = ertlm::GenerationRequest::new(vec![1, 2, 3], 8, SamplerConfig::greedy());
    request.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    let result = engine.generate(&request, &mut |_| panic!("no text after cancellation")).unwrap();
    assert_eq!(result.finish_reason, ertlm::FinishReason::Cancelled);
    assert_eq!(result.usage.completion_tokens, 0);
    // A later request still works, and emit returning false cancels.
    let request = ertlm::GenerationRequest {
        ignore_end: true,
        ..ertlm::GenerationRequest::new(vec![97; 4], 64, SamplerConfig::greedy())
    };
    let mut calls: usize = 0;
    let result = engine
        .generate(&request, &mut |_| {
            calls += 1;
            false
        })
        .unwrap();
    assert_eq!(result.finish_reason, ertlm::FinishReason::Cancelled);
    assert_eq!(calls, 1);
}

#[tokio::test]
async fn a_401_says_how_to_authenticate_and_a_405_which_methods_the_path_takes() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.api_keys = vec!["secret".into()];
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    // RFC 9110 section 15.5.2: a 401 MUST carry a WWW-Authenticate field with
    // at least one challenge; RFC 6750 section 3: for a bearer token, of the
    // scheme "Bearer" with at least one parameter. Section 3.1: the error
    // "invalid_token" for a token that is refused, and none for a request
    // without one or that authenticates in another way.
    for (headers, refused) in [
        (&[][..], false),
        (&[("authorization", "Bearer wrong")][..], true),
        (&[("authorization", "Basic wrong")][..], false),
        (&[("x-api-key", "wrong")][..], false),
    ] {
        let (status, fields, _) = Fixture::ask(&server, Method::GET, "/v1/models", headers, None).await;
        assert_eq!(status, 401);
        let challenge: &str = fields.get("www-authenticate").expect("a 401 carries a challenge");
        let (scheme, parameters) = challenge.split_once(' ').expect("a challenge with a parameter");
        assert!(scheme.eq_ignore_ascii_case("bearer") && parameters.contains("realm=\""), "{challenge}");
        assert_eq!(parameters.contains("error=\"invalid_token\""), refused, "{challenge}");
    }
    // RFC 9110 section 15.5.6: a 405 MUST carry an Allow field that lists the
    // methods the resource supports.
    let key: [(&str, &str); 1] = [("authorization", "Bearer secret")];
    for (method, path, takes) in [
        (Method::POST, "/v1/models", "GET"),
        (Method::POST, "/v1/models/fixture", "GET"),
        (Method::POST, "/api/v1/model", "GET"),
        (Method::POST, "/api/v1/health", "GET"),
        (Method::GET, "/v1/chat/completions", "POST"),
        (Method::GET, "/v1/completions", "POST"),
        (Method::GET, "/v1/messages", "POST"),
        (Method::GET, "/v1/messages/count_tokens", "POST"),
        (Method::PUT, "/api/v1/generate", "POST"),
        (Method::GET, "/api/v1/chat", "POST"),
        (Method::GET, "/api/v1/tokenize", "POST"),
        (Method::GET, "/api/v1/detokenize", "POST"),
    ] {
        let (status, fields, _) = Fixture::ask(&server, method, path, &key, None).await;
        assert_eq!(status, 405, "{path}");
        let allow: &str = fields.get("allow").unwrap_or_else(|| panic!("{path}: a 405 carries Allow"));
        assert!(allow.split(',').any(|listed| listed.trim() == takes), "{path}: {allow}");
    }
    // RFC 9110 section 9.1: a method the server does not recognize SHOULD be
    // answered 501, wherever it is sent. Methods are case-sensitive.
    for (method, path) in [("PROPFIND", "/v1/models"), ("get", "/api/v1/health"), ("QUERY", "/v1/chat/completions")] {
        let (status, _, _) = Fixture::ask(&server, method.parse().unwrap(), path, &key, None).await;
        assert_eq!(status, 501, "{method} {path}");
    }
}

#[tokio::test]
async fn a_key_in_either_field_is_enough() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.api_keys = vec!["secret".into(), "other".into()];
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    for (headers, status) in [
        (&[("authorization", "Bearer wrong"), ("x-api-key", "secret")][..], 200),
        (&[("authorization", "Bearer other"), ("x-api-key", "wrong")][..], 200),
        (&[("authorization", "Basic secret"), ("x-api-key", "other")][..], 200),
        (&[("authorization", "Bearer wrong"), ("x-api-key", "wrong")][..], 401),
        (&[("authorization", "Basic secret")][..], 401),
        (&[("authorization", "Bearer secretother")][..], 401),
        (&[("authorization", "Bearer secre")][..], 401),
        (&[("authorization", "Bearer ")][..], 401),
    ] {
        let (answered, _, _) = Fixture::ask(&server, Method::GET, "/v1/models", headers, None).await;
        assert_eq!(answered, status, "{headers:?}");
    }
}

#[test]
fn options_that_cannot_be_served_are_refused() {
    let with = |change: &dyn Fn(&mut ServerOptions)| -> Result<(), String> {
        let mut options: ServerOptions = ServerOptions::new("fixture");
        change(&mut options);
        options.validate()
    };
    assert!(with(&|_| {}).is_ok());
    // A key that a request could never give.
    for key in ["", " ", " secret", "secret ", "secret\n"] {
        assert!(with(&|o| o.api_keys = vec![key.into()]).is_err(), "{key:?}");
    }
    assert!(with(&|o| o.api_keys = vec!["secret".into(), "se cret".into()]).is_ok());
    // A heartbeat is none, or one a connection can keep up with.
    for heartbeat in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e-9, 1e-300, 0.0009] {
        assert!(with(&|o| o.heartbeat = heartbeat).is_err(), "{heartbeat}");
    }
    for heartbeat in [0.0, ServerOptions::MIN_HEARTBEAT, 0.5, 3600.0, 1e300] {
        assert!(with(&|o| o.heartbeat = heartbeat).is_ok(), "{heartbeat}");
    }
    for seconds in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(with(&|o| o.body_timeout = seconds).is_err(), "{seconds}");
        assert!(with(&|o| o.write_timeout = seconds).is_err(), "{seconds}");
    }
    for seconds in [0.0, 0.001, 60.0, 1e300] {
        assert!(with(&|o| o.body_timeout = seconds).is_ok(), "{seconds}");
        assert!(with(&|o| o.write_timeout = seconds).is_ok(), "{seconds}");
    }
    assert!(with(&|o| o.max_pending = 0).is_err());
    // What no request's Host could be, and no browser's Origin, would
    // allow nothing: said when the server starts, not found out later.
    for host in ["", " ", "http://llm.example", "llm.example/", "user@llm.example", " llm.example", "a b"] {
        assert!(with(&|o| o.allowed_hosts = vec![host.into()]).is_err(), "{host:?}");
    }
    for host in ["*", "llm.example", "LLM.example.", "llm.example:8080", "192.168.1.5", "[::1]", "[::1]:8080"] {
        assert!(with(&|o| o.allowed_hosts = vec![host.into()]).is_ok(), "{host:?}");
    }
    for origin in [
        "",
        " ",
        "llm.example",
        "http://",
        "://llm.example",
        "http://llm.example/",
        "http://a/b",
        "http://u@a",
        "nu ll",
    ] {
        assert!(with(&|o| o.allowed_origins = vec![origin.into()]).is_err(), "{origin:?}");
    }
    for origin in [
        "*",
        "null",
        "http://llm.example",
        "https://llm.example:8443",
        "chrome-extension://abcdefgh",
        "http://[::1]:3000",
    ] {
        assert!(with(&|o| o.allowed_origins = vec![origin.into()]).is_ok(), "{origin:?}");
    }
}

#[test]
fn a_host_is_named_without_its_port_its_case_or_a_trailing_dot() {
    // RFC 9110 section 7.2: Host = uri-host [ ":" port ]; RFC 3986 section
    // 3.2.2: a host is case-insensitive, and an IPv6 address is in brackets.
    for (field, name) in [
        ("localhost", "localhost"),
        ("localhost:8080", "localhost"),
        ("LocalHost:8080", "localhost"),
        ("example.com.", "example.com"),
        ("example.com.:443", "example.com"),
        ("example.com:", "example.com"),
        (" example.com ", "example.com"),
        ("127.0.0.1", "127.0.0.1"),
        ("127.0.0.1:80", "127.0.0.1"),
        ("[::1]", "::1"),
        ("[::1]:8080", "::1"),
        ("[2001:DB8::1]:8080", "2001:db8::1"),
    ] {
        assert_eq!(ServerOptions::host_name(field), name, "{field:?}");
    }
}

#[tokio::test]
async fn without_api_keys_a_request_for_a_name_a_page_could_point_here_is_refused() {
    let server: APIServer = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    // No name stands between a request by address and this server, and
    // `localhost` is this machine wherever it is asked.
    for host in [
        "127.0.0.1:8080",
        "127.0.0.1",
        "[::1]:8080",
        "192.168.1.5:11434",
        "localhost:8080",
        "LocalHost",
        "localhost.",
        "api.localhost:8080",
    ] {
        let (status, _, _) = Fixture::ask(&server, Method::GET, "/v1/models", &[("host", host)], None).await;
        assert_eq!(status, 200, "{host}");
    }
    // A request without the field is not a browser's.
    let (status, _, _) = Fixture::ask(&server, Method::GET, "/v1/models", &[], None).await;
    assert_eq!(status, 200);
    for host in [
        "attacker.example",
        "attacker.example:8080",
        "localhost.attacker.example",
        "127.0.0.1.attacker.example:8080",
        "notlocalhost",
        "",
    ] {
        for (method, path) in [(Method::GET, "/v1/models"), (Method::GET, "/api/v1/model")] {
            let (status, _, body) = Fixture::ask(&server, method, path, &[("host", host)], None).await;
            assert_eq!(status, 403, "{host} {path}: {body}");
        }
        // Before anything is done for it.
        let request: Value = json!({"model": "fixture", "prompt": "x", "max_tokens": 1});
        let (status, _, body) =
            Fixture::ask(&server, Method::POST, "/v1/completions", &[("host", host)], Some(request)).await;
        assert_eq!(status, 403, "{host}: {body}");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["type"], "permission_error");
    }
    // Whether the server is up is no secret, and is asked by programs.
    let (status, _, _) =
        Fixture::ask(&server, Method::GET, "/api/v1/health", &[("host", "attacker.example")], None).await;
    assert_eq!(status, 200);
    // A name the options allow, however written; or any.
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.allowed_hosts = vec!["LLM.example.".into()];
    let named: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    for (host, status) in [("llm.example", 200), ("llm.example:8443", 200), ("other.example", 403)] {
        let (answered, _, _) = Fixture::ask(&named, Method::GET, "/v1/models", &[("host", host)], None).await;
        assert_eq!(answered, status, "{host}");
    }
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.allowed_hosts = vec!["*".into()];
    let open: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    let (status, _, _) = Fixture::ask(&open, Method::GET, "/v1/models", &[("host", "attacker.example")], None).await;
    assert_eq!(status, 200);
}

#[tokio::test]
async fn without_api_keys_a_request_from_another_origin_is_refused() {
    let server: APIServer = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    let request: Value = json!({"text": "hello"});
    // RFC 6454 section 4: an origin is a scheme, a host and a port; a page of
    // another has no business here. `null` is what a page that hides its
    // origin sends (section 7.1).
    for (host, origin, status) in [
        ("127.0.0.1:8080", "http://127.0.0.1:8080", 200),
        ("localhost:8080", "http://LOCALHOST:8080", 200),
        ("[::1]:8080", "http://[::1]:8080", 200),
        ("127.0.0.1:8080", "http://attacker.example", 403),
        ("127.0.0.1:8080", "https://attacker.example:8080", 403),
        ("127.0.0.1:8080", "http://127.0.0.1:3000", 403),
        ("127.0.0.1:8080", "http://localhost:8080", 403),
        ("127.0.0.1:8080", "chrome-extension://abcdefgh", 403),
        ("127.0.0.1:8080", "null", 403),
        ("127.0.0.1:8080", "", 403),
    ] {
        let headers: [(&str, &str); 2] = [("host", host), ("origin", origin)];
        let (answered, _, body) =
            Fixture::ask(&server, Method::POST, "/api/v1/tokenize", &headers, Some(request.clone())).await;
        assert_eq!(answered, status, "{origin} to {host}: {body}");
        if status == 403 {
            assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["kind"], "forbidden");
        }
    }
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.allowed_origins = vec!["http://127.0.0.1:3000".into(), "chrome-extension://abcdefgh".into()];
    let listed: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    for (origin, status) in [
        ("http://127.0.0.1:3000", 200),
        ("chrome-extension://abcdefgh", 200),
        ("http://127.0.0.1:3001", 403),
        ("chrome-extension://other", 403),
        ("null", 403),
    ] {
        let headers: [(&str, &str); 2] = [("host", "127.0.0.1:8080"), ("origin", origin)];
        let (answered, _, _) =
            Fixture::ask(&listed, Method::POST, "/api/v1/tokenize", &headers, Some(request.clone())).await;
        assert_eq!(answered, status, "{origin}");
    }
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.allowed_origins = vec!["*".into()];
    let open: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    for origin in ["http://attacker.example", "null"] {
        let headers: [(&str, &str); 2] = [("host", "127.0.0.1:8080"), ("origin", origin)];
        let (status, _, _) =
            Fixture::ask(&open, Method::POST, "/api/v1/tokenize", &headers, Some(request.clone())).await;
        assert_eq!(status, 200, "{origin}");
    }
}

#[tokio::test]
async fn with_api_keys_the_key_decides() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.api_keys = vec!["secret".into()];
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    // No page knows the key: whoever gives it is taken under any name, and
    // whoever does not is told to authenticate, not that the name is wrong.
    let named: [(&str, &str); 2] = [("host", "llm.example"), ("origin", "https://app.example")];
    let (status, _, _) = Fixture::ask(&server, Method::GET, "/v1/models", &named, None).await;
    assert_eq!(status, 401);
    let keyed: [(&str, &str); 3] = [named[0], named[1], ("authorization", "Bearer secret")];
    let (status, _, _) = Fixture::ask(&server, Method::GET, "/v1/models", &keyed, None).await;
    assert_eq!(status, 200);
}

#[test]
fn the_count_of_json_values_is_an_upper_bound_that_text_does_not_raise() {
    use ertlm_server::params::Params;

    fn count(value: &Value) -> usize {
        match value {
            Value::Array(items) => 1 + items.iter().map(count).sum::<usize>(),
            Value::Object(members) => 1 + members.values().map(count).sum::<usize>(),
            _ => 1,
        }
    }
    for document in [
        "{}",
        "[]",
        "0",
        "null",
        r#""text""#,
        "[1,2,3]",
        "  [ 1 , [ 2 ] ]  ",
        r#"{"a":{"b":[true,null,1.5e3,"x"]},"c":[[],[[]],{}]}"#,
        r#"{"a":"[,{:","b":"\"[,","c":"\\","d":[1],"e":"\\\"","f":[2,3]}"#,
        r#"[[[[[[[[[[[[[[[[]]]]]]]]]]]]]]]]"#,
    ] {
        let parsed: Value = serde_json::from_str(document).unwrap();
        assert!(Params::values(document.as_bytes()) >= count(&parsed), "{document}");
    }
    // A text is one value, whatever it holds.
    let quiet: String = json!({"text": ""}).to_string();
    let loud: String = json!({"text": "a, b: [c] {d} \"e\" \\ , ".repeat(1000)}).to_string();
    assert_eq!(Params::values(loud.as_bytes()), Params::values(quiet.as_bytes()));
}

#[tokio::test]
async fn a_body_of_more_json_values_than_allowed_is_refused() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.max_body_values = Some(64);
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    let small: Value = json!({"tokens": vec![97; 32]});
    let (status, _, body) = Fixture::ask(&server, Method::POST, "/api/v1/detokenize", &[], Some(small)).await;
    assert_eq!((status, serde_json::from_str::<Value>(&body).unwrap()["text"].as_str()), (200, Some(&*"a".repeat(32))));
    for large in [json!({"tokens": vec![97; 128]}), json!({"text": "x", "more": vec![json!([]); 128]})] {
        for path in ["/api/v1/detokenize", "/api/v1/tokenize", "/api/v1/generate", "/v1/chat/completions"] {
            let (status, _, body) = Fixture::ask(&server, Method::POST, path, &[], Some(large.clone())).await;
            assert_eq!(status, 400, "{path}: {body}");
        }
    }
    // A text is not counted by its length.
    let long: Value = json!({"text": "a, b, ".repeat(1000)});
    let (status, _, _) = Fixture::ask(&server, Method::POST, "/api/v1/tokenize", &[], Some(long)).await;
    assert_eq!(status, 200);
    // Unless set, tens of thousands of values are taken: a prompt given as
    // token ids holds one for each.
    let server: APIServer = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    let many: Value = json!({"tokens": vec![97; 60000]});
    let (status, _, _) = Fixture::ask(&server, Method::POST, "/api/v1/detokenize", &[], Some(many)).await;
    assert_eq!(status, 200);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_place_is_taken_before_a_body_is_read() {
    use std::time::{Duration, Instant};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.max_pending = 1;
    let handle: ServerHandle =
        APIServer::new(Fixture::engine(), options).unwrap().serve(&[Port::TCP(0)]).await.unwrap();
    let port: u16 = handle.address().unwrap().port();
    let base: String = format!("http://127.0.0.1:{port}");
    // (A body the server does not read in with the request's head.)
    let long: String = "a".repeat(200_000);
    for (path, large, small, answered) in [
        ("/api/v1/tokenize", json!({"text": long}), json!({"text": "b"}), 200),
        ("/api/v1/generate", json!({"prompt": long, "max_tokens": 1}), json!({"prompt": "b", "max_tokens": 1}), 400),
    ] {
        let body: String = large.to_string();
        // A request whose body does not come holds the one place ...
        let mut slow = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let head: String = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
             Expect: 100-continue\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        slow.write_all(head.as_bytes()).await.unwrap();
        // Soyokaze sends Continue when the handler starts reading the body.
        // Racing the two connections could let the small request take the
        // only place first, leaving the server discarding the slow body.
        let mut interim = [0; 1024];
        let mut used = 0;
        tokio::time::timeout(Duration::from_secs(10), async {
            while !interim[..used].ends_with(b"\r\n\r\n") {
                let n = slow.read(&mut interim[used..]).await.unwrap();
                assert_ne!(n, 0, "{path}: no complete interim response");
                used += n;
            }
        })
        .await
        .unwrap();
        assert!(interim[..used].starts_with(b"HTTP/1.1 100 "), "{path}: {}", String::from_utf8_lossy(&interim[..used]));
        slow.write_all(&body.as_bytes()[..16]).await.unwrap();
        let (status, _) = Fixture::call(&base, "POST", path, Some(small.clone()), &[]).await;
        assert_eq!(status, 429, "{path}");
        // Its body comes: it is answered, and the place is free again.
        slow.write_all(&body.as_bytes()[16..]).await.unwrap();
        let mut answer: Vec<u8> = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), slow.read_to_end(&mut answer)).await.unwrap().unwrap();
        let expected: String = format!("HTTP/1.1 {answered}");
        assert!(
            answer.starts_with(expected.as_bytes()),
            "{path}: {}",
            String::from_utf8_lossy(&answer[..answer.len().min(64)])
        );
        let deadline: Instant = Instant::now() + Duration::from_secs(30);
        loop {
            let (status, _) = Fixture::call(&base, "POST", path, Some(small.clone()), &[]).await;
            if status == 200 {
                break;
            }
            assert_eq!(status, 429, "{path}");
            assert!(Instant::now() < deadline, "{path}: the place was not given back");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    handle.close(Some(1.0)).await;
}

#[tokio::test]
async fn a_chat_request_to_a_model_without_a_chat_template_is_the_clients_error() {
    let engine: Arc<Engine> = Fixture::engine_of(Fixture::model_with(None));
    let server: APIServer = APIServer::new(engine, ServerOptions::new("fixture")).unwrap();
    let messages: Value = json!([{"role": "user", "content": "hi"}]);
    for (path, request) in [
        ("/v1/chat/completions", json!({"model": "fixture", "messages": messages, "max_tokens": 2})),
        ("/v1/messages", json!({"model": "fixture", "messages": messages, "max_tokens": 2})),
        ("/v1/messages/count_tokens", json!({"model": "fixture", "messages": messages})),
        ("/api/v1/chat", json!({"messages": messages, "max_tokens": 2})),
    ] {
        // Nothing failed in the server: the request asks what this model
        // cannot do, which is a 4xx (RFC 9110 section 15.5), not a 5xx.
        let (status, _, body) = Fixture::ask(&server, Method::POST, path, &[], Some(request)).await;
        assert!((400..500).contains(&status), "{path}: {status} {body}");
    }
    // What needs no template is served.
    let request: Value = json!({"model": "fixture", "prompt": "x", "max_tokens": 2});
    let (status, _, body) = Fixture::ask(&server, Method::POST, "/v1/completions", &[], Some(request)).await;
    assert_eq!(status, 200, "{body}");
}

#[tokio::test]
async fn openai_parameters_that_would_be_ignored_are_refused() {
    let server: APIServer = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    let request: Value = json!({"model": "fixture", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2});
    for (field, value, status) in [
        // The form the output takes by default, and no bias: nothing to do.
        ("response_format", json!({"type": "text"}), 200),
        ("response_format", Value::Null, 200),
        ("logit_bias", json!({}), 200),
        ("logit_bias", Value::Null, 200),
        // An answer that is not what was asked for is worse than none.
        ("response_format", json!({"type": "json_object"}), 400),
        ("response_format", json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}), 400),
        ("response_format", json!({}), 400),
        ("response_format", json!("json"), 400),
        ("logit_bias", json!({"97": -100}), 400),
        ("logit_bias", json!([1]), 400),
    ] {
        let mut changed: Value = request.clone();
        changed[field] = value.clone();
        let (answered, _, body) = Fixture::ask(&server, Method::POST, "/v1/chat/completions", &[], Some(changed)).await;
        assert_eq!(answered, status, "{field}: {value}: {body}");
        if status == 400 {
            assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["type"], "invalid_request_error");
        }
    }
}

#[tokio::test]
async fn a_model_is_found_by_its_id_as_a_path_segment_writes_it() {
    let server: APIServer = APIServer::new(Fixture::engine(), ServerOptions::new("my model/β")).unwrap();
    // RFC 3986 section 2.1: an octet outside the unreserved set is written
    // `%` and two hexadecimal digits, of either case (section 2.4: a `/` that
    // is data must be).
    for path in ["/v1/models/my%20model%2F%CE%B2", "/v1/models/my%20model%2f%ce%b2", "/v1/models/%6dy%20model%2F%CE%B2"]
    {
        let (status, _, body) = Fixture::ask(&server, Method::GET, path, &[], None).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["id"], "my model/β");
    }
    for path in [
        "/v1/models/other",
        "/v1/models/my%20model",
        "/v1/models/my%20model%2F%CE",
        "/v1/models/my%2model%2F%CE%B2",
        "/v1/models/my%20model%2F%CE%B2%",
        "/v1/models/my%20model%2F%CE%B2%zz",
        "/v1/models/",
    ] {
        let (status, _, _) = Fixture::ask(&server, Method::GET, path, &[], None).await;
        assert_eq!(status, 404, "{path}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_waiting_stream_sends_comments_between_its_events() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.heartbeat = ServerOptions::MIN_HEARTBEAT;
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    // (Prompts that share no beginning, so that each is processed in full
    // and has the time to wait. How many comments that makes depends on the
    // machine; `tests/bodies.rs` holds the bodies to their heartbeat.)
    for (path, request, headers) in [
        ("/api/v1/generate", json!({"prompt": "a".repeat(400), "max_tokens": 8, "stream": true}), &[][..]),
        (
            "/v1/chat/completions",
            json!({"model": "fixture", "messages": [{"role": "user", "content": "b".repeat(400)}], "max_tokens": 8, "stream": true}),
            &[][..],
        ),
        (
            "/v1/messages",
            json!({"model": "fixture", "messages": [{"role": "user", "content": "c".repeat(400)}], "max_tokens": 8, "stream": true}),
            &[("anthropic-version", "2023-06-01")][..],
        ),
    ] {
        let (status, fields, body) = Fixture::ask(&server, Method::POST, path, headers, Some(request)).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(fields.get("content-type"), Some("text/event-stream"));
        // The HTML standard, "Server-sent events", "Interpreting an event
        // stream": a blank line ends an event, and a line that starts with a
        // colon is ignored. A comment is therefore a block of its own
        // between events, and takes nothing from them.
        let frames: Vec<&str> =
            body.strip_suffix("\n\n").unwrap_or_else(|| panic!("{path}: ends in a blank line")).split("\n\n").collect();
        let comments: usize = frames.iter().filter(|frame| frame.starts_with(':')).count();
        for frame in &frames {
            if frame.starts_with(':') {
                assert!(frame.lines().all(|line| line.starts_with(':')), "{path}: {frame}");
            } else {
                let data: String =
                    frame.lines().filter_map(|line| line.strip_prefix("data: ")).collect::<Vec<&str>>().join("\n");
                assert!(frame.lines().all(|line| line.starts_with("data: ") || line.starts_with("event: ")), "{frame}");
                assert!(data == "[DONE]" || serde_json::from_str::<Value>(&data).is_ok(), "{path}: {frame}");
            }
        }
        let events: Vec<(Option<String>, String)> = Fixture::events(&body);
        assert_eq!(events.len(), frames.len() - comments);
        let last: &(Option<String>, String) = events.last().unwrap();
        match path {
            "/api/v1/generate" => assert_eq!(last.0.as_deref(), Some("done")),
            "/v1/chat/completions" => assert_eq!(last.1, "[DONE]"),
            _ => assert_eq!(last.0.as_deref(), Some("message_stop")),
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_answer_is_its_json_after_white_space() {
    let serve = |heartbeat: f64| -> APIServer {
        let mut options: ServerOptions = ServerOptions::new("fixture");
        options.heartbeat = heartbeat;
        options.sampler = SamplerConfig::greedy();
        APIServer::new(Fixture::engine(), options).unwrap()
    };
    let (waiting, whole): (APIServer, APIServer) = (serve(ServerOptions::MIN_HEARTBEAT), serve(0.0));
    // (Prompts that share no beginning, so that each is processed in full
    // and has the time to wait. How much white space that makes depends on
    // the machine; `tests/bodies.rs` holds the bodies to their heartbeat.)
    for (path, request, headers) in [
        ("/api/v1/generate", json!({"prompt": "a".repeat(400), "max_tokens": 8}), &[][..]),
        ("/v1/completions", json!({"model": "fixture", "prompt": "b".repeat(400), "max_tokens": 8}), &[][..]),
        (
            "/v1/chat/completions",
            json!({"model": "fixture", "messages": [{"role": "user", "content": "c".repeat(400)}], "max_tokens": 8}),
            &[][..],
        ),
        (
            "/v1/messages",
            json!({"model": "fixture", "messages": [{"role": "user", "content": "d".repeat(400)}], "max_tokens": 8}),
            &[("anthropic-version", "2023-06-01")][..],
        ),
    ] {
        let (status, fields, body) = Fixture::ask(&waiting, Method::POST, path, headers, Some(request.clone())).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(fields.get("content-type"), Some("application/json"));
        // RFC 8259 section 2: a JSON text is a value with white space
        // (space, tab, line feed, carriage return) allowed around it, so
        // what was sent while waiting changes nothing of the answer.
        // What follows it is the answer: one object, to the body's end.
        let start: usize = body.find(|c: char| !matches!(c, ' ' | '\t' | '\n' | '\r')).expect("an answer");
        assert!(body[start..].starts_with('{') && body.ends_with('}'), "{path}: {body}");
        let answer: Value = serde_json::from_str(&body[start..]).unwrap_or_else(|e| panic!("{path}: {e}: {body}"));
        // The same answer as one that was not waited for (ids and times apart).
        let (status, _, body) = Fixture::ask(&whole, Method::POST, path, headers, Some(request)).await;
        assert_eq!(status, 200);
        assert!(!body.starts_with(' '));
        let direct: Value = serde_json::from_str(&body).unwrap();
        for field in ["content", "choices", "usage", "finish_reason", "stop_reason", "object", "type", "role", "model"]
        {
            let (mut a, mut b): (Value, Value) = (answer[field].clone(), direct[field].clone());
            for usage in [&mut a, &mut b] {
                // (How long it took is not part of what was answered.)
                if let Some(members) = usage.as_object_mut() {
                    members.retain(|name, _| !name.contains("seconds") && !name.contains("per_second"));
                }
            }
            assert_eq!(a, b, "{path}: {field}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_the_body_of_a_pending_answer_cancels_generation() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use ertlm_server::runner::{Admission, Generations, Prepared, Runner};

    let engine: Arc<Engine> = Fixture::engine();
    let prepared: Prepared = Prepared {
        request: ertlm::GenerationRequest {
            ignore_end: true,
            ..ertlm::GenerationRequest::new(vec![97; 4], 400, SamplerConfig::greedy())
        },
        parser: Box::new(ertlm_chat::PlainParser),
        single_call: false,
    };
    let count: Arc<AtomicUsize> = Arc::new(AtomicUsize::new(0));
    let admission: Admission = Admission::acquire(&count, 1).unwrap();
    let cancel = Arc::clone(&prepared.request.cancel);
    let heartbeat: Option<Duration> = Some(Duration::from_nanos(1));
    let response =
        Runner::respond(&engine, prepared, admission, &Generations::new(), heartbeat, |_, _| json!({})).await;
    let Ok(response) = response else { panic!("a generation that runs is answered") };
    // Still generating: the answer is a body to wait for, and the client
    // that stops waiting for it stops the generation.
    assert!(!cancel.load(Ordering::Relaxed));
    drop(response);
    assert!(cancel.load(Ordering::Relaxed));
}

#[test]
fn closing_cancels_the_generations_there_are_and_those_to_come() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use ertlm_server::Generations;

    let generations: Generations = Generations::new();
    let (running, other): (Arc<AtomicBool>, Arc<AtomicBool>) = Default::default();
    generations.track(&running);
    generations.track(&other);
    assert!(!running.load(Ordering::Relaxed) && !other.load(Ordering::Relaxed));
    generations.cancel();
    assert!(running.load(Ordering::Relaxed) && other.load(Ordering::Relaxed));
    let late: Arc<AtomicBool> = Arc::default();
    generations.track(&late);
    assert!(late.load(Ordering::Relaxed));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_closing_server_answers_that_it_is_instead_of_part_of_an_answer() {
    let server: APIServer = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    server.generations().cancel();
    let anthropic: [(&str, &str); 1] = [("anthropic-version", "2023-06-01")];
    let messages: Value = json!([{"role": "user", "content": "hi"}]);
    // RFC 9110 section 15.6.4: 503, the server cannot handle the request now.
    for (path, request, headers, kind) in [
        ("/api/v1/generate", json!({"prompt": "hello", "max_tokens": 4}), &[][..], "/error/kind"),
        ("/v1/completions", json!({"model": "fixture", "prompt": "hello", "max_tokens": 4}), &[][..], "/error/type"),
        (
            "/v1/chat/completions",
            json!({"model": "fixture", "messages": messages, "max_tokens": 4}),
            &[][..],
            "/error/type",
        ),
        (
            "/v1/messages",
            json!({"model": "fixture", "messages": messages, "max_tokens": 4}),
            &anthropic[..],
            "/error/type",
        ),
    ] {
        let (status, _, body) = Fixture::ask(&server, Method::POST, path, headers, Some(request.clone())).await;
        assert_eq!(status, 503, "{path}: {body}");
        let error: Value = serde_json::from_str(&body).unwrap();
        assert!(error.pointer(kind).is_some_and(Value::is_string), "{path}: {body}");
        // A stream has sent its 200: it ends in an error, not as an answer
        // that is complete.
        let mut streaming: Value = request;
        streaming["stream"] = json!(true);
        let (status, _, body) = Fixture::ask(&server, Method::POST, path, headers, Some(streaming)).await;
        assert_eq!(status, 200, "{path}: {body}");
        let events: Vec<(Option<String>, String)> = Fixture::events(&body);
        let last: Value = serde_json::from_str(&events.last().expect("an event").1).unwrap();
        assert!(last.get("error").is_some(), "{path}: {body}");
        assert!(
            !events
                .iter()
                .any(|(name, data)| { data == "[DONE]" || matches!(name.as_deref(), Some("done" | "message_stop")) })
        );
    }
}

#[test]
fn json_in_the_arguments_of_tool_calls_counts_against_the_request() {
    use ertlm_server::openai::OpenAI;
    use ertlm_server::params::Params;

    // OpenAI's API gives a call's arguments as JSON in a string, which the
    // bound on a body's values does not see into. What they hold together
    // is bounded as a body is: `[[],[],…]` takes ten times its length in
    // memory, and megabytes of it gigabytes.
    let nested = |arrays: usize| -> String { format!("{{\"a\":[{}]}}", vec!["[]"; arrays].join(",")) };
    let request = |arguments: &[String]| -> Value {
        let calls: Vec<Value> = arguments
            .iter()
            .enumerate()
            .map(|(i, a)| json!({"id": format!("call_{i}"), "type": "function", "function": {"name": "f", "arguments": a}}))
            .collect();
        json!({"messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "user", "content": "again"},
        ]})
    };
    let sampler: SamplerConfig = SamplerConfig::default();
    let limit: usize = 1000;
    let taken = |arguments: &[String]| -> bool {
        OpenAI::chat_request(request(arguments).as_object().unwrap(), &sampler, limit).is_ok()
    };
    let values = |arguments: &[String]| -> usize { arguments.iter().map(|a| Params::values(a.as_bytes())).sum() };
    // One call at the bound and one past it; several calls together.
    let (most, more): (Vec<String>, Vec<String>) = (vec![nested(498)], vec![nested(499)]);
    assert!(values(&most) <= limit && values(&more) > limit);
    assert!(taken(&most));
    assert!(!taken(&more));
    let (most, more): (Vec<String>, Vec<String>) = (vec![nested(249), nested(248)], vec![nested(249), nested(249)]);
    assert!(values(&most) <= limit && values(&more) > limit);
    assert!(taken(&most));
    assert!(!taken(&more));
    assert!(!taken(&vec![nested(100); 6]));
    // Text is no value however long: an argument of commas and brackets
    // in a string within the string is one.
    let text: String = json!({"a": "[,]:{".repeat(5000)}).to_string();
    assert!(Params::values(text.as_bytes()) < 10);
    assert!(taken(&[text]));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_body_that_does_not_arrive_in_time_is_answered_408_and_gives_its_place_back() {
    use std::time::{Duration, Instant};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.max_pending = 1;
    options.body_timeout = 0.5;
    let handle: ServerHandle =
        APIServer::new(Fixture::engine(), options).unwrap().serve(&[Port::TCP(0)]).await.unwrap();
    let port: u16 = handle.address().unwrap().port();
    let base: String = format!("http://127.0.0.1:{port}");
    for (path, length) in [
        ("/api/v1/generate", 200_000),
        ("/api/v1/tokenize", 200_000),
        ("/v1/chat/completions", 200_000),
        ("/v1/chat/completions", 100),
        ("/api/v1/tokenize", 18),
    ] {
        // A request that sends the start of its body and no more.
        let mut slow = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let head: String = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
             Content-Length: {length}\r\n\r\n"
        );
        let started: Instant = Instant::now();
        slow.write_all(head.as_bytes()).await.unwrap();
        slow.write_all(b"{\"text\": \"aaaaaaa").await.unwrap();
        // RFC 9110 section 15.5.9: 408, the server did not receive a complete
        // request in the time it was prepared to wait; the connection is
        // then closed (nothing that follows could be told from the body),
        // and the answer says so.
        let mut answer: Vec<u8> = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), slow.read_to_end(&mut answer)).await.unwrap().unwrap();
        let answer: String = String::from_utf8_lossy(&answer).into_owned();
        assert!(answer.starts_with("HTTP/1.1 408 "), "{path}: {}", &answer[..answer.len().min(200)]);
        assert!(started.elapsed() >= Duration::from_millis(400), "{path}: {:?}", started.elapsed());
        assert!(started.elapsed() < Duration::from_secs(20), "{path}: {:?}", started.elapsed());
        let (head, body) = answer.split_once("\r\n\r\n").unwrap();
        assert!(head.to_ascii_lowercase().contains("\r\nconnection: close"), "{path}: {head}");
        assert!(body.contains("did not arrive"), "{path}: {body}");
        // The place it held is free.
        let deadline: Instant = Instant::now() + Duration::from_secs(30);
        loop {
            let (status, _) = Fixture::call(&base, "POST", "/api/v1/tokenize", Some(json!({"text": "b"})), &[]).await;
            if status == 200 {
                break;
            }
            assert_eq!(status, 429, "{path}");
            assert!(Instant::now() < deadline, "{path}: the place was not given back");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    handle.close(Some(1.0)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refusal_reaches_a_client_that_is_still_sending_its_request() {
    use std::time::{Duration, Instant};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.api_keys = vec!["secret".into()];
    let handle: ServerHandle =
        APIServer::new(Fixture::engine(), options).unwrap().serve(&[Port::TCP(0)]).await.unwrap();
    let port: u16 = handle.address().unwrap().port();
    let body: Vec<u8> = vec![b'a'; 400_000];
    // Refused on its head alone: no key, no such path, the wrong method.
    // A client that sends its whole request before it reads (as most do)
    // must still find the answer: a connection closed on what it was sent
    // meanwhile is reset, and the answer may be lost with it (RFC 9112
    // section 9.6).
    for (method, path, key, status) in [
        ("POST", "/v1/chat/completions", "wrong", 401),
        ("POST", "/v1/nothing/here", "secret", 404),
        ("PUT", "/api/v1/generate", "secret", 405),
        // Nor is a body lost on it that the request had no need of.
        ("GET", "/api/v1/model", "secret", 200),
    ] {
        let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let head: String = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\n\
             Connection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        client.write_all(head.as_bytes()).await.unwrap();
        for piece in body.chunks(20_000) {
            client
                .write_all(piece)
                .await
                .unwrap_or_else(|e| panic!("{path}: the connection was closed on the request: {e}"));
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let mut answer: Vec<u8> = Vec::new();
        let read = tokio::time::timeout(Duration::from_secs(30), client.read_to_end(&mut answer)).await.unwrap();
        read.unwrap_or_else(|e| panic!("{path}: the answer was lost: {e}"));
        let expected: String = format!("HTTP/1.1 {status} ");
        assert!(
            answer.starts_with(expected.as_bytes()),
            "{path}: {}",
            String::from_utf8_lossy(&answer[..answer.len().min(80)])
        );
    }
    // A client that asks before it sends (RFC 9110 section 10.1.1) is
    // answered at once, and not asked for a body that would be let go.
    let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let head: String = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nExpect: 100-continue\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let started: Instant = Instant::now();
    client.write_all(head.as_bytes()).await.unwrap();
    let mut answer: Vec<u8> = vec![0; 12];
    tokio::time::timeout(Duration::from_secs(10), client.read_exact(&mut answer)).await.unwrap().unwrap();
    assert_eq!(answer, b"HTTP/1.1 401", "{}", String::from_utf8_lossy(&answer));
    assert!(started.elapsed() < Duration::from_secs(10));
    handle.close(Some(1.0)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn head_is_answered_as_get_without_content_and_http_1_0_with_a_whole_answer() {
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.heartbeat = ServerOptions::MIN_HEARTBEAT;
    let handle: ServerHandle =
        APIServer::new(Fixture::engine(), options).unwrap().serve(&[Port::TCP(0)]).await.unwrap();
    let port: u16 = handle.address().unwrap().port();
    let exchange = |request: String| async move {
        let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        client.write_all(request.as_bytes()).await.unwrap();
        let mut answer: Vec<u8> = Vec::new();
        tokio::time::timeout(Duration::from_secs(60), client.read_to_end(&mut answer)).await.unwrap().unwrap();
        let answer: String = String::from_utf8(answer).unwrap();
        let (head, body) = answer.split_once("\r\n\r\n").expect("a response has a head");
        (head.to_ascii_lowercase(), body.to_string())
    };
    // RFC 9110 section 9.3.2: HEAD is GET without the content, and every
    // server supports it; the fields are those GET would send.
    for path in ["/api/v1/health", "/api/v1/model", "/v1/models", "/v1/models/fixture"] {
        let get: String = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        let (got_head, got_body) = exchange(get).await;
        assert!(got_head.starts_with("http/1.1 200 "), "{path}: {got_head}");
        assert!(!got_body.is_empty(), "{path}");
        let (head, body) =
            exchange(format!("HEAD {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")).await;
        assert!(head.starts_with("http/1.1 200 "), "{path}: {head}");
        assert_eq!(body, "", "{path}");
        let field = |head: &str, name: &str| -> Option<String> {
            head.lines().find_map(|line| line.strip_prefix(name).map(str::to_string))
        };
        assert_eq!(field(&head, "content-type:"), field(&got_head, "content-type:"), "{path}");
        if let Some(length) = field(&head, "content-length:") {
            assert_eq!(length.trim(), got_body.len().to_string(), "{path}");
        }
    }
    let (head, _) =
        exchange(format!("HEAD /api/v1/generate HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"))
            .await;
    assert!(head.starts_with("http/1.1 405 "), "{head}");
    assert!(head.lines().any(|line| line.starts_with("allow:") && line.contains("post")), "{head}");
    let (head, _) =
        exchange(format!("DELETE /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")).await;
    assert!(head.starts_with("http/1.1 405 "), "{head}");
    let allow: &str = head.lines().find(|line| line.starts_with("allow:")).expect("a 405 carries Allow");
    assert!(allow.contains("get") && allow.contains("head"), "{allow}");
    // HTTP/1.0 ends a body of unknown length by closing the connection: an
    // answer that is one JSON document comes whole, with its length, where
    // a later version is sent it as it is made (a generation of some
    // hundred tokens outlasts a heartbeat of a millisecond).
    let request: String = json!({"prompt": "abc", "max_tokens": 300, "ignore_end": true}).to_string();
    for version in ["1.0", "1.1"] {
        let (head, body) = exchange(format!(
            "POST /api/v1/generate HTTP/{version}\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{request}",
            request.len()
        ))
        .await;
        assert!(head.contains(" 200 "), "HTTP/{version}: {head}");
        if version == "1.0" {
            let length: &str = head.lines().find_map(|line| line.strip_prefix("content-length:")).expect("a length");
            assert_eq!(length.trim(), body.len().to_string());
            assert!(body.starts_with('{'), "{}", &body[..body.len().min(40)]);
            assert!(serde_json::from_str::<Value>(&body).unwrap()["content"].is_string());
        }
    }
    handle.close(Some(1.0)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_ends_with_its_last_event_or_with_an_error() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use ertlm::GenerationResult;
    use ertlm_chat::{ChatEvent, OutputParser};
    use ertlm_server::APIError;
    use ertlm_server::runner::{Admission, Generations, Prepared, Runner, StreamFormat};

    /// A parser that holds text back to the end, as one does that waits to
    /// see whether a tag begins.
    struct Late;
    impl OutputParser for Late {
        fn push(&mut self, _text: &str) -> Vec<ChatEvent> {
            vec![ChatEvent::Content("token".into())]
        }
        fn finish(&mut self) -> Vec<ChatEvent> {
            vec![ChatEvent::Content("held".into())]
        }
    }
    /// What goes wrong while a stream is written.
    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        None,
        /// The server begins to close while the last, held event is written.
        ClosingAtTheEnd,
        /// The program fails (a panic) while an event is written.
        Panic,
    }
    struct Marked {
        fault: Fault,
        cancel: Arc<AtomicBool>,
    }
    impl StreamFormat for Marked {
        fn start(&mut self, _prompt_tokens: usize) -> String {
            "[start]".into()
        }
        fn event(&mut self, event: &ChatEvent, _tokens: usize) -> String {
            let held: bool = matches!(event, ChatEvent::Content(text) if text == "held");
            match self.fault {
                Fault::ClosingAtTheEnd if held => self.cancel.store(true, Ordering::Relaxed),
                Fault::Panic => panic!("a fault while writing an event (expected by this test)"),
                _ => {}
            }
            if held { "[held]".into() } else { "[token]".into() }
        }
        fn finish(&mut self, _result: &GenerationResult) -> String {
            "[finish]".into()
        }
        fn error(&mut self, _error: &APIError) -> String {
            "[error]".into()
        }
    }
    let engine: Arc<Engine> = Fixture::engine();
    for (fault, end) in [
        (Fault::None, "[token][held][finish]"),
        (Fault::ClosingAtTheEnd, "[token][held][finish]"),
        (Fault::Panic, "[start][error]"),
    ] {
        let prepared: Prepared = Prepared {
            request: ertlm::GenerationRequest {
                ignore_end: true,
                ..ertlm::GenerationRequest::new(vec![97; 4], 6, SamplerConfig::greedy())
            },
            parser: Box::new(Late),
            single_call: false,
        };
        let count: Arc<AtomicUsize> = Arc::new(AtomicUsize::new(0));
        let admission: Admission = Admission::acquire(&count, 1).unwrap();
        let format: Marked = Marked { fault, cancel: Arc::clone(&prepared.request.cancel) };
        let mut response = Runner::stream(&engine, prepared, Box::new(format), admission, &Generations::new(), None);
        let text: String = response.text().await.unwrap();
        assert!(text.starts_with("[start]"), "{text}");
        assert!(text.ends_with(end), "{text}");
        assert_eq!(text.matches("[finish]").count() + text.matches("[error]").count(), 1, "{text}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_answer_keeps_its_place_until_it_is_sent() {
    let mut options: ServerOptions = ServerOptions::new("fixture");
    options.max_pending = 1;
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    for (path, body) in
        [("/api/v1/tokenize", json!({"text": "hello"})), ("/api/v1/detokenize", json!({"tokens": [104, 105]}))]
    {
        // An answer that is ready and not yet read (a client that asks
        // and does not read holds an answer in the server's memory) ...
        let request: Request = Request::new(Method::POST, path).with_body(body.to_string());
        let mut waiting = server.on_request(request).await;
        assert_eq!(waiting.status_code, 200, "{path}");
        // ... is one of the requests the server takes at once.
        let (status, _, _) = Fixture::ask(&server, Method::POST, path, &[], Some(body.clone())).await;
        assert_eq!(status, 429, "{path}");
        let answer: Value = serde_json::from_str(&waiting.text().await.unwrap()).unwrap();
        assert!(answer.is_object(), "{path}");
        drop(waiting);
        let (status, _, _) = Fixture::ask(&server, Method::POST, path, &[], Some(body.clone())).await;
        assert_eq!(status, 200, "{path}");
    }
}

#[tokio::test]
async fn without_api_keys_every_host_and_origin_field_must_be_one_that_is_answered() {
    let server: APIServer = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    let ask = |fields: Vec<(&'static str, Vec<u8>)>| {
        let server: &APIServer = &server;
        async move {
            let mut request: Request =
                Request::new(Method::POST, "/api/v1/tokenize").with_body(json!({"text": "a"}).to_string());
            for (name, value) in fields {
                request = request.with_header(name, value);
            }
            server.on_request(request).await.status_code
        }
    };
    let own: (&str, Vec<u8>) = ("origin", b"http://127.0.0.1:8080".to_vec());
    let host: (&str, Vec<u8>) = ("host", b"127.0.0.1:8080".to_vec());
    assert_eq!(ask(vec![host.clone(), own.clone()]).await, 200);
    // A browser sends one Origin, of text. A second one, or one that is
    // not text, is no way past the first.
    assert_eq!(ask(vec![host.clone(), own.clone(), ("origin", b"http://attacker.example".to_vec())]).await, 403);
    assert_eq!(ask(vec![host.clone(), ("origin", b"http://attacker.example".to_vec()), own.clone()]).await, 403);
    assert_eq!(ask(vec![host.clone(), ("origin", vec![0xff, 0xfe, b'a'])]).await, 403);
    assert_eq!(ask(vec![host.clone(), ("origin", vec![0xff]), own.clone()]).await, 403);
    assert_eq!(ask(vec![("host", vec![0xff, b'x']), own.clone()]).await, 403);
    assert_eq!(ask(vec![host.clone(), ("host", b"attacker.example".to_vec())]).await, 403);
    // The pages of this very host, under the scheme a proxy in front of
    // the server speaks for it.
    assert_eq!(ask(vec![host.clone(), ("origin", b"https://127.0.0.1:8080".to_vec())]).await, 200);
    assert_eq!(ask(vec![host.clone(), ("origin", b"https://127.0.0.1:8081".to_vec())]).await, 403);
}

#[tokio::test(flavor = "multi_thread")]
async fn over_a_connection_the_host_and_origin_a_client_sends_are_those_checked() {
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let handle: ServerHandle =
        APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap().serve(&[Port::TCP(0)]).await.unwrap();
    let port: u16 = handle.address().unwrap().port();
    let status = |fields: String| async move {
        let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let request: String = format!("GET /v1/models HTTP/1.1\r\n{fields}Connection: close\r\n\r\n");
        client.write_all(request.as_bytes()).await.unwrap();
        let mut answer: Vec<u8> = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), client.read_to_end(&mut answer)).await.unwrap().unwrap();
        String::from_utf8_lossy(&answer).split(' ').nth(1).unwrap_or("").to_string()
    };
    // As a browser would send them: for the server by its address, and for
    // a name a page pointed at it; from the server's own pages, and from a
    // page of elsewhere.
    assert_eq!(status(format!("Host: 127.0.0.1:{port}\r\n")).await, "200");
    assert_eq!(status(format!("Host: localhost:{port}\r\n")).await, "200");
    assert_eq!(status(format!("Host: attacker.example:{port}\r\n")).await, "403");
    assert_eq!(status(format!("Host: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\n")).await, "200");
    assert_eq!(status(format!("Host: 127.0.0.1:{port}\r\nOrigin: http://attacker.example\r\n")).await, "403");
    assert_eq!(status(format!("Host: 127.0.0.1:{port}\r\nOrigin: null\r\n")).await, "403");
    // The name of an absolute request target is the request's host
    // (RFC 9112 section 3.2.2), whatever its Host field says.
    let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let request: String = format!(
        "GET http://attacker.example:{port}/v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    client.write_all(request.as_bytes()).await.unwrap();
    let mut answer: Vec<u8> = Vec::new();
    tokio::time::timeout(Duration::from_secs(30), client.read_to_end(&mut answer)).await.unwrap().unwrap();
    let answer: String = String::from_utf8_lossy(&answer).into_owned();
    assert!(!answer.starts_with("HTTP/1.1 200 "), "{}", &answer[..answer.len().min(80)]);
    handle.close(Some(1.0)).await;
}

#[tokio::test]
async fn count_and_tokenize_accept_text_beyond_the_generation_limit() {
    let engine = Fixture::engine();
    let n = engine.context_length();
    let server = APIServer::new(engine, ServerOptions::new("fixture")).unwrap();
    let text = "8".repeat(n + 17);
    let (status, _, body) =
        Fixture::ask(&server, Method::POST, "/api/v1/tokenize", &[], Some(json!({"text":text}))).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["tokens"].as_array().unwrap().len(), n + 17);

    let chat = json!({"model":"fixture","max_tokens":1,"messages":[{"role":"user","content":text}]});
    let headers = [("anthropic-version", "2023-06-01")];
    let (status, _, body) =
        Fixture::ask(&server, Method::POST, "/v1/messages/count_tokens", &headers, Some(chat.clone())).await;
    assert_eq!(status, 200, "{body}");
    assert!(serde_json::from_str::<Value>(&body).unwrap()["input_tokens"].as_u64().unwrap() > n as u64);

    for (path, request) in [
        ("/api/v1/generate", json!({"prompt":text,"max_tokens":1})),
        ("/v1/completions", json!({"prompt":"8".repeat(n),"model":"fixture","max_tokens":1,"stream":true})),
        ("/v1/chat/completions", chat.clone()),
        ("/v1/messages", chat),
    ] {
        let extra = if path == "/v1/messages" { &headers[..] } else { &[] };
        let (status, _, body) = Fixture::ask(&server, Method::POST, path, extra, Some(request)).await;
        assert_eq!(status, 400, "{path} {body}");
        assert!(body.contains("limit"), "{path} {body}");
    }
    let valid = json!({"model":"fixture","prompt":"8".repeat(n-1),"max_tokens":1});
    let (status, _, body) = Fixture::ask(&server, Method::POST, "/v1/completions", &[], Some(valid)).await;
    assert_eq!(status, 200, "{body}");
}

#[tokio::test]
async fn detokenization_checks_the_size_of_the_expanded_token_bytes() {
    let mut options = ServerOptions::new("fixture");
    let n = 8;
    options.max_body_bytes = n * Fixture::SPECIALS[0].0.len();
    let server = APIServer::new(Fixture::engine(), options).unwrap();
    for (count, want) in [(n, 200), (n + 1, 400)] {
        let ids = json!({"tokens":vec![256;count]});
        let (status, _, answer) = Fixture::ask(&server, Method::POST, "/api/v1/detokenize", &[], Some(ids)).await;
        assert_eq!(status, want, "{answer}");
        if want == 200 {
            assert_eq!(serde_json::from_str::<Value>(&answer).unwrap()["text"], Fixture::SPECIALS[0].0.repeat(n));
        }
    }
}

/// Every API tells the speeds and rates of a generation in the same form, in whole answers
/// and at the end of streams, and they fit the counts of its usage.
#[tokio::test(flavor = "multi_thread")]
async fn every_answer_tells_its_timings() {
    let server = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    let check = |timings: &Value, prompt: u64, cached: u64, generated: u64| {
        assert_eq!(timings["cached_tokens"], json!(cached), "{timings}");
        assert_eq!(timings["processed_prompt_tokens"], json!(prompt - cached));
        assert_eq!(timings["generated_tokens"], json!(generated));
        assert_eq!(timings["cache_hit_rate"], json!(cached as f64 / prompt as f64));
        let number = |key: &str| timings[key].as_f64().unwrap_or_else(|| panic!("{key}: {timings}"));
        let (seconds, speed) = (number("prompt_seconds"), number("prompt_tokens_per_second"));
        assert!((seconds * speed - (prompt - cached) as f64).abs() < 1e-6);
        // The first token comes with the prompt.
        if generated > 1 {
            let (seconds, speed) = (number("generation_seconds"), number("generation_tokens_per_second"));
            assert!((seconds * speed - (generated - 1) as f64).abs() < 1e-6);
        } else {
            assert_eq!(timings["generation_tokens_per_second"], Value::Null);
        }
        assert!(number("time_to_first_token_seconds") >= number("prompt_seconds"));
        assert!(number("waiting_seconds") >= 0.0);
        assert_eq!(timings["draft_acceptance_rate"], Value::Null);
    };
    let anthropic = [("anthropic-version", "2023-06-01")];
    let messages = json!([{"role": "user", "content": "How long does this take, and how fast is it?"}]);
    let mut totals = (0, 0, 0);
    for (path, headers) in [
        ("/api/v1/chat", &[][..]),
        ("/v1/chat/completions", &[]),
        ("/v1/messages", &anthropic),
        ("/v1/completions", &[]),
    ] {
        for stream in [false, true] {
            let mut body = json!({"model": "fixture", "messages": messages, "max_tokens": 6, "stream": stream});
            if path == "/v1/completions" {
                body = json!({"prompt": format!("A prompt of its own, {stream}"), "max_tokens": 6, "stream": stream});
            }
            if stream && path.starts_with("/v1/c") {
                body["stream_options"] = json!({"include_usage": true});
            }
            let (status, _, text) = Fixture::ask(&server, Method::POST, path, headers, Some(body)).await;
            assert_eq!(status, 200, "{path}: {text}");
            let parts: Vec<Value> = if stream {
                let events = Fixture::events(&text).into_iter().filter(|(_, data)| data != "[DONE]");
                events.map(|(_, data)| serde_json::from_str(&data).unwrap()).collect()
            } else {
                vec![serde_json::from_str(&text).unwrap()]
            };
            let timed: Vec<&Value> = parts.iter().filter_map(|part| part.get("timings")).collect();
            assert_eq!(timed.len(), 1, "{path}, stream {stream}: {text}");
            let usage =
                parts.iter().rev().filter_map(|part| part.get("usage")).find(|usage| usage.is_object()).unwrap();
            let count = |key: &str| usage[key].as_u64().unwrap();
            let (prompt, cached, generated) = match path {
                "/api/v1/chat" => (count("prompt_tokens"), count("cached_tokens"), count("completion_tokens")),
                "/v1/messages" => {
                    let cached = count("cache_read_input_tokens");
                    (count("input_tokens") + cached, cached, count("output_tokens"))
                }
                _ => {
                    let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
                    (count("prompt_tokens"), cached, count("completion_tokens"))
                }
            };
            if cached < prompt {
                check(timed[0], prompt, cached, generated);
            } else {
                // All of the prompt was known: there is no speed of reading it.
                assert_eq!(timed[0]["cache_hit_rate"], json!(1.0));
                assert_eq!(timed[0]["prompt_tokens_per_second"], Value::Null);
            }
            totals = (totals.0 + prompt, totals.1 + cached, totals.2 + generated);
        }
    }
    assert!(totals.1 > 0, "no prompt was reused");
    let (status, _, body) = Fixture::ask(&server, Method::GET, "/api/v1/status", &[], None).await;
    let state: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(state["requests"], json!({"completed": 8, "cancelled": 0, "failed": 0}));
    assert_eq!(
        [&state["prompt_tokens"], &state["cached_tokens"], &state["generated_tokens"]],
        [&json!(totals.0), &json!(totals.1), &json!(totals.2)]
    );
    assert_eq!(state["cache_hit_rate"], json!(totals.1 as f64 / totals.0 as f64));
    assert_eq!(state["max_pending"], json!(ServerOptions::DEFAULT_MAX_PENDING));
}

/// ErtLM's own streams tell how far the prompt is, and how many tokens there are.
#[tokio::test(flavor = "multi_thread")]
async fn a_native_stream_tells_its_progress() {
    let server = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    let body = json!({"messages": [{"role": "user", "content": "x".repeat(400)}], "max_tokens": 5, "stream": true});
    let (status, _, text) = Fixture::ask(&server, Method::POST, "/api/v1/chat", &[], Some(body)).await;
    assert_eq!(status, 200);
    let events = Fixture::events(&text);
    let of = |wanted: &str| -> Vec<Value> {
        let found = events.iter().filter(|(name, _)| name.as_deref() == Some(wanted));
        found.map(|(_, data)| serde_json::from_str(data).unwrap()).collect()
    };
    let (start, progress, done) = (of("start"), of("progress"), of("done"));
    let total = start[0]["prompt_tokens"].as_u64().unwrap();
    assert!(!progress.is_empty() && progress.iter().all(|p| p["prompt_tokens"] == json!(total)));
    let steps: Vec<u64> = progress.iter().map(|p| p["processed_tokens"].as_u64().unwrap()).collect();
    assert!(steps.is_sorted() && steps[0] == 0 && steps.last() == Some(&total), "{steps:?}");
    let counts: Vec<u64> = of("content").iter().map(|c| c["tokens"].as_u64().unwrap()).collect();
    assert!(counts.is_sorted());
    assert!(counts.last().copied().unwrap_or(0) <= done[0]["usage"]["completion_tokens"].as_u64().unwrap());
}

/// What a request finds in the prefix cache would tell one client what another asked: clients
/// with different keys share nothing, and those with the same key do.
#[tokio::test(flavor = "multi_thread")]
async fn clients_with_different_keys_do_not_share_prompts() {
    let mut options = ServerOptions::new("fixture");
    options.api_keys = vec!["first".into(), "second".into()];
    let server = APIServer::new(Fixture::engine(), options).unwrap();
    let cached = |field: &'static str, value: &'static str| {
        let server = &server;
        async move {
            let body = json!({"messages": [{"role": "user", "content": "A secret of some length to be kept."}],
                "max_tokens": 1});
            let (status, _, text) =
                Fixture::ask(server, Method::POST, "/v1/chat/completions", &[(field, value)], Some(body)).await;
            assert_eq!(status, 200, "{text}");
            let answer: Value = serde_json::from_str(&text).unwrap();
            answer["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap()
        }
    };
    assert_eq!(cached("authorization", "Bearer first").await, 0);
    assert_eq!(cached("authorization", "Bearer second").await, 0);
    assert!(cached("x-api-key", "first").await > 0);
    assert!(cached("x-api-key", "second").await > 0);
}

/// The web interface is there without a key, because it says nothing of the model; what it
/// asks for is not. Its policy keeps it to this server.
#[tokio::test(flavor = "multi_thread")]
async fn the_web_interface_is_served_and_can_be_left_out() {
    let mut options = ServerOptions::new("fixture");
    options.api_keys = vec!["key".into()];
    let engine = Fixture::engine();
    let server = APIServer::new(Arc::clone(&engine), options.clone()).unwrap();
    let (status, headers, page) = Fixture::ask(&server, Method::GET, "/", &[], None).await;
    assert_eq!((status, headers.get("content-type")), (200, Some("text/html; charset=utf-8")));
    // Every file the page and its scripts name is there, and nothing of another server is named.
    let mut files: Vec<String> = Vec::new();
    let mut open = vec![page];
    while let Some(text) = open.pop() {
        for name in text.split(['"', '\'']).filter(|part| part.starts_with("/ui/") || part.starts_with("./")) {
            let path = name.replace("./", "/ui/");
            if files.contains(&path) {
                continue;
            }
            let (status, headers, text) = Fixture::ask(&server, Method::GET, &path, &[], None).await;
            assert_eq!(status, 200, "{path}");
            let policy = headers.get("content-security-policy").unwrap();
            assert!(policy.contains("default-src 'none'"), "{path}: {policy}");
            assert!(!policy.contains("http") && !policy.contains('*'), "{path}: {policy}");
            assert_eq!(headers.get("x-content-type-options"), Some("nosniff"));
            files.push(path);
            open.push(text);
        }
    }
    assert!(files.len() >= 5, "{files:?}");
    // Pages that a model wrote run in a sandbox without an origin.
    let (_, headers, _) = Fixture::ask(&server, Method::GET, "/ui/preview.html", &[], None).await;
    let policy = headers.get("content-security-policy").unwrap();
    assert!(policy.contains("sandbox allow-scripts;") && !policy.contains("allow-same-origin"), "{policy}");
    for path in ["/api/v1/model", "/api/v1/status"] {
        assert_eq!(Fixture::ask(&server, Method::GET, path, &[], None).await.0, 401, "{path}");
    }
    let (status, headers, _) = Fixture::ask(&server, Method::POST, "/", &[], Some(json!({}))).await;
    assert_eq!((status, headers.get("allow")), (405, Some("GET, HEAD")));
    options.web_ui = false;
    let server = APIServer::new(engine, options).unwrap();
    for path in ["/", "/ui/app.js"] {
        assert_eq!(Fixture::ask(&server, Method::GET, path, &[("x-api-key", "key")], None).await.0, 404, "{path}");
    }
}

/// A body over the limit is answered with the API's own error, over a connection, to a client
/// that sends all of it before it reads; and HTTP/2, which has no time limit for a client
/// that stops reading, is not spoken.
#[tokio::test(flavor = "multi_thread")]
async fn over_a_connection_a_body_that_is_too_large_gets_its_answer() {
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut options = ServerOptions::new("fixture");
    options.max_body_bytes = 100_000;
    let handle = APIServer::new(Fixture::engine(), options).unwrap().serve(&[Port::TCP(0)]).await.unwrap();
    let port = handle.address().unwrap().port();
    let exchange = |head: String, body: Vec<u8>| async move {
        let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        client.write_all(head.as_bytes()).await.unwrap();
        for piece in body.chunks(8192) {
            client.write_all(piece).await.unwrap();
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let mut answer: Vec<u8> = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), client.read_to_end(&mut answer)).await.unwrap().unwrap();
        String::from_utf8_lossy(&answer).into_owned()
    };
    let text = json!({"text": "a".repeat(400_000)}).to_string();
    let head = |length: &str| {
        format!("POST /api/v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n{length}\r\n\r\n")
    };
    let mut chunked = Vec::new();
    for piece in text.as_bytes().chunks(5000) {
        chunked.extend(format!("{:x}\r\n", piece.len()).bytes().chain(piece.iter().copied()).chain(*b"\r\n"));
    }
    chunked.extend(b"0\r\n\r\n");
    for (length, body) in [
        (format!("Content-Length: {}", text.len()), text.clone().into_bytes()),
        ("Transfer-Encoding: chunked".to_string(), chunked),
    ] {
        let answer = exchange(head(&length), body).await;
        assert!(answer.starts_with("HTTP/1.1 413 "), "{length}: {answer}");
        assert!(answer.contains(r#""kind":"too_large""#), "{length}: {answer}");
    }
    let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    client.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\0\0\0\x04\0\0\0\0\0").await.unwrap();
    let mut answer: Vec<u8> = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(30), client.read_to_end(&mut answer)).await.unwrap();
    assert!(answer.is_empty() || answer.starts_with(b"HTTP/1.1 "), "{answer:?}");
    handle.close(Some(1.0)).await;
}

/// Calls of one answer after another have ids of their own, and a client that wants a single
/// call gets an answer that ends with it.
#[tokio::test]
async fn an_answer_ends_after_its_first_call_if_asked_to() {
    use std::sync::atomic::AtomicUsize;

    use ertlm_chat::{ChatEvent, OutputParser, ToolCall};
    use ertlm_server::runner::{Admission, Generations, Prepared, Runner};

    /// Text, then a call with every further token.
    struct Calls(usize);
    impl OutputParser for Calls {
        fn push(&mut self, _text: &str) -> Vec<ChatEvent> {
            self.0 += 1;
            if self.0 == 1 {
                return vec![ChatEvent::Content("text".into())];
            }
            let call = ToolCall { id: format!("call_{}", self.0), name: "f".into(), arguments: Default::default() };
            vec![ChatEvent::ToolCall(call.clone()), ChatEvent::ToolCall(call)]
        }
        fn finish(&mut self) -> Vec<ChatEvent> {
            vec![ChatEvent::Content("rest".into())]
        }
    }
    let engine = Fixture::engine();
    for (single_call, calls, reason) in [(true, 1, "end"), (false, 6, "length")] {
        let mut request = ertlm::GenerationRequest::new(vec![97; 4], 4, SamplerConfig::greedy());
        request.ignore_end = true;
        // (Bytes above 127 alone are held back as parts of characters.)
        let prepared = Prepared { request, parser: Box::new(Calls(0)), single_call };
        let admission = Admission::acquire(&Arc::new(AtomicUsize::new(0)), 1).unwrap();
        let render = |outcome: &ertlm_server::runner::Outcome, result: &ertlm::GenerationResult| json!({"calls": outcome.tool_calls.len(), "content": outcome.content, "reason": result.finish_reason});
        let mut response =
            Runner::respond(&engine, prepared, admission, &Generations::new(), None, render).await.unwrap();
        let answer: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(answer["reason"], reason, "{answer}");
        assert!(answer["calls"].as_u64().unwrap() <= calls, "{answer}");
        if single_call {
            assert_eq!((&answer["calls"], &answer["content"]), (&json!(1), &json!("text")));
        }
    }
}

#[tokio::test]
async fn parameters_that_promise_what_is_not_done_are_refused() {
    let server = APIServer::new(Fixture::engine(), ServerOptions::new("fixture")).unwrap();
    let user = json!([{"role": "user", "content": "hi"}]);
    let schema = json!({"format": {"type": "json_schema", "schema": {"type": "object"}}});
    for (path, field, value, status) in [
        ("/v1/chat/completions", "functions", json!([{"name": "f"}]), 400),
        ("/v1/chat/completions", "function_call", json!("auto"), 400),
        ("/v1/chat/completions", "best_of", json!(2), 400),
        ("/v1/chat/completions", "best_of", json!(1), 200),
        ("/v1/chat/completions", "reasoning_effort", json!("none"), 200),
        ("/v1/messages", "output_config", schema, 400),
        ("/v1/messages", "output_config", json!({"effort": "high"}), 200),
        // An answer that is begun, and instructions in the middle.
        ("/v1/messages", "messages", json!([user[0], {"role": "assistant", "content": "It is"}]), 400),
        ("/v1/messages", "messages", json!([user[0], {"role": "system", "content": "Be brief."}]), 200),
    ] {
        let mut body = json!({"messages": user, "max_tokens": 1});
        body[field] = value;
        let headers = [("anthropic-version", "2023-06-01")];
        let (got, _, text) = Fixture::ask(&server, Method::POST, path, &headers, Some(body)).await;
        assert_eq!(got, status, "{path} {field}: {text}");
    }
}

/// The whole answer to a stream of `POST /v1/completions` whose client reads nothing for `pause`, with
/// events that are far more than a connection holds.
async fn answer_after_a_pause(write_timeout: f64, pause: std::time::Duration) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut options: ServerOptions = ServerOptions::new("m".repeat(40_000));
    options.write_timeout = write_timeout;
    let server: APIServer = APIServer::new(Fixture::engine(), options).unwrap();
    let pending = server.pending();
    let handle: ServerHandle = server.serve(&[Port::TCP(0)]).await.unwrap();
    let port: u16 = handle.address().unwrap().port();
    let body: String = json!({"prompt": "hello", "max_tokens": 480, "stream": true, "temperature": 0}).to_string();
    let head: String = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    client.write_all(format!("{head}{body}").as_bytes()).await.unwrap();
    tokio::time::sleep(pause).await;
    if write_timeout > 0.0 && pause.as_secs_f64() > write_timeout {
        // Its place is free, though it still holds its connection open.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while pending.load(std::sync::atomic::Ordering::Acquire) > 0 {
            assert!(std::time::Instant::now() < deadline, "the place was not given back");
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }
    let mut answer: Vec<u8> = Vec::new();
    // (A reset connection is an end, too.)
    let _ = client.read_to_end(&mut answer).await;
    handle.close(Some(1.0)).await;
    String::from_utf8_lossy(&answer).into_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_takes_nothing_for_too_long_is_let_go() {
    use std::time::Duration;

    let ended = |answer: &str| answer.contains("data: [DONE]") && answer.ends_with("\r\n0\r\n\r\n");
    let pause: Duration = Duration::from_secs(2);
    let (cut, whole, unlimited) = tokio::join!(
        answer_after_a_pause(0.5, pause),
        answer_after_a_pause(60.0, pause),
        answer_after_a_pause(0.0, pause)
    );
    // RFC 9112 section 7.1: a chunked body without its last chunk is incomplete.
    assert!(!ended(&cut) && !cut.ends_with("\r\n0\r\n\r\n"));
    assert!(ended(&whole) && ended(&unlimited));
}

#[test]
fn consecutive_messages_of_one_role_are_one_turn() {
    use ertlm_chat::{Message, Role};
    use ertlm_server::anthropic::Anthropic;

    // The Messages API: "consecutive user or assistant turns in your request will be combined into a
    // single turn".
    let turns = |messages: Value| -> Vec<Message> {
        Anthropic::count_request(json!({"messages": messages}).as_object().unwrap()).unwrap().messages
    };
    let result = |id: &str| json!({"type": "tool_result", "tool_use_id": id, "content": id});
    let read = turns(json!([
        {"role": "user", "content": "one"},
        {"role": "user", "content": [{"type": "text", "text": "two"}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": ""}, {"type": "text", "text": "three"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "f", "input": {}}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "b", "name": "f", "input": {}}]},
        {"role": "user", "content": [result("a")]},
        {"role": "user", "content": [result("b"), {"type": "text", "text": "four"}]},
        {"role": "user", "content": "five"},
    ]));
    assert_eq!(
        read.iter().map(|m| m.role).collect::<Vec<Role>>(),
        [Role::User, Role::Assistant, Role::Tool, Role::Tool, Role::User]
    );
    // Texts of two messages are not run together into one word.
    assert_eq!(read[0].joined_text().split_whitespace().collect::<Vec<&str>>(), ["one", "two"]);
    assert_eq!((read[1].joined_text().as_str(), read[1].reasoning.as_deref()), ("three", Some("hm")));
    assert_eq!(read[1].tool_calls.iter().map(|call| call.id.as_str()).collect::<Vec<&str>>(), ["a", "b"]);
    assert_eq!(read[2].tool_call_id.as_deref(), Some("a"));
    assert_eq!(read[4].joined_text().split_whitespace().collect::<Vec<&str>>(), ["four", "five"]);
}
