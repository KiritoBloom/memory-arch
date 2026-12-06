use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

use crate::error::{MemoryError, Result};

/// Default OpenAI-compatible base URL used when no override is configured.
pub const DEFAULT_SLEEP_LLM_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Default REM reflection model slug.
pub const DEFAULT_SLEEP_LLM_MODEL: &str = "deepseek/deepseek-chat";
/// Conservative input price ceiling: $0.30 per 1M input tokens.
pub const SLEEP_LLM_INPUT_USD_PER_TOKEN: f64 = 0.30 / 1_000_000.0;
/// Conservative output price ceiling: $0.90 per 1M output tokens.
pub const SLEEP_LLM_OUTPUT_USD_PER_TOKEN: f64 = 0.90 / 1_000_000.0;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(25);
const RETRY_BACKOFF: Duration = Duration::from_millis(150);
const TEMPERATURE: f64 = 0.2;
const MAX_TOKENS: u64 = 1800;
const MAX_TRANSIENT_RETRIES: usize = 1;

/// Backend contract for REM sleep reflection completions.
pub trait ReflectionBackend: Send + Sync {
    fn model(&self) -> &str;
    fn complete_json(&self, system_prompt: &str, user_payload: &Value) -> Result<Value>;
    fn live_calls(&self) -> usize;
    fn input_tokens(&self) -> u64;
    fn output_tokens(&self) -> u64;
    fn estimated_cost_usd(&self) -> f64;
}

/// OpenAI-compatible chat-completions client with a hard USD budget guard.
pub struct HttpReflectionClient {
    base_url: String,
    api_key: Option<String>,
    model: String,
    max_usd: f64,
    agent: ureq::Agent,
    live_calls: AtomicUsize,
    input_tokens: AtomicU64,
    output_tokens: AtomicU64,
}

impl fmt::Debug for HttpReflectionClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpReflectionClient")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_deref().map(|_| "<redacted>"))
            .field("model", &self.model)
            .field("max_usd", &self.max_usd)
            .field("live_calls", &self.live_calls())
            .field("estimated_cost_usd", &self.estimated_cost_usd())
            .finish()
    }
}

impl HttpReflectionClient {
    pub fn new(base_url: String, api_key: Option<String>, model: String, max_usd: f64) -> Self {
        let cleaned_base = base_url.trim().trim_end_matches('/').to_string();
        let base_url = if cleaned_base.is_empty() {
            DEFAULT_SLEEP_LLM_BASE_URL.to_string()
        } else {
            cleaned_base
        };
        let cleaned_model = model.trim().to_string();
        let model = if cleaned_model.is_empty() {
            DEFAULT_SLEEP_LLM_MODEL.to_string()
        } else {
            cleaned_model
        };
        let api_key = api_key.and_then(|key| {
            let trimmed = key.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });
        let agent = ureq::AgentBuilder::new().timeout(REQUEST_TIMEOUT).build();
        Self {
            base_url,
            api_key,
            model,
            max_usd,
            agent,
            live_calls: AtomicUsize::new(0),
            input_tokens: AtomicU64::new(0),
            output_tokens: AtomicU64::new(0),
        }
    }

    /// Load configuration from the process environment or the first matching `.env` file.
    ///
    /// Returns `None` when neither an API key nor a custom base URL is configured.
    pub fn from_env(env_paths: &[&Path], max_usd: f64) -> Option<Self> {
        Self::from_sources(env_paths, max_usd, &|name| std::env::var(name).ok())
    }

    fn from_sources(
        env_paths: &[&Path],
        max_usd: f64,
        process_var: &dyn Fn(&str) -> Option<String>,
    ) -> Option<Self> {
        let api_key = lookup_env(env_paths, process_var, "MEMORY_ARCH_LLM_API_KEY")
            .or_else(|| lookup_env(env_paths, process_var, "OPENAI_API_KEY"));
        let base_url = lookup_env(env_paths, process_var, "MEMORY_ARCH_LLM_BASE_URL");
        let model = lookup_env(env_paths, process_var, "MEMORY_ARCH_LLM_MODEL");
        if api_key.is_none() && base_url.is_none() {
            return None;
        }
        Some(Self::new(
            base_url.unwrap_or_else(|| DEFAULT_SLEEP_LLM_BASE_URL.to_string()),
            api_key,
            model.unwrap_or_else(|| DEFAULT_SLEEP_LLM_MODEL.to_string()),
            max_usd,
        ))
    }

    fn completion_url(&self) -> String {
        if self.base_url.ends_with("/chat/completions") {
            self.base_url.clone()
        } else {
            format!("{}/chat/completions", self.base_url)
        }
    }

    fn request_body(&self, system_prompt: &str, user_content: &str, json_format: bool) -> Vec<u8> {
        let mut payload = json!({
            "model": self.model,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_content },
            ],
        });
        if json_format {
            payload["response_format"] = json!({ "type": "json_object" });
        }
        serde_json::to_vec(&payload).unwrap_or_default()
    }

    fn send(&self, body: &[u8], url: &str) -> std::result::Result<Value, SendFailure> {
        let mut req = self.agent.post(url).set("Content-Type", "application/json");
        if let Some(ref key) = self.api_key {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        match req.send_bytes(body) {
            Ok(resp) => resp
                .into_json::<Value>()
                .map_err(|e| SendFailure::Fatal(format!("sleep LLM returned invalid JSON: {e}"))),
            Err(ureq::Error::Status(code, resp)) => {
                let detail = resp.into_string().unwrap_or_default();
                Err(SendFailure::Status { code, detail })
            }
            Err(ureq::Error::Transport(t)) => Err(SendFailure::Fatal(format!(
                "sleep LLM transport error: {}",
                t.kind()
            ))),
        }
    }

    fn record_usage(&self, raw: &Value, input_chars: usize, output_chars: usize) {
        let usage = raw.get("usage");
        let input = usage
            .and_then(|u| u.get("prompt_tokens").or_else(|| u.get("input_tokens")))
            .and_then(Value::as_u64)
            .unwrap_or_else(|| (input_chars / 4) as u64);
        let output = usage
            .and_then(|u| {
                u.get("completion_tokens")
                    .or_else(|| u.get("output_tokens"))
            })
            .and_then(Value::as_u64)
            .unwrap_or_else(|| (output_chars / 4) as u64);
        self.live_calls.fetch_add(1, Ordering::Relaxed);
        self.input_tokens.fetch_add(input, Ordering::Relaxed);
        self.output_tokens.fetch_add(output, Ordering::Relaxed);
    }
}

enum SendFailure {
    Status { code: u16, detail: String },
    Fatal(String),
}

fn lookup_env(
    env_paths: &[&Path],
    process_var: &dyn Fn(&str) -> Option<String>,
    name: &str,
) -> Option<String> {
    if let Some(value) = process_var(name) {
        let trimmed = value.trim().to_string();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    let prefix = format!("{name}=");
    for path in env_paths {
        let content = match std::fs::read_to_string(path) {
            Ok(c) => c,
            Err(_) => continue,
        };
        for line in content.lines() {
            let clean = line.trim().trim_start_matches('\u{feff}');
            let clean = clean.strip_prefix("export ").unwrap_or(clean);
            if let Some(rest) = clean.strip_prefix(prefix.as_str()) {
                if let Some(value) = unquote_env_value(rest) {
                    return Some(value);
                }
            }
        }
    }
    None
}

fn unquote_env_value(raw: &str) -> Option<String> {
    let mut value = raw.trim();
    if value.starts_with('"') || value.starts_with('\'') {
        let quote = value.chars().next().unwrap_or_default();
        if let Some(end) = value[1..].find(quote) {
            value = &value[1..=end];
        }
    } else {
        value = value.split(" #").next().unwrap_or(value).trim();
    }
    let unquoted = if value.len() >= 2
        && ((value.starts_with('"') && value.ends_with('"'))
            || (value.starts_with('\'') && value.ends_with('\'')))
    {
        &value[1..value.len() - 1]
    } else {
        value
    };
    let trimmed = unquoted.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn message_content(raw: &Value) -> Option<&str> {
    raw.get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
}

fn extract_json_object(content: &str) -> Result<Value> {
    let trimmed = content.trim();
    let stripped = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
        .map(str::trim)
        .and_then(|inner| inner.strip_suffix("```").map(str::trim))
        .unwrap_or(trimmed);

    if let Ok(value) = serde_json::from_str::<Value>(stripped) {
        return ensure_object(value);
    }

    if let (Some(start), Some(end)) = (stripped.find('{'), stripped.rfind('}')) {
        if end > start {
            if let Ok(value) = serde_json::from_str::<Value>(&stripped[start..=end]) {
                return ensure_object(value);
            }
        }
    }

    Err(MemoryError::Jev(
        "sleep LLM content did not contain a JSON object".into(),
    ))
}

fn ensure_object(value: Value) -> Result<Value> {
    match value {
        Value::Object(_) => Ok(value),
        _ => Err(MemoryError::Jev(
            "sleep LLM content is not a JSON object".into(),
        )),
    }
}

impl ReflectionBackend for HttpReflectionClient {
    fn model(&self) -> &str {
        &self.model
    }

    fn complete_json(&self, system_prompt: &str, user_payload: &Value) -> Result<Value> {
        if self.estimated_cost_usd() >= self.max_usd {
            return Err(MemoryError::Jev("sleep LLM USD ceiling reached".into()));
        }

        let user_content = serde_json::to_string(user_payload)?;
        let input_chars = system_prompt.chars().count() + user_content.chars().count();
        let url = self.completion_url();
        let mut json_format = true;
        let mut transient_retries = 0usize;

        loop {
            let body = self.request_body(system_prompt, &user_content, json_format);
            match self.send(&body, &url) {
                Ok(raw) => {
                    let content = message_content(&raw).ok_or_else(|| {
                        MemoryError::Jev("sleep LLM response missing message content".into())
                    })?;
                    let parsed = extract_json_object(content)?;
                    self.record_usage(&raw, input_chars, content.chars().count());
                    return Ok(parsed);
                }
                Err(SendFailure::Status { code, detail }) => {
                    let lower = detail.to_lowercase();
                    let format_issue = code == 400
                        && json_format
                        && (lower.contains("response_format") || lower.contains("json_object"));
                    if format_issue {
                        json_format = false;
                        continue;
                    }
                    if code == 429 || code >= 500 {
                        if transient_retries >= MAX_TRANSIENT_RETRIES {
                            return Err(MemoryError::Jev(format!("sleep LLM HTTP {code}")));
                        }
                        transient_retries += 1;
                        thread::sleep(RETRY_BACKOFF);
                        continue;
                    }
                    return Err(MemoryError::Jev(format!("sleep LLM HTTP {code}")));
                }
                Err(SendFailure::Fatal(message)) => {
                    return Err(MemoryError::Jev(message));
                }
            }
        }
    }

    fn live_calls(&self) -> usize {
        self.live_calls.load(Ordering::Relaxed)
    }

    fn input_tokens(&self) -> u64 {
        self.input_tokens.load(Ordering::Relaxed)
    }

    fn output_tokens(&self) -> u64 {
        self.output_tokens.load(Ordering::Relaxed)
    }

    fn estimated_cost_usd(&self) -> f64 {
        self.input_tokens() as f64 * SLEEP_LLM_INPUT_USD_PER_TOKEN
            + self.output_tokens() as f64 * SLEEP_LLM_OUTPUT_USD_PER_TOKEN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    struct MockReply {
        status: u16,
        body: String,
    }

    impl MockReply {
        fn json(body: &str) -> Self {
            Self {
                status: 200,
                body: body.to_string(),
            }
        }

        fn status(status: u16, body: &str) -> Self {
            Self {
                status,
                body: body.to_string(),
            }
        }
    }

    struct MockServer {
        base_url: String,
        addr: std::net::SocketAddr,
        shutdown: Arc<AtomicBool>,
        hits: Arc<Mutex<Vec<(String, String)>>>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl MockServer {
        fn start(replies: Vec<MockReply>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
            let addr = listener.local_addr().expect("mock address");
            let shutdown = Arc::new(AtomicBool::new(false));
            let hits: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
            let thread_hits = Arc::clone(&hits);
            let thread_shutdown = Arc::clone(&shutdown);
            let handle = std::thread::spawn(move || {
                for reply in replies {
                    let (stream, _) = match listener.accept() {
                        Ok(pair) => pair,
                        Err(_) => return,
                    };
                    if thread_shutdown.load(Ordering::SeqCst) {
                        return;
                    }
                    serve(stream, &reply, &thread_hits);
                }
            });
            Self {
                base_url: format!("http://{addr}/v1"),
                addr,
                shutdown,
                hits,
                handle: Some(handle),
            }
        }

        fn hits(&self) -> usize {
            self.hits.lock().expect("hits lock").len()
        }

        fn bodies(&self) -> Vec<String> {
            self.hits
                .lock()
                .expect("hits lock")
                .iter()
                .map(|(_, body)| body.clone())
                .collect()
        }

        fn paths(&self) -> Vec<String> {
            self.hits
                .lock()
                .expect("hits lock")
                .iter()
                .map(|(path, _)| path.clone())
                .collect()
        }
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect(self.addr);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn serve(mut stream: TcpStream, reply: &MockReply, hits: &Mutex<Vec<(String, String)>>) {
        let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
        let mut request_line = String::new();
        let _ = reader.read_line(&mut request_line);
        let path = request_line
            .split_whitespace()
            .nth(1)
            .unwrap_or_default()
            .to_string();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let trimmed = line.trim_end();
            if trimmed.is_empty() {
                break;
            }
            let lower = trimmed.to_ascii_lowercase();
            if let Some(rest) = lower.strip_prefix("content-length:") {
                content_length = rest.trim().parse().unwrap_or(0);
            }
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            let _ = reader.read_exact(&mut body);
        }
        hits.lock()
            .expect("hits lock")
            .push((path, String::from_utf8_lossy(&body).to_string()));
        let head = format!(
            "HTTP/1.1 {} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            reply.status,
            reply.body.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(reply.body.as_bytes());
        let _ = stream.flush();
    }

    fn completion_body(content: &str, prompt_tokens: u64, completion_tokens: u64) -> String {
        json!({
            "choices": [{ "message": { "role": "assistant", "content": content } }],
            "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens },
        })
        .to_string()
    }

    fn client_for(server: &MockServer, max_usd: f64) -> HttpReflectionClient {
        HttpReflectionClient::new(
            server.base_url.clone(),
            Some("sk-test-key".to_string()),
            "test-model".to_string(),
            max_usd,
        )
    }

    #[test]
    fn parses_valid_json_completion_and_tracks_usage() {
        let server = MockServer::start(vec![MockReply::json(&completion_body(
            "{\"summary\": \"ok\", \"strength\": 0.5}",
            120,
            40,
        ))]);
        let client = client_for(&server, 10.0);
        let out = client
            .complete_json("system", &json!({ "episode": 1 }))
            .expect("completion succeeds");
        assert_eq!(out["summary"], json!("ok"));
        assert_eq!(client.live_calls(), 1);
        assert_eq!(client.input_tokens(), 120);
        assert_eq!(client.output_tokens(), 40);
        let expected =
            120.0 * SLEEP_LLM_INPUT_USD_PER_TOKEN + 40.0 * SLEEP_LLM_OUTPUT_USD_PER_TOKEN;
        assert!((client.estimated_cost_usd() - expected).abs() < 1e-12);
        assert_eq!(server.hits(), 1);
    }

    #[test]
    fn posts_to_chat_completions_path() {
        let server = MockServer::start(vec![MockReply::json(&completion_body(
            "{\"ok\": true}",
            10,
            5,
        ))]);
        let client = client_for(&server, 10.0);
        client
            .complete_json("sys", &json!({ "a": 1 }))
            .expect("completion succeeds");
        assert_eq!(server.paths(), vec!["/v1/chat/completions".to_string()]);
        let body = &server.bodies()[0];
        assert!(body.contains("\"response_format\""));
        assert!(body.contains("\"json_object\""));
        assert!(body.contains("\"max_tokens\":1800"));
    }

    #[test]
    fn accepts_full_completion_url_without_duplication() {
        let server = MockServer::start(vec![MockReply::json(&completion_body(
            "{\"ok\": true}",
            1,
            1,
        ))]);
        let full = format!("{}/chat/completions", server.base_url);
        let client = HttpReflectionClient::new(full, None, "m".to_string(), 10.0);
        assert_eq!(
            client.completion_url(),
            format!("{}/chat/completions", server.base_url)
        );
        client
            .complete_json("sys", &json!({}))
            .expect("completion succeeds");
        assert_eq!(server.paths(), vec!["/v1/chat/completions".to_string()]);
    }

    #[test]
    fn strips_json_markdown_fences() {
        let fenced = "```json\n{\"reflections\": [1, 2]}\n```";
        let server = MockServer::start(vec![MockReply::json(&completion_body(fenced, 10, 10))]);
        let client = client_for(&server, 10.0);
        let out = client
            .complete_json("sys", &json!({}))
            .expect("fenced completion succeeds");
        assert_eq!(out["reflections"], json!([1, 2]));
    }

    #[test]
    fn strips_bare_markdown_fences() {
        let fenced = "```\n{\"kind\": \"rem\"}\n```";
        let server = MockServer::start(vec![MockReply::json(&completion_body(fenced, 10, 10))]);
        let client = client_for(&server, 10.0);
        let out = client
            .complete_json("sys", &json!({}))
            .expect("fenced completion succeeds");
        assert_eq!(out["kind"], json!("rem"));
    }

    #[test]
    fn extracts_json_surrounded_by_prose() {
        let content = "Sure, here is the reflection:\n{\"insight\": \"deep\"}\nHope that helps!";
        let server = MockServer::start(vec![MockReply::json(&completion_body(content, 10, 10))]);
        let client = client_for(&server, 10.0);
        let out = client
            .complete_json("sys", &json!({}))
            .expect("prose-wrapped completion succeeds");
        assert_eq!(out["insight"], json!("deep"));
    }

    #[test]
    fn rejects_non_object_json() {
        let server = MockServer::start(vec![MockReply::json(&completion_body("[1, 2, 3]", 5, 5))]);
        let client = client_for(&server, 10.0);
        let err = client
            .complete_json("sys", &json!({}))
            .expect_err("array is not an object");
        assert!(err.to_string().contains("not a JSON object"));
        assert_eq!(client.live_calls(), 0);
    }

    #[test]
    fn retries_without_response_format_on_400() {
        let server = MockServer::start(vec![
            MockReply::status(
                400,
                "{\"error\": \"unsupported response_format json_object\"}",
            ),
            MockReply::json(&completion_body("{\"ok\": true}", 10, 10)),
        ]);
        let client = client_for(&server, 10.0);
        let out = client
            .complete_json("sys", &json!({}))
            .expect("fallback retry succeeds");
        assert_eq!(out["ok"], json!(true));
        let bodies = server.bodies();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0].contains("\"response_format\""));
        assert!(!bodies[1].contains("\"response_format\""));
        assert_eq!(client.live_calls(), 1);
    }

    #[test]
    fn retries_once_on_503_then_succeeds() {
        let server = MockServer::start(vec![
            MockReply::status(503, "upstream unavailable"),
            MockReply::json(&completion_body("{\"ok\": true}", 7, 3)),
        ]);
        let client = client_for(&server, 10.0);
        let out = client
            .complete_json("sys", &json!({}))
            .expect("transient retry succeeds");
        assert_eq!(out["ok"], json!(true));
        assert_eq!(server.hits(), 2);
        assert_eq!(client.live_calls(), 1);
    }

    #[test]
    fn propagates_non_retryable_400() {
        let server = MockServer::start(vec![MockReply::status(400, "bad request")]);
        let client = client_for(&server, 10.0);
        let err = client
            .complete_json("sys", &json!({}))
            .expect_err("hard 400 fails");
        assert!(err.to_string().contains("sleep LLM HTTP 400"));
        assert_eq!(server.hits(), 1);
    }

    #[test]
    fn budget_ceiling_blocks_further_calls() {
        let server = MockServer::start(vec![MockReply::json(&completion_body(
            "{\"ok\": true}",
            100_000,
            100_000,
        ))]);
        let client = client_for(&server, 0.05);
        client
            .complete_json("sys", &json!({}))
            .expect("first call within budget");
        assert!(client.estimated_cost_usd() >= 0.05);
        let err = client
            .complete_json("sys", &json!({}))
            .expect_err("budget exhausted");
        assert!(err.to_string().contains("USD ceiling reached"));
        assert_eq!(server.hits(), 1);
        assert_eq!(client.live_calls(), 1);
    }

    #[test]
    fn zero_budget_makes_no_http_calls() {
        let server = MockServer::start(vec![]);
        let client = client_for(&server, 0.0);
        let err = client
            .complete_json("sys", &json!({}))
            .expect_err("zero budget rejects");
        assert!(err.to_string().contains("USD ceiling reached"));
        assert_eq!(server.hits(), 0);
    }

    #[test]
    fn estimates_tokens_from_char_counts_without_usage() {
        let body = json!({
            "choices": [{ "message": { "content": "{\"n\": 1}" } }],
        })
        .to_string();
        let server = MockServer::start(vec![MockReply::json(&body)]);
        let client = client_for(&server, 10.0);
        let payload = json!({ "episode": "abcd" });
        client
            .complete_json("four", &payload)
            .expect("completion succeeds");
        let expected_input = (4 + payload.to_string().len()) / 4;
        assert_eq!(client.input_tokens(), expected_input as u64);
        assert_eq!(client.output_tokens(), ("{\"n\": 1}".len() / 4) as u64);
        assert!(client.estimated_cost_usd() > 0.0);
    }

    #[test]
    fn debug_never_leaks_api_key() {
        let client = HttpReflectionClient::new(
            "http://127.0.0.1:1/v1".to_string(),
            Some("sk-super-secret".to_string()),
            "m".to_string(),
            1.0,
        );
        let rendered = format!("{client:?}");
        assert!(rendered.contains("<redacted>"));
        assert!(!rendered.contains("sk-super-secret"));
    }

    #[test]
    fn new_normalizes_trailing_slash() {
        let client = HttpReflectionClient::new(
            "http://localhost:1234/v1/".to_string(),
            None,
            "m".to_string(),
            1.0,
        );
        assert_eq!(
            client.completion_url(),
            "http://localhost:1234/v1/chat/completions"
        );
    }

    fn temp_env_file(name: &str, contents: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("sleep_llm_{}_{}.env", name, std::process::id()));
        std::fs::write(&path, contents).expect("write temp env file");
        path
    }

    #[test]
    fn from_env_parses_dotenv_variants() {
        let contents = concat!(
            "# comment line\n",
            "\u{feff}# BOM-prefixed comment\n",
            "export MEMORY_ARCH_LLM_API_KEY=sk-dummy-from-file\n",
            "export MEMORY_ARCH_LLM_BASE_URL=\"http://127.0.0.1:9/v1\"\n",
            "MEMORY_ARCH_LLM_MODEL='dummy/model' # inline comment\n",
        );
        let path = temp_env_file("parsed", contents);
        let paths = [path.as_path()];
        let client = HttpReflectionClient::from_sources(&paths, 2.0, &|_| None)
            .expect("configured from file");
        assert_eq!(client.model(), "dummy/model");
        assert_eq!(
            client.completion_url(),
            "http://127.0.0.1:9/v1/chat/completions"
        );
        let rendered = format!("{client:?}");
        assert!(!rendered.contains("sk-dummy-from-file"));
        assert!(rendered.contains("<redacted>"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn from_env_handles_bom_and_quoted_key() {
        let contents = "\u{feff}MEMORY_ARCH_LLM_API_KEY=\"sk-dummy-bom-key\"\n";
        let path = temp_env_file("bom", contents);
        let paths = [path.as_path()];
        let client = HttpReflectionClient::from_sources(&paths, 1.0, &|_| None)
            .expect("configured from file");
        assert_eq!(client.model(), DEFAULT_SLEEP_LLM_MODEL);
        assert!(!format!("{client:?}").contains("sk-dummy-bom-key"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn from_env_falls_back_to_openai_api_key() {
        let path = temp_env_file("openai", "OPENAI_API_KEY=sk-dummy-openai\n");
        let paths = [path.as_path()];
        let client =
            HttpReflectionClient::from_sources(&paths, 1.0, &|_| None).expect("fallback key used");
        assert!(!format!("{client:?}").contains("sk-dummy-openai"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn from_env_returns_none_when_unconfigured() {
        let path = temp_env_file("empty", "# nothing here\nOTHER=1\n");
        let missing = std::path::PathBuf::from("this-path-does-not-exist.env");
        let paths = [missing.as_path(), path.as_path()];
        let result = HttpReflectionClient::from_sources(&paths, 1.0, &|_| None);
        let _ = std::fs::remove_file(&path);
        assert!(result.is_none());
    }

    #[test]
    fn from_env_ignores_empty_values() {
        let path = temp_env_file(
            "blank",
            "MEMORY_ARCH_LLM_API_KEY=\nMEMORY_ARCH_LLM_BASE_URL=\n",
        );
        let paths = [path.as_path()];
        let result = HttpReflectionClient::from_sources(&paths, 1.0, &|_| None);
        let _ = std::fs::remove_file(&path);
        assert!(result.is_none());
    }

    #[test]
    fn from_env_prefers_process_variable() {
        let path = temp_env_file(
            "process",
            "MEMORY_ARCH_LLM_BASE_URL=http://file.invalid/v1\n",
        );
        let paths = [path.as_path()];
        let client = HttpReflectionClient::from_sources(&paths, 1.0, &|name| {
            (name == "MEMORY_ARCH_LLM_API_KEY").then(|| "sk-dummy-process".to_string())
        })
        .expect("process key used");
        assert!(!format!("{client:?}").contains("sk-dummy-process"));
        let _ = std::fs::remove_file(&path);
    }
}
