use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::error::{MemoryError, Result};

/// Published Jev input token price: $0.042 per 1M input tokens.
pub const JEV_PRICE_PER_INPUT_TOKEN: f64 = 0.042 / 1_000_000.0;
pub const DEFAULT_JEV_MODEL: &str = "jev-1.14.0";
pub const TYPESAFE_ENDPOINT: &str = "https://api.typesafe.ai/v1/systemone";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Question {
    Noul {
        instructions: String,
    },
    Choice {
        instructions: String,
        criteria: HashMap<String, String>,
    },
    Score {
        instructions: String,
        criteria: Vec<String>,
    },
}

impl Question {
    pub fn noul(instructions: impl Into<String>) -> Self {
        Self::Noul {
            instructions: instructions.into(),
        }
    }

    pub fn choice(instructions: impl Into<String>, criteria: HashMap<String, String>) -> Self {
        Self::Choice {
            instructions: instructions.into(),
            criteria,
        }
    }

    pub fn score(instructions: impl Into<String>, criteria: Vec<String>) -> Self {
        Self::Score {
            instructions: instructions.into(),
            criteria,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JevUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JevResponse {
    pub model: String,
    pub answers: HashMap<String, Value>,
    #[serde(default = "default_usage")]
    pub usage: JevUsage,
}

fn default_usage() -> JevUsage {
    JevUsage {
        input_tokens: 0,
        output_tokens: 0,
    }
}

impl JevResponse {
    pub fn noul(&self, key: &str) -> Option<f64> {
        self.answers
            .get(key)
            .and_then(|v| v.get("noul"))
            .and_then(|v| v.as_f64())
    }

    pub fn choice(&self, key: &str) -> Option<(&str, HashMap<String, f64>)> {
        let ans = self.answers.get(key)?;
        let selected = ans.get("choice")?.as_str()?;
        let mut probs = HashMap::new();
        if let Some(obj) = ans.get("probabilities").and_then(|v| v.as_object()) {
            for (k, val) in obj {
                if let Some(p) = val.as_f64() {
                    probs.insert(k.clone(), p);
                }
            }
        }
        Some((selected, probs))
    }

    pub fn score(&self, key: &str) -> Option<f64> {
        self.answers
            .get(key)
            .and_then(|v| v.get("score"))
            .and_then(|v| v.as_f64())
    }
}

pub trait JevBackend: Send + Sync {
    fn model(&self) -> &str;
    fn ask(&self, state: &Value, questions: &HashMap<String, Question>) -> Result<JevResponse>;
    fn live_calls(&self) -> usize;
    fn cache_hits(&self) -> usize;
    fn input_tokens(&self) -> u64;
    fn estimated_cost_usd(&self) -> f64 {
        self.input_tokens() as f64 * JEV_PRICE_PER_INPUT_TOKEN
    }
    fn avg_latency_ms(&self) -> f64 {
        0.0
    }
    fn record_cache_hit(&self);
}

pub struct HttpJevClient {
    api_key: String,
    model: String,
    max_usd: f64,
    retries: usize,
    agent: ureq::Agent,
    live_calls: AtomicUsize,
    cache_hits: AtomicUsize,
    input_tokens: AtomicU64,
    total_latency_ms: AtomicU64,
}

impl HttpJevClient {
    pub fn new(api_key: String, model: Option<String>, max_usd: f64) -> Self {
        let timeout_secs = 20;
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(timeout_secs))
            .build();
        Self {
            api_key,
            model: model.unwrap_or_else(|| DEFAULT_JEV_MODEL.to_string()),
            max_usd,
            retries: 2,
            agent,
            live_calls: AtomicUsize::new(0),
            cache_hits: AtomicUsize::new(0),
            input_tokens: AtomicU64::new(0),
            total_latency_ms: AtomicU64::new(0),
        }
    }

    /// Load `TYPESAFE_API_KEY` from process environment or a `.env` file (without ever printing it).
    pub fn from_env(env_paths: &[&Path], max_usd: f64) -> Option<Self> {
        if let Ok(key) = std::env::var("TYPESAFE_API_KEY") {
            let trimmed = key.trim().to_string();
            if !trimmed.is_empty() {
                return Some(Self::new(trimmed, None, max_usd));
            }
        }
        for path in env_paths {
            if let Ok(content) = std::fs::read_to_string(path) {
                for line in content.lines() {
                    let clean = line.trim().trim_start_matches('\u{feff}');
                    let clean = clean.strip_prefix("export ").unwrap_or(clean);
                    if let Some(rest) = clean.strip_prefix("TYPESAFE_API_KEY=") {
                        let val = rest.trim();
                        let unquoted = if (val.starts_with('"') && val.ends_with('"'))
                            || (val.starts_with('\'') && val.ends_with('\''))
                        {
                            &val[1..val.len().saturating_sub(1)]
                        } else {
                            val.split(" #").next().unwrap_or(val).trim()
                        };
                        if !unquoted.is_empty() {
                            return Some(Self::new(unquoted.to_string(), None, max_usd));
                        }
                    }
                }
            }
        }
        None
    }
}

pub fn compute_request_hash(
    model: &str,
    state: &Value,
    questions: &HashMap<String, Question>,
) -> String {
    let payload = json!({
        "model": model,
        "state": state,
        "questions": questions,
    });
    let canonical = serde_json::to_string(&payload).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    format!("{:x}", hasher.finalize())
}

fn validate_response(questions: &HashMap<String, Question>, resp: &JevResponse) -> Result<()> {
    for (key, q) in questions {
        let ans = resp
            .answers
            .get(key)
            .ok_or_else(|| MemoryError::Jev(format!("missing answer for '{key}'")))?;
        match q {
            Question::Noul { .. } => {
                let v = ans
                    .get("noul")
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| MemoryError::Jev(format!("invalid noul for '{key}'")))?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(MemoryError::Jev(format!("out-of-range noul for '{key}'")));
                }
            }
            Question::Choice { criteria, .. } => {
                let c = ans
                    .get("choice")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| MemoryError::Jev(format!("invalid choice for '{key}'")))?;
                if !criteria.contains_key(c) {
                    return Err(MemoryError::Jev(format!(
                        "choice '{c}' not in criteria for '{key}'"
                    )));
                }
            }
            Question::Score { criteria, .. } => {
                let s = ans
                    .get("score")
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| MemoryError::Jev(format!("invalid score for '{key}'")))?;
                let max_val = criteria.len().saturating_sub(1) as f64;
                if !s.is_finite() || s < 0.0 || s > max_val {
                    return Err(MemoryError::Jev(format!("out-of-range score for '{key}'")));
                }
            }
        }
    }
    Ok(())
}

impl JevBackend for HttpJevClient {
    fn model(&self) -> &str {
        &self.model
    }

    fn ask(&self, state: &Value, questions: &HashMap<String, Question>) -> Result<JevResponse> {
        if questions.is_empty() {
            return Err(MemoryError::Invalid("at least one Jev question required".into()));
        }
        let body = json!({
            "model": self.model,
            "state": state,
            "questions": questions,
        });
        let raw_bytes = serde_json::to_vec(&body)?;
        if raw_bytes.len() > 96_000 {
            return Err(MemoryError::Jev("request exceeds safe byte budget".into()));
        }

        let est_tokens = self.input_tokens.load(Ordering::Relaxed) + raw_bytes.len() as u64 + 512;
        if est_tokens as f64 * JEV_PRICE_PER_INPUT_TOKEN > self.max_usd {
            return Err(MemoryError::Jev("configured USD spend ceiling reached".into()));
        }

        let started = Instant::now();
        let mut last_err = String::new();
        for attempt in 0..=self.retries {
            let res = self
                .agent
                .post(TYPESAFE_ENDPOINT)
                .set("Authorization", &format!("Bearer {}", self.api_key))
                .set("Content-Type", "application/json")
                .send_bytes(&raw_bytes);

            match res {
                Ok(ok_resp) => {
                    let parsed: JevResponse = ok_resp
                        .into_json()
                        .map_err(|e| MemoryError::Jev(format!("invalid JSON from TypeSafe: {e}")))?;
                    validate_response(questions, &parsed)?;
                    let elapsed_ms = started.elapsed().as_millis() as u64;
                    self.live_calls.fetch_add(1, Ordering::Relaxed);
                    self.input_tokens
                        .fetch_add(parsed.usage.input_tokens, Ordering::Relaxed);
                    self.total_latency_ms
                        .fetch_add(elapsed_ms, Ordering::Relaxed);
                    return Ok(parsed);
                }
                Err(ureq::Error::Status(code, _)) => {
                    last_err = format!("TypeSafe HTTP {code}");
                    if !matches!(code, 429 | 500 | 502 | 503 | 504) || attempt == self.retries {
                        break;
                    }
                    thread::sleep(Duration::from_millis(400 * (1 << attempt)));
                }
                Err(ureq::Error::Transport(t)) => {
                    last_err = format!("TypeSafe transport error: {}", t.kind());
                    if attempt == self.retries {
                        break;
                    }
                    thread::sleep(Duration::from_millis(400 * (1 << attempt)));
                }
            }
        }
        Err(MemoryError::Jev(last_err))
    }

    fn live_calls(&self) -> usize {
        self.live_calls.load(Ordering::Relaxed)
    }

    fn cache_hits(&self) -> usize {
        self.cache_hits.load(Ordering::Relaxed)
    }

    fn input_tokens(&self) -> u64 {
        self.input_tokens.load(Ordering::Relaxed)
    }

    fn avg_latency_ms(&self) -> f64 {
        let calls = self.live_calls.load(Ordering::Relaxed);
        if calls == 0 {
            0.0
        } else {
            self.total_latency_ms.load(Ordering::Relaxed) as f64 / calls as f64
        }
    }

    fn record_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
    }
}

pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_OPENAI_MODEL: &str = "gpt-4o-mini";

/// OpenAI-compatible Chat Completions semantic backend supporting OpenAI, local Ollama,
/// OpenRouter, DeepSeek, Groq, and vLLM via `POST {base_url}/chat/completions`.
pub struct OpenAiCompatBackend {
    base_url: String,
    api_key: Option<String>,
    model: String,
    retries: usize,
    agent: ureq::Agent,
    live_calls: AtomicUsize,
    cache_hits: AtomicUsize,
    input_tokens: AtomicU64,
    total_latency_ms: AtomicU64,
}

impl OpenAiCompatBackend {
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<String>,
        model: impl Into<String>,
    ) -> Self {
        let cleaned_base = base_url.into().trim().trim_end_matches('/').to_string();
        let base_url = if cleaned_base.is_empty() {
            DEFAULT_OPENAI_BASE_URL.to_string()
        } else {
            cleaned_base
        };
        let cleaned_model = model.into().trim().to_string();
        let model = if cleaned_model.is_empty() {
            DEFAULT_OPENAI_MODEL.to_string()
        } else {
            cleaned_model
        };
        let api_key = api_key.and_then(|k| {
            let t = k.trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        });
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(30))
            .build();
        Self {
            base_url,
            api_key,
            model,
            retries: 1,
            agent,
            live_calls: AtomicUsize::new(0),
            cache_hits: AtomicUsize::new(0),
            input_tokens: AtomicU64::new(0),
            total_latency_ms: AtomicU64::new(0),
        }
    }

    /// Construct from `MEMORY_ARCH_LLM_BASE_URL`, `MEMORY_ARCH_LLM_API_KEY` (or `OPENAI_API_KEY`),
    /// and `MEMORY_ARCH_LLM_MODEL`. Returns `None` if neither base URL nor API key is configured.
    pub fn from_env() -> Option<Self> {
        let base_url = std::env::var("MEMORY_ARCH_LLM_BASE_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let api_key = std::env::var("MEMORY_ARCH_LLM_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("OPENAI_API_KEY")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        if base_url.is_none() && api_key.is_none() {
            return None;
        }
        let model = std::env::var("MEMORY_ARCH_LLM_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_OPENAI_MODEL.to_string());
        Some(Self::new(
            base_url.unwrap_or_else(|| DEFAULT_OPENAI_BASE_URL.to_string()),
            api_key,
            model,
        ))
    }

    fn build_prompts(state: &Value, questions: &HashMap<String, Question>) -> (String, String) {
        let system = concat!(
            "You are a deterministic structured memory classifier. ",
            "Given `state` and `questions`, output ONLY a single valid JSON object of the form ",
            "{\"answers\": {\"<question_key>\": <answer_object>}}.\n",
            "Answer schemas by question `type`:\n",
            "- `noul`: {\"noul\": <number in [0.0, 1.0]>}\n",
            "- `choice`: {\"choice\": \"<exact key from criteria>\", \"probabilities\": {\"<key>\": <number in [0.0, 1.0]>}}\n",
            "- `score`: {\"score\": <integer or number in [0, criteria.length - 1]>}\n",
            "Every key in `questions` must appear in `answers`."
        )
        .to_string();
        let user = serde_json::to_string(&json!({
            "state": state,
            "questions": questions,
        }))
        .unwrap_or_else(|_| "{}".to_string());
        (system, user)
    }

    fn parse_completion_response(
        &self,
        raw: &Value,
        questions: &HashMap<String, Question>,
    ) -> Result<JevResponse> {
        let content = raw
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .ok_or_else(|| MemoryError::Jev("OpenAI-compat response missing message content".into()))?;

        let trimmed = content.trim();
        let cleaned = trimmed
            .strip_prefix("```json")
            .or_else(|| trimmed.strip_prefix("```"))
            .map(|s| s.trim_start())
            .and_then(|s| s.strip_suffix("```").map(str::trim))
            .unwrap_or(trimmed);

        let parsed_val: Value = serde_json::from_str(cleaned).map_err(|e| {
            MemoryError::Jev(format!("invalid JSON in OpenAI-compat content: {e}"))
        })?;

        let answers_obj = parsed_val
            .get("answers")
            .and_then(|v| v.as_object())
            .or_else(|| parsed_val.as_object())
            .ok_or_else(|| MemoryError::Jev("OpenAI-compat JSON must be an object".into()))?;

        let mut answers = HashMap::with_capacity(questions.len());
        for (k, q) in questions {
            let mut val = answers_obj
                .get(k)
                .cloned()
                .ok_or_else(|| MemoryError::Jev(format!("missing answer for '{k}'")))?;
            if let Question::Choice { .. } = q {
                if let Some(obj) = val.as_object_mut() {
                    if !obj.contains_key("probabilities") {
                        if let Some(choice) = obj.get("choice").and_then(|c| c.as_str()) {
                            let mut probs = serde_json::Map::new();
                            probs.insert(choice.to_string(), json!(1.0));
                            obj.insert("probabilities".to_string(), Value::Object(probs));
                        }
                    }
                }
            }
            answers.insert(k.clone(), val);
        }

        let usage_obj = raw.get("usage");
        let input_tokens = usage_obj
            .and_then(|u| u.get("prompt_tokens").or_else(|| u.get("input_tokens")))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let output_tokens = usage_obj
            .and_then(|u| {
                u.get("completion_tokens")
                    .or_else(|| u.get("output_tokens"))
            })
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        let resp = JevResponse {
            model: self.model.clone(),
            answers,
            usage: JevUsage {
                input_tokens,
                output_tokens,
            },
        };
        validate_response(questions, &resp)?;
        Ok(resp)
    }
}

impl JevBackend for OpenAiCompatBackend {
    fn model(&self) -> &str {
        &self.model
    }

    fn ask(&self, state: &Value, questions: &HashMap<String, Question>) -> Result<JevResponse> {
        if questions.is_empty() {
            return Err(MemoryError::Invalid(
                "at least one Jev question required".into(),
            ));
        }

        let (system_prompt, user_prompt) = Self::build_prompts(state, questions);
        let payload = json!({
            "model": self.model,
            "temperature": 0.0,
            "response_format": { "type": "json_object" },
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt },
            ],
        });
        let raw_bytes = serde_json::to_vec(&payload)?;
        let url = format!("{}/chat/completions", self.base_url);

        let started = Instant::now();
        let mut last_err = String::new();
        for attempt in 0..=self.retries {
            let mut req = self
                .agent
                .post(&url)
                .set("Content-Type", "application/json");
            if let Some(ref key) = self.api_key {
                req = req.set("Authorization", &format!("Bearer {key}"));
            }
            match req.send_bytes(&raw_bytes) {
                Ok(ok_resp) => {
                    let raw_json: Value = ok_resp.into_json().map_err(|e| {
                        MemoryError::Jev(format!("invalid JSON from OpenAI-compat endpoint: {e}"))
                    })?;
                    let parsed = self.parse_completion_response(&raw_json, questions)?;
                    let elapsed_ms = started.elapsed().as_millis() as u64;
                    self.live_calls.fetch_add(1, Ordering::Relaxed);
                    self.input_tokens
                        .fetch_add(parsed.usage.input_tokens, Ordering::Relaxed);
                    self.total_latency_ms
                        .fetch_add(elapsed_ms, Ordering::Relaxed);
                    return Ok(parsed);
                }
                Err(ureq::Error::Status(code, _)) => {
                    last_err = format!("OpenAI-compat HTTP {code}");
                    if !matches!(code, 429 | 500 | 502 | 503 | 504) || attempt == self.retries {
                        break;
                    }
                    thread::sleep(Duration::from_millis(300 * (1 << attempt)));
                }
                Err(ureq::Error::Transport(t)) => {
                    last_err = format!("OpenAI-compat transport error: {}", t.kind());
                    if attempt == self.retries {
                        break;
                    }
                    thread::sleep(Duration::from_millis(300 * (1 << attempt)));
                }
            }
        }
        Err(MemoryError::Jev(last_err))
    }

    fn live_calls(&self) -> usize {
        self.live_calls.load(Ordering::Relaxed)
    }

    fn cache_hits(&self) -> usize {
        self.cache_hits.load(Ordering::Relaxed)
    }

    fn input_tokens(&self) -> u64 {
        self.input_tokens.load(Ordering::Relaxed)
    }

    fn avg_latency_ms(&self) -> f64 {
        let calls = self.live_calls.load(Ordering::Relaxed);
        if calls == 0 {
            0.0
        } else {
            self.total_latency_ms.load(Ordering::Relaxed) as f64 / calls as f64
        }
    }

    fn record_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
    }
}

/// Failover wrapper that delegates to `primary` and automatically falls back to `secondary`
/// if `primary.ask(...)` returns an error.
pub struct FallbackJevBackend {
    primary: Arc<dyn JevBackend>,
    secondary: Arc<dyn JevBackend>,
}

impl FallbackJevBackend {
    pub fn new(primary: Arc<dyn JevBackend>, secondary: Arc<dyn JevBackend>) -> Self {
        Self { primary, secondary }
    }
}

impl JevBackend for FallbackJevBackend {
    fn model(&self) -> &str {
        self.primary.model()
    }

    fn ask(&self, state: &Value, questions: &HashMap<String, Question>) -> Result<JevResponse> {
        match self.primary.ask(state, questions) {
            Ok(resp) => Ok(resp),
            Err(_) => self.secondary.ask(state, questions),
        }
    }

    fn live_calls(&self) -> usize {
        self.primary.live_calls() + self.secondary.live_calls()
    }

    fn cache_hits(&self) -> usize {
        self.primary.cache_hits() + self.secondary.cache_hits()
    }

    fn input_tokens(&self) -> u64 {
        self.primary.input_tokens() + self.secondary.input_tokens()
    }

    fn estimated_cost_usd(&self) -> f64 {
        self.primary.estimated_cost_usd() + self.secondary.estimated_cost_usd()
    }

    fn avg_latency_ms(&self) -> f64 {
        let c1 = self.primary.live_calls();
        let c2 = self.secondary.live_calls();
        let total = c1 + c2;
        if total == 0 {
            0.0
        } else {
            (self.primary.avg_latency_ms() * c1 as f64
                + self.secondary.avg_latency_ms() * c2 as f64)
                / total as f64
        }
    }

    fn record_cache_hit(&self) {
        self.primary.record_cache_hit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    struct FailingBackend;
    impl JevBackend for FailingBackend {
        fn model(&self) -> &str {
            "failing-primary"
        }
        fn ask(&self, _state: &Value, _questions: &HashMap<String, Question>) -> Result<JevResponse> {
            Err(MemoryError::Jev("simulated primary outage".into()))
        }
        fn live_calls(&self) -> usize {
            0
        }
        fn cache_hits(&self) -> usize {
            0
        }
        fn input_tokens(&self) -> u64 {
            0
        }
        fn record_cache_hit(&self) {}
    }

    struct StubBackend {
        calls: AtomicUsize,
        tokens: AtomicU64,
        caches: AtomicUsize,
    }
    impl StubBackend {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                tokens: AtomicU64::new(0),
                caches: AtomicUsize::new(0),
            }
        }
    }
    impl JevBackend for StubBackend {
        fn model(&self) -> &str {
            "stub-secondary"
        }
        fn ask(&self, _state: &Value, _questions: &HashMap<String, Question>) -> Result<JevResponse> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.tokens.fetch_add(42, Ordering::Relaxed);
            let mut answers = HashMap::new();
            answers.insert("worthiness".to_string(), json!({ "score": 2 }));
            Ok(JevResponse {
                model: "stub-secondary".to_string(),
                answers,
                usage: JevUsage {
                    input_tokens: 42,
                    output_tokens: 8,
                },
            })
        }
        fn live_calls(&self) -> usize {
            self.calls.load(Ordering::Relaxed)
        }
        fn cache_hits(&self) -> usize {
            self.caches.load(Ordering::Relaxed)
        }
        fn input_tokens(&self) -> u64 {
            self.tokens.load(Ordering::Relaxed)
        }
        fn record_cache_hit(&self) {
            self.caches.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn fallback_jev_backend_automatically_fails_over_on_primary_error() {
        let primary = Arc::new(FailingBackend);
        let secondary = Arc::new(StubBackend::new());
        let fallback = FallbackJevBackend::new(primary, secondary.clone());

        let mut qs = HashMap::new();
        qs.insert(
            "worthiness".into(),
            Question::score("rate", vec!["0".into(), "1".into(), "2".into(), "3".into()]),
        );
        let resp = fallback.ask(&json!({ "text": "test" }), &qs).expect("failover must succeed");
        assert_eq!(resp.score("worthiness"), Some(2.0));
        assert_eq!(fallback.live_calls(), 1);
        assert_eq!(fallback.input_tokens(), 42);
        assert_eq!(secondary.live_calls(), 1);
    }

    #[test]
    fn fallback_jev_backend_uses_primary_when_healthy() {
        let primary = Arc::new(StubBackend::new());
        let secondary = Arc::new(StubBackend::new());
        let fallback = FallbackJevBackend::new(primary.clone(), secondary.clone());

        let mut qs = HashMap::new();
        qs.insert(
            "worthiness".into(),
            Question::score("rate", vec!["0".into(), "1".into(), "2".into(), "3".into()]),
        );
        let resp = fallback.ask(&json!({ "text": "test" }), &qs).expect("primary must succeed");
        assert_eq!(resp.score("worthiness"), Some(2.0));
        assert_eq!(primary.live_calls(), 1);
        assert_eq!(secondary.live_calls(), 0);
    }

    #[test]
    fn openai_compat_backend_parses_chat_completions_over_http() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock openai server");
        let addr = listener.local_addr().unwrap();
        let server_thread = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let body = json!({
                    "id": "chatcmpl-test",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "{\"answers\":{\"worthiness\":{\"score\":3},\"updates_prior\":{\"noul\":0.15},\"shelf\":{\"choice\":\"lifestyle/food\",\"probabilities\":{\"lifestyle/food\":0.92}}}}"
                        }
                    }],
                    "usage": {
                        "prompt_tokens": 110,
                        "completion_tokens": 24
                    }
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let backend = OpenAiCompatBackend::new(
            format!("http://{addr}/v1"),
            Some("test-key".into()),
            "gpt-4o-mini",
        );
        let mut qs = HashMap::new();
        qs.insert(
            "worthiness".into(),
            Question::score("rate", vec!["0".into(), "1".into(), "2".into(), "3".into()]),
        );
        qs.insert("updates_prior".into(), Question::noul("updates?"));
        let mut criteria = HashMap::new();
        criteria.insert("lifestyle/food".into(), "Food".into());
        qs.insert("shelf".into(), Question::choice("shelf?", criteria));

        let resp = backend.ask(&json!({"text": "I love sushi"}), &qs).unwrap();
        assert_eq!(resp.score("worthiness"), Some(3.0));
        assert_eq!(resp.noul("updates_prior"), Some(0.15));
        assert_eq!(resp.choice("shelf").map(|(c, _)| c), Some("lifestyle/food"));
        assert_eq!(backend.live_calls(), 1);
        assert_eq!(backend.input_tokens(), 110);

        let _ = server_thread.join();
    }
}
