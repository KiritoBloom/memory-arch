//! Embedding backends and vector helpers.
//!
//! Vectors are stored L2-normalized so similarity is a plain dot product. The
//! [`HttpEmbedder`] talks to any OpenAI-compatible `/v1/embeddings` endpoint
//! (including `scripts/local_embed_server.py`).

use std::time::Duration;

use crate::error::{MemoryError, Result};

/// Default model served by `scripts/local_embed_server.py`.
const DEFAULT_MODEL: &str = "multi-qa-MiniLM-L6-cos-v1";

/// Anything that can turn text into dense vectors.
pub trait Embedder: Send + Sync {
    /// Stable identifier for the model, used to keep vector spaces separate.
    fn model_id(&self) -> &str;

    /// Embed a batch of texts. Output order matches input order.
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Embed a single text, returning a normalized vector.
    fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let mut vectors = self.embed(&[text])?;
        let first = vectors.drain(..).next().ok_or_else(|| {
            MemoryError::Invalid("embedder returned no vectors for a single input".to_string())
        })?;
        let normalized = l2_normalize(&first);
        if normalized.is_empty() {
            return Err(MemoryError::Invalid(
                "embedder returned an empty or non-finite vector".to_string(),
            ));
        }
        Ok(normalized)
    }
}

/// Scale `v` to unit L2 length.
///
/// Returns an empty vector for empty input, for any non-finite component, and
/// for a (near) zero norm, so callers can treat `is_empty()` as "unusable".
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Vec::new();
    }

    let squared: f64 = v
        .iter()
        .map(|&x| {
            let x = f64::from(x);
            x * x
        })
        .sum();
    if !squared.is_finite() || squared <= 1e-12 {
        return Vec::new();
    }

    let norm = squared.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Vec::new();
    }

    let inv = 1.0 / norm;
    v.iter().map(|&x| (f64::from(x) * inv) as f32).collect()
}

/// Dot product over the common prefix of `a` and `b`.
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Pack floats as little-endian bytes for storage.
pub fn encode_f32_le(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Unpack little-endian bytes, ignoring any trailing partial float.
pub fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Debug, Clone, serde::Deserialize)]
struct EmbeddingEntry {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingEntry>,
}

/// OpenAI-compatible HTTP embeddings client.
#[derive(Debug, Clone)]
pub struct HttpEmbedder {
    endpoint: String,
    model: String,
    api_key: Option<String>,
    timeout_secs: u64,
}

impl HttpEmbedder {
    /// Point at an endpoint directly (e.g. `http://127.0.0.1:7743/v1/embeddings`).
    pub fn new(
        endpoint: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_key,
            timeout_secs: 30,
        }
    }

    /// Override the per-request timeout.
    pub fn with_timeout(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Build from `MEMORY_ARCH_EMBED_URL`, `MEMORY_ARCH_EMBED_MODEL` and
    /// `MEMORY_ARCH_EMBED_API_KEY`. Returns `None` when no URL is configured.
    pub fn from_env() -> Option<Self> {
        let endpoint = non_empty_var("MEMORY_ARCH_EMBED_URL")?;
        let model = non_empty_var("MEMORY_ARCH_EMBED_MODEL")
            .unwrap_or_else(|| DEFAULT_MODEL.to_string());
        let api_key = non_empty_var("MEMORY_ARCH_EMBED_API_KEY");
        Some(Self::new(endpoint, model, api_key))
    }
}

fn non_empty_var(name: &str) -> Option<String> {
    let value = std::env::var(name).ok()?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

impl Embedder for HttpEmbedder {
    fn model_id(&self) -> &str {
        &self.model
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let body = serde_json::json!({"model": self.model, "input": texts});
        let mut request = ureq::post(&self.endpoint).timeout(Duration::from_secs(self.timeout_secs));
        if let Some(key) = self.api_key.as_deref() {
            if !key.is_empty() {
                request = request.set("Authorization", &format!("Bearer {key}"));
            }
        }

        let response = request.send_json(body).map_err(|err| {
            MemoryError::Invalid(format!("embedding request to {} failed: {err}", self.endpoint))
        })?;

        let parsed: EmbeddingResponse = response.into_json()?;
        let mut data = parsed.data;
        if data.len() != texts.len() {
            return Err(MemoryError::Invalid(format!(
                "embedding count mismatch: expected {}, got {}",
                texts.len(),
                data.len()
            )));
        }

        data.sort_by_key(|entry| entry.index);

        let mut vectors = Vec::with_capacity(data.len());
        for (position, entry) in data.into_iter().enumerate() {
            if entry.index != position {
                return Err(MemoryError::Invalid(format!(
                    "embedding index mismatch at position {position}: got {}",
                    entry.index
                )));
            }
            let normalized = l2_normalize(&entry.embedding);
            if normalized.is_empty() {
                return Err(MemoryError::Invalid(format!(
                    "embedding at position {position} is empty or non-finite"
                )));
            }
            vectors.push(normalized);
        }

        Ok(vectors)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    use super::*;

    fn norm(v: &[f32]) -> f32 {
        dot_product(v, v).sqrt()
    }

    fn spawn_mock_server(status: u16, body: &str) -> (String, Arc<Mutex<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let addr = listener.local_addr().expect("mock addr");
        let captured = Arc::new(Mutex::new(String::new()));
        let sink = Arc::clone(&captured);
        let payload = body.to_string();

        thread::spawn(move || {
            let (stream, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(_) => return,
            };
            let mut writer = stream.try_clone().expect("clone stream");
            let mut reader = BufReader::new(stream);

            let mut head = String::new();
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                head.push_str(&line);
                if line == "\r\n" || line == "\n" {
                    break;
                }
            }

            let content_length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        value.trim().parse::<usize>().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);

            let mut body_bytes = vec![0u8; content_length];
            let _ = reader.read_exact(&mut body_bytes);

            if let Ok(mut slot) = sink.lock() {
                *slot = format!("{head}{}", String::from_utf8_lossy(&body_bytes));
            }

            let response = format!(
                "HTTP/1.1 {status} Mock\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let _ = writer.write_all(response.as_bytes());
            let _ = writer.flush();
        });

        (format!("http://{addr}/v1/embeddings"), captured)
    }

    #[test]
    fn l2_normalize_unit_vector() {
        let v = l2_normalize(&[3.0, 4.0]);
        assert!((norm(&v) - 1.0).abs() < 1e-6, "norm was {}", norm(&v));
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn l2_normalize_zero_vector_is_empty() {
        assert!(l2_normalize(&[]).is_empty());
        assert!(l2_normalize(&[0.0, 0.0, 0.0]).is_empty());
    }

    #[test]
    fn l2_normalize_rejects_non_finite() {
        assert!(l2_normalize(&[f32::NAN, 1.0]).is_empty());
        assert!(l2_normalize(&[f32::INFINITY, 1.0]).is_empty());
        assert!(l2_normalize(&[1.0, f32::NEG_INFINITY]).is_empty());
    }

    #[test]
    fn dot_product_orthogonal_is_zero() {
        assert_eq!(dot_product(&[1.0, 0.0], &[0.0, 1.0]), 0.0);
    }

    #[test]
    fn dot_product_identical_normalized_is_one() {
        let v = l2_normalize(&[1.0, 2.0, 3.0]);
        assert!((dot_product(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn encode_decode_roundtrip() {
        let values = vec![0.0f32, -1.5, 3.25, -0.125, 1234.5];
        let bytes = encode_f32_le(&values);
        assert_eq!(bytes.len(), values.len() * 4);
        assert_eq!(decode_f32_le(&bytes), values);
        assert!(decode_f32_le(&[]).is_empty());
        assert_eq!(decode_f32_le(&[0u8]), Vec::<f32>::new());
    }

    #[test]
    fn encode_is_little_endian() {
        assert_eq!(encode_f32_le(&[1.0]), vec![0x00, 0x00, 0x80, 0x3f]);
    }

    #[test]
    fn embed_one_normalizes_via_trait_default() {
        struct Fixed;
        impl Embedder for Fixed {
            fn model_id(&self) -> &str {
                "fixed"
            }
            fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| vec![3.0, 4.0]).collect())
            }
        }

        let v = Fixed.embed_one("hello").expect("embed_one");
        assert!((norm(&v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn embed_one_errors_when_embedder_returns_empty() {
        struct Empty;
        impl Embedder for Empty {
            fn model_id(&self) -> &str {
                "empty"
            }
            fn embed(&self, _texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                Ok(Vec::new())
            }
        }

        assert!(matches!(Empty.embed_one("x"), Err(MemoryError::Invalid(_))));
    }

    #[test]
    fn http_embed_empty_input_skips_network() {
        let embedder = HttpEmbedder::new("http://127.0.0.1:9/v1/embeddings", "m", None);
        let out = embedder.embed(&[]).expect("empty input must not call network");
        assert!(out.is_empty());
    }

    #[test]
    fn http_embed_sorts_out_of_order_indices_and_normalizes() {
        // index 1 comes first; the client must restore input order.
        let body = r#"{"data":[{"index":1,"embedding":[0.0,2.0]},{"index":0,"embedding":[3.0,4.0]}]}"#;
        let (url, captured) = spawn_mock_server(200, body);
        let embedder = HttpEmbedder::new(url, "test-model", None).with_timeout(10);

        let vectors = embedder.embed(&["first", "second"]).expect("embed");
        assert_eq!(vectors.len(), 2);

        assert!((vectors[0][0] - 0.6).abs() < 1e-5, "first vector: {:?}", vectors[0]);
        assert!((vectors[0][1] - 0.8).abs() < 1e-5, "first vector: {:?}", vectors[0]);
        assert!((vectors[1][0] - 0.0).abs() < 1e-5, "second vector: {:?}", vectors[1]);
        assert!((vectors[1][1] - 1.0).abs() < 1e-5, "second vector: {:?}", vectors[1]);
        for v in &vectors {
            assert!((norm(v) - 1.0).abs() < 1e-5);
        }

        let request = captured.lock().expect("capture lock").clone();
        let (head, request_body) = request.split_once("\r\n\r\n").unwrap_or(("", ""));
        assert!(head.to_ascii_lowercase().contains("post /v1/embeddings"), "head was {head}");
        assert!(request_body.contains("test-model"), "body was {request_body}");
        assert!(request_body.contains("first"), "body was {request_body}");
        assert!(request_body.contains("second"), "body was {request_body}");
    }

    #[test]
    fn http_embed_sends_bearer_token() {
        let body = r#"{"data":[{"index":0,"embedding":[1.0,0.0]}]}"#;
        let (url, captured) = spawn_mock_server(200, body);
        let embedder = HttpEmbedder::new(url, "m", Some("sekret".to_string())).with_timeout(10);

        embedder.embed(&["hello"]).expect("embed");

        let request = captured.lock().expect("capture lock").clone();
        let head = request.split_once("\r\n\r\n").map(|(h, _)| h).unwrap_or("");
        let has_auth = head.lines().any(|line| {
            line.to_ascii_lowercase()
                .starts_with("authorization: bearer sekret")
        });
        assert!(has_auth, "headers were {head}");
    }

    #[test]
    fn http_embed_errors_on_non_2xx() {
        let (url, _captured) = spawn_mock_server(500, "{\"error\":\"boom\"}");
        let embedder = HttpEmbedder::new(url, "m", None).with_timeout(10);

        let err = embedder.embed(&["hello"]).expect_err("should fail");
        assert!(matches!(err, MemoryError::Invalid(_)), "got {err:?}");
    }

    #[test]
    fn http_embed_errors_on_count_mismatch() {
        let body = r#"{"data":[{"index":0,"embedding":[1.0,0.0]}]}"#;
        let (url, _captured) = spawn_mock_server(200, body);
        let embedder = HttpEmbedder::new(url, "m", None).with_timeout(10);

        let err = embedder
            .embed(&["one", "two"])
            .expect_err("mismatched count must fail");
        assert!(matches!(err, MemoryError::Invalid(_)), "got {err:?}");
    }
}
