use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::error::{MemoryError, Result};
use crate::librarian::{AsyncMemoryArch, MemoryArch};
use crate::model::{ConversationInput, DocumentInput, LibraryStats, RecallOptions, TurnInput};
use crate::prospective::{new_intention, IntentionStatus, IntentionUrgency};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const RATE_WINDOW: Duration = Duration::from_secs(60);

/// Configuration for the loopback-first HTTP/JSON daemon (terminate TLS via a reverse proxy such as Caddy or Nginx before exposing non-loopback interfaces).
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Optional Bearer token. When `Some(_)`, every endpoint except `GET /health` requires
    /// `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Maximum requests per peer IP per rolling minute (`0` disables limiting).
    pub rate_limit_per_min: usize,
    /// Maximum accepted request body size in bytes.
    pub max_body_bytes: usize,
    /// Run the circadian auto-sleep watcher alongside the daemon.
    pub sleep_auto: bool,
    /// Seconds between circadian auto-sleep sweeps.
    pub sleep_poll_secs: u64,
    /// Idle minutes to force onto every discovered schedule before auto-sleeping.
    pub sleep_idle_minutes: Option<i64>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            rate_limit_per_min: 600,
            max_body_bytes: 16 * 1024 * 1024,
            sleep_auto: false,
            sleep_poll_secs: 300,
            sleep_idle_minutes: None,
        }
    }
}

pub struct RunningServer {
    pub addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    sleep_handle: Option<JoinHandle<()>>,
}

impl RunningServer {
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(250));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        if let Some(sleep_handle) = self.sleep_handle.take() {
            let _ = sleep_handle.join();
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

/// Spawn the HTTP server with the default `ServerConfig`.
pub fn spawn_server(arch: MemoryArch, bind_addr: &str) -> Result<RunningServer> {
    spawn_server_with_config(arch, bind_addr, ServerConfig::default())
}

/// Spawn the HTTP server with explicit enterprise `ServerConfig`.
pub fn spawn_server_with_config(
    arch: MemoryArch,
    bind_addr: &str,
    config: ServerConfig,
) -> Result<RunningServer> {
    let listener = TcpListener::bind(bind_addr)?;
    let addr = listener.local_addr()?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_flag = Arc::clone(&shutdown);
    let sleep_shutdown = Arc::clone(&shutdown);
    let shared = Arc::new(AsyncMemoryArch::new(arch));

    let sleep_handle = if config.sleep_auto {
        let sleep_cfg = config.clone();
        let sleep_arch = Arc::clone(&shared);
        Some(
            thread::Builder::new()
                .name("memory-arch-auto-sleep".to_string())
                .spawn(move || auto_sleep_loop(sleep_arch, sleep_cfg, sleep_shutdown))
                .map_err(MemoryError::Io)?,
        )
    } else {
        None
    };

    let handle = thread::Builder::new()
        .name("memory-arch-http".to_string())
        .spawn(move || {
            accept_loop(listener, shared, config, shutdown_flag);
        })
        .map_err(MemoryError::Io)?;

    Ok(RunningServer {
        addr,
        shutdown,
        handle: Some(handle),
        sleep_handle,
    })
}

/// Serve the HTTP daemon on the current thread with the default `ServerConfig`.
pub fn serve_blocking(arch: MemoryArch, bind_addr: &str) -> Result<()> {
    serve_blocking_with_config(arch, bind_addr, ServerConfig::default())
}

/// Serve the HTTP daemon on the current thread with explicit enterprise `ServerConfig`.
pub fn serve_blocking_with_config(
    arch: MemoryArch,
    bind_addr: &str,
    config: ServerConfig,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(AsyncMemoryArch::new(arch));
    let sleep_handle = if config.sleep_auto {
        let sleep_cfg = config.clone();
        let sleep_arch = Arc::clone(&shared);
        let sleep_shutdown = Arc::clone(&shutdown);
        Some(
            thread::Builder::new()
                .name("memory-arch-auto-sleep".to_string())
                .spawn(move || auto_sleep_loop(sleep_arch, sleep_cfg, sleep_shutdown))
                .map_err(MemoryError::Io)?,
        )
    } else {
        None
    };
    let loop_shutdown = Arc::clone(&shutdown);
    accept_loop(listener, shared, config, loop_shutdown);
    shutdown.store(true, Ordering::Release);
    if let Some(sleep_handle) = sleep_handle {
        let _ = sleep_handle.join();
    }
    Ok(())
}

struct ServerState {
    arch: Arc<AsyncMemoryArch>,
    config: ServerConfig,
    rate: Mutex<HashMap<IpAddr, VecDeque<Instant>>>,
    http_requests_total: Arc<AtomicU64>,
}

fn auto_sleep_loop(
    arch: Arc<AsyncMemoryArch>,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) {
    let poll = Duration::from_secs(config.sleep_poll_secs.max(1));
    let mut elapsed = Duration::ZERO;
    while !shutdown.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
        elapsed += Duration::from_millis(250);
        if elapsed < poll {
            continue;
        }
        elapsed = Duration::ZERO;

        let namespaces = match arch.with_arch(|a| a.store().list_active_namespaces()) {
            Ok(ns) => ns,
            Err(e) => {
                eprintln!("auto-sleep: namespace scan failed: {e}");
                continue;
            }
        };

        for ns in namespaces {
            if shutdown.load(Ordering::Acquire) {
                return;
            }
            let status = match arch.with_arch(|a| a.sleep_schedule_get(&ns)) {
                Ok(status) => status,
                Err(e) => {
                    eprintln!("auto-sleep: schedule read failed for {ns}: {e}");
                    continue;
                }
            };

            if let Some(idle) = config.sleep_idle_minutes {
                let mut cfg = status.config;
                let default_idle = crate::circadian::SleepScheduleConfig::default().idle_minutes;
                if cfg.idle_minutes == default_idle && cfg.idle_minutes != idle {
                    cfg.idle_minutes = idle;
                    cfg.updated_at = chrono::Utc::now().to_rfc3339();
                    if let Err(e) = arch.with_arch(|a| a.sleep_schedule_set(cfg)) {
                        eprintln!("auto-sleep: schedule update failed for {ns}: {e}");
                    }
                }
            }

            let opts = crate::model::SleepOptions {
                namespace: Some(ns.clone()),
                horizon: crate::circadian::SleepHorizon::Daily,
                trigger: crate::circadian::SleepTrigger::Cron,
                now: None,
                force: false,
                dry_run: false,
                use_llm: true,
            };
            if let Err(e) = arch.with_arch(|a| a.sleep_run(opts)) {
                eprintln!("auto-sleep: sleep cycle failed for {ns}: {e}");
            }
        }
    }
}

fn accept_loop(
    listener: TcpListener,
    arch: Arc<AsyncMemoryArch>,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) {
    let state = ServerState {
        arch,
        config,
        rate: Mutex::new(HashMap::new()),
        http_requests_total: Arc::new(AtomicU64::new(0)),
    };

    for stream_res in listener.incoming() {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let Ok(mut stream) = stream_res else {
            continue;
        };
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let peer = stream.peer_addr().ok();
        let _ = handle_connection(&mut stream, peer, &state);
    }
}

struct HttpRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    authorization: Option<String>,
    body: Vec<u8>,
}

enum ReadOutcome {
    Request(HttpRequest),
    Empty,
    TooLarge,
}

fn read_http_request(
    stream: &mut TcpStream,
    max_body_bytes: usize,
) -> std::io::Result<ReadOutcome> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 2048];

    let header_end = loop {
        if let Some(pos) = find_double_crlf(&buf) {
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Ok(ReadOutcome::Empty);
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(ReadOutcome::Empty);
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        return Ok(ReadOutcome::Empty);
    };
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_uppercase();
    let raw_target = parts.next().unwrap_or("/");
    if method.is_empty() {
        return Ok(ReadOutcome::Empty);
    }

    let (path, query) = match raw_target.split_once('?') {
        Some((p, qs)) => (p.to_string(), parse_query_string(qs)),
        None => (raw_target.to_string(), HashMap::new()),
    };

    let mut content_length: usize = 0;
    let mut authorization: Option<String> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let name = k.trim();
            let value = v.trim();
            if name.eq_ignore_ascii_case("content-length") {
                content_length = value.parse::<usize>().unwrap_or(0);
            } else if name.eq_ignore_ascii_case("authorization") {
                authorization = Some(value.to_string());
            }
        }
    }
    if content_length > max_body_bytes {
        return Ok(ReadOutcome::TooLarge);
    }

    let body_start = header_end + 4;
    let mut body = Vec::with_capacity(content_length);
    if buf.len() > body_start {
        let take = (buf.len() - body_start).min(content_length);
        body.extend_from_slice(&buf[body_start..body_start + take]);
    }
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(chunk.len());
        let n = stream.read(&mut chunk[..to_read])?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }

    Ok(ReadOutcome::Request(HttpRequest {
        method,
        path,
        query,
        authorization,
        body,
    }))
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_query_string(qs: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        if !k.is_empty() {
            map.insert(k, v);
        }
    }
    map
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = &s[i + 1..i + 3];
                if let Ok(b) = u8::from_str_radix(hex, 16) {
                    out.push(b);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, PUT, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    val: &Value,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    write_response(
        stream,
        status,
        reason,
        "application/json; charset=utf-8",
        &body,
    )
}

/// Length-independent constant-time byte comparison for bearer tokens.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_bearer(header: &str) -> Option<&str> {
    const PREFIX: &str = "bearer ";
    if header.len() >= PREFIX.len() && header[..PREFIX.len()].eq_ignore_ascii_case(PREFIX) {
        Some(header[PREFIX.len()..].trim())
    } else {
        None
    }
}

fn authorized(state: &ServerState, req: &HttpRequest) -> bool {
    let Some(ref key) = state.config.api_key else {
        return true;
    };
    if req.method == "GET" && req.path == "/health" {
        return true;
    }
    match req.authorization.as_deref().and_then(extract_bearer) {
        Some(token) => constant_time_eq(token.as_bytes(), key.as_bytes()),
        None => false,
    }
}

fn rate_allowed(state: &ServerState, peer: Option<SocketAddr>) -> bool {
    let limit = state.config.rate_limit_per_min;
    if limit == 0 {
        return true;
    }
    let Some(peer) = peer else {
        return true;
    };
    let ip = peer.ip();
    let now = Instant::now();
    let mut map = match state.rate.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let window = map.entry(ip).or_default();
    while let Some(oldest) = window.front().copied() {
        if now.duration_since(oldest) >= RATE_WINDOW {
            window.pop_front();
        } else {
            break;
        }
    }
    if window.len() >= limit {
        false
    } else {
        window.push_back(now);
        true
    }
}

#[derive(Debug, Deserialize)]
struct RecallRequest {
    query: String,
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    scope_path: Option<String>,
    #[serde(default)]
    include_historical: bool,
    #[serde(default = "default_true")]
    include_passing: bool,
    #[serde(default = "default_true")]
    include_self: bool,
    #[serde(default = "default_immediate_window")]
    immediate_window_secs: Option<i64>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    force_jev: bool,
    #[serde(default)]
    at: Option<String>,
    #[serde(default)]
    query_embedding: Option<Vec<f32>>,
}

fn default_limit() -> usize {
    5
}
fn default_true() -> bool {
    true
}
fn default_immediate_window() -> Option<i64> {
    Some(1800)
}

fn opt_query<'a>(req: &'a HttpRequest, key: &str) -> Option<&'a str> {
    req.query
        .get(key)
        .map(|s| s.as_str())
        .filter(|s| !s.trim().is_empty())
}

fn handle_connection(
    stream: &mut TcpStream,
    peer: Option<SocketAddr>,
    state: &ServerState,
) -> std::io::Result<()> {
    let req = match read_http_request(stream, state.config.max_body_bytes)? {
        ReadOutcome::Empty => return Ok(()),
        ReadOutcome::TooLarge => {
            return write_json(
                stream,
                413,
                "Payload Too Large",
                &json!({ "error": "payload too large" }),
            );
        }
        ReadOutcome::Request(req) => req,
    };

    state.http_requests_total.fetch_add(1, Ordering::Relaxed);

    if req.method == "OPTIONS" {
        return write_response(stream, 204, "No Content", "text/plain; charset=utf-8", b"");
    }

    if !authorized(state, &req) {
        return write_json(
            stream,
            401,
            "Unauthorized",
            &json!({ "error": "unauthorized" }),
        );
    }

    if !rate_allowed(state, peer) {
        return write_json(
            stream,
            429,
            "Too Many Requests",
            &json!({ "error": "rate limit exceeded" }),
        );
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => write_json(
            stream,
            200,
            "OK",
            &json!({
                "status": "ok",
                "engine": "memory-arch",
                "version": env!("CARGO_PKG_VERSION"),
            }),
        ),
        ("GET", "/metrics") => match state.arch.stats() {
            Ok(stats) => {
                let total = state.http_requests_total.load(Ordering::Relaxed);
                let body = render_metrics(&stats, total);
                write_response(
                    stream,
                    200,
                    "OK",
                    "text/plain; version=0.0.4; charset=utf-8",
                    body.as_bytes(),
                )
            }
            Err(e) => write_json(
                stream,
                500,
                "Internal Server Error",
                &json!({ "error": e.to_string() }),
            ),
        },
        ("POST", "/v1/ingest") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            let async_ingest = body
                .get("async")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || body
                    .get("async_write")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            let turn: TurnInput = match serde_json::from_value(body) {
                Ok(t) => t,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            if turn.text.trim().is_empty() {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing non-empty 'text'" }),
                );
            }
            let result = if async_ingest {
                state.arch.ingest_async(turn)
            } else {
                state.arch.with_arch(|a| a.ingest(turn))
            };
            match result {
                Ok(rep) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(rep).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/ingest/document") => {
            let doc: DocumentInput = match serde_json::from_slice(&req.body) {
                Ok(d) => d,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            if doc.text.trim().is_empty() {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing non-empty 'text'" }),
                );
            }
            match state.arch.with_arch(|a| a.ingest_document(doc)) {
                Ok(rep) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(rep).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/ingest/conversation") => {
            let conv: ConversationInput = match serde_json::from_slice(&req.body) {
                Ok(c) => c,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            let has_transcript = conv
                .transcript
                .as_deref()
                .map(str::trim)
                .map(|t| !t.is_empty())
                .unwrap_or(false);
            if conv.turns.is_empty() && !has_transcript {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing 'turns' array or non-empty 'transcript'" }),
                );
            }
            match state.arch.with_arch(|a| a.ingest_conversation(conv)) {
                Ok(rep) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(rep).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/ingest_batch") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            let turns_val = match body.get("turns") {
                Some(v) if v.is_array() => v.clone(),
                _ => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": "missing 'turns' array" }),
                    );
                }
            };
            let async_write = body
                .get("async")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || body
                    .get("async_write")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            let started = Instant::now();
            let mut reports: Vec<Value> = Vec::new();
            if let Some(items) = turns_val.as_array() {
                for item in items {
                    let turn: TurnInput = match serde_json::from_value(item.clone()) {
                        Ok(t) => t,
                        Err(e) => {
                            return write_json(
                                stream,
                                400,
                                "Bad Request",
                                &json!({ "error": e.to_string() }),
                            );
                        }
                    };
                    // Blank turns are skipped so a single empty item never fails the whole batch.
                    if turn.text.trim().is_empty() {
                        continue;
                    }
                    let result = if async_write {
                        state.arch.ingest_async(turn)
                    } else {
                        state.arch.with_arch(|a| a.ingest(turn))
                    };
                    match result {
                        Ok(rep) => reports
                            .push(serde_json::to_value(rep).unwrap_or_else(|_| json!({}))),
                        Err(e) => {
                            return write_json(
                                stream,
                                500,
                                "Internal Server Error",
                                &json!({ "error": e.to_string() }),
                            );
                        }
                    }
                }
            }
            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "reports": reports,
                    "count": reports.len(),
                    "elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
                }),
            )
        }
        ("POST", "/v1/flush") => {
            state.arch.flush();
            let (pending, completed) = match state.arch.stats() {
                Ok(st) => (st.pending_async_jobs, st.completed_async_jobs),
                Err(_) => (0, 0),
            };
            write_json(
                stream,
                200,
                "OK",
                &json!({
                    "flushed": true,
                    "pending_async_jobs": pending,
                    "completed_async_jobs": completed,
                }),
            )
        }
        ("POST", "/v1/recall") => {
            let rreq: RecallRequest = match serde_json::from_slice(&req.body) {
                Ok(r) => r,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            if rreq.query.trim().is_empty() {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing non-empty 'query'" }),
                );
            }
            let opts = RecallOptions {
                limit: rreq.limit,
                include_historical: rreq.include_historical,
                include_passing: rreq.include_passing,
                force_jev: rreq.force_jev,
                scope_path: rreq.scope_path.clone(),
                at: rreq.at.clone(),
                immediate_window_secs: rreq.immediate_window_secs,
                max_tokens: rreq.max_tokens,
                include_self: rreq.include_self,
                namespace: rreq.namespace.clone(),
                query_embedding: rreq.query_embedding.clone(),
            };
            match state.arch.with_arch(|a| a.recall(&rreq.query, opts)) {
                Ok(res) => {
                    let rendered = res.render_for_agent_budget(rreq.max_tokens);
                    let mut val = serde_json::to_value(&res).unwrap_or_else(|_| json!({}));
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("rendered".to_string(), json!(rendered));
                    }
                    write_json(stream, 200, "OK", &val)
                }
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/immediate") => {
            let cue = opt_query(&req, "cue");
            let namespace = opt_query(&req, "namespace");
            let at = opt_query(&req, "at");
            let window_secs = req
                .query
                .get("window_secs")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(1800);
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            match state
                .arch
                .with_arch(|a| a.immediate_recall(cue, namespace, at, window_secs, limit))
            {
                Ok(cards) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(cards).unwrap_or_else(|_| json!([])),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/self") => {
            let cue = opt_query(&req, "cue");
            let namespace = opt_query(&req, "namespace");
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8);
            match state.arch.with_arch(|a| a.emergent_self(cue, namespace, limit)) {
                Ok(snap) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(snap).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/catalog") => match state.arch.with_arch(|a| a.catalog()) {
            Ok(cat) => write_json(
                stream,
                200,
                "OK",
                &serde_json::to_value(cat).unwrap_or_else(|_| json!([])),
            ),
            Err(e) => write_json(
                stream,
                500,
                "Internal Server Error",
                &json!({ "error": e.to_string() }),
            ),
        },
        ("GET", "/v1/brain") => match state.arch.with_arch(|a| a.render_brain_html_string()) {
            Ok(html) => write_response(
                stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                html.as_bytes(),
            ),
            Err(e) => write_json(
                stream,
                500,
                "Internal Server Error",
                &json!({ "error": e.to_string() }),
            ),
        },
        ("GET", "/v1/stats") => match state.arch.stats() {
            Ok(st) => write_json(
                stream,
                200,
                "OK",
                &serde_json::to_value(st).unwrap_or_else(|_| json!({})),
            ),
            Err(e) => write_json(
                stream,
                500,
                "Internal Server Error",
                &json!({ "error": e.to_string() }),
            ),
        },
        ("GET", "/v1/persona") => {
            let namespace = opt_query(&req, "namespace").unwrap_or("default");
            let cue = opt_query(&req, "cue");
            match state.arch.with_arch(|a| a.living_persona(cue, namespace)) {
                Ok(packet) => {
                    let mut val = serde_json::to_value(&packet).unwrap_or_else(|_| json!({}));
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "system_prompt".to_string(),
                            json!(packet.render_system_block()),
                        );
                    }
                    write_json(stream, 200, "OK", &val)
                }
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("PUT", "/v1/persona") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            match state.arch.with_arch(|a| a.patch_persona(&body)) {
                Ok(cfg) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(cfg).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/proactive") => {
            let cue = req.query.get("cue").map(|s| s.as_str()).unwrap_or("");
            let namespace = opt_query(&req, "namespace");
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(6);
            match state
                .arch
                .with_arch(|a| a.proactive_alerts(cue, namespace, limit))
            {
                Ok(alerts) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(alerts).unwrap_or_else(|_| json!([])),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/intentions") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            let title = body
                .get("title")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(title) = title else {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing non-empty 'title'" }),
                );
            };
            let namespace = body
                .get("namespace")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("default");
            let trigger_terms: Vec<String> = body
                .get("trigger_terms")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let urgency = body
                .get("urgency")
                .and_then(|v| v.as_str())
                .map(IntentionUrgency::from_str)
                .unwrap_or(IntentionUrgency::Normal);
            let due_at = body
                .get("due_at")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let source_encounter_id = body
                .get("source_encounter_id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let intention = new_intention(
                title,
                trigger_terms,
                urgency,
                due_at,
                namespace,
                source_encounter_id,
            );
            match state.arch.with_arch(|a| a.add_intention(&intention)) {
                Ok(()) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(&intention).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/intentions/resolve") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            let id = body
                .get("intention_id")
                .or_else(|| body.get("id"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(id) = id else {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing 'intention_id'" }),
                );
            };
            let status = IntentionStatus::from_str(
                body.get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("fulfilled"),
            );
            match state.arch.with_arch(|a| a.resolve_intention(id, status)) {
                Ok(resolved) => write_json(
                    stream,
                    200,
                    "OK",
                    &json!({
                        "resolved": resolved,
                        "intention_id": id,
                        "status": status.as_str(),
                    }),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/consolidate") => {
            let body: Value = if req.body.is_empty() {
                json!({})
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(v) => v,
                    Err(e) => {
                        return write_json(
                            stream,
                            400,
                            "Bad Request",
                            &json!({ "error": e.to_string() }),
                        );
                    }
                }
            };
            let namespace = body
                .get("namespace")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match state.arch.with_arch(|a| a.consolidate(namespace)) {
                Ok(report) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(report).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/entities") => {
            let namespace = opt_query(&req, "namespace");
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20);
            match state
                .arch
                .with_arch(|a| a.entity_profiles(namespace, limit))
            {
                Ok(profiles) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(profiles).unwrap_or_else(|_| json!([])),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/backup") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            let path = body
                .get("path")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(path) = path else {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing non-empty 'path'" }),
                );
            };
            let dest = path.to_string();
            match state.arch.with_arch(|a| a.hot_backup(&dest)) {
                Ok(()) => write_json(
                    stream,
                    200,
                    "OK",
                    &json!({ "backed_up": true, "path": dest }),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/sleep") => {
            let opts: crate::model::SleepOptions = if req.body.is_empty() {
                crate::model::SleepOptions::default()
            } else {
                match serde_json::from_slice(&req.body) {
                    Ok(o) => o,
                    Err(e) => {
                        return write_json(
                            stream,
                            400,
                            "Bad Request",
                            &json!({ "error": e.to_string() }),
                        );
                    }
                }
            };
            match state.arch.with_arch(|a| a.sleep_run(opts)) {
                Ok(report) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(report).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/sleep/history") => {
            let namespace = opt_query(&req, "namespace");
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            match state.arch.with_arch(|a| a.sleep_history(namespace, limit)) {
                Ok(rows) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(rows).unwrap_or_else(|_| json!([])),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/sleep/lessons") => {
            let namespace = opt_query(&req, "namespace");
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(10);
            match state.arch.with_arch(|a| a.sleep_lessons(namespace, limit)) {
                Ok(rows) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(rows).unwrap_or_else(|_| json!([])),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("POST", "/v1/sleep/rollback") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            let cycle_id = body
                .get("cycle_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(cycle_id) = cycle_id else {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "missing non-empty 'cycle_id'" }),
                );
            };
            let cycle_id = cycle_id.to_string();
            match state.arch.with_arch(|a| a.sleep_rollback(&cycle_id)) {
                Ok(report) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(report).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains("not found") {
                        write_json(
                            stream,
                            404,
                            "Not Found",
                            &json!({ "error": msg }),
                        )
                    } else {
                        write_json(
                            stream,
                            500,
                            "Internal Server Error",
                            &json!({ "error": msg }),
                        )
                    }
                }
            }
        }
        ("GET", "/v1/sleep/schedule") => {
            let ns = opt_query(&req, "namespace").unwrap_or("default");
            match state.arch.with_arch(|a| a.sleep_schedule_get(ns)) {
                Ok(status) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(status).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("PUT", "/v1/sleep/schedule") => {
            let body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return write_json(
                        stream,
                        400,
                        "Bad Request",
                        &json!({ "error": e.to_string() }),
                    );
                }
            };
            if !body.is_object() {
                return write_json(
                    stream,
                    400,
                    "Bad Request",
                    &json!({ "error": "expected a JSON object" }),
                );
            }
            let ns = body
                .get("namespace")
                .and_then(|v| v.as_str())
                .or_else(|| opt_query(&req, "namespace"))
                .unwrap_or("default");
            match state.arch.with_arch(|a| {
                let mut cfg = a.sleep_schedule_get(ns)?.config;
                if let Some(v) = body.get("enabled").and_then(|v| v.as_bool()) {
                    cfg.enabled = v;
                }
                if let Some(v) = body.get("idle_minutes").and_then(|v| v.as_i64()) {
                    cfg.idle_minutes = v;
                }
                if let Some(v) = body.get("preferred_quiet_start_hour") {
                    cfg.preferred_quiet_start_hour = if v.is_null() {
                        None
                    } else {
                        v.as_u64().map(|h| h.min(23) as u8)
                    };
                }
                if let Some(v) = body.get("preferred_quiet_end_hour") {
                    cfg.preferred_quiet_end_hour = if v.is_null() {
                        None
                    } else {
                        v.as_u64().map(|h| h.min(23) as u8)
                    };
                }
                if let Some(v) = body.get("min_hours_between_daily").and_then(|v| v.as_i64()) {
                    cfg.min_hours_between_daily = v;
                }
                if let Some(v) = body.get("min_days_between_weekly").and_then(|v| v.as_i64()) {
                    cfg.min_days_between_weekly = v;
                }
                if let Some(v) = body.get("timezone_offset_minutes").and_then(|v| v.as_i64()) {
                    cfg.timezone_offset_minutes = v as i32;
                }
                cfg.updated_at = chrono::Utc::now().to_rfc3339();
                a.sleep_schedule_set(cfg)
            }) {
                Ok(status) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(status).unwrap_or_else(|_| json!({})),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/sleep/briefing") => {
            let ns = opt_query(&req, "namespace").unwrap_or("default");
            match state.arch.with_arch(|a| a.sleep_briefing(Some(ns))) {
                Ok(briefing) => write_json(
                    stream,
                    200,
                    "OK",
                    &json!({ "namespace": ns, "briefing": briefing }),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        ("GET", "/v1/sleep/insights") => {
            let namespace = opt_query(&req, "namespace");
            let limit = req
                .query
                .get("limit")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20);
            match state.arch.with_arch(|a| a.sleep_insights(namespace, limit)) {
                Ok(rows) => write_json(
                    stream,
                    200,
                    "OK",
                    &serde_json::to_value(rows).unwrap_or_else(|_| json!([])),
                ),
                Err(e) => write_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &json!({ "error": e.to_string() }),
                ),
            }
        }
        _ => write_json(
            stream,
            404,
            "Not Found",
            &json!({ "error": format!("unknown route: {} {}", req.method, req.path) }),
        ),
    }
}

fn render_metrics(stats: &LibraryStats, http_requests_total: u64) -> String {
    let mut out = String::with_capacity(1024);
    let gauges: [(&str, &str, f64); 19] = [
        (
            "memory_arch_encounters_total",
            "Total encounters stored.",
            stats.total_encounters as f64,
        ),
        (
            "memory_arch_active_memories",
            "Number of active (non-superseded, non-noise) memories.",
            stats.active_memories as f64,
        ),
        (
            "memory_arch_active_facets",
            "Number of active atomic facets.",
            stats.active_facets as f64,
        ),
        (
            "memory_arch_active_intentions",
            "Number of active prospective intentions.",
            stats.active_intentions as f64,
        ),
        (
            "memory_arch_jev_live_calls_total",
            "Total live Jev calls.",
            stats.jev_live_calls as f64,
        ),
        (
            "memory_arch_jev_cache_hits_total",
            "Total Jev cache hits.",
            stats.jev_cache_hits as f64,
        ),
        (
            "memory_arch_jev_cost_usd",
            "Estimated Jev spend in USD.",
            stats.jev_estimated_cost_usd,
        ),
        (
            "memory_arch_embedded_memories",
            "Number of encounters with a persisted dense embedding.",
            stats.embedded_memories as f64,
        ),
        (
            "memory_arch_consolidated_bridges",
            "Number of cross-session bridges created by consolidation.",
            stats.consolidated_bridges as f64,
        ),
        (
            "memory_arch_entity_profiles",
            "Number of durable entity summary profiles.",
            stats.entity_profiles as f64,
        ),
        (
            "memory_arch_duplicates_reinforced",
            "Number of near-duplicate turns reinforced instead of re-stored.",
            stats.duplicates_reinforced as f64,
        ),
        (
            "memory_arch_secrets_redacted",
            "Number of secrets redacted by the PII firewall.",
            stats.secrets_redacted as f64,
        ),
        (
            "memory_arch_secrets_blocked",
            "Number of turns blocked by the secret firewall.",
            stats.secrets_blocked as f64,
        ),
        (
            "memory_arch_corefs_resolved",
            "Number of shadow coreference bindings resolved.",
            stats.corefs_resolved as f64,
        ),
        (
            "memory_arch_offline_supersedes",
            "Number of offline bi-temporal facet supersedes.",
            stats.offline_supersedes as f64,
        ),
        (
            "memory_arch_chunks_created",
            "Number of document chunks created by the write refinery.",
            stats.chunks_created as f64,
        ),
        (
            "memory_arch_sleep_cycles_total",
            "Total sleep cycles recorded.",
            stats.sleep_cycles_total as f64,
        ),
        (
            "memory_arch_sleep_lessons_active",
            "Number of active sleep lessons.",
            stats.sleep_lessons_active as f64,
        ),
        (
            "memory_arch_sleep_insights_total",
            "Number of active SWR dream insights discovered.",
            stats.sleep_insights_total as f64,
        ),
    ];
    for (name, help, value) in gauges {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} gauge\n"));
        out.push_str(&format!("{name} {value}\n"));
    }

    let gauges_int: [(&str, &str, u64); 3] = [
        (
            "memory_arch_pending_async_jobs",
            "Pending asynchronous Jev enrichment jobs.",
            stats.pending_async_jobs as u64,
        ),
        (
            "memory_arch_completed_async_jobs",
            "Completed asynchronous Jev enrichment jobs.",
            stats.completed_async_jobs as u64,
        ),
        (
            "memory_arch_http_requests_total",
            "Total HTTP requests handled.",
            http_requests_total,
        ),
    ];
    for (name, help, value) in gauges_int {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} gauge\n"));
        out.push_str(&format!("{name} {value}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MemoryPerspective;

    fn http_request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).expect("connect test server");
        let payload = body.unwrap_or("");
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
        };
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        (status, resp_body.to_string())
    }

    #[test]
    fn http_server_endpoints_work_and_shutdown_cleanly() {
        let arch = MemoryArch::open_in_memory(None).unwrap();
        let server = spawn_server(arch, "127.0.0.1:0").unwrap();
        let addr = server.addr;

        let (st, body) = http_request(addr, "GET", "/health", None);
        assert_eq!(st, 200);
        assert!(body.contains("\"status\":\"ok\""));

        let ingest_body = serde_json::to_string(&json!({
            "text": "I prefer concise technical explanations with concrete Rust examples.",
            "role": "assistant",
            "speaker": "agent",
            "namespace": "alpha",
            "perspective": MemoryPerspective::AgentOpinion,
        }))
        .unwrap();
        let (st, ing) = http_request(addr, "POST", "/v1/ingest", Some(&ingest_body));
        assert_eq!(st, 200, "ingest failed: {ing}");

        let recall_body = serde_json::to_string(&json!({
            "query": "concise technical explanations",
            "namespace": "alpha"
        }))
        .unwrap();
        let (st, rec) = http_request(addr, "POST", "/v1/recall", Some(&recall_body));
        assert_eq!(st, 200, "recall failed: {rec}");
        assert!(rec.contains("concise technical explanations"));
        assert!(rec.contains("\"rendered\""));
        assert!(rec.contains("\"proactive_alerts\""));

        let (st, imm) = http_request(addr, "GET", "/v1/immediate?namespace=alpha&limit=5", None);
        assert_eq!(st, 200);
        assert!(imm.contains("concise technical explanations"));

        let (st, self_snap) = http_request(addr, "GET", "/v1/self?namespace=alpha", None);
        assert_eq!(st, 200);
        assert!(self_snap.contains("concise technical explanations"));

        let (st, cat) = http_request(addr, "GET", "/v1/catalog", None);
        assert_eq!(st, 200);
        assert!(cat.contains("\"slug\":\"self\""));

        let (st, stats) = http_request(addr, "GET", "/v1/stats", None);
        assert_eq!(st, 200);
        assert!(stats.contains("\"total_encounters\":1"));

        let (st, brain) = http_request(addr, "GET", "/v1/brain", None);
        assert_eq!(st, 200);
        assert!(brain.contains("<!DOCTYPE html>"));

        let (st, metrics) = http_request(addr, "GET", "/metrics", None);
        assert_eq!(st, 200);
        assert!(metrics.contains("memory_arch_encounters_total 1"));
        assert!(metrics.contains("memory_arch_http_requests_total"));

        let (st, persona) = http_request(addr, "GET", "/v1/persona?namespace=alpha", None);
        assert_eq!(st, 200, "persona failed: {persona}");
        assert!(persona.contains("system_prompt"));

        let (st, _) = http_request(
            addr,
            "PUT",
            "/v1/persona",
            Some(r#"{"namespace":"alpha","name":"Nova","preset":"sharp_engineer"}"#),
        );
        assert_eq!(st, 200);

        let (st, _) = http_request(
            addr,
            "POST",
            "/v1/intentions",
            Some(r#"{"title":"Renew passport","namespace":"alpha","urgency":"high"}"#),
        );
        assert_eq!(st, 200);

        let (st, proactive) = http_request(addr, "GET", "/v1/proactive?namespace=alpha", None);
        assert_eq!(st, 200);
        assert!(proactive.starts_with('['));

        server.shutdown();
    }

    #[test]
    fn api_key_is_enforced_except_health() {
        let arch = MemoryArch::open_in_memory(None).unwrap();
        let config = ServerConfig {
            api_key: Some("secret-token".to_string()),
            ..Default::default()
        };
        let server = spawn_server_with_config(arch, "127.0.0.1:0", config).unwrap();
        let addr = server.addr;

        assert_eq!(http_request(addr, "GET", "/health", None).0, 200);
        assert_eq!(http_request(addr, "GET", "/v1/stats", None).0, 401);

        let mut stream = TcpStream::connect(addr).unwrap();
        let req = format!(
            "GET /v1/stats HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer secret-token\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        assert!(raw.starts_with("HTTP/1.1 200"), "got: {raw}");

        server.shutdown();
    }

    #[test]
    fn rate_limit_returns_429() {
        let arch = MemoryArch::open_in_memory(None).unwrap();
        let config = ServerConfig {
            rate_limit_per_min: 1,
            ..Default::default()
        };
        let server = spawn_server_with_config(arch, "127.0.0.1:0", config).unwrap();
        let addr = server.addr;

        assert_eq!(http_request(addr, "GET", "/health", None).0, 200);
        assert_eq!(http_request(addr, "GET", "/health", None).0, 429);

        server.shutdown();
    }

    #[test]
    fn oversized_body_returns_413() {
        let arch = MemoryArch::open_in_memory(None).unwrap();
        let config = ServerConfig {
            max_body_bytes: 8,
            ..Default::default()
        };
        let server = spawn_server_with_config(arch, "127.0.0.1:0", config).unwrap();
        let addr = server.addr;

        let body = r#"{"text":"this body is definitely longer than eight bytes"}"#;
        assert_eq!(http_request(addr, "POST", "/v1/ingest", Some(body)).0, 413);

        server.shutdown();
    }

    #[test]
    fn sleep_endpoints_work_end_to_end() {
        let arch = MemoryArch::open_in_memory(None).unwrap();
        let server = spawn_server(arch, "127.0.0.1:0").unwrap();
        let addr = server.addr;

        let (st, run) = http_request(addr, "POST", "/v1/sleep", None);
        assert_eq!(st, 200, "sleep run failed: {run}");
        assert!(run.contains("\"cycle_id\""));

        let (st, body) = http_request(
            addr,
            "POST",
            "/v1/sleep",
            Some(r#"{"namespace":"alpha","force":true,"dry_run":true,"use_llm":false}"#),
        );
        assert_eq!(st, 200, "sleep run w/ body failed: {body}");
        assert!(body.contains("\"dry_run\"") || body.contains("\"cycle_id\""));

        let (st, bad) = http_request(addr, "POST", "/v1/sleep", Some("not-json"));
        assert_eq!(st, 400, "expected 400 on bad json: {bad}");

        let (st, hist) = http_request(addr, "GET", "/v1/sleep/history?limit=5", None);
        assert_eq!(st, 200);
        assert!(hist.starts_with('['), "history: {hist}");

        let (st, lessons) = http_request(addr, "GET", "/v1/sleep/lessons?namespace=alpha", None);
        assert_eq!(st, 200);
        assert!(lessons.starts_with('['), "lessons: {lessons}");

        let (st, schedule) = http_request(addr, "GET", "/v1/sleep/schedule?namespace=alpha", None);
        assert_eq!(st, 200);
        assert!(schedule.contains("\"config\""), "schedule: {schedule}");

        let (st, put) = http_request(
            addr,
            "PUT",
            "/v1/sleep/schedule",
            Some(r#"{"namespace":"alpha","idle_minutes":45,"preferred_quiet_start_hour":1}"#),
        );
        assert_eq!(st, 200, "schedule put failed: {put}");
        assert!(put.contains("\"idle_minutes\":45"), "put: {put}");

        let (st, clear_quiet) = http_request(
            addr,
            "PUT",
            "/v1/sleep/schedule?namespace=alpha",
            Some(r#"{"preferred_quiet_start_hour":null}"#),
        );
        assert_eq!(st, 200, "schedule put null failed: {clear_quiet}");
        assert!(
            clear_quiet.contains("\"preferred_quiet_start_hour\":null"),
            "clear quiet: {clear_quiet}"
        );

        let (st, put_bad) = http_request(addr, "PUT", "/v1/sleep/schedule", Some("[1,2]"));
        assert_eq!(st, 400, "expected 400 on non-object: {put_bad}");

        let (st, briefing) = http_request(addr, "GET", "/v1/sleep/briefing?namespace=alpha", None);
        assert_eq!(st, 200);
        assert!(
            briefing.contains("\"namespace\":\"alpha\""),
            "briefing: {briefing}"
        );

        let (st, insights) = http_request(addr, "GET", "/v1/sleep/insights?limit=5", None);
        assert_eq!(st, 200);
        assert!(insights.starts_with('['), "insights: {insights}");

        let (st, missing) = http_request(
            addr,
            "POST",
            "/v1/sleep/rollback",
            Some(r#"{"cycle_id":"does-not-exist"}"#),
        );
        assert_eq!(st, 404, "expected 404 for unknown cycle: {missing}");

        let (st, no_id) = http_request(addr, "POST", "/v1/sleep/rollback", Some(r#"{}"#));
        assert_eq!(st, 400, "expected 400 for missing cycle_id: {no_id}");

        let (st, metrics) = http_request(addr, "GET", "/metrics", None);
        assert_eq!(st, 200);
        assert!(metrics.contains("memory_arch_sleep_cycles_total"));
        assert!(metrics.contains("memory_arch_sleep_lessons_active"));
        assert!(metrics.contains("memory_arch_sleep_insights_total"));

        server.shutdown();
    }

    #[test]
    fn sleep_auto_watcher_spawns_and_shuts_down_cleanly() {
        let arch = MemoryArch::open_in_memory(None).unwrap();
        let config = ServerConfig {
            sleep_auto: true,
            sleep_poll_secs: 1,
            sleep_idle_minutes: Some(15),
            ..Default::default()
        };
        let server = spawn_server_with_config(arch, "127.0.0.1:0", config).unwrap();
        let addr = server.addr;
        assert_eq!(http_request(addr, "GET", "/health", None).0, 200);
        server.shutdown();
    }
}
