//! Enterprise Secret & PII Firewall.
//!
//! Zero-regex, single-pass, linear-time detection and redaction of credentials
//! and personally identifiable information. Every detector is a byte/prefix
//! check anchored on ASCII bytes, so multi-byte UTF-8 sequences are never split
//! and the scanner cannot panic on char boundaries.

use serde::{Deserialize, Serialize};

use crate::model::AttachmentRef;

/// What to do when the firewall finds a secret.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SecretPolicy {
    #[default]
    Redact,
    Block,
    Allow,
}

impl SecretPolicy {
    pub fn as_str(&self) -> &'static str {
        match self {
            SecretPolicy::Redact => "redact",
            SecretPolicy::Block => "block",
            SecretPolicy::Allow => "allow",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        let t = s.trim();
        if t.eq_ignore_ascii_case("block") {
            SecretPolicy::Block
        } else if t.eq_ignore_ascii_case("allow") {
            SecretPolicy::Allow
        } else {
            SecretPolicy::Redact
        }
    }
}

/// The family of secret that was detected. Never carries the secret itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SecretKind {
    OpenAiKey,
    AnthropicKey,
    GitHubToken,
    AwsAccessKey,
    StripeKey,
    SlackToken,
    GoogleApiKey,
    HuggingFaceToken,
    PrivateKeyPem,
    Jwt,
    BearerToken,
    ConnectionUriPassword,
    AssignedSecret,
    CreditCard,
    Ssn,
}

impl SecretKind {
    pub fn label(&self) -> &'static str {
        match self {
            SecretKind::OpenAiKey => "OPENAI_KEY",
            SecretKind::AnthropicKey => "ANTHROPIC_KEY",
            SecretKind::GitHubToken => "GITHUB_TOKEN",
            SecretKind::AwsAccessKey => "AWS_ACCESS_KEY",
            SecretKind::StripeKey => "STRIPE_KEY",
            SecretKind::SlackToken => "SLACK_TOKEN",
            SecretKind::GoogleApiKey => "GOOGLE_API_KEY",
            SecretKind::HuggingFaceToken => "HUGGINGFACE_TOKEN",
            SecretKind::PrivateKeyPem => "PRIVATE_KEY",
            SecretKind::Jwt => "JWT",
            SecretKind::BearerToken => "BEARER_TOKEN",
            SecretKind::ConnectionUriPassword => "CONNECTION_URI_PASSWORD",
            SecretKind::AssignedSecret => "ASSIGNED_SECRET",
            SecretKind::CreditCard => "CREDIT_CARD",
            SecretKind::Ssn => "SSN",
        }
    }
}

/// A single finding: the kind plus its stable uppercase label.
///
/// Deliberately does **not** retain the matched bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretDetection {
    pub kind: SecretKind,
    pub label: String,
}

/// Outcome of sanitizing a turn (text + attachments).
#[derive(Debug, Clone)]
pub struct SanitizeResult {
    pub text: String,
    pub attachments: Vec<AttachmentRef>,
    pub detections: Vec<SecretDetection>,
    pub blocked: bool,
}

/// Sanitize free text according to `policy`.
///
/// Returns the (possibly rewritten) text, the detections, and whether the text
/// was blocked. In `Block` mode a non-empty detection list yields empty text
/// and `blocked = true`.
pub fn sanitize_text(text: &str, policy: SecretPolicy) -> (String, Vec<SecretDetection>, bool) {
    match policy {
        SecretPolicy::Allow => (text.to_string(), Vec::new(), false),
        SecretPolicy::Block => {
            let found = scan_all(text);
            if found.is_empty() {
                (text.to_string(), Vec::new(), false)
            } else {
                let detections = found.iter().map(detection).collect();
                (String::new(), detections, true)
            }
        }
        SecretPolicy::Redact => {
            let found = scan_all(text);
            let detections = found.iter().map(detection).collect();
            let cleaned = apply(text, &found);
            (cleaned, detections, false)
        }
    }
}

/// Sanitize an entire turn: message text plus every attachment summary and any
/// credentials embedded in attachment URIs.
pub fn sanitize_turn(
    text: &str,
    attachments: &[AttachmentRef],
    policy: SecretPolicy,
) -> SanitizeResult {
    if policy == SecretPolicy::Allow {
        return SanitizeResult {
            text: text.to_string(),
            attachments: attachments.to_vec(),
            detections: Vec::new(),
            blocked: false,
        };
    }

    let found = scan_all(text);
    let mut detections: Vec<SecretDetection> = found.iter().map(detection).collect();

    let mut scrubbed: Vec<AttachmentRef> = Vec::with_capacity(attachments.len());
    let mut attachment_hits = 0usize;

    for att in attachments {
        let uri_found = scan_all(&att.uri);
        let summary_found = scan_all(&att.summary);
        detections.extend(uri_found.iter().map(detection));
        detections.extend(summary_found.iter().map(detection));
        attachment_hits += uri_found.len() + summary_found.len();

        scrubbed.push(AttachmentRef {
            uri: apply(&att.uri, &uri_found),
            kind: att.kind.clone(),
            summary: apply(&att.summary, &summary_found),
        });
    }

    if policy == SecretPolicy::Block {
        let blocked = !found.is_empty() || attachment_hits > 0;
        return SanitizeResult {
            text: if blocked {
                String::new()
            } else {
                text.to_string()
            },
            attachments: if blocked {
                Vec::new()
            } else {
                attachments.to_vec()
            },
            detections,
            blocked,
        };
    }

    SanitizeResult {
        text: apply(text, &found),
        attachments: scrubbed,
        detections,
        blocked: false,
    }
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

/// A matched byte span. Spans always start/end on an ASCII byte, so they are
/// guaranteed to sit on UTF-8 char boundaries.
#[derive(Debug, Clone, Copy)]
struct Found {
    start: usize,
    end: usize,
    kind: SecretKind,
}

impl Found {
    #[inline]
    fn new(start: usize, end: usize, kind: SecretKind) -> Self {
        Found { start, end, kind }
    }
}

fn detection(f: &Found) -> SecretDetection {
    SecretDetection {
        kind: f.kind,
        label: f.kind.label().to_string(),
    }
}

/// Render `[REDACTED:<LABEL>]` over each non-overlapping span.
fn apply(text: &str, found: &[Found]) -> String {
    if found.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len() + found.len() * 4);
    let mut cursor = 0usize;
    for f in found {
        if f.start < cursor || f.end > text.len() {
            continue;
        }
        if !text.is_char_boundary(f.start) || !text.is_char_boundary(f.end) {
            continue;
        }
        out.push_str(&text[cursor..f.start]);
        out.push_str("[REDACTED:");
        out.push_str(f.kind.label());
        out.push(']');
        cursor = f.end;
    }
    out.push_str(&text[cursor..]);
    out
}

fn scan_all(text: &str) -> Vec<Found> {
    let b = text.as_bytes();
    let n = b.len();
    let mut found: Vec<Found> = Vec::new();

    let mut i = 0usize;
    while i < n {
        match detect_at(b, i) {
            Some(f) => {
                i = f.end.max(i + 1);
                found.push(f);
            }
            None => i += 1,
        }
    }

    scan_bearer(text, &mut found);

    found.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)));
    let mut out: Vec<Found> = Vec::with_capacity(found.len());
    let mut last_end = 0usize;
    for f in found {
        if f.start < last_end {
            continue;
        }
        last_end = f.end;
        out.push(f);
    }
    out
}

/// Try every detector at byte offset `i`. Specific/longer prefixes are tested
/// before the generic ones they overlap with.
fn detect_at(b: &[u8], i: usize) -> Option<Found> {
    let n = b.len();
    let c = b[i];
    let prev = if i == 0 { None } else { Some(b[i - 1]) };

    match c {
        b'-' => {
            if let Some(f) = pem_at(b, i) {
                return Some(f);
            }
        }
        b's' => {
            if b[i..].starts_with(b"sk-ant-") {
                let s = i + 7;
                let e = take_while(b, s, is_b64url);
                if e - s >= 20 {
                    return Some(Found::new(i, e, SecretKind::AnthropicKey));
                }
            }
            if b[i..].starts_with(b"sk-proj-") && is_boundary(prev) {
                let s = i + 8;
                let e = take_while(b, s, is_b64url);
                if e - s >= 20 {
                    return Some(Found::new(i, e, SecretKind::OpenAiKey));
                }
            }
            if b[i..].starts_with(b"sk-") && is_boundary(prev) {
                let s = i + 3;
                let e = take_while(b, s, is_b64url);
                if e - s >= 20 {
                    return Some(Found::new(i, e, SecretKind::OpenAiKey));
                }
            }
            if b[i..].starts_with(b"sk_live_") {
                let s = i + 8;
                let e = take_while(b, s, is_alnum);
                if e - s >= 16 {
                    return Some(Found::new(i, e, SecretKind::StripeKey));
                }
            }
        }
        b'r' => {
            if b[i..].starts_with(b"rk_live_") {
                let s = i + 8;
                let e = take_while(b, s, is_alnum);
                if e - s >= 16 {
                    return Some(Found::new(i, e, SecretKind::StripeKey));
                }
            }
        }
        b'w' => {
            if b[i..].starts_with(b"whsec_") {
                let s = i + 6;
                let e = take_while(b, s, is_alnum);
                if e - s >= 16 {
                    return Some(Found::new(i, e, SecretKind::StripeKey));
                }
            }
        }
        b'g' => {
            if b[i..].starts_with(b"github_pat_") {
                let s = i + 11;
                let e = take_while(b, s, is_alnum_us);
                if e - s >= 22 {
                    return Some(Found::new(i, e, SecretKind::GitHubToken));
                }
            }
            for p in GH_CLASSIC {
                if b[i..].starts_with(p) {
                    let s = i + 4;
                    let e = take_while(b, s, is_alnum);
                    if e - s >= 36 {
                        return Some(Found::new(i, e, SecretKind::GitHubToken));
                    }
                }
            }
        }
        b'A' => {
            if b[i..].starts_with(b"AKIA") || b[i..].starts_with(b"ASIA") {
                if is_soft_boundary(prev) {
                    let s = i + 4;
                    let e = s + 16;
                    if e <= n
                        && b[s..e]
                            .iter()
                            .all(|&x| x.is_ascii_digit() || x.is_ascii_uppercase())
                        && (e == n || !b[e].is_ascii_alphanumeric())
                    {
                        return Some(Found::new(i, e, SecretKind::AwsAccessKey));
                    }
                }
            }
            if b[i..].starts_with(b"AIza") {
                let e = i + 39;
                if e <= n && b[i + 4..e].iter().all(|&x| is_b64url(x)) {
                    return Some(Found::new(i, e, SecretKind::GoogleApiKey));
                }
            }
        }
        b'x' => {
            if n >= i + 5 && b[i + 1] == b'o' && b[i + 2] == b'x' {
                let d = b[i + 3];
                if (d == b'b' || d == b'a' || d == b'p' || d == b'r' || d == b's')
                    && b[i + 4] == b'-'
                {
                    let s = i + 5;
                    let e = take_while(b, s, is_b64url);
                    if e - s >= 10 {
                        return Some(Found::new(i, e, SecretKind::SlackToken));
                    }
                }
            }
        }
        b'h' => {
            if b[i..].starts_with(b"hf_") && is_boundary(prev) {
                let s = i + 3;
                let e = take_while(b, s, is_alnum);
                if e - s >= 20 {
                    return Some(Found::new(i, e, SecretKind::HuggingFaceToken));
                }
            }
        }
        b'e' => {
            if let Some(e) = jwt_at(b, i) {
                return Some(Found::new(i, e, SecretKind::Jwt));
            }
        }
        _ => {}
    }

    if c.is_ascii_alphabetic() {
        if let Some(f) = uri_at(b, i) {
            return Some(f);
        }
        if let Some(f) = kv_at(b, i) {
            return Some(f);
        }
    }

    if c.is_ascii_digit() {
        if let Some(e) = ssn_at(b, i) {
            return Some(Found::new(i, e, SecretKind::Ssn));
        }
        if let Some(f) = card_at(b, i) {
            return Some(f);
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Character classes
// ---------------------------------------------------------------------------

#[inline]
fn is_alnum(c: u8) -> bool {
    c.is_ascii_alphanumeric()
}

#[inline]
fn is_alnum_us(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

#[inline]
fn is_b64url(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'-'
}

/// A word/separator boundary for tokens embedded in prose.
#[inline]
fn is_boundary(prev: Option<u8>) -> bool {
    match prev {
        None => true,
        Some(c) => !is_alnum_us(c) && c != b'-',
    }
}

/// Stricter boundary used for fixed-width AWS key ids.
#[inline]
fn is_soft_boundary(prev: Option<u8>) -> bool {
    match prev {
        None => true,
        Some(c) => !c.is_ascii_alphanumeric(),
    }
}

#[inline]
fn take_while(b: &[u8], mut j: usize, pred: fn(u8) -> bool) -> usize {
    while j < b.len() && pred(b[j]) {
        j += 1;
    }
    j
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    let first = needle[0];
    let last = hay.len() - needle.len();
    let mut i = 0usize;
    while i <= last {
        if hay[i] == first && &hay[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn starts_with_ci(hay: &[u8], needle: &[u8]) -> bool {
    hay.len() >= needle.len() && hay[..needle.len()].eq_ignore_ascii_case(needle)
}

// ---------------------------------------------------------------------------
// Detectors
// ---------------------------------------------------------------------------

const GH_CLASSIC: [&[u8]; 5] = [b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_"];

const URI_SCHEMES: [&[u8]; 9] = [
    b"postgresql",
    b"postgres",
    b"mongodb+srv",
    b"mongodb",
    b"mysql",
    b"rediss",
    b"redis",
    b"amqps",
    b"amqp",
];

const KV_KEYS: [&[u8]; 12] = [
    b"db_password",
    b"client_secret",
    b"private_key",
    b"api_secret",
    b"access_token",
    b"auth_token",
    b"secret_key",
    b"api_key",
    b"apikey",
    b"password",
    b"passwd",
    b"pwd",
];

const PEM_BEGIN: &[u8] = b"-----BEGIN ";
const PEM_LABEL: &[u8] = b"PRIVATE KEY-----";
const PEM_END: &[u8] = b"-----END ";

fn pem_at(b: &[u8], i: usize) -> Option<Found> {
    if !b[i..].starts_with(PEM_BEGIN) {
        return None;
    }
    let after = i + PEM_BEGIN.len();
    let header_limit = (after + 128).min(b.len());
    let rel = find_sub(&b[after..header_limit], PEM_LABEL)?;
    let body_start = after + rel + PEM_LABEL.len();

    let end = match find_sub(&b[body_start..], PEM_END) {
        Some(r) => {
            let s = body_start + r;
            let limit = (s + 128).min(b.len());
            match find_sub(&b[s..limit], PEM_LABEL) {
                Some(r2) => s + r2 + PEM_LABEL.len(),
                None => b.len(),
            }
        }
        None => b.len(),
    };

    Some(Found::new(i, end, SecretKind::PrivateKeyPem))
}

fn jwt_at(b: &[u8], i: usize) -> Option<usize> {
    if !b[i..].starts_with(b"eyJ") {
        return None;
    }
    if i > 0 && is_b64url(b[i - 1]) {
        return None;
    }

    let mut j = i;
    while j < b.len() && is_b64url(b[j]) {
        j += 1;
    }
    if j - i < 8 || j >= b.len() || b[j] != b'.' {
        return None;
    }

    let seg2 = j + 1;
    if !b[seg2..].starts_with(b"eyJ") {
        return None;
    }
    let mut k = seg2;
    while k < b.len() && is_b64url(b[k]) {
        k += 1;
    }
    if k - seg2 < 8 || k >= b.len() || b[k] != b'.' {
        return None;
    }

    let seg3 = k + 1;
    let mut m = seg3;
    while m < b.len() && is_b64url(b[m]) {
        m += 1;
    }
    if m - seg3 < 8 {
        return None;
    }

    Some(m)
}

#[inline]
fn is_uri_stop(c: u8) -> bool {
    c.is_ascii_whitespace()
        || matches!(
            c,
            b'/' | b'?' | b'#' | b'"' | b'\'' | b'`' | b'<' | b'>' | b')' | b']' | b'}'
        )
}

fn uri_at(b: &[u8], i: usize) -> Option<Found> {
    if i > 0 && is_alnum_us(b[i - 1]) {
        return None;
    }

    for scheme in URI_SCHEMES {
        if !b[i..].starts_with(scheme) {
            continue;
        }
        let after = i + scheme.len();
        if !b[after..].starts_with(b"://") {
            continue;
        }

        let mut j = after + 3;
        let user_start = j;
        while j < b.len() && b[j] != b':' && b[j] != b'@' && !is_uri_stop(b[j]) {
            j += 1;
        }
        if j >= b.len() || b[j] != b':' || j == user_start {
            return None;
        }

        let pw_start = j + 1;
        let mut k = pw_start;
        while k < b.len() && b[k] != b'@' && !is_uri_stop(b[k]) {
            k += 1;
        }
        if k >= b.len() || b[k] != b'@' || k == pw_start {
            return None;
        }

        return Some(Found::new(pw_start, k, SecretKind::ConnectionUriPassword));
    }

    None
}

fn is_placeholder(v: &[u8]) -> bool {
    if v.is_empty() || v[0] == b'<' {
        return true;
    }
    const PLACEHOLDERS: [&[u8]; 5] = [
        b"changeme",
        b"example",
        b"placeholder",
        b"your_",
        b"[redacted",
    ];
    PLACEHOLDERS.iter().any(|p| starts_with_ci(v, *p))
}

fn kv_at(b: &[u8], i: usize) -> Option<Found> {
    if i > 0 && is_alnum_us(b[i - 1]) {
        return None;
    }
    if !b[i].is_ascii_alphabetic() {
        return None;
    }

    let mut j = i;
    while j < b.len() && is_alnum_us(b[j]) {
        j += 1;
    }
    let ident_len = j - i;
    if ident_len == 0 {
        return None;
    }
    let ident = &b[i..j];
    if !KV_KEYS
        .iter()
        .any(|k| k.len() == ident_len && ident.eq_ignore_ascii_case(*k))
    {
        return None;
    }

    let mut p = j;
    while p < b.len() && b[p] == b' ' {
        p += 1;
    }
    if p < b.len() && (b[p] == b'"' || b[p] == b'\'') {
        p += 1;
        while p < b.len() && b[p] == b' ' {
            p += 1;
        }
    }
    if p >= b.len() || (b[p] != b'=' && b[p] != b':') {
        return None;
    }
    p += 1;
    while p < b.len() && b[p] == b' ' {
        p += 1;
    }

    let mut quote = 0u8;
    if p < b.len() && (b[p] == b'"' || b[p] == b'\'') {
        quote = b[p];
        p += 1;
    }

    let value_start = p;
    let mut q = p;
    while q < b.len() {
        let ch = b[q];
        if quote != 0 && ch == quote {
            break;
        }
        if ch.is_ascii_whitespace() || matches!(ch, b',' | b';' | b'"' | b'\'') {
            break;
        }
        q += 1;
    }

    if q - value_start < 6 {
        return None;
    }
    if is_placeholder(&b[value_start..q]) {
        return None;
    }

    Some(Found::new(value_start, q, SecretKind::AssignedSecret))
}

#[inline]
fn dec(d: &[u8]) -> u32 {
    d.iter().fold(0u32, |acc, &c| acc * 10 + (c - b'0') as u32)
}

fn ssn_at(b: &[u8], i: usize) -> Option<usize> {
    if i + 11 > b.len() {
        return None;
    }
    if i > 0 && (b[i - 1].is_ascii_digit() || b[i - 1] == b'-') {
        return None;
    }

    let s = &b[i..i + 11];
    for (k, &ch) in s.iter().enumerate() {
        if k == 3 || k == 6 {
            if ch != b'-' {
                return None;
            }
        } else if !ch.is_ascii_digit() {
            return None;
        }
    }

    let end = i + 11;
    if end < b.len() && (b[end].is_ascii_digit() || b[end] == b'-') {
        return None;
    }

    let area = dec(&s[0..3]);
    let group = dec(&s[4..6]);
    let serial = dec(&s[7..11]);
    if area == 0 || area == 666 || area >= 900 || group == 0 || serial == 0 {
        return None;
    }

    Some(end)
}

fn luhn(digits: &[u8]) -> bool {
    let mut sum = 0u32;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut v = d as u32;
        if double {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        double = !double;
    }
    sum % 10 == 0
}

fn valid_iin(d: &[u8]) -> bool {
    if d.len() < 2 {
        return false;
    }
    if d[0] == 4 || (51..=55).contains(&d[0]) {
        return true;
    }
    if d.len() >= 4 {
        let p = (d[0] as u32) * 1000 + (d[1] as u32) * 100 + (d[2] as u32) * 10 + d[3] as u32;
        if (2221..=2720).contains(&p) {
            return true;
        }
        if d[0] == 6 && d[1] == 0 && d[2] == 1 && d[3] == 1 {
            return true;
        }
    }
    matches!((d[0], d[1]), (3, 4) | (3, 7) | (6, 5))
}

fn card_at(b: &[u8], i: usize) -> Option<Found> {
    if !b[i].is_ascii_digit() {
        return None;
    }
    if i > 0 && b[i - 1].is_ascii_digit() {
        return None;
    }

    let mut digits = [0u8; 19];
    let mut count = 0usize;
    let mut end = i;
    let mut j = i;

    while j < b.len() && count < 19 {
        let c = b[j];
        if c.is_ascii_digit() {
            digits[count] = c - b'0';
            count += 1;
            j += 1;
            end = j;
        } else if (c == b' ' || c == b'-')
            && j > i
            && b[j - 1].is_ascii_digit()
            && j + 1 < b.len()
            && b[j + 1].is_ascii_digit()
        {
            j += 1;
        } else {
            break;
        }
    }

    if count < 13 {
        return None;
    }
    if end < b.len() && b[end].is_ascii_digit() {
        return None;
    }

    let slice = &digits[..count];
    if !luhn(slice) || !valid_iin(slice) {
        return None;
    }

    Some(Found::new(i, end, SecretKind::CreditCard))
}

#[inline]
fn is_token_byte(c: u8) -> bool {
    (0x21..0x7f).contains(&c)
}

fn scan_bearer(text: &str, found: &mut Vec<Found>) {
    let b = text.as_bytes();
    let n = b.len();
    let pat = b"Bearer ";
    let mut i = 0usize;

    while i + pat.len() <= n {
        if !b[i..i + pat.len()].eq_ignore_ascii_case(pat) || (i > 0 && is_alnum_us(b[i - 1])) {
            i += 1;
            continue;
        }

        let token_start = i + pat.len();
        if token_start < n && !b[token_start].is_ascii_whitespace() {
            let mut j = token_start;
            while j < n && is_token_byte(b[j]) {
                j += 1;
            }
            if j - token_start >= 16 {
                let token = &b[token_start..j];
                let has_letter = token.iter().any(|c| c.is_ascii_alphabetic());
                let has_digit_or_punct = token
                    .iter()
                    .any(|&c| c.is_ascii_digit() || c == b'.' || c == b'_' || c == b'-');
                let overlaps = found.iter().any(|m| m.start < j && m.end > token_start);
                let already_redacted = token[0] == b'[';
                if has_letter && has_digit_or_punct && !overlaps && !already_redacted {
                    found.push(Found::new(token_start, j, SecretKind::BearerToken));
                }
            }
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<SecretKind> {
        let (_, dets, _) = sanitize_text(text, SecretPolicy::Redact);
        dets.into_iter().map(|d| d.kind).collect()
    }

    fn redact(text: &str) -> String {
        sanitize_text(text, SecretPolicy::Redact).0
    }

    fn assert_clean(text: &str) {
        let (out, dets, blocked) = sanitize_text(text, SecretPolicy::Redact);
        assert!(
            dets.is_empty(),
            "unexpected detections for {text:?}: {dets:?}"
        );
        assert!(!blocked);
        assert_eq!(out, text);
    }

    #[test]
    fn policy_and_label_roundtrip() {
        assert_eq!(SecretPolicy::default(), SecretPolicy::Redact);
        assert_eq!(SecretPolicy::from_str("block"), SecretPolicy::Block);
        assert_eq!(SecretPolicy::from_str(" ALLOW "), SecretPolicy::Allow);
        assert_eq!(SecretPolicy::from_str("nonsense"), SecretPolicy::Redact);
        assert_eq!(SecretPolicy::Block.as_str(), "block");
        assert_eq!(SecretKind::OpenAiKey.label(), "OPENAI_KEY");
        assert_eq!(SecretKind::Ssn.label(), "SSN");
        assert_eq!(
            SecretKind::ConnectionUriPassword.label(),
            "CONNECTION_URI_PASSWORD"
        );
    }

    #[test]
    fn detects_openai_key() {
        let text = "key is sk-proj-abcdefghijklmnopqrstuvwx here";
        assert_eq!(kinds(text), vec![SecretKind::OpenAiKey]);
        assert_eq!(redact(text), "key is [REDACTED:OPENAI_KEY] here");
    }

    #[test]
    fn detects_anthropic_key_before_openai() {
        let text = "anthropic: sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUV";
        assert_eq!(kinds(text), vec![SecretKind::AnthropicKey]);
        assert!(redact(text).contains("[REDACTED:ANTHROPIC_KEY]"));
        assert!(!redact(text).contains("OPENAI_KEY"));
    }

    #[test]
    fn detects_github_tokens() {
        let classic = "ghp_0123456789abcdefghijklmnopqrstuvwxyz";
        assert_eq!(kinds(classic), vec![SecretKind::GitHubToken]);
        let fine = "github_pat_11ABCDEFG0123456789_abcdefghijklmnop";
        assert_eq!(kinds(fine), vec![SecretKind::GitHubToken]);
        assert_eq!(redact(classic), "[REDACTED:GITHUB_TOKEN]");
    }

    #[test]
    fn detects_aws_access_key() {
        let akia = format!("{}IOSFODNN7EXAMPLE", "AKIA");
        let asia = format!("{}IOSFODNN7EXAMPLE", "ASIA");
        assert_eq!(
            kinds(&format!("id {akia} ok")),
            vec![SecretKind::AwsAccessKey]
        );
        assert_eq!(
            kinds(&format!("id {asia} ok")),
            vec![SecretKind::AwsAccessKey]
        );
        assert_eq!(
            redact(&format!("id {akia} ok")),
            "id [REDACTED:AWS_ACCESS_KEY] ok"
        );
    }

    #[test]
    fn detects_stripe_keys() {
        assert_eq!(
            kinds("sk_live_0123456789abcdef"),
            vec![SecretKind::StripeKey]
        );
        assert_eq!(
            kinds("rk_live_0123456789abcdef"),
            vec![SecretKind::StripeKey]
        );
        assert_eq!(kinds("whsec_0123456789abcdef"), vec![SecretKind::StripeKey]);
    }

    #[test]
    fn detects_slack_tokens() {
        let text = "xoxb-1234567890-abcdefghijKL";
        assert_eq!(kinds(text), vec![SecretKind::SlackToken]);
        assert_eq!(redact(text), "[REDACTED:SLACK_TOKEN]");
    }

    #[test]
    fn detects_google_api_key() {
        let text = format!("{}{}1234567890abcdefghijklmnopqrstuv", "AIza", "SyA");
        assert_eq!(text.len(), 39);
        assert_eq!(kinds(&text), vec![SecretKind::GoogleApiKey]);
        assert_eq!(redact(&text), "[REDACTED:GOOGLE_API_KEY]");
    }

    #[test]
    fn detects_huggingface_token() {
        let text = "hf_abcdefghijklmnopqrstuvwx";
        assert_eq!(kinds(text), vec![SecretKind::HuggingFaceToken]);
        assert_eq!(redact(text), "[REDACTED:HUGGINGFACE_TOKEN]");
    }

    #[test]
    fn detects_pem_private_key_block() {
        let pem =
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----";
        let text = format!("before {pem} after");
        assert_eq!(kinds(&text), vec![SecretKind::PrivateKeyPem]);
        assert_eq!(redact(&text), "before [REDACTED:PRIVATE_KEY] after");
    }

    #[test]
    fn detects_jwt() {
        let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
        assert_eq!(kinds(jwt), vec![SecretKind::Jwt]);
        assert_eq!(redact(jwt), "[REDACTED:JWT]");
    }

    #[test]
    fn detects_bearer_token_and_keeps_prefix() {
        let text = "Authorization: Bearer abcdef1234567890XYZ";
        assert_eq!(kinds(text), vec![SecretKind::BearerToken]);
        assert_eq!(
            redact(text),
            "Authorization: Bearer [REDACTED:BEARER_TOKEN]"
        );
    }

    #[test]
    fn bearer_does_not_double_wrap_jwt() {
        let text = "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghij";
        assert_eq!(kinds(text), vec![SecretKind::Jwt]);
        assert_eq!(redact(text), "Bearer [REDACTED:JWT]");
    }

    #[test]
    fn connection_uri_preserves_user_and_host() {
        let text = "postgres://admin:s3cr3tpass@db.internal:5432/app";
        assert_eq!(kinds(text), vec![SecretKind::ConnectionUriPassword]);
        assert_eq!(
            redact(text),
            "postgres://admin:[REDACTED:CONNECTION_URI_PASSWORD]@db.internal:5432/app"
        );
    }

    #[test]
    fn assigned_secret_keeps_key_and_delimiter() {
        let text = "password = hunter2supersecret";
        assert_eq!(kinds(text), vec![SecretKind::AssignedSecret]);
        assert_eq!(redact(text), "password = [REDACTED:ASSIGNED_SECRET]");

        let json = "{\"api_key\": \"abc123def456ghi\"}";
        assert_eq!(kinds(json), vec![SecretKind::AssignedSecret]);
        assert_eq!(
            redact(json),
            "{\"api_key\": \"[REDACTED:ASSIGNED_SECRET]\"}"
        );
    }

    #[test]
    fn assigned_secret_ignores_placeholders() {
        assert_clean("password = changeme");
        assert_clean("api_key = your_api_key_here");
        assert_clean("secret_key = <your-secret>");
    }

    #[test]
    fn detects_credit_card() {
        assert_eq!(
            kinds("card 4111 1111 1111 1111 ok"),
            vec![SecretKind::CreditCard]
        );
        assert_eq!(
            kinds("card 4111111111111111 ok"),
            vec![SecretKind::CreditCard]
        );
        assert_eq!(
            redact("card 4111 1111 1111 1111 ok"),
            "card [REDACTED:CREDIT_CARD] ok"
        );
    }

    #[test]
    fn rejects_luhn_invalid_or_bad_iin_cards() {
        assert_clean("card 4111 1111 1111 1112 ok");
        assert_clean("card 1234 5678 9012 3456 ok");
    }

    #[test]
    fn detects_ssn_and_rejects_invalid() {
        assert_eq!(kinds("ssn 123-45-6789 ok"), vec![SecretKind::Ssn]);
        assert_eq!(redact("ssn 123-45-6789 ok"), "ssn [REDACTED:SSN] ok");
        assert_clean("ssn 000-45-6789 ok");
        assert_clean("ssn 666-45-6789 ok");
        assert_clean("ssn 900-45-6789 ok");
        assert_clean("ssn 123-00-6789 ok");
    }

    #[test]
    fn no_false_positives_on_ordinary_prose() {
        assert_clean("My passport number is X1234567");
        assert_clean("POST_BACKUP_SECRET_5521 was written after the backup");
        assert_clean("Ticket ENG-4092 is closed");
        assert_clean("Flight FL-2002 departed");
        assert_clean("id 550e8400-e29b-41d4-a716-446655440000");
        assert_clean("at 2024-01-15T10:30:00Z the job ran");
        assert_clean("call 555-867-5309 or +1 (555) 123-4567");
        assert_clean("order #10045 shipped");
        assert_clean("The sk- prefix alone is not a key");
    }

    #[test]
    fn allow_policy_passes_everything_through() {
        let text = "key sk-proj-abcdefghijklmnopqrstuvwx";
        let (out, dets, blocked) = sanitize_text(text, SecretPolicy::Allow);
        assert_eq!(out, text);
        assert!(dets.is_empty());
        assert!(!blocked);
    }

    #[test]
    fn block_policy_blocks_and_empties_text() {
        let text = "leaked sk-proj-abcdefghijklmnopqrstuvwx here";
        let (out, dets, blocked) = sanitize_text(text, SecretPolicy::Block);
        assert!(blocked);
        assert_eq!(out, "");
        assert_eq!(dets.len(), 1);

        let (ok, dets, blocked) = sanitize_text("plain words", SecretPolicy::Block);
        assert!(!blocked);
        assert_eq!(ok, "plain words");
        assert!(dets.is_empty());
    }

    #[test]
    fn sanitize_turn_scrubs_summary_and_uri_credentials() {
        let atts = vec![
            AttachmentRef {
                uri: "postgres://app:s3cr3tpass@db.internal/app".to_string(),
                kind: "db".to_string(),
                summary: "token sk-proj-abcdefghijklmnopqrstuvwx".to_string(),
            },
            AttachmentRef {
                uri: "file:///tmp/notes.txt".to_string(),
                kind: "file".to_string(),
                summary: "harmless note".to_string(),
            },
        ];
        let res = sanitize_turn("hello world", &atts, SecretPolicy::Redact);
        assert!(!res.blocked);
        assert_eq!(res.text, "hello world");
        assert_eq!(
            res.attachments[0].uri,
            "postgres://app:[REDACTED:CONNECTION_URI_PASSWORD]@db.internal/app"
        );
        assert_eq!(res.attachments[0].summary, "token [REDACTED:OPENAI_KEY]");
        assert_eq!(res.attachments[1], atts[1]);
        assert_eq!(res.attachments[0].kind, "db");
        assert_eq!(res.detections.len(), 2);
    }

    #[test]
    fn sanitize_turn_block_mode_on_attachment() {
        let atts = vec![AttachmentRef {
            uri: "https://example.com/a".to_string(),
            kind: "link".to_string(),
            summary: "ghp_0123456789abcdefghijklmnopqrstuvwxyz".to_string(),
        }];
        let res = sanitize_turn("clean text", &atts, SecretPolicy::Block);
        assert!(res.blocked);
        assert_eq!(res.text, "");
        assert!(res.attachments.is_empty());
        assert_eq!(res.detections.len(), 1);
        assert_eq!(res.detections[0].kind, SecretKind::GitHubToken);
    }

    #[test]
    fn sanitize_turn_allow_is_identity() {
        let atts = vec![AttachmentRef {
            uri: "postgres://app:s3cr3tpass@db/app".to_string(),
            kind: "db".to_string(),
            summary: "sk-proj-abcdefghijklmnopqrstuvwx".to_string(),
        }];
        let res = sanitize_turn("text", &atts, SecretPolicy::Allow);
        assert!(!res.blocked);
        assert_eq!(res.text, "text");
        assert_eq!(res.attachments, atts);
        assert!(res.detections.is_empty());
    }

    #[test]
    fn multibyte_utf8_around_secret_is_safe() {
        let text = "🔐 秘密 sk-proj-abcdefghijklmnopqrstuvwx ✅ fin";
        let out = redact(text);
        assert_eq!(out, "🔐 秘密 [REDACTED:OPENAI_KEY] ✅ fin");
        assert!(out.contains("🔐") && out.contains("秘密") && out.contains("✅"));
    }

    #[test]
    fn multiple_secrets_in_one_pass() {
        let text = "a sk-proj-abcdefghijklmnopqrstuvwx b 123-45-6789 c";
        let mut kinds = kinds(text);
        kinds.sort_by_key(|k| k.label());
        assert!(kinds.contains(&SecretKind::OpenAiKey));
        assert!(kinds.contains(&SecretKind::Ssn));
        assert_eq!(kinds.len(), 2);
        let out = redact(text);
        assert!(out.contains("[REDACTED:OPENAI_KEY]"));
        assert!(out.contains("[REDACTED:SSN]"));
    }
}
