//! Semantic document/transcript chunking plus an upgraded deterministic offline
//! classifier.
//!
//! Everything here is pure (no I/O, no network) so the ingest pipeline can use it
//! before any model call is made. Chunking never slices inside a UTF-8 code point.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::model::{MemoryKind, MemoryTier};

// ---------------------------------------------------------------------------
// Public configuration & data types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkConfig {
    pub target_chars: usize,
    pub max_chars: usize,
    pub overlap_sentences: usize,
    pub min_chunk_threshold: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            target_chars: 1400,
            max_chars: 1800,
            overlap_sentences: 1,
            min_chunk_threshold: 1800,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextChunk {
    pub index: usize,
    pub total: usize,
    pub heading: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedTranscriptTurn {
    pub speaker: String,
    pub role: String,
    pub text: String,
}

// ---------------------------------------------------------------------------
// Document chunking
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Section {
    heading: Option<String>,
    body: String,
}

/// Split a document into heading-delimited sections and then into overlapping
/// chunks that respect [`ChunkConfig`].
///
/// Chunk bodies are always `<= cfg.max_chars` characters (the `[Section: ...]`
/// prefix counts toward that budget), and chunks never split a UTF-8 code point.
pub fn chunk_document(text: &str, cfg: &ChunkConfig) -> Vec<TextChunk> {
    let max_chars = cfg.max_chars.max(1);
    let target = cfg.target_chars.clamp(1, max_chars);
    let sections = split_sections(text);
    let total_chars = text.chars().count();

    // Small single-section documents are kept whole rather than fragmented.
    let headroom = cfg.min_chunk_threshold.max(1);
    if sections.len() <= 1 && total_chars <= max_chars && total_chars <= headroom {
        let section = &sections[0];
        let body = if section.heading.is_some() {
            section.body.trim().to_string()
        } else {
            text.trim().to_string()
        };
        return vec![assemble_chunk(0, 1, section.heading.clone(), body)];
    }

    let mut raw: Vec<(Option<String>, String)> = Vec::new();
    for section in &sections {
        for body in build_section_chunks(section, target, max_chars, cfg.overlap_sentences) {
            raw.push((section.heading.clone(), body));
        }
    }

    if raw.is_empty() {
        return vec![assemble_chunk(0, 1, None, text.trim().to_string())];
    }

    let total = raw.len();
    raw.into_iter()
        .enumerate()
        .map(|(index, (heading, body))| assemble_chunk(index, total, heading, body))
        .collect()
}

fn assemble_chunk(index: usize, total: usize, heading: Option<String>, body: String) -> TextChunk {
    let text = match &heading {
        Some(h) => {
            let prefix = format!("[Section: {h}]");
            if body.starts_with(&prefix) {
                body
            } else if body.is_empty() {
                prefix
            } else {
                format!("{prefix} {body}")
            }
        }
        None => body,
    };
    TextChunk {
        index,
        total,
        heading,
        text,
    }
}

fn split_sections(text: &str) -> Vec<Section> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut sections: Vec<Section> = Vec::new();
    let mut heading: Option<String> = None;
    let mut body = String::new();

    for line in normalized.split('\n') {
        if let Some(found) = parse_heading(line) {
            flush_section(&mut heading, &mut body, &mut sections);
            heading = Some(found);
        } else {
            body.push_str(line);
            body.push('\n');
        }
    }

    flush_section(&mut heading, &mut body, &mut sections);
    if sections.is_empty() {
        sections.push(Section {
            heading: None,
            body: String::new(),
        });
    }
    sections
}

fn flush_section(heading: &mut Option<String>, body: &mut String, sections: &mut Vec<Section>) {
    if heading.is_some() || !body.trim().is_empty() {
        sections.push(Section {
            heading: heading.take(),
            body: std::mem::take(body),
        });
    } else {
        body.clear();
    }
}

fn parse_heading(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('#') {
        return None;
    }
    let hashes = trimmed.chars().take_while(|c| *c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = trimmed[hashes..].strip_prefix(' ')?;
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        return None;
    }
    Some(title.to_string())
}

fn build_section_chunks(
    section: &Section,
    target: usize,
    max: usize,
    overlap: usize,
) -> Vec<String> {
    let prefix_len = section
        .heading
        .as_ref()
        .map(|h| format!("[Section: {h}] ").chars().count())
        .unwrap_or(0);
    let budget = max.saturating_sub(prefix_len).max(1);
    let target_eff = target.min(budget).max(1);

    let mut units: Vec<String> = Vec::new();
    for para in section.body.split("\n\n") {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        for unit in split_sentences(para) {
            if unit.chars().count() <= budget {
                units.push(unit);
            } else {
                units.extend(hard_split(&unit, budget));
            }
        }
    }

    if units.is_empty() {
        return Vec::new();
    }

    let mut bodies: Vec<String> = Vec::new();
    let mut cursor = 0usize;
    let mut carry: Vec<String> = Vec::new();

    while cursor < units.len() {
        let mut parts: Vec<String> = Vec::new();
        let mut length = 0usize;

        if !carry.is_empty() {
            let carry_len: usize = carry.iter().map(|s| s.chars().count()).sum::<usize>()
                + carry.len().saturating_sub(1);
            let next_len = units[cursor].chars().count();
            if carry_len + 1 + next_len <= budget {
                parts = carry.clone();
                length = carry_len;
            }
        }

        while cursor < units.len() {
            let unit_len = units[cursor].chars().count();
            let proposed = if parts.is_empty() {
                unit_len
            } else {
                length + 1 + unit_len
            };
            if proposed > budget && !parts.is_empty() {
                break;
            }
            parts.push(units[cursor].clone());
            length = proposed;
            cursor += 1;
            if length >= target_eff {
                break;
            }
        }

        // Units are pre-split to fit the budget, so this is only a safety net.
        if parts.is_empty() {
            parts.push(units[cursor].clone());
            cursor += 1;
        }

        carry = if overlap > 0 && parts.len() > overlap {
            parts[parts.len() - overlap..].to_vec()
        } else {
            Vec::new()
        };

        bodies.push(parts.join(" "));
    }

    bodies
}

/// Split a paragraph into sentences, collapsing internal whitespace. Newlines
/// are treated as spaces. Sentence terminators are `.`, `!` and `?` followed by
/// whitespace or end of input.
fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut prev_space = true;
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\n' || ch == '\r' {
            if !current.is_empty() && !prev_space {
                current.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch == ' ' || ch == '\t' {
            if !current.is_empty() && !prev_space {
                current.push(' ');
                prev_space = true;
            }
            continue;
        }

        current.push(ch);
        prev_space = false;

        if matches!(ch, '.' | '!' | '?') {
            let boundary = chars.peek().map(|n| n.is_whitespace()).unwrap_or(true);
            if boundary {
                while let Some(&closer) = chars.peek() {
                    if matches!(closer, '"' | '\'' | ')' | ']') {
                        current.push(closer);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let sentence = current.trim().to_string();
                if !sentence.is_empty() {
                    sentences.push(sentence);
                }
                current.clear();
                prev_space = true;
            }
        }
    }

    let tail = current.trim().to_string();
    if !tail.is_empty() {
        sentences.push(tail);
    }
    if sentences.is_empty() && !text.trim().is_empty() {
        sentences.push(text.trim().to_string());
    }
    sentences
}

/// Hard-split an unpunctuated block strictly on UTF-8 character boundaries,
/// preferring whitespace near the limit. Never panics on multi-byte text.
fn hard_split(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    if text.chars().count() <= max_chars {
        return vec![text.to_string()];
    }

    let bytes: Vec<(usize, char)> = text.char_indices().collect();
    let mut pieces: Vec<String> = Vec::new();
    let mut start = 0usize;

    while start < bytes.len() {
        let end = (start + max_chars).min(bytes.len());
        if end == bytes.len() {
            pieces.push(text[bytes[start].0..].trim().to_string());
            break;
        }

        let mut cut = end;
        for idx in (start..end).rev() {
            if bytes[idx].1.is_whitespace() && idx > start {
                cut = idx;
                break;
            }
        }

        let begin_byte = bytes[start].0;
        let end_byte = bytes[cut].0;
        pieces.push(text[begin_byte..end_byte].trim().to_string());

        start = cut;
        while start < bytes.len() && bytes[start].1.is_whitespace() {
            start += 1;
        }
    }

    pieces.retain(|p| !p.is_empty());
    pieces
}

/// Build a compact parent summary: title, chunk count, opening excerpt and the
/// distinct section headings found in the source text.
pub fn build_parent_summary(title: Option<&str>, text: &str, total_chunks: usize) -> String {
    let mut out = String::new();

    if let Some(t) = title {
        let t = t.trim();
        if !t.is_empty() {
            out.push_str(t);
        }
    }

    if total_chunks > 0 {
        if !out.is_empty() {
            out.push_str(" \u{2014} ");
        }
        let suffix = if total_chunks == 1 { "" } else { "s" };
        out.push_str(&format!("{total_chunks} chunk{suffix}"));
    }

    let excerpt = excerpt_chars(text.trim(), 240);
    if !excerpt.is_empty() {
        out.push_str(" \u{00b7} starts: \"");
        out.push_str(&excerpt);
        out.push('"');
    }

    let headings = collect_headings(text);
    if !headings.is_empty() {
        out.push_str(" \u{00b7} sections: ");
        out.push_str(&headings.join(", "));
    }

    if out.chars().count() > 600 {
        out = out.chars().take(600).collect();
    }
    out
}

fn excerpt_chars(text: &str, max: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max {
        return collapsed;
    }
    let cut: String = collapsed.chars().take(max).collect();
    match cut.rfind(' ') {
        Some(pos) if pos > max / 2 => cut[..pos].to_string(),
        _ => cut,
    }
}

fn collect_headings(text: &str) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    for line in text.replace("\r\n", "\n").split('\n') {
        if let Some(heading) = parse_heading(line) {
            if !seen.contains(&heading) {
                seen.push(heading);
            }
            if seen.len() >= 8 {
                break;
            }
        }
    }
    seen
}

// ---------------------------------------------------------------------------
// Transcript parsing
// ---------------------------------------------------------------------------

/// Parse a raw chat transcript into speaker turns.
///
/// Recognises `[role] Speaker: text`, `Speaker: text`, and bare `Role: text`
/// lines. Multi-line continuations are merged into the current turn. Lines with
/// no speaker labels at all are split into paragraph-level `user` turns.
pub fn parse_raw_transcript(raw: &str) -> Vec<ParsedTranscriptTurn> {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut turns: Vec<ParsedTranscriptTurn> = Vec::new();
    let mut leading: Vec<String> = Vec::new();
    let mut matched_any = false;

    for line in normalized.split('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(turn) = parse_turn_line(trimmed) {
            matched_any = true;
            turns.push(turn);
        } else if let Some(last) = turns.last_mut() {
            if !last.text.is_empty() {
                last.text.push(' ');
            }
            last.text.push_str(trimmed);
        } else {
            leading.push(trimmed.to_string());
        }
    }

    if !matched_any {
        let mut fallback: Vec<ParsedTranscriptTurn> = Vec::new();
        for para in normalized.split("\n\n") {
            let para = para.trim();
            if !para.is_empty() {
                fallback.push(ParsedTranscriptTurn {
                    speaker: "user".to_string(),
                    role: "user".to_string(),
                    text: para.to_string(),
                });
            }
        }
        return fallback;
    }

    if !leading.is_empty() {
        turns.insert(
            0,
            ParsedTranscriptTurn {
                speaker: "user".to_string(),
                role: "user".to_string(),
                text: leading.join(" "),
            },
        );
    }
    turns
}

fn parse_turn_line(line: &str) -> Option<ParsedTranscriptTurn> {
    let (tag, rest) = extract_tag(line);

    if let Some((speaker, text)) = split_speaker(rest) {
        let role = match tag.as_deref() {
            Some(tag) => infer_role(tag),
            None => infer_role(&speaker),
        };
        return Some(ParsedTranscriptTurn {
            speaker,
            role,
            text,
        });
    }

    if let Some(tag) = tag {
        let text = rest.trim().to_string();
        if !text.is_empty() {
            return Some(ParsedTranscriptTurn {
                speaker: tag.clone(),
                role: infer_role(&tag),
                text,
            });
        }
    }

    None
}

fn extract_tag(line: &str) -> (Option<String>, &str) {
    if let Some(inner) = line.strip_prefix('[') {
        if let Some(close) = inner.find(']') {
            let tag = inner[..close].trim();
            let rest = inner[close + 1..].trim_start();
            let valid = !tag.is_empty()
                && tag.chars().count() <= 24
                && tag
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == ' ');
            if valid {
                return (Some(tag.to_string()), rest);
            }
        }
    }
    (None, line)
}

fn split_speaker(line: &str) -> Option<(String, String)> {
    let colon = line.find(':')?;
    let token = line[..colon].trim();
    let after = &line[colon + 1..];

    let separated = after
        .chars()
        .next()
        .map(|c| c.is_whitespace())
        .unwrap_or(true);
    if !separated {
        return None;
    }
    if token.is_empty() || token.chars().count() > 24 {
        return None;
    }
    if !token
        .chars()
        .all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '.' || c == ' ')
    {
        return None;
    }
    if !token.chars().any(|c| c.is_alphabetic()) {
        return None;
    }

    let lowered = token.to_lowercase();
    if matches!(lowered.as_str(), "http" | "https" | "ftp") {
        return None;
    }
    if after.trim_start().starts_with("//") {
        return None;
    }

    let text = after.trim().to_string();
    if text.is_empty() {
        return None;
    }
    Some((token.to_string(), text))
}

fn infer_role(token: &str) -> String {
    let lowered = token.trim().to_lowercase();
    let first = lowered.split_whitespace().next().unwrap_or("");
    if matches!(
        first,
        "assistant" | "agent" | "bot" | "ai" | "jarvis" | "claude" | "gpt"
    ) {
        "assistant".to_string()
    } else if matches!(first, "tool" | "system") {
        "tool".to_string()
    } else {
        "user".to_string()
    }
}

// ---------------------------------------------------------------------------
// Offline memory-kind classification
// ---------------------------------------------------------------------------

/// Deterministic memory-kind classifier covering all seven [`MemoryKind`]
/// variants. Cues are matched on normalised, whitespace-delimited words.
pub fn classify_offline_kind(text: &str) -> MemoryKind {
    let norm = normalize(text);
    let padded = format!(" {norm} ");
    let has = |word: &str| norm.split(' ').any(|t| t == word);
    let phrase = |p: &str| padded.contains(&format!(" {p} "));

    if phrase("must")
        || has("must")
        || has("never")
        || has("rule")
        || phrase("workflow rule")
        || phrase("always rule")
        || phrase("do not")
        || phrase("don't")
        || phrase("must not")
        || phrase("should always")
        || has("policy")
    {
        return MemoryKind::Rule;
    }

    if has("booked")
        || has("confirmed")
        || has("deadline")
        || has("appointment")
        || has("reservation")
        || has("remind")
        || has("flight")
        || has("trip")
        || has("scheduled")
        || has("due")
        || has("meeting")
        || phrase("follow up")
    {
        return MemoryKind::Commitment;
    }

    if has("prefer")
        || has("love")
        || has("hate")
        || has("favorite")
        || has("favourite")
        || has("dislike")
        || has("enjoy")
        || has("vegetarian")
        || has("pescatarian")
        || has("vegan")
        || phrase("can't stand")
        || phrase("not a fan")
    {
        return MemoryKind::Preference;
    }

    if has("sister")
        || has("brother")
        || has("mom")
        || has("dad")
        || has("mother")
        || has("father")
        || has("friend")
        || has("coworker")
        || has("colleague")
        || has("partner")
        || has("wife")
        || has("husband")
        || has("son")
        || has("daughter")
        || has("dog")
        || has("cat")
        || has("boss")
        || has("family")
    {
        return MemoryKind::Relationship;
    }

    if phrase("live in")
        || phrase("lives in")
        || phrase("moved to")
        || phrase("work at")
        || phrase("works at")
        || phrase("born in")
        || has("passport")
        || has("allergy")
        || has("allergic")
        || has("revenue")
        || has("port")
        || has("number")
        || has("email")
        || has("phone")
        || has("address")
        || norm.split(' ').any(|t| t.starts_with("eng-"))
    {
        return MemoryKind::Fact;
    }

    if has("saw")
        || has("visited")
        || has("yesterday")
        || has("today")
        || has("met")
        || has("watched")
        || phrase("went to")
        || phrase("last night")
        || phrase("this morning")
        || phrase("hung out")
        || phrase("ate at")
    {
        return MemoryKind::Episode;
    }

    MemoryKind::PassingDetail
}

// ---------------------------------------------------------------------------
// Offline shelf scoring
// ---------------------------------------------------------------------------

/// Score candidate shelves for a piece of text.
///
/// Combines curated domain rules (built-in shelf paths) with dynamic keyword
/// overlap against each shelf's own `path` and `description`, so user-created
/// shelves also match. Returns one or two `(shelf_path, confidence)` pairs,
/// sorted by descending confidence, or the `episodes/passing` fallback.
pub fn score_offline_shelves(text: &str, shelves: &[(String, String)]) -> Vec<(String, f64)> {
    let norm = normalize(text);
    let padded = format!(" {norm} ");
    let raw_lower = text.to_lowercase();
    let input_tokens: BTreeSet<String> = norm
        .split(' ')
        .filter(|t| t.len() >= 3 && !is_stopword(t))
        .map(|t| t.to_string())
        .collect();

    let rules: &[(&str, &[&str])] = &[
        (
            "plans/tasks",
            &[
                "book a table",
                "reservation",
                "appointment",
                "dentist",
                "remind",
                "deadline",
                "meeting",
                "schedule",
                "todo",
                "confirmed",
                "declined",
                "task",
            ],
        ),
        (
            "lifestyle/food",
            &[
                "pizza",
                "ramen",
                "coffee",
                "espresso",
                "food",
                "eat",
                "dinner",
                "lunch",
                "restaurant",
                "drink",
                "tea",
                "sushi",
                "spicy",
                "vegetarian",
                "pescatarian",
                "vegan",
                "anniversary dinner",
                "neapolitan",
                "pasta",
                "dessert",
                "bakery",
            ],
        ),
        (
            "lifestyle/health",
            &[
                "allergy",
                "allergic",
                "shellfish",
                "peanut",
                "doctor",
                "sleep",
                "gym",
                "workout",
                "medicine",
                "headache",
                "health",
            ],
        ),
        (
            "lifestyle/hobbies",
            &[
                "game", "music", "movie", "book", "dune", "guitar", "hobby", "chess", "anime",
            ],
        ),
        (
            "people/family",
            &[
                "mom", "dad", "sister", "brother", "wife", "husband", "partner", "family", "son",
                "daughter",
            ],
        ),
        ("people/friends", &["friend", "hangout", "buddy"]),
        (
            "people/colleagues",
            &[
                "boss",
                "coworker",
                "colleague",
                "teammate",
                "client",
                "manager",
                "team",
            ],
        ),
        (
            "work/projects",
            &[
                "rust", "python", "repo", "github", "project", "code", "deploy", "server", "api",
                "bug", "sql", "postgres", "ticket", "eng-", "release", "sprint",
            ],
        ),
        (
            "work/decisions",
            &[
                "decided",
                "decision",
                "chose",
                "tradeoff",
                "architecture",
                "we agreed",
            ],
        ),
        (
            "plans/trips",
            &[
                "flight",
                "trip",
                "travel",
                "hotel",
                "kyoto",
                "tokyo",
                "paris",
                "vacation",
                "itinerary",
                "airbnb",
            ],
        ),
        (
            "finance/purchases",
            &[
                "bought",
                "order",
                "price",
                "budget",
                "subscription",
                "paid",
                "keyboard",
                "$",
            ],
        ),
        (
            "identity/preferences",
            &[
                "always",
                "never",
                "prefer",
                "hate",
                "love",
                "favorite",
                "favourite",
            ],
        ),
        (
            "episodes/events",
            &[
                "saw",
                "visited",
                "met",
                "party",
                "concert",
                "wedding",
                "birthday",
                "yesterday",
            ],
        ),
    ];

    let mut scored: Vec<(String, f64)> = Vec::new();

    for (path, description) in shelves {
        let mut raw = 0.0_f64;

        if let Some(keywords) = rules
            .iter()
            .find(|entry| entry.0 == path.as_str())
            .map(|entry| entry.1)
        {
            for &keyword in keywords {
                if keyword_matches(&norm, &padded, &raw_lower, keyword) {
                    raw += 1.2;
                }
            }
        }

        let shelf_text = format!("{path} {description}");
        let shelf_norm = normalize(&shelf_text);
        let shelf_tokens: BTreeSet<&str> = shelf_norm
            .split(' ')
            .filter(|t| t.len() >= 3 && !is_stopword(t))
            .collect();

        let shared = input_tokens
            .iter()
            .filter(|token| shelf_tokens.contains(token.as_str()))
            .count();
        raw += (shared.min(4) as f64) * 0.55;

        if raw <= 0.0 {
            continue;
        }
        let confidence = 0.5 + 0.45 * (raw / (raw + 2.0));
        scored.push((path.clone(), confidence));
    }

    if scored.is_empty() {
        return vec![("episodes/passing".to_string(), 0.7)];
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let top = scored[0].1;
    if scored.len() > 1 && scored[1].1 >= 0.60 && top - scored[1].1 <= 0.35 {
        scored.truncate(2);
    } else {
        scored.truncate(1);
    }
    scored
}

// ---------------------------------------------------------------------------
// Offline salience
// ---------------------------------------------------------------------------

/// Calibrated offline salience in `0.05..=0.98` from tier, kind and information
/// density (numbers, capitalised entities, explicit constraints).
pub fn compute_offline_salience(text: &str, tier: MemoryTier, kind: MemoryKind) -> f64 {
    let base = match tier {
        MemoryTier::Noise => 0.05,
        MemoryTier::Passing => 0.32,
        MemoryTier::Standard => 0.52,
        MemoryTier::Core => 0.74,
    };

    let kind_boost = match kind {
        MemoryKind::Rule | MemoryKind::Commitment => 0.05,
        MemoryKind::Fact | MemoryKind::Relationship | MemoryKind::Preference => 0.03,
        MemoryKind::Episode | MemoryKind::PassingDetail => 0.0,
    };

    let norm = normalize(text);
    let tokens: Vec<&str> = norm.split(' ').filter(|t| !t.is_empty()).collect();

    let mut density = 0.0_f64;

    let digits = tokens
        .iter()
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
        .count();
    density += (digits.min(4) as f64) * 0.02;

    let entities = text
        .split_whitespace()
        .filter(|w| w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
        .count();
    density += (entities.min(6) as f64) * 0.015;

    let constraints = [
        "allergy",
        "allergic",
        "safety",
        "password",
        "deadline",
        "must",
        "never",
        "emergency",
        "medical",
        "critical",
        "confidential",
    ];
    let constraint_hits = constraints
        .iter()
        .filter(|c| tokens.iter().any(|t| t == *c))
        .count();
    density += (constraint_hits.min(4) as f64) * 0.02;

    if tokens.len() > 40 {
        density += 0.02;
    }

    (base + kind_boost + density.min(0.16)).clamp(0.05, 0.98)
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.to_lowercase().chars() {
        if ch.is_alphanumeric() || ch == '-' || ch == '\'' || ch == '_' {
            out.push(ch);
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn is_stopword(word: &str) -> bool {
    const STOPWORDS: &[&str] = &[
        "the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "at", "for", "with", "is",
        "are", "was", "were", "be", "been", "being", "it", "this", "that", "these", "those", "my",
        "your", "his", "her", "their", "our", "i", "you", "we", "they", "he", "she", "me", "us",
        "them", "as", "by", "from", "so", "if", "then", "than", "about", "into", "over", "after",
        "before", "just", "very", "really", "not", "no", "yes", "do", "does", "did", "have", "has",
        "had", "can", "could", "would", "should", "will", "get", "got", "up", "out", "some", "any",
        "all", "more", "most", "one", "two",
    ];
    STOPWORDS.contains(&word)
}

fn keyword_matches(norm: &str, padded: &str, raw_lower: &str, keyword: &str) -> bool {
    if keyword == "$" {
        return raw_lower.contains('$');
    }
    if let Some(stem) = keyword.strip_suffix('-') {
        if stem.is_empty() {
            return false;
        }
        return norm.split(' ').any(|token| token.starts_with(keyword));
    }
    if keyword.contains(' ') || keyword.contains('\'') {
        return padded.contains(&format!(" {keyword} "));
    }
    norm.split(' ').any(|token| token == keyword)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg() -> ChunkConfig {
        ChunkConfig {
            target_chars: 80,
            max_chars: 160,
            overlap_sentences: 1,
            min_chunk_threshold: 0,
        }
    }

    fn long_markdown_doc() -> String {
        let sentence = "The quick brown fox jumps over the lazy dog while the engineer \
                        reviews the detailed deployment plan for production systems safely. ";
        let mut doc = String::new();
        for section in 0..6 {
            doc.push_str(&format!("# Section {section}\n\n"));
            for _ in 0..24 {
                doc.push_str(sentence);
            }
            doc.push_str("\n\n");
        }
        doc
    }

    fn standard_shelves() -> Vec<(String, String)> {
        vec![
            (
                "plans/tasks".to_string(),
                "errands and reminders".to_string(),
            ),
            (
                "lifestyle/food".to_string(),
                "dining and restaurants".to_string(),
            ),
            (
                "lifestyle/health".to_string(),
                "wellness and medical".to_string(),
            ),
            (
                "lifestyle/hobbies".to_string(),
                "leisure and games".to_string(),
            ),
            ("people/family".to_string(), "relatives at home".to_string()),
            ("people/friends".to_string(), "social buddies".to_string()),
            (
                "people/colleagues".to_string(),
                "work teammates".to_string(),
            ),
            ("work/projects".to_string(), "engineering repos".to_string()),
            (
                "work/decisions".to_string(),
                "choices and tradeoffs".to_string(),
            ),
            ("plans/trips".to_string(), "travel itineraries".to_string()),
            (
                "finance/purchases".to_string(),
                "spending and orders".to_string(),
            ),
            (
                "identity/preferences".to_string(),
                "tastes and rules".to_string(),
            ),
            (
                "episodes/passing".to_string(),
                "miscellaneous moments".to_string(),
            ),
            (
                "episodes/events".to_string(),
                "gatherings and occasions".to_string(),
            ),
        ]
    }

    #[test]
    fn default_config_values() {
        let cfg = ChunkConfig::default();
        assert_eq!(cfg.target_chars, 1400);
        assert_eq!(cfg.max_chars, 1800);
        assert_eq!(cfg.overlap_sentences, 1);
        assert_eq!(cfg.min_chunk_threshold, 1800);
    }

    #[test]
    fn short_document_returns_single_chunk() {
        let text = "Hello world. This is short.";
        let chunks = chunk_document(text, &ChunkConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[0].total, 1);
        assert_eq!(chunks[0].heading, None);
        assert_eq!(chunks[0].text, text);
    }

    #[test]
    fn single_section_under_max_single_chunk() {
        let text = "# Solo\n\nshort body.";
        let chunks = chunk_document(text, &ChunkConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].heading.as_deref(), Some("Solo"));
        assert_eq!(chunks[0].text, "[Section: Solo] short body.");
    }

    #[test]
    fn long_multi_section_splits_under_max() {
        let doc = long_markdown_doc();
        assert!(doc.split_whitespace().count() >= 2900);
        let cfg = ChunkConfig::default();
        let chunks = chunk_document(&doc, &cfg);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(
                chunk.text.chars().count() <= cfg.max_chars,
                "chunk {} is {} chars",
                chunk.index,
                chunk.text.chars().count()
            );
        }
    }

    #[test]
    fn section_prefix_propagated() {
        let chunks = chunk_document(&long_markdown_doc(), &ChunkConfig::default());
        for chunk in &chunks {
            let heading = chunk.heading.as_deref().expect("heading expected");
            assert!(chunk.text.starts_with(&format!("[Section: {heading}] ")));
        }
    }

    #[test]
    fn chunk_indices_and_total_consistent() {
        let chunks = chunk_document(&long_markdown_doc(), &ChunkConfig::default());
        let total = chunks.len();
        for (position, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.index, position);
            assert_eq!(chunk.total, total);
        }
    }

    #[test]
    fn sentence_overlap_between_chunks() {
        let cfg = small_cfg();
        let text = "# Notes\n\nAlpha sentence number one. Beta sentence number two. \
                    Gamma sentence number three. Delta sentence number four. \
                    Epsilon sentence number five.";
        let chunks = chunk_document(text, &cfg);
        assert!(chunks.len() >= 2);
        let shared = "Gamma sentence number three.";
        assert!(chunks[0].text.contains(shared));
        assert!(chunks[1].text.contains(shared));
    }

    #[test]
    fn unpunctuated_utf8_never_panics() {
        let cfg = ChunkConfig {
            target_chars: 100,
            max_chars: 200,
            overlap_sentences: 1,
            min_chunk_threshold: 0,
        };
        let body = "\u{65e5}\u{672c}\u{8a9e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}".repeat(1000);
        let text = format!("# \u{1f600}\n\n{body}");
        let chunks = chunk_document(&text, &cfg);
        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(chunk.text.chars().count() <= cfg.max_chars);
            assert!(std::str::from_utf8(chunk.text.as_bytes()).is_ok());
        }
    }

    #[test]
    fn emoji_stress_never_panics() {
        let cfg = ChunkConfig {
            target_chars: 40,
            max_chars: 150,
            overlap_sentences: 2,
            min_chunk_threshold: 0,
        };
        let text = "\u{1f389}\u{1f680}\u{1f525}".repeat(2000);
        let chunks = chunk_document(&text, &cfg);
        assert!(!chunks.is_empty());
        for chunk in &chunks {
            assert!(chunk.text.chars().count() <= cfg.max_chars);
        }
    }

    #[test]
    fn hard_split_keeps_char_boundaries() {
        let original = "\u{3b1}\u{3b2}\u{3b3}\u{3b4}\u{3b5}\u{3b6}\u{3b7}\u{3b8}\u{3b9}\u{3ba}\u{3bb}\u{3bc}\u{3bd}\u{3be}\u{3bf}\u{3c0}\u{3c1}\u{3c3}\u{3c4}\u{3c5}\u{3c6}\u{3c7}\u{3c8}\u{3c9}".repeat(100);
        let pieces = hard_split(&original, 50);
        assert!(pieces.len() > 1);
        for piece in &pieces {
            assert!(piece.chars().count() <= 50);
        }
        let rejoined: String = pieces.concat();
        assert_eq!(rejoined.chars().count(), original.chars().count());
    }

    #[test]
    fn heading_levels_create_boundaries() {
        let cfg = ChunkConfig {
            target_chars: 20,
            max_chars: 60,
            overlap_sentences: 0,
            min_chunk_threshold: 0,
        };
        let text = "# One\n\nalpha text here.\n\n## Two\n\nbeta text here.";
        let chunks = chunk_document(text, &cfg);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].heading.as_deref(), Some("One"));
        assert_eq!(chunks[1].heading.as_deref(), Some("Two"));
    }

    #[test]
    fn parent_summary_includes_title_and_count() {
        let text = "# Trip Plan\n\nWe fly to Kyoto.\n\n## Flights\n\nBooked JAL 12.";
        let summary = build_parent_summary(Some("Trip Plan"), text, 3);
        assert!(summary.contains("Trip Plan"));
        assert!(summary.contains("3 chunks"));
        assert!(summary.contains("Flights"));
        assert!(summary.contains("starts:"));
    }

    #[test]
    fn parent_summary_unicode_safe() {
        let text = "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}\u{304c}\u{3053}\u{3053}\u{306b}\u{3042}\u{308a}\u{307e}\u{3059}\u{3002}".repeat(50);
        let summary = build_parent_summary(Some("\u{30e1}\u{30e2}"), &text, 2);
        assert!(summary.starts_with("\u{30e1}\u{30e2}"));
        assert!(summary.chars().count() <= 600);
    }

    #[test]
    fn parse_transcript_bracket_and_roles() {
        let raw =
            "[user] Alex: hello\n[assistant] Jarvis: hi\n[assistant] Jarvis: bye\n[user] Alex: ok";
        let turns = parse_raw_transcript(raw);
        assert_eq!(turns.len(), 4);
        assert_eq!(turns[0].speaker, "Alex");
        assert_eq!(turns[0].role, "user");
        assert_eq!(turns[1].speaker, "Jarvis");
        assert_eq!(turns[1].role, "assistant");

        let tools = parse_raw_transcript("Tool: ran tests\nSystem: boot");
        assert_eq!(tools.len(), 2);
        assert!(tools.iter().all(|t| t.role == "tool"));
    }

    #[test]
    fn parse_transcript_plain_speakers() {
        let raw = "Alex: hi\nUser: hello\nAgent: working";
        let turns = parse_raw_transcript(raw);
        assert_eq!(turns.len(), 3);
        assert_eq!(turns[0].role, "user");
        assert_eq!(turns[1].role, "user");
        assert_eq!(turns[2].role, "assistant");
    }

    #[test]
    fn parse_transcript_merges_multiline() {
        let raw = "User: hello there\nthis line continues\nAssistant: hi\nsecond line";
        let turns = parse_raw_transcript(raw);
        assert_eq!(turns.len(), 2);
        assert!(turns[0].text.contains("this line continues"));
        assert!(turns[1].text.contains("second line"));
    }

    #[test]
    fn parse_transcript_ignores_timestamps_and_urls() {
        let raw = "Alex: let us meet at 10:30\nSee https://example.com for the agenda";
        let turns = parse_raw_transcript(raw);
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].speaker, "Alex");
        assert!(turns[0].text.contains("10:30"));
        assert!(turns[0].text.contains("https://example.com"));

        let timestamped = parse_raw_transcript("10:30 standup\nAlex: quick note");
        assert!(timestamped
            .iter()
            .all(|t| t.speaker != "10" && t.speaker != "https"));
        assert!(timestamped.iter().any(|t| t.speaker == "Alex"));
    }

    #[test]
    fn parse_transcript_fallback_paragraphs() {
        let raw = "Just some thoughts about the day.\n\nAnother paragraph without labels.";
        let turns = parse_raw_transcript(raw);
        assert_eq!(turns.len(), 2);
        assert!(turns.iter().all(|t| t.role == "user"));
        assert_eq!(turns[0].speaker, "user");
    }

    #[test]
    fn classify_rule() {
        assert_eq!(
            classify_offline_kind("You must never run migrations on Fridays without approval."),
            MemoryKind::Rule
        );
        assert_eq!(
            classify_offline_kind("Workflow rule: always squash before merge."),
            MemoryKind::Rule
        );
    }

    #[test]
    fn classify_commitment() {
        assert_eq!(
            classify_offline_kind("I booked the flight and confirmed the hotel."),
            MemoryKind::Commitment
        );
    }

    #[test]
    fn classify_preference() {
        assert_eq!(
            classify_offline_kind("I prefer oat milk and love matcha."),
            MemoryKind::Preference
        );
    }

    #[test]
    fn classify_relationship() {
        assert_eq!(
            classify_offline_kind("My brother Sam and his wife are visiting."),
            MemoryKind::Relationship
        );
    }

    #[test]
    fn classify_fact() {
        assert_eq!(
            classify_offline_kind(
                "Our revenue hit 4.2 million; the office port number is on file."
            ),
            MemoryKind::Fact
        );
        assert_eq!(
            classify_offline_kind("Ticket ENG-4092 is blocked."),
            MemoryKind::Fact
        );
    }

    #[test]
    fn classify_episode() {
        assert_eq!(
            classify_offline_kind("Yesterday I visited the museum and met Sam."),
            MemoryKind::Episode
        );
    }

    #[test]
    fn classify_passing_detail() {
        assert_eq!(
            classify_offline_kind("lol ok sure"),
            MemoryKind::PassingDetail
        );
    }

    #[test]
    fn shelves_food_compatibility() {
        let shelves = standard_shelves();
        let result = score_offline_shelves("anniversary dinner at a new restaurant", &shelves);
        assert_eq!(result[0].0, "lifestyle/food");

        let pizza = score_offline_shelves("Neapolitan pizza", &shelves);
        assert!(pizza.iter().any(|(path, _)| path == "lifestyle/food"));
    }

    #[test]
    fn shelves_work_projects_compatibility() {
        let shelves = standard_shelves();
        let result = score_offline_shelves("ENG-4092 blocks the release", &shelves);
        assert_eq!(result[0].0, "work/projects");
    }

    #[test]
    fn shelves_trip_compatibility() {
        let shelves = standard_shelves();
        let result = score_offline_shelves("Kyoto flight next month", &shelves);
        assert!(result
            .iter()
            .any(|(path, _)| path == "plans/trips" || path == "plans/tasks"));
        assert!(result[0].1 >= result[result.len() - 1].1);
    }

    #[test]
    fn shelves_custom_description_overlap() {
        let shelves = vec![(
            "recipes/baking".to_string(),
            "sourdough bread baking and pastries".to_string(),
        )];
        let result = score_offline_shelves("I baked sourdough bread today", &shelves);
        assert!(!result.is_empty());
        assert_eq!(result[0].0, "recipes/baking");
    }

    #[test]
    fn shelves_fallback() {
        let shelves = standard_shelves();
        let result = score_offline_shelves("hmm maybe later", &shelves);
        assert_eq!(result, vec![("episodes/passing".to_string(), 0.7)]);
    }

    #[test]
    fn salience_bounds() {
        for tier in [
            MemoryTier::Noise,
            MemoryTier::Passing,
            MemoryTier::Standard,
            MemoryTier::Core,
        ] {
            for kind in [
                MemoryKind::Preference,
                MemoryKind::Fact,
                MemoryKind::Episode,
                MemoryKind::Commitment,
                MemoryKind::Relationship,
                MemoryKind::Rule,
                MemoryKind::PassingDetail,
            ] {
                let value = compute_offline_salience("Some text 123 with ALL CAPS", tier, kind);
                assert!(
                    (0.05..=0.98).contains(&value),
                    "out of range: {value} for {tier:?}/{kind:?}"
                );
            }
        }
    }

    #[test]
    fn salience_rule_outranks_passing() {
        let high = compute_offline_salience(
            "You must never share the allergy medical data or the emergency password.",
            MemoryTier::Core,
            MemoryKind::Rule,
        );
        let low =
            compute_offline_salience("ok thanks", MemoryTier::Passing, MemoryKind::PassingDetail);
        assert!(high > low);
        assert!(high > 0.8);
        assert_eq!(low, 0.32);
    }
}
