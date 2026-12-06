//! Sharp-Wave Ripple (SWR): cross-vault discovery during NREM replay, the Bayesian
//! Beta(alpha, beta) lesson policy ledger, synaptic homeostasis accounting, and the
//! anticipatory morning briefing that front-loads the coming day's likely friction.
//!
//! Everything here is deterministic and evidence-locked: discoveries point at real
//! encounter ids, insight ids are stable functions of their evidence, and the policy
//! ledger only moves on observed friction.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use chrono::{Datelike, NaiveDate};
use serde::{Deserialize, Serialize};

use crate::dedup::{normalize_for_dedup, token_jaccard};
use crate::index::extract_terms;
use crate::sleep_eval::{ExchangePair, FrictionFinding};
use crate::temporal::{extract_anchored_dates, parse_reference_date};

/// Scheduling / event cues that frame an encounter as a live commitment.
const SCHEDULE_CUES: &[&str] = &[
    "flight",
    "trip",
    "travel",
    "meeting",
    "appointment",
    "dentist",
    "doctor",
    "dinner",
    "lunch",
    "reservation",
    "conference",
    "interview",
    "call",
    "exam",
    "presentation",
    "workshop",
    "deadline",
    "wedding",
    "concert",
    "booked",
    "scheduled",
    "gym",
    "checkup",
];

/// Cues that mark a mention as a past anecdote rather than a live commitment.
const PASSIVE_CUES: &[&str] = &[
    "remember when",
    "last year",
    "dreamed about",
    "years ago",
    "declined",
    "canceled",
    "cancelled",
];

/// Month names and unambiguous abbreviations.
const MONTH_TOKENS: [(&str, u32); 24] = [
    ("january", 1),
    ("february", 2),
    ("march", 3),
    ("april", 4),
    ("may", 5),
    ("june", 6),
    ("july", 7),
    ("august", 8),
    ("september", 9),
    ("october", 10),
    ("november", 11),
    ("december", 12),
    ("jan", 1),
    ("feb", 2),
    ("mar", 3),
    ("apr", 4),
    ("jun", 6),
    ("jul", 7),
    ("aug", 8),
    ("sep", 9),
    ("sept", 9),
    ("oct", 10),
    ("nov", 11),
    ("dec", 12),
];

/// Entities that never carry cross-temporal signal on their own.
const GENERIC_ENTITIES: &[&str] = &[
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "today",
    "tomorrow",
    "yesterday",
    "week",
    "weekend",
    "month",
    "year",
    "day",
    "time",
    "thing",
    "things",
    "stuff",
    "someone",
    "somebody",
    "everyone",
    "anyone",
    "something",
    "anything",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
];

/// Classification of a discovery surfaced by the SWR replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DreamInsightKind {
    ScheduleConflict,
    CrossDomainInvariant,
    CrossTemporalBridge,
}

impl DreamInsightKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ScheduleConflict => "schedule_conflict",
            Self::CrossDomainInvariant => "cross_domain_invariant",
            Self::CrossTemporalBridge => "cross_temporal_bridge",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cross_domain_invariant" => Self::CrossDomainInvariant,
            "cross_temporal_bridge" => Self::CrossTemporalBridge,
            _ => Self::ScheduleConflict,
        }
    }
}

/// A single evidence-locked discovery.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamInsight {
    pub id: String,
    pub namespace: String,
    pub kind: DreamInsightKind,
    pub confidence: f64,
    pub title: String,
    pub summary: String,
    pub date_anchor: Option<String>,
    pub evidence_ids: Vec<String>,
    pub shelves: Vec<String>,
    pub created_at: String,
}

/// Lifecycle stage of a learned lesson inside the Bayesian policy ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LessonStage {
    Hypothesis,
    #[default]
    Active,
    CoreHabit,
    Retired,
}

impl LessonStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hypothesis => "hypothesis",
            Self::Active => "active",
            Self::CoreHabit => "core_habit",
            Self::Retired => "retired",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "hypothesis" => Self::Hypothesis,
            "core_habit" => Self::CoreHabit,
            "retired" => Self::Retired,
            _ => Self::Active,
        }
    }
}

/// Beta(alpha, beta) belief about a lesson's reliability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BayesianLessonState {
    pub id: String,
    pub when_condition: String,
    pub lesson_text: String,
    pub alpha: f64,
    pub beta: f64,
    pub posterior: f64,
    pub stage: LessonStage,
    pub validations: usize,
    pub contradictions: usize,
}

/// Synaptic homeostasis accounting for one replayed night.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HomeostasisReport {
    pub edges_downscaled: usize,
    pub edges_pruned: usize,
    pub passing_decayed: usize,
    pub core_protected: usize,
}

/// The anticipatory briefing assembled before the user wakes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorningBriefing {
    pub namespace: String,
    pub generated_at: String,
    pub upcoming_deadlines: Vec<String>,
    pub discovered_conflicts: Vec<DreamInsight>,
    pub cross_domain_insights: Vec<DreamInsight>,
    pub unfinished_threads: Vec<String>,
    pub active_habits: Vec<String>,
    pub rendered: String,
}

/// A single replayed encounter, flattened to what SWR discovery actually needs.
#[derive(Debug, Clone)]
pub struct SwrEncounter {
    pub seq: i64,
    pub id: String,
    pub session_id: String,
    pub text: String,
    pub recorded_at: String,
    pub shelves: Vec<String>,
    pub entities: Vec<String>,
    pub kind_str: String,
    pub salience: f64,
}
/// A strict `YYYY-MM-DD` calendar date (never a bare `YYYY-MM` month anchor).
fn is_calendar_date(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && token[..4].bytes().all(|b| b.is_ascii_digit())
        && token[5..7].bytes().all(|b| b.is_ascii_digit())
        && token[8..].bytes().all(|b| b.is_ascii_digit())
        && NaiveDate::parse_from_str(token, "%Y-%m-%d").is_ok()
}

/// Lowercase alphanumeric word stream, punctuation-free.
fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn month_number(token: &str) -> Option<u32> {
    MONTH_TOKENS
        .iter()
        .find(|(name, _)| *name == token)
        .map(|(_, num)| *num)
}

fn as_day(token: &str) -> Option<u32> {
    if token.len() > 2 || !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let day: u32 = token.parse().ok()?;
    (1..=31).contains(&day).then_some(day)
}

fn as_year(token: &str) -> Option<i32> {
    if token.len() != 4 || !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let year: i32 = token.parse().ok()?;
    (1900..=2200).contains(&year).then_some(year)
}

fn render_date(year: i32, month: u32, day: u32) -> Option<String> {
    NaiveDate::from_ymd_opt(year, month, day)
        .map(|d| format!("{:04}-{:02}-{:02}", d.year(), d.month(), d.day()))
}

/// Every calendar date a text anchors, combining relative resolution with explicit
/// ISO and English (`Month Day, Year` / `Day Month Year` / `Month Day`) forms.
///
/// Bare month anchors (`2026-05`) are deliberately excluded: a conflict needs a day.
pub fn extract_calendar_dates(text: &str, recorded_at: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |date: String| {
        if seen.insert(date.clone()) {
            out.push(date);
        }
    };

    for anchor in extract_anchored_dates(text, recorded_at) {
        if is_calendar_date(&anchor) {
            push(anchor);
        }
    }

    let tokens = words(text);
    let reference_year = parse_reference_date(recorded_at).map(|d| d.year());

    for token in text.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| {
            matches!(
                c,
                ',' | '.' | '!' | '?' | ';' | ':' | ')' | '(' | '"' | '\''
            )
        });
        if is_calendar_date(trimmed) {
            push(trimmed.to_string());
        }
    }

    for (idx, token) in tokens.iter().enumerate() {
        // `Month Day, Year` and `Month Day`
        if let Some(month) = month_number(token) {
            if let Some(day) = tokens.get(idx + 1).and_then(|t| as_day(t)) {
                let year = tokens
                    .get(idx + 2)
                    .and_then(|t| as_year(t))
                    .or(reference_year);
                if let Some(date) = year.and_then(|y| render_date(y, month, day)) {
                    push(date);
                }
            }
            continue;
        }

        // `Day Month Year`
        if let Some(day) = as_day(token) {
            if let Some(month) = tokens.get(idx + 1).and_then(|t| month_number(t)) {
                let year = tokens
                    .get(idx + 2)
                    .and_then(|t| as_year(t))
                    .or(reference_year);
                if let Some(date) = year.and_then(|y| render_date(y, month, day)) {
                    push(date);
                }
            }
        }
    }

    out
}

/// True when the normalized text carries one of the cues as a whole word / phrase.
fn carries_cue(normalized: &str, cue: &str) -> bool {
    let padded = format!(" {} ", normalized);
    padded.contains(&format!(" {cue} "))
        || (cue.ends_with('s') && padded.contains(&format!(" {} ", &cue[..cue.len() - 1])))
}

fn sorted_unique(items: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = items.into_iter().collect();
    out.sort();
    out.dedup();
    out
}

/// Insight ids are a stable function of date and lead evidence.
fn short_id(id: &str) -> &str {
    &id[..id.len().min(8)]
}

/// Active commitments sharing an exact calendar day across vaults.
pub fn discover_schedule_conflicts(
    namespace: &str,
    encounters: &[SwrEncounter],
    now: &str,
) -> Vec<DreamInsight> {
    let mut active: Vec<(&SwrEncounter, String)> = Vec::new();
    for encounter in encounters {
        let normalized = normalize_for_dedup(&encounter.text);
        if normalized.is_empty() {
            continue;
        }
        if PASSIVE_CUES.iter().any(|cue| carries_cue(&normalized, cue)) {
            continue;
        }
        if !SCHEDULE_CUES
            .iter()
            .any(|cue| carries_cue(&normalized, cue))
        {
            continue;
        }
        for date in extract_calendar_dates(&encounter.text, &encounter.recorded_at) {
            active.push((encounter, date));
        }
    }

    let mut by_date: HashMap<&str, Vec<&SwrEncounter>> = HashMap::new();
    for (encounter, date) in &active {
        by_date.entry(date.as_str()).or_default().push(encounter);
    }

    let mut found: Vec<DreamInsight> = Vec::new();
    let mut dates: Vec<&str> = by_date.keys().copied().collect();
    dates.sort_unstable();

    let mut seen_conflicts = HashSet::new();

    for date in dates {
        let bucket = &by_date[date];
        for a in bucket.iter() {
            for b in bucket.iter() {
                if a.id == b.id {
                    continue;
                }
                if a.session_id == b.session_id
                    && sorted_unique(a.shelves.iter().cloned())
                        == sorted_unique(b.shelves.iter().cloned())
                {
                    continue;
                }

                let left = normalize_for_dedup(&a.text);
                let right = normalize_for_dedup(&b.text);
                if left == right {
                    continue;
                }
                let terms_a = extract_terms(&a.text);
                let terms_b = extract_terms(&b.text);
                if token_jaccard(&terms_a, &terms_b) >= 0.58 {
                    continue;
                }

                let mut evidence = vec![a.id.clone(), b.id.clone()];
                evidence.sort();
                evidence.dedup();
                let id = format!("swr-conf-{}-{}", date, short_id(&evidence[0]));
                if !seen_conflicts.insert(id.clone()) {
                    continue;
                }

                let shelves = sorted_unique(a.shelves.iter().chain(b.shelves.iter()).cloned());
                let diff_shelf = sorted_unique(a.shelves.iter().cloned())
                    != sorted_unique(b.shelves.iter().cloned());
                let summary = format!(
                    "{date}: \"{}\" conflicts with \"{}\"",
                    snippet(&a.text),
                    snippet(&b.text)
                );
                found.push(DreamInsight {
                    id,
                    namespace: namespace.to_string(),
                    kind: DreamInsightKind::ScheduleConflict,
                    confidence: if diff_shelf { 0.92 } else { 0.86 },
                    title: format!("Schedule conflict on {date}"),
                    summary,
                    date_anchor: Some(date.to_string()),
                    evidence_ids: evidence,
                    shelves,
                    created_at: now.to_string(),
                });
            }
        }
    }

    found.sort_by(|x, y| {
        x.date_anchor
            .as_deref()
            .cmp(&y.date_anchor.as_deref())
            .then_with(|| x.id.cmp(&y.id))
    });
    found.dedup_by(|x, y| x.id == y.id);
    found.truncate(8);
    found
}

/// Short, single-line evidence excerpt for summaries.
fn snippet(text: &str) -> String {
    let normalized = normalize_for_dedup(text);
    if normalized.chars().count() <= 90 {
        return normalized;
    }
    let cut: String = normalized.chars().take(90).collect();
    format!("{}...", cut.trim_end())
}
/// A friction category that keeps recurring across sessions or vault shelves is no
/// longer an isolated incident: it is an invariant of the user's world model.
pub fn discover_cross_domain_invariants(
    namespace: &str,
    findings: &[FrictionFinding],
    encounters_by_id: &HashMap<String, SwrEncounter>,
    now: &str,
) -> Vec<DreamInsight> {
    let mut categories: HashMap<&str, Vec<&FrictionFinding>> = HashMap::new();
    for finding in findings {
        if finding.category == "praise_alignment" {
            continue;
        }
        categories
            .entry(finding.category.as_str())
            .or_default()
            .push(finding);
    }

    let mut names: Vec<&str> = categories.keys().copied().collect();
    names.sort_unstable();

    let mut found: Vec<DreamInsight> = Vec::new();
    for category in names {
        let group = &categories[category];
        let sessions: HashSet<&str> = group
            .iter()
            .filter_map(|f| encounters_by_id.get(&f.encounter_id))
            .map(|e| e.session_id.as_str())
            .collect();
        let shelf_set: HashSet<&str> = group
            .iter()
            .filter_map(|f| encounters_by_id.get(&f.encounter_id))
            .flat_map(|e| e.shelves.iter().map(String::as_str))
            .collect();

        if sessions.len() < 2 && shelf_set.len() < 2 {
            continue;
        }

        let evidence_ids = sorted_unique(group.iter().map(|f| f.encounter_id.clone()));
        if evidence_ids.is_empty() {
            continue;
        }
        let spread = (sessions.len().max(shelf_set.len()) as f64 / 3.0).min(1.0);
        let shelves = sorted_unique(shelf_set.into_iter().map(String::from));
        let severity = group.iter().map(|f| f.severity).fold(0.0f64, f64::max);
        let confidence = (0.72 + 0.18 * spread).min(0.95).max(severity.min(0.95));

        found.push(DreamInsight {
            id: format!("swr-dom-{}-{}", category, short_id(&evidence_ids[0])),
            namespace: namespace.to_string(),
            kind: DreamInsightKind::CrossDomainInvariant,
            confidence,
            title: format!(
                "Recurring {category} across {} session(s)",
                sessions.len().max(1)
            ),
            summary: format!(
                "{category} recurs in {} sessions and {} shelf(es): {}",
                sessions.len(),
                shelves.len(),
                group.first().map(|f| f.summary.clone()).unwrap_or_default()
            ),
            date_anchor: None,
            evidence_ids,
            shelves,
            created_at: now.to_string(),
        });
    }

    found.sort_by(|x, y| {
        y.confidence
            .partial_cmp(&x.confidence)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.id.cmp(&y.id))
    });
    found
}

/// Calendar distance in days, or `None` when either timestamp is opaque.
fn days_between(a: &str, b: &str) -> Option<i64> {
    let left = parse_reference_date(a)?;
    let right = parse_reference_date(b)?;
    Some((right - left).num_days().abs())
}

fn is_rare_entity(entity: &str) -> bool {
    entity.chars().count() >= 3
        && !GENERIC_ENTITIES.contains(&entity)
        && !entity.chars().all(|c| c.is_ascii_digit())
}

/// Two distant, lexically distinct encounters that resurface the same rare entity
/// are a bridge: the brain is still working on that thread.
pub fn discover_cross_temporal_bridges(
    namespace: &str,
    encounters: &[SwrEncounter],
    now: &str,
) -> Vec<DreamInsight> {
    let candidates: Vec<&SwrEncounter> = encounters.iter().filter(|e| e.salience >= 0.50).collect();
    if candidates.len() < 2 {
        return Vec::new();
    }

    let mut document_frequency: HashMap<String, usize> = HashMap::new();
    for encounter in &candidates {
        let mut seen = HashSet::new();
        for entity in &encounter.entities {
            let norm = entity.to_lowercase();
            if is_rare_entity(&norm) && seen.insert(norm.clone()) {
                *document_frequency.entry(norm).or_insert(0) += 1;
            }
        }
    }

    let mut found: Vec<DreamInsight> = Vec::new();
    for (i, a) in candidates.iter().enumerate() {
        for b in candidates.iter().skip(i + 1) {
            if a.id == b.id {
                continue;
            }
            let same_session = a.session_id == b.session_id;
            let same_shelves = sorted_unique(a.shelves.iter().cloned())
                == sorted_unique(b.shelves.iter().cloned());
            let far_apart = days_between(&a.recorded_at, &b.recorded_at)
                .map(|days| days >= 7)
                .unwrap_or(false);
            if !far_apart && !(!same_session && !same_shelves) {
                continue;
            }

            let terms_a = extract_terms(&a.text);
            let terms_b = extract_terms(&b.text);
            if token_jaccard(&terms_a, &terms_b) >= 0.25 {
                continue;
            }

            let entities_a: HashSet<String> = a.entities.iter().map(|e| e.to_lowercase()).collect();
            let entities_b: HashSet<String> = b.entities.iter().map(|e| e.to_lowercase()).collect();
            let mut shared: Vec<String> = entities_a
                .intersection(&entities_b)
                .filter(|e| {
                    is_rare_entity(e.as_str())
                        && document_frequency
                            .get(e.as_str())
                            .map(|df| *df <= 8)
                            .unwrap_or(false)
                })
                .cloned()
                .collect();
            shared.sort();
            if shared.is_empty() {
                continue;
            }

            let mut evidence = vec![a.id.clone(), b.id.clone()];
            evidence.sort();
            let shelves = sorted_unique(a.shelves.iter().chain(b.shelves.iter()).cloned());
            let distance = days_between(&a.recorded_at, &b.recorded_at).unwrap_or(0);
            let salience = (a.salience + b.salience) / 2.0;
            let span = (1.0 - (distance as f64 / 90.0)).clamp(0.0, 1.0);
            let confidence = (0.55 + 0.25 * span + 0.15 * salience).min(0.93);

            found.push(DreamInsight {
                id: format!("swr-bridge-{}-{}", shared[0], short_id(&evidence[0])),
                namespace: namespace.to_string(),
                kind: DreamInsightKind::CrossTemporalBridge,
                confidence,
                title: format!("{} resurfaces after {distance} day(s)", shared[0]),
                summary: format!(
                    "\"{}\" and \"{}\" share `{}` across {} day(s)",
                    snippet(&a.text),
                    snippet(&b.text),
                    shared.join(", "),
                    distance
                ),
                date_anchor: None,
                evidence_ids: evidence,
                shelves,
                created_at: now.to_string(),
            });
        }
    }

    found.sort_by(|x, y| {
        y.confidence
            .partial_cmp(&x.confidence)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.id.cmp(&y.id))
    });
    found.dedup_by(|x, y| x.id == y.id);
    found.truncate(3);
    found
}
/// Prior Beta(alpha, beta) for a freshly admitted lesson.
///
/// Dream-corroborated lessons or lessons with repeated evidence start closer to
/// belief (2.5, 1.0, posterior 0.714); everything else starts as a hypothesis
/// (1.5, 1.0, posterior 0.600).
pub fn bayesian_initial_params(
    dream_verified: bool,
    dream_win_rate: f64,
    evidence_count: usize,
) -> (f64, f64, LessonStage) {
    if (dream_verified && dream_win_rate >= 0.65) || evidence_count >= 2 {
        (2.5, 1.0, LessonStage::Active)
    } else {
        (1.5, 1.0, LessonStage::Hypothesis)
    }
}

/// Trigger terms a lesson keys on: content words of length >= 3, minus stopwords.
fn salient_terms(text: &str) -> Vec<String> {
    extract_terms(text)
        .into_iter()
        .filter(|term| term.chars().count() >= 3)
        .collect()
}

fn has_term_collision(terms: &[String], text: &str) -> bool {
    let haystack: HashSet<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .map(|word| word.to_lowercase())
        .filter(|word| word.chars().count() >= 3)
        .collect();
    terms.iter().any(|term| haystack.contains(term.as_str()))
}

fn is_general_condition(condition: &str) -> bool {
    let normalized = normalize_for_dedup(condition);
    normalized.is_empty()
        || normalized.split(' ').any(|word| {
            matches!(
                word,
                "routine" | "technical" | "all" | "daily" | "always" | "generally"
            )
        })
}

/// Replay evidence against a lesson's Beta belief and advance its lifecycle.
///
/// Returns `true` when `alpha`, `beta`, or `stage` actually moved.
pub fn bayesian_update_lesson(
    lesson: &mut BayesianLessonState,
    exchanges: &[ExchangePair],
    findings: &[FrictionFinding],
) -> bool {
    let mut trigger_terms = salient_terms(&lesson.when_condition);
    trigger_terms.extend(salient_terms(&lesson.lesson_text));
    trigger_terms.sort();
    trigger_terms.dedup();

    let general = is_general_condition(&lesson.when_condition);
    let old_alpha = lesson.alpha;
    let old_beta = lesson.beta;
    let old_stage = lesson.stage;

    for exchange in exchanges {
        let user_hit = has_term_collision(&trigger_terms, &exchange.user_turn.text);
        let assistant_hit = exchange
            .assistant_turn
            .as_ref()
            .map(|turn| has_term_collision(&trigger_terms, &turn.text))
            .unwrap_or(false);
        let triggered = user_hit || assistant_hit || (general && exchange.assistant_turn.is_some());
        if !triggered {
            continue;
        }

        let mut referenced = vec![exchange.user_turn.id.clone()];
        if let Some(turn) = &exchange.assistant_turn {
            referenced.push(turn.id.clone());
        }
        if let Some(turn) = &exchange.followup_user_turn {
            referenced.push(turn.id.clone());
        }

        let friction_hit = findings
            .iter()
            .any(|finding| referenced.iter().any(|id| *id == finding.encounter_id));

        if friction_hit {
            lesson.beta += 1.25;
            lesson.contradictions += 1;
        } else {
            lesson.alpha += 1.0;
            lesson.validations += 1;
        }
    }

    let total = lesson.alpha + lesson.beta;
    lesson.posterior = if total > 0.0 {
        lesson.alpha / total
    } else {
        0.5
    };

    lesson.stage =
        if lesson.posterior < 0.45 || (lesson.contradictions >= 2 && lesson.posterior < 0.55) {
            LessonStage::Retired
        } else if lesson.posterior >= 0.80 && lesson.validations >= 3 {
            LessonStage::CoreHabit
        } else if lesson.posterior >= 0.62 {
            LessonStage::Active
        } else {
            LessonStage::Hypothesis
        };

    lesson.alpha != old_alpha || lesson.beta != old_beta || lesson.stage != old_stage
}

/// Append a section header + bullet lines, stopping at the character budget.
fn push_section(out: &mut String, title: &str, lines: Vec<String>, cap: usize) {
    if lines.is_empty() {
        return;
    }
    let mut block = String::new();
    block.push_str(title);
    block.push('\n');
    for line in &lines {
        block.push_str(line);
        block.push('\n');
    }
    if out.chars().count() + block.chars().count() <= cap {
        out.push_str(&block);
    }
}

fn bullet(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .filter(|line| !line.trim().is_empty())
        .map(|line| format!("- {line}"))
        .collect()
}

/// Assemble the briefing the user reads on waking. Output is deterministic, sectioned,
/// and hard-capped at `max_tokens * 4` characters.
pub fn compile_morning_briefing(
    namespace: &str,
    now: &str,
    upcoming_deadlines: Vec<String>,
    insights: &[DreamInsight],
    unfinished_threads: Vec<String>,
    active_habits: Vec<String>,
    max_tokens: usize,
) -> MorningBriefing {
    let cap = max_tokens.saturating_mul(4).max(1);

    let mut conflicts: Vec<DreamInsight> = insights
        .iter()
        .filter(|i| i.kind == DreamInsightKind::ScheduleConflict)
        .cloned()
        .collect();
    conflicts.sort_by(|x, y| {
        y.confidence
            .partial_cmp(&x.confidence)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.id.cmp(&y.id))
    });

    let mut seen_ids = HashSet::new();
    let mut cross_domain: Vec<DreamInsight> = Vec::new();
    for insight in insights {
        if insight.kind != DreamInsightKind::ScheduleConflict && seen_ids.insert(insight.id.clone())
        {
            cross_domain.push(insight.clone());
        }
    }
    cross_domain.sort_by(|x, y| {
        y.confidence
            .partial_cmp(&x.confidence)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.id.cmp(&y.id))
    });

    let header = format!("[MORNING BRIEFING | ns={namespace} | at={now}]");
    let mut rendered = header.clone();
    rendered.push('\n');

    if let Some(alert) = conflicts.first() {
        let remaining = cap.saturating_sub(rendered.chars().count());
        let line = format!("[!] {}", alert.summary);
        let clipped: String = line.chars().take(remaining.min(cap / 2)).collect();
        rendered.push_str(clipped.trim_end());
        rendered.push('\n');
    }

    push_section(
        &mut rendered,
        "SCHEDULE CONFLICTS",
        bullet(
            &conflicts
                .iter()
                .map(|i| format!("{} ({:.2})", i.title, i.confidence))
                .collect::<Vec<_>>(),
        ),
        cap,
    );
    push_section(
        &mut rendered,
        "UPCOMING DEADLINES",
        bullet(&upcoming_deadlines),
        cap,
    );
    push_section(
        &mut rendered,
        "CROSS-DOMAIN INSIGHTS",
        bullet(
            &cross_domain
                .iter()
                .map(|i| format!("{} ({:.2})", i.title, i.confidence))
                .collect::<Vec<_>>(),
        ),
        cap,
    );
    push_section(
        &mut rendered,
        "UNFINISHED THREADS",
        bullet(&unfinished_threads),
        cap,
    );
    push_section(&mut rendered, "ACTIVE HABITS", bullet(&active_habits), cap);

    if rendered.chars().count() > cap {
        let clipped: String = rendered.chars().take(cap).collect();
        rendered = match clipped.rfind('\n') {
            Some(idx) => clipped[..idx].to_string(),
            None => clipped,
        };
    }

    MorningBriefing {
        namespace: namespace.to_string(),
        generated_at: now.to_string(),
        upcoming_deadlines,
        discovered_conflicts: conflicts,
        cross_domain_insights: cross_domain,
        unfinished_threads,
        active_habits,
        rendered,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{MemoryKind, MemoryPerspective, MemoryTier};
    use crate::sleep_eval::SleepEncounter;

    fn enc(
        id: &str,
        session: &str,
        text: &str,
        recorded_at: &str,
        shelves: &[&str],
        entities: &[&str],
        salience: f64,
    ) -> SwrEncounter {
        SwrEncounter {
            seq: 1,
            id: id.to_string(),
            session_id: session.to_string(),
            text: text.to_string(),
            recorded_at: recorded_at.to_string(),
            shelves: shelves.iter().map(|s| s.to_string()).collect(),
            entities: entities.iter().map(|s| s.to_string()).collect(),
            kind_str: "fact".to_string(),
            salience,
        }
    }

    fn sleep_enc(id: &str, text: &str) -> SleepEncounter {
        SleepEncounter {
            seq: 1,
            id: id.to_string(),
            session_id: "s1".to_string(),
            role: "user".to_string(),
            speaker: "user".to_string(),
            perspective: MemoryPerspective::User,
            text: text.to_string(),
            recorded_at: "2026-05-12T09:00:00Z".to_string(),
            tier: MemoryTier::Standard,
            kind: MemoryKind::Fact,
            salience: 0.7,
        }
    }

    fn exchange(user: &str, reply: Option<&str>, ids: (&str, Option<&str>)) -> ExchangePair {
        ExchangePair {
            session_id: "s1".to_string(),
            user_turn: sleep_enc(ids.0, user),
            assistant_turn: reply.map(|text| sleep_enc(ids.1.unwrap_or("a"), text)),
            followup_user_turn: None,
        }
    }

    fn finding(encounter_id: &str, category: &str, severity: f64) -> FrictionFinding {
        FrictionFinding {
            encounter_id: encounter_id.to_string(),
            category: category.to_string(),
            severity,
            summary: format!("{category} noted"),
            suggested_trait_deltas: Vec::new(),
            suggested_lesson: None,
        }
    }

    fn lesson(condition: &str, text: &str, alpha: f64, beta: f64) -> BayesianLessonState {
        BayesianLessonState {
            id: "lesson-1".to_string(),
            when_condition: condition.to_string(),
            lesson_text: text.to_string(),
            alpha,
            beta,
            posterior: alpha / (alpha + beta),
            stage: LessonStage::default(),
            validations: 0,
            contradictions: 0,
        }
    }

    #[test]
    fn extracts_iso_dates() {
        let dates = extract_calendar_dates("Kyoto flight on 2026-05-12", "2026-05-01T00:00:00Z");
        assert!(dates.contains(&"2026-05-12".to_string()));
    }

    #[test]
    fn extracts_english_month_day_year() {
        let dates = extract_calendar_dates("Dentist on May 12, 2026", "2026-01-01T00:00:00Z");
        assert_eq!(dates, vec!["2026-05-12".to_string()]);
    }

    #[test]
    fn extracts_day_month_year_form() {
        let dates = extract_calendar_dates("Wedding on 12 May 2026", "2026-01-01T00:00:00Z");
        assert_eq!(dates, vec!["2026-05-12".to_string()]);
    }

    #[test]
    fn borrows_reference_year_when_omitted() {
        let dates = extract_calendar_dates("Lunch on May 12", "2026-05-01T12:00:00Z");
        assert_eq!(dates, vec!["2026-05-12".to_string()]);
    }

    #[test]
    fn rejects_bare_month_anchors() {
        let dates = extract_calendar_dates("sometime in 2026-05", "2026-01-01T00:00:00Z");
        assert!(
            dates.is_empty(),
            "month anchors must not survive: {dates:?}"
        );
    }

    #[test]
    fn discovers_conflict_across_vaults() {
        let encounters = vec![
            enc(
                "enc-trip-1",
                "session-trips",
                "Kyoto flight on 2026-05-12",
                "2026-05-01T09:00:00Z",
                &["plans/trips"],
                &["kyoto"],
                0.7,
            ),
            enc(
                "enc-task-1",
                "session-tasks",
                "Dentist appointment on May 12, 2026",
                "2026-05-02T09:00:00Z",
                &["plans/tasks"],
                &["dentist"],
                0.6,
            ),
        ];
        let found = discover_schedule_conflicts("primary", &encounters, "2026-05-12T07:00:00Z");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, DreamInsightKind::ScheduleConflict);
        assert_eq!(found[0].date_anchor.as_deref(), Some("2026-05-12"));
        assert!(found[0].id.starts_with("swr-conf-2026-05-12-"));
        assert_eq!(found[0].confidence, 0.92);
        assert_eq!(found[0].evidence_ids.len(), 2);
    }

    #[test]
    fn distinct_days_are_not_conflicts() {
        let encounters = vec![
            enc(
                "a1",
                "s-a",
                "Lunch with Ada on May 12",
                "2026-05-01T09:00:00Z",
                &["plans/tasks"],
                &["ada"],
                0.6,
            ),
            enc(
                "b1",
                "s-b",
                "Lunch with Grace on May 19",
                "2026-05-02T09:00:00Z",
                &["plans/trips"],
                &["grace"],
                0.6,
            ),
        ];
        assert!(discover_schedule_conflicts("ns", &encounters, "2026-05-12T00:00:00Z").is_empty());
    }

    #[test]
    fn near_duplicate_wording_is_not_a_conflict() {
        let encounters = vec![
            enc(
                "a2",
                "s-a",
                "Dinner reservation on 2026-06-01 at the Sushi place",
                "2026-05-01T09:00:00Z",
                &["plans/tasks"],
                &["sushi"],
                0.6,
            ),
            enc(
                "b2",
                "s-b",
                "Dinner reservation on 2026-06-01 at Sushi place",
                "2026-05-02T09:00:00Z",
                &["plans/trips"],
                &["sushi"],
                0.6,
            ),
        ];
        assert!(discover_schedule_conflicts("ns", &encounters, "2026-05-12T00:00:00Z").is_empty());
    }

    #[test]
    fn cancelled_commitments_are_rejected() {
        let encounters = vec![
            enc(
                "a3",
                "s-a",
                "I cancelled the dentist appointment on 2026-05-12",
                "2026-05-01T09:00:00Z",
                &["plans/tasks"],
                &["dentist"],
                0.6,
            ),
            enc(
                "b3",
                "s-b",
                "Kyoto flight on 2026-05-12",
                "2026-05-02T09:00:00Z",
                &["plans/trips"],
                &["kyoto"],
                0.6,
            ),
        ];
        assert!(discover_schedule_conflicts("ns", &encounters, "2026-05-12T00:00:00Z").is_empty());
    }

    #[test]
    fn past_anecdotes_are_rejected() {
        let encounters = vec![
            enc(
                "a4",
                "s-a",
                "Remember when we booked the Kyoto trip on 2026-05-12",
                "2026-05-01T09:00:00Z",
                &["plans/tasks"],
                &["kyoto"],
                0.6,
            ),
            enc(
                "b4",
                "s-b",
                "Dentist appointment on 2026-05-12",
                "2026-05-02T09:00:00Z",
                &["plans/trips"],
                &["dentist"],
                0.6,
            ),
        ];
        assert!(discover_schedule_conflicts("ns", &encounters, "2026-05-12T00:00:00Z").is_empty());
    }

    #[test]
    fn non_schedule_text_is_ignored() {
        let encounters = vec![
            enc(
                "a5",
                "s-a",
                "The weather was lovely on 2026-05-12",
                "2026-05-01T09:00:00Z",
                &["plans/tasks"],
                &[],
                0.6,
            ),
            enc(
                "b5",
                "s-b",
                "I fixed the shelf on 2026-05-12",
                "2026-05-02T09:00:00Z",
                &["plans/trips"],
                &[],
                0.6,
            ),
        ];
        assert!(discover_schedule_conflicts("ns", &encounters, "2026-05-12T00:00:00Z").is_empty());
    }

    #[test]
    fn same_session_same_shelf_is_not_cross_vault() {
        let encounters = vec![
            enc(
                "a6",
                "s-shared",
                "Kyoto flight on 2026-05-12",
                "2026-05-01T09:00:00Z",
                &["plans/tasks"],
                &["kyoto"],
                0.6,
            ),
            enc(
                "b6",
                "s-shared",
                "Dentist appointment on 2026-05-12",
                "2026-05-02T09:00:00Z",
                &["plans/tasks"],
                &["dentist"],
                0.6,
            ),
        ];
        assert!(discover_schedule_conflicts("ns", &encounters, "2026-05-12T00:00:00Z").is_empty());
    }

    #[test]
    fn same_shelf_different_session_lowers_confidence() {
        let encounters = vec![
            enc(
                "a7",
                "s-a",
                "Kyoto flight on 2026-05-12",
                "2026-05-01T09:00:00Z",
                &["plans/tasks"],
                &["kyoto"],
                0.6,
            ),
            enc(
                "b7",
                "s-b",
                "Dentist appointment on 2026-05-12",
                "2026-05-02T09:00:00Z",
                &["plans/tasks"],
                &["dentist"],
                0.6,
            ),
        ];
        let found = discover_schedule_conflicts("ns", &encounters, "2026-05-12T00:00:00Z");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].confidence, 0.86);
    }

    #[test]
    fn conflicts_are_capped_and_ids_stable() {
        let activities = [
            "Kyoto flight",
            "Dentist appointment",
            "Quarterly budget review",
            "Wedding rehearsal",
            "Marathon registration",
            "Interview at the lab",
            "Theatre reservation",
            "Passport renewal",
            "Board presentation",
            "Conference keynote",
        ];
        let mut encounters = Vec::new();
        for (i, activity) in activities.iter().enumerate() {
            encounters.push(enc(
                &format!("cap-a{i}"),
                &format!("s-a{i}"),
                &format!("{activity} on 2026-07-04"),
                "2026-06-01T09:00:00Z",
                &["plans/tasks"],
                &[],
                0.6,
            ));
        }
        let found = discover_schedule_conflicts("ns", &encounters, "2026-06-02T00:00:00Z");
        assert!(!found.is_empty() && found.len() <= 8);
        let again = discover_schedule_conflicts("ns", &encounters, "2026-06-02T00:00:00Z");
        assert_eq!(
            found.iter().map(|i| i.id.clone()).collect::<Vec<_>>(),
            again.iter().map(|i| i.id.clone()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn invariant_recurs_across_sessions() {
        let encounters = vec![
            enc("e1", "s1", "x", "2026-05-01T00:00:00Z", &["a"], &[], 0.5),
            enc("e2", "s2", "y", "2026-05-02T00:00:00Z", &["a"], &[], 0.5),
            enc("e3", "s3", "z", "2026-05-03T00:00:00Z", &["a"], &[], 0.5),
        ];
        let by_id: HashMap<String, SwrEncounter> = encounters
            .iter()
            .map(|e| (e.id.clone(), e.clone()))
            .collect();
        let findings = vec![
            finding("e1", "verbosity_mismatch", 0.6),
            finding("e2", "verbosity_mismatch", 0.7),
            finding("e3", "verbosity_mismatch", 0.7),
        ];
        let found =
            discover_cross_domain_invariants("ns", &findings, &by_id, "2026-05-04T00:00:00Z");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, DreamInsightKind::CrossDomainInvariant);
        assert_eq!(found[0].evidence_ids.len(), 3);
        assert!(found[0].id.starts_with("swr-dom-verbosity_mismatch-"));
    }

    #[test]
    fn invariant_recurs_across_shelves_in_one_session() {
        let encounters = vec![
            enc("e1", "s1", "x", "2026-05-01T00:00:00Z", &["tech"], &[], 0.5),
            enc("e2", "s1", "y", "2026-05-02T00:00:00Z", &["home"], &[], 0.5),
        ];
        let by_id: HashMap<String, SwrEncounter> = encounters
            .iter()
            .map(|e| (e.id.clone(), e.clone()))
            .collect();
        let findings = vec![
            finding("e1", "verbosity_mismatch", 0.6),
            finding("e2", "verbosity_mismatch", 0.6),
        ];
        let found =
            discover_cross_domain_invariants("ns", &findings, &by_id, "2026-05-04T00:00:00Z");
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].shelves,
            vec!["home".to_string(), "tech".to_string()]
        );
    }

    #[test]
    fn praise_alignment_is_never_an_invariant() {
        let encounters = vec![
            enc("e1", "s1", "x", "2026-05-01T00:00:00Z", &["a"], &[], 0.5),
            enc("e2", "s2", "y", "2026-05-02T00:00:00Z", &["b"], &[], 0.5),
        ];
        let by_id: HashMap<String, SwrEncounter> = encounters
            .iter()
            .map(|e| (e.id.clone(), e.clone()))
            .collect();
        let findings = vec![
            finding("e1", "praise_alignment", 0.9),
            finding("e2", "praise_alignment", 0.9),
        ];
        assert!(discover_cross_domain_invariants("ns", &findings, &by_id, "now").is_empty());
    }

    #[test]
    fn single_incident_is_not_an_invariant() {
        let encounters = vec![enc(
            "e1",
            "s1",
            "x",
            "2026-05-01T00:00:00Z",
            &["a"],
            &[],
            0.5,
        )];
        let by_id: HashMap<String, SwrEncounter> = encounters
            .iter()
            .map(|e| (e.id.clone(), e.clone()))
            .collect();
        let findings = vec![finding("e1", "verbosity_mismatch", 0.6)];
        assert!(discover_cross_domain_invariants("ns", &findings, &by_id, "now").is_empty());
    }

    #[test]
    fn bridge_surfaces_rare_entity_across_weeks() {
        let encounters = vec![
            enc(
                "b1",
                "s1",
                "we planned the Kyoto itinerary in detail",
                "2026-01-05T09:00:00Z",
                &["plans/trips"],
                &["kyoto"],
                0.9,
            ),
            enc(
                "b2",
                "s2",
                "another long discussion about negotiations",
                "2026-03-02T09:00:00Z",
                &["work/notes"],
                &["kyoto"],
                0.9,
            ),
        ];
        let found = discover_cross_temporal_bridges("ns", &encounters, "2026-03-03T00:00:00Z");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].kind, DreamInsightKind::CrossTemporalBridge);
        assert!(found[0].title.contains("kyoto"));
    }

    #[test]
    fn bridge_rejects_lexically_similar_encounters() {
        let text = "we planned the Kyoto itinerary in detail";
        let encounters = vec![
            enc(
                "b3",
                "s1",
                text,
                "2026-01-05T09:00:00Z",
                &["plans/trips"],
                &["kyoto"],
                0.9,
            ),
            enc(
                "b4",
                "s2",
                text,
                "2026-03-02T09:00:00Z",
                &["work/notes"],
                &["kyoto"],
                0.9,
            ),
        ];
        assert!(discover_cross_temporal_bridges("ns", &encounters, "now").is_empty());
    }

    #[test]
    fn bridge_rejects_close_dates_on_same_shelf() {
        let encounters = vec![
            enc(
                "b5",
                "s1",
                "planned the Kyoto itinerary",
                "2026-01-05T09:00:00Z",
                &["plans/trips"],
                &["kyoto"],
                0.9,
            ),
            enc(
                "b6",
                "s1",
                "negotiations about dinner reservations",
                "2026-01-08T09:00:00Z",
                &["plans/trips"],
                &["kyoto"],
                0.9,
            ),
        ];
        assert!(discover_cross_temporal_bridges("ns", &encounters, "now").is_empty());
    }

    #[test]
    fn bridge_ignores_generic_weekday_entities() {
        let encounters = vec![
            enc(
                "b7",
                "s1",
                "planned the itinerary",
                "2026-01-05T09:00:00Z",
                &["plans/trips"],
                &["friday"],
                0.9,
            ),
            enc(
                "b8",
                "s2",
                "negotiations about dinner",
                "2026-03-02T09:00:00Z",
                &["work/notes"],
                &["friday"],
                0.9,
            ),
        ];
        assert!(discover_cross_temporal_bridges("ns", &encounters, "now").is_empty());
    }

    #[test]
    fn initial_params_follow_evidence() {
        assert_eq!(
            bayesian_initial_params(false, 0.0, 0),
            (1.5, 1.0, LessonStage::Hypothesis)
        );
        assert_eq!(
            bayesian_initial_params(true, 0.70, 0),
            (2.5, 1.0, LessonStage::Active)
        );
        assert_eq!(
            bayesian_initial_params(false, 0.0, 2),
            (2.5, 1.0, LessonStage::Active)
        );
        let (alpha, beta, _) = bayesian_initial_params(false, 0.0, 0);
        assert!((alpha / (alpha + beta) - 0.6).abs() < 1e-9);
    }

    #[test]
    fn lifecycle_climbs_to_core_habit() {
        let mut state = lesson(
            "when booking travel",
            "confirm the travel dates twice",
            1.5,
            1.0,
        );
        state.stage = LessonStage::Hypothesis;
        let clean = vec![exchange(
            "I am booking travel now",
            Some("noted"),
            ("u1", Some("a1")),
        )];

        assert!(bayesian_update_lesson(&mut state, &clean, &[]));
        assert_eq!(state.stage, LessonStage::Active);
        assert_eq!(state.validations, 1);

        bayesian_update_lesson(&mut state, &clean, &[]);
        bayesian_update_lesson(&mut state, &clean, &[]);
        assert_eq!(state.stage, LessonStage::CoreHabit);
        assert_eq!(state.validations, 3);
    }

    #[test]
    fn lifecycle_retires_on_repeated_contradiction() {
        let mut state = lesson("when booking travel", "confirm the travel dates", 2.5, 1.0);
        state.stage = LessonStage::Active;
        let clean = vec![exchange(
            "I am booking travel now",
            Some("noted"),
            ("u2", Some("a2")),
        )];
        let friction = vec![finding("u2", "verbosity_mismatch", 0.8)];

        for _ in 0..3 {
            bayesian_update_lesson(&mut state, &clean, &friction);
        }
        assert_eq!(state.contradictions, 3);
        assert_eq!(state.stage, LessonStage::Retired);
    }

    #[test]
    fn update_without_trigger_leaves_state_untouched() {
        let mut state = lesson("when booking travel", "confirm the travel dates", 2.5, 1.0);
        state.stage = LessonStage::Active;
        let unrelated = vec![exchange("let us discuss the garden", None, ("u3", None))];
        assert!(!bayesian_update_lesson(&mut state, &unrelated, &[]));
        assert_eq!(state.alpha, 2.5);
        assert_eq!(state.stage, LessonStage::Active);
    }

    #[test]
    fn general_condition_triggers_on_any_reply() {
        let mut state = lesson("routine", "keep replies short", 1.5, 1.0);
        state.stage = LessonStage::Hypothesis;
        let general = vec![exchange(
            "how are you",
            Some("fine thanks"),
            ("u4", Some("a4")),
        )];
        assert!(bayesian_update_lesson(&mut state, &general, &[]));
        assert_eq!(state.validations, 1);
        assert!((state.posterior - 2.5 / 3.5).abs() < 1e-9);
    }

    #[test]
    fn briefing_renders_every_section() {
        let conflicts = discover_schedule_conflicts(
            "ns",
            &[
                enc(
                    "a9",
                    "s-a",
                    "Kyoto flight on 2026-05-12",
                    "2026-05-01T09:00:00Z",
                    &["plans/trips"],
                    &["kyoto"],
                    0.6,
                ),
                enc(
                    "b9",
                    "s-b",
                    "Dentist appointment on 2026-05-12",
                    "2026-05-02T09:00:00Z",
                    &["plans/tasks"],
                    &["dentist"],
                    0.6,
                ),
            ],
            "2026-05-12T07:00:00Z",
        );
        let briefing = compile_morning_briefing(
            "primary",
            "2026-05-12T07:00:00Z",
            vec!["May 14 deadline".to_string()],
            &conflicts,
            vec!["finish the tax form".to_string()],
            vec!["morning walk".to_string()],
            500,
        );
        assert!(briefing
            .rendered
            .starts_with("[MORNING BRIEFING | ns=primary"));
        for section in [
            "SCHEDULE CONFLICTS",
            "UPCOMING DEADLINES",
            "UNFINISHED THREADS",
            "ACTIVE HABITS",
        ] {
            assert!(briefing.rendered.contains(section), "missing {section}");
        }
        assert_eq!(briefing.discovered_conflicts.len(), 1);
        assert_eq!(briefing.upcoming_deadlines.len(), 1);
    }

    #[test]
    fn briefing_respects_token_budget() {
        let conflicts = discover_schedule_conflicts(
            "ns",
            &[
                enc(
                    "a10",
                    "s-a",
                    "Kyoto flight on 2026-05-12",
                    "2026-05-01T09:00:00Z",
                    &["plans/trips"],
                    &["kyoto"],
                    0.6,
                ),
                enc(
                    "b10",
                    "s-b",
                    "Dentist appointment on 2026-05-12",
                    "2026-05-02T09:00:00Z",
                    &["plans/tasks"],
                    &["dentist"],
                    0.6,
                ),
            ],
            "2026-05-12T07:00:00Z",
        );
        let deadlines = (0..20).map(|i| format!("deadline number {i}")).collect();
        let briefing = compile_morning_briefing(
            "primary",
            "2026-05-12T07:00:00Z",
            deadlines,
            &conflicts,
            Vec::new(),
            Vec::new(),
            40,
        );
        assert!(briefing.rendered.chars().count() <= 160);
        assert!(briefing.rendered.starts_with("[MORNING BRIEFING"));
    }

    #[test]
    fn enums_round_trip_through_strings_and_serde() {
        for kind in [
            DreamInsightKind::ScheduleConflict,
            DreamInsightKind::CrossDomainInvariant,
            DreamInsightKind::CrossTemporalBridge,
        ] {
            assert_eq!(DreamInsightKind::from_str(kind.as_str()), kind);
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(
                serde_json::from_str::<DreamInsightKind>(&json).unwrap(),
                kind
            );
        }
        for stage in [
            LessonStage::Hypothesis,
            LessonStage::Active,
            LessonStage::CoreHabit,
            LessonStage::Retired,
        ] {
            assert_eq!(LessonStage::from_str(stage.as_str()), stage);
            let json = serde_json::to_string(&stage).unwrap();
            assert_eq!(serde_json::from_str::<LessonStage>(&json).unwrap(), stage);
        }
        assert_eq!(LessonStage::default(), LessonStage::Active);
    }

    #[test]
    fn homeostasis_defaults_to_zero() {
        let report = HomeostasisReport::default();
        assert_eq!(report.edges_downscaled + report.edges_pruned, 0);
        assert_eq!(report.passing_decayed + report.core_protected, 0);
    }
}
