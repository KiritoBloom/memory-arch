use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::index::extract_terms;

const SECONDS_PER_DAY: i64 = 86_400;

const MEAL_SOCIAL_TERMS: &[&str] = &[
    "dinner",
    "restaurant",
    "menu",
    "food",
    "eat",
    "chef",
    "lunch",
    "reservation",
    "catering",
    "sushi",
    "bakery",
    "order",
];

const CODING_RULE_TERMS: &[&str] = &["sql", "query", "database", "orm", "postgres", "code"];

const CODING_DETECTION_TOKENS: &[&str] = &[
    "orm",
    "sql",
    "postgres",
    "postgresql",
    "sqlite",
    "mysql",
    "database",
    "query",
    "queries",
    "code",
    "codebase",
    "typescript",
    "rust",
    "python",
    "javascript",
    "schema",
    "migration",
    "lint",
];

const PASSPORT_TRAVEL_TERMS: &[&str] = &[
    "passport",
    "travel",
    "trip",
    "flight",
    "airport",
    "visa",
    "international",
];

const SAFETY_ALLERGY_PHRASES: &[&str] = &[
    "allergic to",
    "allergy to",
    "severe allergy",
    "can't eat",
    "never use",
    "strictly avoid",
];

const REMINDER_PHRASES: &[&str] = &[
    "remind me to",
    "need to renew",
    "don't forget to",
    "have to renew",
    "expires next",
    "deadline",
];

const RENEWAL_DEADLINE_PHRASES: &[&str] = &[
    "need to renew",
    "have to renew",
    "expires next",
    "deadline",
];

const CONDITIONAL_PHRASES: &[&str] = &[
    "whenever i ",
    "when i mention ",
    "before booking ",
    "if i ask about ",
    "next time i ",
];

/// Lifecycle state of a prospective memory intention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentionStatus {
    Active,
    Fulfilled,
    Dismissed,
    Expired,
}

impl IntentionStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Fulfilled => "fulfilled",
            Self::Dismissed => "dismissed",
            Self::Expired => "expired",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "fulfilled" => Self::Fulfilled,
            "dismissed" => Self::Dismissed,
            "expired" => Self::Expired,
            _ => Self::Active,
        }
    }
}

/// Urgency tier governing both alert ranking and personality proactivity gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentionUrgency {
    Low = 0,
    Normal = 1,
    High = 2,
    Safety = 3,
}

impl IntentionUrgency {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Normal => "normal",
            Self::High => "high",
            Self::Safety => "safety",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "low" => Self::Low,
            "high" => Self::High,
            "safety" => Self::Safety,
            _ => Self::Normal,
        }
    }

    fn passes_proactivity_gate(self, proactivity_level: f64) -> bool {
        match self {
            Self::Safety => true,
            Self::High => proactivity_level >= 0.25,
            Self::Normal => proactivity_level >= 0.45,
            Self::Low => proactivity_level >= 0.75,
        }
    }
}

/// Stored prospective / anticipatory memory item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProspectiveIntention {
    pub id: String,
    pub namespace: String,
    pub source_encounter_id: Option<String>,
    pub title: String,
    /// Lowercased normalized cue terms; empty means time-due / always check if due.
    pub trigger_terms: Vec<String>,
    /// Optional ISO-8601 deadline.
    pub due_at: Option<String>,
    pub due_epoch: Option<i64>,
    pub urgency: IntentionUrgency,
    pub status: IntentionStatus,
    pub created_at: String,
    pub trigger_count: u64,
}

/// Build a fresh active intention with a new UUID, computing `due_epoch` from `due_at`.
#[allow(clippy::too_many_arguments)]
pub fn new_intention(
    title: &str,
    trigger_terms: Vec<String>,
    urgency: IntentionUrgency,
    due_at: Option<String>,
    namespace: &str,
    source_encounter_id: Option<String>,
) -> ProspectiveIntention {
    let due_epoch = due_at
        .as_deref()
        .and_then(|iso| DateTime::parse_from_rfc3339(iso.trim()).ok())
        .map(|dt| dt.timestamp());
    ProspectiveIntention {
        id: Uuid::new_v4().to_string(),
        namespace: namespace.to_string(),
        source_encounter_id,
        title: title.to_string(),
        trigger_terms,
        due_at,
        due_epoch,
        urgency,
        status: IntentionStatus::Active,
        created_at: Utc::now().to_rfc3339(),
        trigger_count: 0,
    }
}

/// Surfaced proactive alert returned by [`ProspectiveIndex::evaluate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProactiveAlert {
    pub intention_id: String,
    pub title: String,
    pub reason: String,
    pub urgency: IntentionUrgency,
    pub score: f64,
    pub source_encounter_id: Option<String>,
}

fn deterministic_intention_id(
    namespace: &str,
    source_id: &str,
    category: &str,
    title: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(namespace.as_bytes());
    hasher.update(b"\0");
    hasher.update(source_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(category.as_bytes());
    hasher.update(b"\0");
    hasher.update(title.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Uuid::from_bytes(bytes).to_string()
}

fn normalize_title(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= 160 {
        collapsed
    } else {
        let truncated: String = collapsed.chars().take(157).collect();
        format!("{}...", truncated)
    }
}

const SAFETY_INTENSIFIERS: &[&str] = &[
    "severe",
    "severely",
    "serious",
    "seriously",
    "really",
    "badly",
    "deathly",
];

/// Narrow a safety/allergy turn down to the durable constraint clause.
///
/// A turn such as "I'm strictly vegetarian and severely allergic to shellfish" carries one
/// long-lived constraint next to one revisable fact. Alerts quote the title, so quoting the
/// whole turn would keep re-asserting a clause that compound superseding may have retired
/// (e.g. after "I started eating fish again, so I'm pescatarian now"). Keeping only the
/// constraint clause means an exchange of diet can never resurrect stale phrasing.
fn safety_constraint_title(trimmed: &str, lower: &str) -> String {
    let phrase = match SAFETY_ALLERGY_PHRASES
        .iter()
        .filter_map(|p| lower.find(p).map(|idx| (*p, idx)))
        .min_by_key(|(_, idx)| *idx)
    {
        Some(found) => found,
        None => return normalize_title(trimmed),
    };

    // Keep an intensifier that modifies the constraint ("severely allergic", "severe allergy").
    let mut start = phrase.1;
    let head_len = lower[..start].trim_end().len();
    if let Some(last_token) = lower[..head_len].rsplit(char::is_whitespace).next() {
        if SAFETY_INTENSIFIERS.contains(&last_token) {
            start = head_len - last_token.len();
        }
    }

    let tail = &trimmed[start..];
    let end = tail
        .find([',', ';', '.', '!', '?', '\n'])
        .unwrap_or(tail.len());
    let clause = normalize_title(tail[..end].trim());

    if clause.is_empty() {
        normalize_title(trimmed)
    } else {
        clause
    }
}

fn push_unique_term(out: &mut Vec<String>, seen: &mut HashSet<String>, raw: &str) {
    let norm = raw.trim().to_lowercase();
    if norm.len() >= 2 && seen.insert(norm.clone()) {
        out.push(norm);
    }
}

fn is_fast_stop_word(term: &str) -> bool {
    matches!(
        term,
        "a" | "an"
            | "the"
            | "and"
            | "or"
            | "but"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "of"
            | "with"
            | "by"
            | "from"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "will"
            | "would"
            | "could"
            | "should"
            | "may"
            | "might"
            | "can"
            | "me"
            | "my"
            | "we"
            | "our"
            | "you"
            | "your"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "this"
            | "that"
            | "these"
            | "those"
            | "what"
            | "which"
            | "who"
            | "where"
            | "when"
            | "why"
            | "how"
            | "about"
            | "into"
            | "before"
            | "after"
            | "then"
            | "all"
            | "any"
            | "some"
            | "just"
            | "now"
            | "need"
            | "remind"
            | "don't"
            | "dont"
            | "forget"
            | "please"
            | "whenever"
            | "mention"
            | "ask"
            | "next"
            | "time"
    )
}

/// Fast term extractor for ingest-time trigger extraction (avoids allocating a full STOP_WORDS HashSet).
fn extract_salient_terms_fast(lower: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in lower.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '@') {
        let term = raw.trim_matches(|c: char| !c.is_alphanumeric());
        if term.len() < 2 || is_fast_stop_word(term) {
            continue;
        }
        if seen.insert(term.to_string()) {
            out.push(term.to_string());
        }
        // Add simple singular form for common plurals (e.g. "nuts" -> "nut", "peanuts" -> "peanut")
        if term.len() > 3 && term.ends_with('s') && !term.ends_with("ss") {
            let singular = &term[..term.len() - 1];
            if !is_fast_stop_word(singular) && seen.insert(singular.to_string()) {
                out.push(singular.to_string());
            }
        }
    }
    out
}

fn contains_coding_domain(lower: &str) -> bool {
    lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .any(|tok| CODING_DETECTION_TOKENS.contains(&tok))
}

fn extract_condition_clause(lower: &str) -> Option<&str> {
    for &phrase in CONDITIONAL_PHRASES {
        if let Some(idx) = lower.find(phrase) {
            // Keep "booking ..." when matched via "before booking "
            let tail = if phrase == "before booking " {
                &lower[idx + "before ".len()..]
            } else {
                &lower[idx + phrase.len()..]
            };
            let end = tail
                .find([',', ';', '.', '!', '?', '\n'])
                .unwrap_or(tail.len());
            let mut clause = tail[..end].trim();
            for sep in [" remind ", " tell ", " warn ", " please ", " make sure "] {
                if let Some(s_idx) = clause.find(sep) {
                    clause = clause[..s_idx].trim();
                }
            }
            if !clause.is_empty() {
                return Some(clause);
            }
        }
    }
    None
}

/// Zero-cost deterministic extraction of prospective intentions at ingest time (`< 15 µs`, no LLM call).
pub fn extract_auto_intentions(
    text: &str,
    namespace: &str,
    source_id: &str,
    now_iso: &str,
) -> Vec<ProspectiveIntention> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let lower = trimmed.to_lowercase();
    let has_safety_phrase = SAFETY_ALLERGY_PHRASES.iter().any(|p| lower.contains(p));
    let has_coding_always =
        (lower.contains("always format") || lower.contains("always use")) && contains_coding_domain(&lower);
    let has_reminder_phrase = REMINDER_PHRASES.iter().any(|p| lower.contains(p));
    let condition_clause = extract_condition_clause(&lower);

    if !has_safety_phrase
        && !has_coding_always
        && !has_reminder_phrase
        && condition_clause.is_none()
    {
        return Vec::new();
    }

    let title = if has_safety_phrase && !has_coding_always {
        safety_constraint_title(trimmed, &lower)
    } else {
        normalize_title(trimmed)
    };
    let source_opt = if source_id.is_empty() {
        None
    } else {
        Some(source_id.to_string())
    };
    let mut out = Vec::new();

    // 1. Safety / Allergy Constraints vs Coding Rules
    if has_safety_phrase || has_coding_always {
        let is_coding_rule = has_coding_always
            || lower.contains("never use orm")
            || ((lower.contains("never use") || lower.contains("strictly avoid"))
                && contains_coding_domain(&lower));

        let mut seen = HashSet::new();
        let mut trigger_terms = Vec::new();
        if is_coding_rule {
            for &t in CODING_RULE_TERMS {
                push_unique_term(&mut trigger_terms, &mut seen, t);
            }
            for t in extract_salient_terms_fast(&lower) {
                push_unique_term(&mut trigger_terms, &mut seen, &t);
            }
            out.push(ProspectiveIntention {
                id: deterministic_intention_id(namespace, source_id, "coding_rule", &title),
                namespace: namespace.to_string(),
                source_encounter_id: source_opt.clone(),
                title: title.clone(),
                trigger_terms,
                due_at: None,
                due_epoch: None,
                urgency: IntentionUrgency::High,
                status: IntentionStatus::Active,
                created_at: now_iso.to_string(),
                trigger_count: 0,
            });
        } else {
            for &t in MEAL_SOCIAL_TERMS {
                push_unique_term(&mut trigger_terms, &mut seen, t);
            }
            for t in extract_salient_terms_fast(&lower) {
                push_unique_term(&mut trigger_terms, &mut seen, &t);
            }
            out.push(ProspectiveIntention {
                id: deterministic_intention_id(namespace, source_id, "safety", &title),
                namespace: namespace.to_string(),
                source_encounter_id: source_opt.clone(),
                title: title.clone(),
                trigger_terms,
                due_at: None,
                due_epoch: None,
                urgency: IntentionUrgency::Safety,
                status: IntentionStatus::Active,
                created_at: now_iso.to_string(),
                trigger_count: 0,
            });
        }
    }

    // 2. Explicit Future Reminders & Renewals
    let has_renewal_or_deadline = RENEWAL_DEADLINE_PHRASES.iter().any(|p| lower.contains(p));
    if has_reminder_phrase && (condition_clause.is_none() || has_renewal_or_deadline) {
        let mut seen = HashSet::new();
        let mut trigger_terms = Vec::new();
        if lower.contains("passport") || lower.contains("visa") {
            for &t in PASSPORT_TRAVEL_TERMS {
                push_unique_term(&mut trigger_terms, &mut seen, t);
            }
        }
        for t in extract_salient_terms_fast(&lower) {
            push_unique_term(&mut trigger_terms, &mut seen, &t);
        }
        out.push(ProspectiveIntention {
            id: deterministic_intention_id(namespace, source_id, "reminder", &title),
            namespace: namespace.to_string(),
            source_encounter_id: source_opt.clone(),
            title: title.clone(),
            trigger_terms,
            due_at: None,
            due_epoch: None,
            urgency: IntentionUrgency::High,
            status: IntentionStatus::Active,
            created_at: now_iso.to_string(),
            trigger_count: 0,
        });
    }

    // 3. Conditional Prospective Triggers
    if let Some(clause) = condition_clause {
        let mut seen = HashSet::new();
        let mut trigger_terms = Vec::new();
        for t in extract_salient_terms_fast(clause) {
            push_unique_term(&mut trigger_terms, &mut seen, &t);
        }
        if trigger_terms.is_empty() {
            for t in extract_salient_terms_fast(&lower) {
                push_unique_term(&mut trigger_terms, &mut seen, &t);
            }
        }
        out.push(ProspectiveIntention {
            id: deterministic_intention_id(namespace, source_id, "conditional", &title),
            namespace: namespace.to_string(),
            source_encounter_id: source_opt,
            title,
            trigger_terms,
            due_at: None,
            due_epoch: None,
            urgency: IntentionUrgency::Normal,
            status: IntentionStatus::Active,
            created_at: now_iso.to_string(),
            trigger_count: 0,
        });
    }

    out
}

/// Pure-RAM inverted trigger index and time-due evaluator for prospective memory.
#[derive(Debug, Default)]
pub struct ProspectiveIndex {
    intentions: HashMap<String, ProspectiveIntention>,
    term_map: HashMap<String, Vec<String>>,
    global_due: Vec<String>,
}

impl ProspectiveIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.intentions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.intentions.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&ProspectiveIntention> {
        self.intentions.get(id)
    }

    /// Insert or replace an intention, computing `due_epoch` from `due_at` if present.
    pub fn upsert(&mut self, mut intention: ProspectiveIntention) {
        if let Some(ref iso) = intention.due_at {
            if let Ok(dt) = DateTime::parse_from_rfc3339(iso.trim()) {
                intention.due_epoch = Some(dt.timestamp());
            }
        }

        // Normalize trigger terms while preserving order and deduplicating.
        let mut seen = HashSet::new();
        let mut normalized_terms = Vec::with_capacity(intention.trigger_terms.len());
        for raw in &intention.trigger_terms {
            let term = raw.trim().to_lowercase();
            if !term.is_empty() && seen.insert(term.clone()) {
                normalized_terms.push(term);
            }
        }
        intention.trigger_terms = normalized_terms;

        let id = intention.id.clone();
        self.deindex_id(&id);
        if intention.status == IntentionStatus::Active {
            self.index_intention(&intention);
        }
        self.intentions.insert(id, intention);
    }

    /// Update an intention's status (`Fulfilled`, `Dismissed`, `Expired`, or reactivate `Active`).
    pub fn resolve(&mut self, id: &str, status: IntentionStatus) -> bool {
        let Some(existing) = self.intentions.get_mut(id) else {
            return false;
        };
        existing.status = status;
        let snapshot = if status == IntentionStatus::Active {
            Some(existing.clone())
        } else {
            None
        };

        self.deindex_id(id);
        if let Some(active) = snapshot {
            self.index_intention(&active);
        }
        true
    }

    /// Remove all intentions originating from a specific encounter ID.
    pub fn remove_by_source(&mut self, source_encounter_id: &str) {
        let to_remove: Vec<String> = self
            .intentions
            .iter()
            .filter(|(_, intent)| {
                intent.source_encounter_id.as_deref() == Some(source_encounter_id)
            })
            .map(|(id, _)| id.clone())
            .collect();

        for id in to_remove {
            self.deindex_id(&id);
            self.intentions.remove(&id);
        }
    }

    /// Return all active intentions, optionally scoped to a namespace.
    pub fn list_active(&self, namespace: Option<&str>) -> Vec<ProspectiveIntention> {
        let mut active: Vec<ProspectiveIntention> = self
            .intentions
            .values()
            .filter(|intent| {
                intent.status == IntentionStatus::Active
                    && namespace.map_or(true, |ns| intent.namespace == ns)
            })
            .cloned()
            .collect();

        active.sort_by(|a, b| {
            b.urgency
                .cmp(&a.urgency)
                .then_with(|| match (a.due_epoch, b.due_epoch) {
                    (Some(da), Some(db)) => da.cmp(&db),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => std::cmp::Ordering::Equal,
                })
                .then_with(|| b.created_at.cmp(&a.created_at))
                .then_with(|| a.id.cmp(&b.id))
        });
        active
    }

    /// Evaluate cue terms and 24-hour time-due intentions under personality proactivity gating.
    pub fn evaluate(
        &self,
        cue: &str,
        namespace: Option<&str>,
        now_epoch: i64,
        proactivity_level: f64,
        limit: usize,
    ) -> Vec<ProactiveAlert> {
        if limit == 0 || self.intentions.is_empty() {
            return Vec::new();
        }

        let cue_terms = extract_terms(cue);
        // Overlap counts: a linear scan is fastest for the common small candidate set, while a
        // hash map avoids the previous O(N^2) blow-up when a cue term is shared by thousands of
        // intentions.
        let estimated_matches: usize = cue_terms
            .iter()
            .filter_map(|term| self.term_map.get(term.as_str()))
            .map(|ids| ids.len())
            .sum();
        let entries: Vec<(&str, u32)> = if estimated_matches > 256 {
            let mut matched: HashMap<&str, u32> =
                HashMap::with_capacity(estimated_matches.min(4096));
            for term in &cue_terms {
                if let Some(ids) = self.term_map.get(term.as_str()) {
                    for id in ids {
                        *matched.entry(id.as_str()).or_insert(0) += 1;
                    }
                }
            }
            for id in &self.global_due {
                if let Some(intent) = self.intentions.get(id.as_str()) {
                    if intent
                        .due_epoch
                        .map_or(false, |due| due <= now_epoch + SECONDS_PER_DAY)
                    {
                        matched.entry(id.as_str()).or_insert(0);
                    }
                }
            }
            matched.into_iter().collect()
        } else {
            let mut matched: Vec<(&str, u32)> = Vec::new();
            for term in &cue_terms {
                if let Some(ids) = self.term_map.get(term.as_str()) {
                    for id in ids {
                        let id_str = id.as_str();
                        if let Some((_, count)) =
                            matched.iter_mut().find(|(existing, _)| *existing == id_str)
                        {
                            *count += 1;
                        } else {
                            matched.push((id_str, 1));
                        }
                    }
                }
            }
            for id in &self.global_due {
                if let Some(intent) = self.intentions.get(id.as_str()) {
                    if intent
                        .due_epoch
                        .map_or(false, |due| due <= now_epoch + SECONDS_PER_DAY)
                    {
                        let id_str = id.as_str();
                        if !matched.iter().any(|(existing, _)| *existing == id_str) {
                            matched.push((id_str, 0));
                        }
                    }
                }
            }
            matched
        };

        // Score cheaply, sort + truncate to `limit`, then reconstruct matched terms and reason
        // strings only for the few survivors.
        let mut scored: Vec<(IntentionUrgency, f64, &str, u32, bool)> =
            Vec::with_capacity(entries.len());
        for (id, trigger_overlap) in entries {
            let Some(intent) = self.intentions.get(id) else {
                continue;
            };
            if intent.status != IntentionStatus::Active {
                continue;
            }
            if let Some(ns) = namespace {
                if intent.namespace != ns {
                    continue;
                }
            }
            if !intent.urgency.passes_proactivity_gate(proactivity_level) {
                continue;
            }

            let time_urgency = match intent.due_epoch {
                Some(due) if due <= now_epoch => 1.5,
                Some(due) if due <= now_epoch + SECONDS_PER_DAY => {
                    let remaining = (due - now_epoch) as f64;
                    0.5 + 0.5 * (1.0 - (remaining / SECONDS_PER_DAY as f64))
                }
                _ => 0.0,
            };
            let is_due_soon = time_urgency > 0.0;

            if trigger_overlap == 0 && !is_due_soon {
                continue;
            }

            scored.push((
                intent.urgency,
                trigger_overlap as f64 + time_urgency,
                id,
                trigger_overlap,
                is_due_soon,
            ));
        }

        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(b.2))
        });
        scored.truncate(limit);

        let mut alerts = Vec::with_capacity(scored.len());
        for (urgency, score, id, trigger_overlap, is_due_soon) in scored {
            let Some(intent) = self.intentions.get(id) else {
                continue;
            };
            let matched_terms: Vec<&str> = if trigger_overlap == 0 {
                Vec::new()
            } else {
                cue_terms
                    .iter()
                    .filter_map(|term| {
                        let ids = self.term_map.get(term.as_str())?;
                        if ids.iter().any(|candidate| candidate == id) {
                            Some(term.as_str())
                        } else {
                            None
                        }
                    })
                    .collect()
            };
            alerts.push(ProactiveAlert {
                intention_id: intent.id.clone(),
                title: intent.title.clone(),
                reason: format_alert_reason(urgency, &matched_terms, is_due_soon),
                urgency,
                score,
                source_encounter_id: intent.source_encounter_id.clone(),
            });
        }
        alerts
    }

    fn index_intention(&mut self, intention: &ProspectiveIntention) {
        if intention.trigger_terms.is_empty() || intention.due_epoch.is_some() {
            self.global_due.push(intention.id.clone());
        }
        for term in &intention.trigger_terms {
            let entry = self.term_map.entry(term.clone()).or_default();
            if !entry.iter().any(|existing| existing == &intention.id) {
                entry.push(intention.id.clone());
            }
        }
    }

    fn deindex_id(&mut self, id: &str) {
        if let Some(prev) = self.intentions.get(id) {
            for term in &prev.trigger_terms {
                if let Some(list) = self.term_map.get_mut(term) {
                    list.retain(|item| item != id);
                    if list.is_empty() {
                        self.term_map.remove(term);
                    }
                }
            }
        }
        self.global_due.retain(|item| item != id);
    }
}

fn format_alert_reason(
    urgency: IntentionUrgency,
    matched_terms: &[&str],
    is_due_soon: bool,
) -> String {
    if urgency == IntentionUrgency::Safety && !matched_terms.is_empty() {
        return format!(
            "matched safety constraint (allergy/diet): {}",
            matched_terms.join(", ")
        );
    }
    if is_due_soon && matched_terms.is_empty() {
        return "due within 24h".to_string();
    }
    if is_due_soon {
        return format!(
            "due within 24h + conditional trigger: {}",
            matched_terms.join(", ")
        );
    }
    format!("conditional trigger: {}", matched_terms.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_manual_intention(
        id: &str,
        title: &str,
        triggers: &[&str],
        urgency: IntentionUrgency,
        due_at: Option<&str>,
    ) -> ProspectiveIntention {
        ProspectiveIntention {
            id: id.to_string(),
            namespace: "default".to_string(),
            source_encounter_id: Some("enc-manual".to_string()),
            title: title.to_string(),
            trigger_terms: triggers.iter().map(|s| s.to_string()).collect(),
            due_at: due_at.map(|s| s.to_string()),
            due_epoch: None,
            urgency,
            status: IntentionStatus::Active,
            created_at: "2026-12-04T10:00:00Z".to_string(),
            trigger_count: 0,
        }
    }

    #[test]
    fn auto_extracts_allergy_and_fires_safety_alert() {
        let extracted = extract_auto_intentions(
            "I have a severe allergy to tree nuts and shellfish.",
            "default",
            "enc-1",
            "2026-12-04T10:00:00Z",
        );
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].urgency, IntentionUrgency::Safety);
        assert!(extracted[0].trigger_terms.contains(&"restaurant".to_string()));
        assert!(extracted[0].trigger_terms.contains(&"shellfish".to_string()));
        assert!(extracted[0].trigger_terms.contains(&"nuts".to_string()));

        let mut index = ProspectiveIndex::new();
        for item in extracted {
            index.upsert(item);
        }

        let alerts = index.evaluate(
            "Recommend a Thai restaurant for tonight",
            Some("default"),
            1_796_378_400,
            0.0, // Even at zero proactivity, Safety must surface.
            5,
        );
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].urgency, IntentionUrgency::Safety);
        assert!(alerts[0].reason.contains("safety constraint"));
        assert_eq!(alerts[0].title, "severe allergy to tree nuts and shellfish");
    }

    #[test]
    fn safety_alert_title_quotes_only_the_constraint_clause() {
        // A revisable diet clause must never be re-asserted by a durable allergy constraint.
        let extracted = extract_auto_intentions(
            "I'm strictly vegetarian and severely allergic to shellfish.",
            "default",
            "enc-diet",
            "2026-12-04T10:00:00Z",
        );
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].urgency, IntentionUrgency::Safety);
        assert_eq!(extracted[0].title, "severely allergic to shellfish");
        assert!(!extracted[0].title.to_lowercase().contains("vegetarian"));
    }

    #[test]
    fn safety_alert_title_drops_trailing_advice() {
        let extracted = extract_auto_intentions(
            "I have a severe allergy to shellfish, so never suggest sushi or seafood for me.",
            "default",
            "enc-advice",
            "2026-12-04T10:00:00Z",
        );
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].title, "severe allergy to shellfish");
    }

    #[test]
    fn auto_extracts_coding_rule_with_high_urgency() {
        let orm = extract_auto_intentions(
            "Never use ORM in this service.",
            "dev",
            "enc-2",
            "2026-12-04T10:00:00Z",
        );
        let sql = extract_auto_intentions(
            "Always format my SQL queries neatly.",
            "dev",
            "enc-3",
            "2026-12-04T10:00:00Z",
        );
        assert_eq!(orm.len(), 1);
        assert_eq!(orm[0].urgency, IntentionUrgency::High);
        assert_eq!(sql.len(), 1);
        assert_eq!(sql[0].urgency, IntentionUrgency::High);

        let mut index = ProspectiveIndex::new();
        for item in orm.into_iter().chain(sql) {
            index.upsert(item);
        }

        let alerts = index.evaluate(
            "Write a postgres database query for users",
            Some("dev"),
            1_796_378_400,
            0.30,
            5,
        );
        assert_eq!(alerts.len(), 2);
        assert!(alerts.iter().all(|a| a.urgency == IntentionUrgency::High));
    }

    #[test]
    fn auto_extracts_passport_renewal_and_fires_high_alert() {
        let extracted = extract_auto_intentions(
            "I need to renew my passport before the trip.",
            "default",
            "enc-4",
            "2026-12-04T10:00:00Z",
        );
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].urgency, IntentionUrgency::High);
        assert!(extracted[0].trigger_terms.contains(&"flight".to_string()));
        assert!(extracted[0].trigger_terms.contains(&"international".to_string()));

        let mut index = ProspectiveIndex::new();
        for item in extracted {
            index.upsert(item);
        }

        let alerts = index.evaluate(
            "booking an international flight",
            Some("default"),
            1_796_378_400,
            0.30,
            5,
        );
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].urgency, IntentionUrgency::High);
    }

    #[test]
    fn auto_extracts_conditional_prospective_trigger() {
        let extracted = extract_auto_intentions(
            "Whenever I mention deployment, remind me to verify DB migrations.",
            "default",
            "enc-5",
            "2026-12-04T10:00:00Z",
        );
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].urgency, IntentionUrgency::Normal);
        assert!(extracted[0].trigger_terms.contains(&"deployment".to_string()));

        let mut index = ProspectiveIndex::new();
        for item in extracted {
            index.upsert(item);
        }

        let alerts = index.evaluate(
            "Starting production deployment now",
            Some("default"),
            1_796_378_400,
            0.50,
            5,
        );
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].urgency, IntentionUrgency::Normal);
        assert!(alerts[0].reason.contains("conditional trigger"));
    }

    #[test]
    fn proactivity_knob_gating_respects_all_urgency_levels() {
        let mut index = ProspectiveIndex::new();
        index.upsert(make_manual_intention(
            "low-1",
            "Suggest stretch break",
            &["coding", "sprint"],
            IntentionUrgency::Low,
            None,
        ));
        index.upsert(make_manual_intention(
            "norm-1",
            "Check coffee beans stock",
            &["coding", "coffee"],
            IntentionUrgency::Normal,
            None,
        ));
        index.upsert(make_manual_intention(
            "high-1",
            "Renew API token",
            &["coding", "token"],
            IntentionUrgency::High,
            None,
        ));
        index.upsert(make_manual_intention(
            "safe-1",
            "Peanut allergy warning",
            &["coding", "snack"],
            IntentionUrgency::Safety,
            None,
        ));

        let cue = "coding sprint coffee token snack";
        // At 0.20: only Safety fires. Low/Normal/High are gated out.
        let low_gate = index.evaluate(cue, None, 1_796_378_400, 0.20, 10);
        assert_eq!(low_gate.len(), 1);
        assert_eq!(low_gate[0].intention_id, "safe-1");

        // At 0.30: Safety + High fire; Normal/Low stay silent.
        let mid_low = index.evaluate(cue, None, 1_796_378_400, 0.30, 10);
        let ids_mid_low: Vec<&str> = mid_low.iter().map(|a| a.intention_id.as_str()).collect();
        assert_eq!(ids_mid_low, vec!["safe-1", "high-1"]);

        // At 0.50: Safety + High + Normal fire; Low stays silent.
        let mid = index.evaluate(cue, None, 1_796_378_400, 0.50, 10);
        let ids_mid: Vec<&str> = mid.iter().map(|a| a.intention_id.as_str()).collect();
        assert_eq!(ids_mid, vec!["safe-1", "high-1", "norm-1"]);

        // At 0.85: all 4 tiers fire, ordered by urgency descending.
        let high_gate = index.evaluate(cue, None, 1_796_378_400, 0.85, 10);
        let ids_high: Vec<&str> = high_gate.iter().map(|a| a.intention_id.as_str()).collect();
        assert_eq!(ids_high, vec!["safe-1", "high-1", "norm-1", "low-1"]);
    }

    #[test]
    fn resolution_stops_firing_immediately() {
        let mut index = ProspectiveIndex::new();
        index.upsert(make_manual_intention(
            "i-1",
            "Buy flowers",
            &["anniversary", "dinner"],
            IntentionUrgency::High,
            None,
        ));
        index.upsert(make_manual_intention(
            "i-2",
            "Cancel subscription",
            &["billing", "subscription"],
            IntentionUrgency::Normal,
            None,
        ));

        assert_eq!(index.list_active(None).len(), 2);
        assert_eq!(
            index
                .evaluate("anniversary dinner", None, 1_796_378_400, 0.9, 5)
                .len(),
            1
        );

        assert!(index.resolve("i-1", IntentionStatus::Fulfilled));
        assert!(index.resolve("i-2", IntentionStatus::Dismissed));
        assert!(!index.resolve("missing", IntentionStatus::Fulfilled));

        assert_eq!(index.list_active(None).len(), 0);
        assert!(index
            .evaluate("anniversary dinner billing subscription", None, 1_796_378_400, 1.0, 5)
            .is_empty());
    }

    #[test]
    fn due_within_24h_surfaces_without_cue_overlap() {
        let mut index = ProspectiveIndex::new();
        index.upsert(make_manual_intention(
            "due-1",
            "Submit passport application",
            &[],
            IntentionUrgency::High,
            Some("2026-12-04T18:00:00Z"),
        ));

        let due_epoch = DateTime::parse_from_rfc3339("2026-12-04T18:00:00Z")
            .unwrap()
            .timestamp();

        // 48h before deadline: should NOT fire on unrelated cue.
        let early = index.evaluate("hello there", None, due_epoch - 2 * SECONDS_PER_DAY, 0.8, 5);
        assert!(early.is_empty());

        // 6h before deadline: MUST fire even with unrelated cue.
        let soon = index.evaluate("hello there", None, due_epoch - 6 * 3600, 0.8, 5);
        assert_eq!(soon.len(), 1);
        assert_eq!(soon[0].intention_id, "due-1");
        assert_eq!(soon[0].reason, "due within 24h");
    }

    #[test]
    fn remove_by_source_and_upsert_clean_old_terms() {
        let mut index = ProspectiveIndex::new();
        let mut item = make_manual_intention(
            "u-1",
            "First version",
            &["alpha", "beta"],
            IntentionUrgency::Normal,
            None,
        );
        item.source_encounter_id = Some("enc-src".to_string());
        index.upsert(item);

        // Replace with new terms: "alpha" must no longer trigger.
        let mut updated = make_manual_intention(
            "u-1",
            "Updated version",
            &["gamma"],
            IntentionUrgency::Normal,
            None,
        );
        updated.source_encounter_id = Some("enc-src".to_string());
        index.upsert(updated);

        assert!(index
            .evaluate("alpha beta", None, 1_796_378_400, 0.8, 5)
            .is_empty());
        assert_eq!(
            index
                .evaluate("gamma", None, 1_796_378_400, 0.8, 5)
                .len(),
            1
        );

        index.remove_by_source("enc-src");
        assert!(index.is_empty());
        assert!(index
            .evaluate("gamma", None, 1_796_378_400, 0.8, 5)
            .is_empty());
    }

    #[test]
    fn deterministic_ids_and_namespace_isolation() {
        let a = extract_auto_intentions(
            "I'm allergic to peanuts",
            "ns-a",
            "enc-99",
            "2026-12-04T10:00:00Z",
        );
        let b = extract_auto_intentions(
            "I'm allergic to peanuts",
            "ns-a",
            "enc-99",
            "2026-12-04T10:00:00Z",
        );
        assert_eq!(a[0].id, b[0].id);

        let mut index = ProspectiveIndex::new();
        index.upsert(a[0].clone());
        index.upsert(b[0].clone());
        assert_eq!(index.len(), 1);

        assert_eq!(
            index
                .evaluate("Thai restaurant", Some("ns-b"), 1_796_378_400, 1.0, 5)
                .len(),
            0
        );
        assert_eq!(
            index
                .evaluate("Thai restaurant", Some("ns-a"), 1_796_378_400, 1.0, 5)
                .len(),
            1
        );
    }

    #[test]
    fn evaluation_across_200_intentions_is_sub_50_microseconds() {
        let mut index = ProspectiveIndex::new();
        for i in 0..200 {
            let term_a = format!("topic{}", i);
            let term_b = format!("project{}", i % 25);
            let urgency = match i % 4 {
                0 => IntentionUrgency::Low,
                1 => IntentionUrgency::Normal,
                2 => IntentionUrgency::High,
                _ => IntentionUrgency::Safety,
            };
            index.upsert(ProspectiveIntention {
                id: format!("bench-{}", i),
                namespace: "default".to_string(),
                source_encounter_id: Some(format!("enc-{}", i)),
                title: format!("Intention #{}", i),
                trigger_terms: vec![term_a, term_b],
                due_at: if i % 20 == 0 {
                    Some("2026-12-04T14:00:00Z".to_string())
                } else {
                    None
                },
                due_epoch: None,
                urgency,
                status: IntentionStatus::Active,
                created_at: "2026-12-04T10:00:00Z".to_string(),
                trigger_count: 0,
            });
        }

        let now_epoch = DateTime::parse_from_rfc3339("2026-12-04T12:00:00Z")
            .unwrap()
            .timestamp();

        // Warmup once
        let _ = index.evaluate(
            "Check topic42 and project17 status",
            Some("default"),
            now_epoch,
            0.85,
            5,
        );

        let iters = 200;
        let cue = "Check topic42 and project17 status";
        let start_extract = Instant::now();
        let mut extract_terms_len = 0usize;
        for _ in 0..iters {
            extract_terms_len += extract_terms(cue).len();
        }
        let extract_us = start_extract.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;

        let start = Instant::now();
        let mut total_hits = 0usize;
        for _ in 0..iters {
            let hits = index.evaluate(cue, Some("default"), now_epoch, 0.85, 5);
            total_hits += hits.len();
        }
        let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;
        assert!(extract_terms_len > 0);
        assert!(total_hits > 0);

        #[cfg(not(debug_assertions))]
        {
            let _ = extract_us;
            assert!(
                elapsed_us < 50.0,
                "expected < 50 us per evaluate across 200 intentions in release, got {:.2} us",
                elapsed_us
            );
        }

        #[cfg(debug_assertions)]
        {
            let index_overhead_us = (elapsed_us - extract_us).max(0.0);
            assert!(
                index_overhead_us < 250.0 && elapsed_us < 600.0,
                "expected < 250 us index overhead in debug (got {:.2} us overhead, {:.2} us total, {:.2} us extract_terms)",
                index_overhead_us,
                elapsed_us,
                extract_us
            );
        }
    }
}
