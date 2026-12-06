//! Offline bi-temporal contradiction and state-flip detection.
//!
//! This module answers one narrow question at ingestion time: *does this new
//! utterance supersede a previously-active facet?* It never guesses. Every rule
//! is gated behind perspective locks, speaker locks, allergy safety, and
//! past-tense anecdote guards so multi-speaker dialogues and historical
//! storytelling can never silently clobber current state.

use serde::{Deserialize, Serialize};

use crate::model::MemoryPerspective;

/// Runtime switch for the contradiction engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ContradictionMode {
    #[default]
    Auto,
    Off,
}

impl ContradictionMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "off" | "disabled" | "none" | "never" => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// A currently-active facet that may be superseded by an incoming utterance.
#[derive(Debug, Clone)]
pub struct ActiveFacetCandidate {
    pub facet_id: String,
    pub encounter_id: String,
    pub seq: i64,
    pub text: String,
    pub speaker: String,
    pub perspective: MemoryPerspective,
}

/// A facet that the incoming utterance contradicts, with a human-readable reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContradictionMatch {
    pub facet_id: String,
    pub encounter_id: String,
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Public pre-check
// ---------------------------------------------------------------------------

/// Ultra-fast pre-check: is this text worth running the full rule set on?
///
/// Returns `false` for questions and for text carrying no state-flip cue at all.
/// Never returns `false` for a genuine flip cue, so the cheap gate cannot lose a
/// real contradiction.
pub fn might_supersede_locally(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.ends_with('?') {
        return false;
    }
    let lower = trimmed.to_lowercase();
    if is_hypothetical(&lower) {
        return false;
    }
    let mut prev = "";
    for raw in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'') {
        let token = raw.trim_matches('\'');
        if token.is_empty() {
            continue;
        }
        if is_word_cue(token) {
            return true;
        }
        if is_pair_cue(prev, token) {
            return true;
        }
        prev = token;
    }
    false
}

fn is_word_cue(token: &str) -> bool {
    matches!(
        token,
        "live"
            | "lives"
            | "living"
            | "moved"
            | "moving"
            | "move"
            | "relocate"
            | "relocated"
            | "relocating"
            | "based"
            | "reside"
            | "resides"
            | "residence"
            | "vegan"
            | "vegetarian"
            | "pescatarian"
            | "keto"
            | "carnivore"
            | "omnivore"
            | "joined"
            | "employer"
            | "employed"
            | "resigned"
            | "quit"
            | "switched"
            | "switch"
            | "migrated"
            | "instead"
            | "replaced"
            | "replace"
            | "prefer"
            | "prefers"
            | "stopped"
            | "cancel"
            | "canceled"
            | "cancelled"
            | "rescheduled"
            | "reschedule"
            | "single"
            | "engaged"
            | "married"
            | "divorced"
            | "dating"
            | "breakup"
            | "love"
            | "loved"
            | "hate"
            | "hated"
            | "dislike"
            | "enjoy"
            | "enjoyed"
            | "anymore"
            | "actually"
            | "postgres"
            | "postgresql"
            | "sqlite"
            | "mysql"
            | "vim"
            | "vscode"
            | "neovim"
            | "emacs"
            | "graphql"
            | "grpc"
            | "trpc"
            | "rust"
            | "python"
            | "typescript"
            | "javascript"
            | "aws"
            | "gcp"
            | "azure"
            | "linux"
            | "macos"
            | "ubuntu"
    )
}

fn is_pair_cue(prev: &str, current: &str) -> bool {
    matches!(
        (prev, current),
        ("no", "longer")
            | ("instead", "of")
            | ("used", "to")
            | ("switched", "to")
            | ("switched", "from")
            | ("moved", "to")
            | ("moved", "from")
            | ("migrated", "to")
            | ("changed", "my")
            | ("changed", "from")
            | ("replaced", "with")
            | ("broke", "up")
            | ("got", "engaged")
            | ("got", "married")
            | ("got", "divorced")
            | ("started", "working")
            | ("started", "eating")
            | ("work", "at")
            | ("work", "for")
            | ("now", "at")
            | ("can't", "stand")
            | ("cant", "stand")
            | ("cannot", "stand")
            | ("don't", "like")
            | ("dont", "like")
            | ("don't", "love")
            | ("don't", "use")
            | ("don't", "drink")
            | ("don't", "eat")
    )
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// A turn that passed the offline gate, pre-analyzed so the matcher need not tokenize again.
#[derive(Debug)]
pub(crate) struct ContradictionProbe {
    state: IncomingState,
    speaker: String,
}

impl ContradictionProbe {
    /// Tokenize the turn once and return `None` when it cannot supersede anything.
    ///
    /// This fuses [`might_supersede_locally`] and [`IncomingState::analyze`], so the
    /// ingest hot path never pays for the facet lookup or a second pass over the text.
    pub(crate) fn for_turn(text: &str, speaker: &str) -> Option<Self> {
        if !might_supersede_locally(text) {
            return None;
        }
        let state = IncomingState::analyze(text, speaker);
        if state.question || state.hypothetical || state.is_empty() {
            return None;
        }
        Some(Self {
            state,
            speaker: speaker.to_string(),
        })
    }

    /// Apply the candidate rules already proven to be reachable for this state.
    pub(crate) fn matches(
        &self,
        perspective: MemoryPerspective,
        candidates: &[ActiveFacetCandidate],
    ) -> Vec<ContradictionMatch> {
        let mut out = Vec::new();
        for cand in candidates {
            if cand.perspective != perspective {
                continue;
            }
            if !cand
                .speaker
                .trim()
                .eq_ignore_ascii_case(self.speaker.trim())
            {
                continue;
            }
            let cand_body = strip_speaker_prefix(&cand.text, &self.speaker);
            let cand_lower = cand_body.trim().to_lowercase();
            if cand_lower.is_empty() {
                continue;
            }
            if let Some(reason) = evaluate_candidate(&self.state, &cand_lower) {
                out.push(ContradictionMatch {
                    facet_id: cand.facet_id.clone(),
                    encounter_id: cand.encounter_id.clone(),
                    reason,
                });
            }
        }
        out
    }
}

/// Cheap pre-check: does this turn carry any state that could supersede a prior facet?
///
/// Runs the exact same [`IncomingState::analyze`] the full matcher uses, so it can never
/// hide a real contradiction: when no state slot is filled, `evaluate_candidate` cannot
/// match any candidate, and the caller can skip the facet lookup entirely.
pub fn carries_actionable_state(text: &str, speaker: &str) -> bool {
    ContradictionProbe::for_turn(text, speaker).is_some()
}

/// Returns the subset of `candidates` that `incoming_text` supersedes.
///
/// Every safety guard is applied per candidate; a candidate either produces at
/// most one match or is left untouched.
pub fn find_contradicted_facets(
    incoming_text: &str,
    incoming_speaker: &str,
    incoming_perspective: MemoryPerspective,
    candidates: &[ActiveFacetCandidate],
) -> Vec<ContradictionMatch> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let Some(probe) = ContradictionProbe::for_turn(incoming_text, incoming_speaker) else {
        return Vec::new();
    };
    probe.matches(incoming_perspective, candidates)
}

#[derive(Debug, Default)]
struct IncomingState {
    question: bool,
    hypothetical: bool,
    residence: Option<String>,
    diet: Option<String>,
    employer: Option<String>,
    tech: Option<(String, String)>,
    tech_framed: bool,
    relationship: Option<String>,
    replacements: Vec<Vec<String>>,
    polarity: Option<(Vec<String>, bool)>,
    allergy_cleared: Vec<String>,
}

impl IncomingState {
    fn analyze(text: &str, speaker: &str) -> Self {
        let body = strip_speaker_prefix(text, speaker).trim();
        if body.is_empty() {
            return Self::default();
        }
        let lower = body.to_lowercase();
        let question = body.ends_with('?');
        let hypothetical = is_hypothetical(&lower);

        Self {
            question,
            hypothetical,
            residence: extract_residence(&lower),
            diet: extract_diet(&lower),
            employer: extract_employer(&lower),
            tech: extract_tech(&lower).map(|h| (h.domain.to_string(), h.tool.to_string())),
            tech_framed: has_tech_framing(&lower),
            relationship: extract_relationship(&lower),
            replacements: replacement_targets(&lower),
            polarity: detect_incoming_polarity(&lower),
            allergy_cleared: allergy_negations(&lower),
        }
    }

    fn is_empty(&self) -> bool {
        self.residence.is_none()
            && self.diet.is_none()
            && self.employer.is_none()
            && self.tech.is_none()
            && self.relationship.is_none()
            && self.replacements.is_empty()
            && self.polarity.is_none()
            && self.allergy_cleared.is_empty()
    }
}

fn evaluate_candidate(incoming: &IncomingState, cand_lower: &str) -> Option<String> {
    // Allergy Safety Lock: absolute, applies before every other rule.
    if has_allergy_terms(cand_lower) {
        if incoming.allergy_cleared.is_empty() {
            return None;
        }
        let allergens = allergen_terms(cand_lower);
        let matched: Vec<String> = incoming
            .allergy_cleared
            .iter()
            .filter(|a| allergens.iter().any(|b| words_overlap(a, b)))
            .cloned()
            .collect();
        if matched.is_empty() {
            return None;
        }
        return Some(format!("allergy cleared: {}", matched.join(" ")));
    }

    if let (Some(new_place), Some(old_place)) = (&incoming.residence, extract_residence(cand_lower))
    {
        if new_place != &old_place {
            return Some(format!("residence change: {old_place} -> {new_place}"));
        }
    }

    if let (Some(new_diet), Some(old_diet)) = (&incoming.diet, extract_diet(cand_lower)) {
        if new_diet != &old_diet {
            return Some(format!("diet change: {old_diet} -> {new_diet}"));
        }
    }

    if let (Some(new_org), Some(old_org)) = (&incoming.employer, extract_employer(cand_lower)) {
        if new_org != &old_org {
            return Some(format!("employer change: {old_org} -> {new_org}"));
        }
    }

    if incoming.tech_framed {
        if let (Some((new_domain, new_tool)), Some(hit)) =
            (&incoming.tech, extract_tech(cand_lower))
        {
            if hit.domain == new_domain.as_str() && hit.tool != new_tool.as_str() {
                return Some(format!(
                    "tech preference change ({new_domain}): {} -> {new_tool}",
                    hit.tool
                ));
            }
        }
    }

    if let (Some(new_status), Some(old_status)) =
        (&incoming.relationship, extract_relationship(cand_lower))
    {
        if new_status != &old_status {
            return Some(format!("relationship change: {old_status} -> {new_status}"));
        }
    }

    for target in &incoming.replacements {
        if contains_all_words(cand_lower, target) {
            return Some(format!("explicit replacement: {}", target.join(" ")));
        }
    }

    if let Some((target, positive)) = &incoming.polarity {
        if let Some(cand_positive) = polarity_of(cand_lower) {
            if cand_positive != *positive && contains_all_words(cand_lower, target) {
                let (from, to) = if *positive {
                    ("negative", "positive")
                } else {
                    ("positive", "negative")
                };
                return Some(format!(
                    "polarity flip on '{}': {from} -> {to}",
                    target.join(" ")
                ));
            }
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

fn is_hypothetical(lower: &str) -> bool {
    [
        "if i ",
        "maybe i",
        "i wish ",
        "what if ",
        "should i ",
        "would i ",
        "thinking about moving",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

fn is_state_keyword(head: &str) -> bool {
    matches!(
        head.to_lowercase().as_str(),
        "note"
            | "fact"
            | "residence"
            | "diet"
            | "employer"
            | "status"
            | "relationship"
            | "update"
            | "summary"
            | "info"
    )
}

/// Strips a leading `"Speaker: "` label from a facet text, if present.
fn strip_speaker_prefix<'a>(text: &'a str, speaker: &str) -> &'a str {
    let trimmed = text.trim_start();
    let Some(colon) = trimmed.find(':') else {
        return trimmed;
    };
    let head = trimmed[..colon].trim();
    if head.is_empty() || head.len() > 32 {
        return trimmed;
    }
    if head.contains(',') || head.contains('.') || head.contains('!') || head.contains('?') {
        return trimmed;
    }
    let words = head.split_whitespace().count();
    if words == 0 || words > 2 {
        return trimmed;
    }
    let speaker_match = !speaker.trim().is_empty() && head.eq_ignore_ascii_case(speaker.trim());
    let generic = words == 1
        && head
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
        && !is_state_keyword(head);
    if speaker_match || generic {
        trimmed[colon + 1..].trim_start()
    } else {
        trimmed
    }
}

fn clause_start(lower: &str, pos: usize) -> usize {
    let bytes = lower.as_bytes();
    let mut i = pos.min(bytes.len());
    while i > 0 {
        if matches!(bytes[i - 1], b',' | b';' | b'.' | b'!' | b'?' | b'\n') {
            return i;
        }
        i -= 1;
    }
    0
}

fn clause_end(lower: &str, from: usize) -> usize {
    let bytes = lower.as_bytes();
    let mut i = from.min(bytes.len());
    while i < bytes.len() {
        if matches!(bytes[i], b',' | b';' | b'.' | b'!' | b'?' | b'\n') {
            return i;
        }
        i += 1;
    }
    bytes.len()
}

fn clause_slice(lower: &str, pos: usize) -> &str {
    let start = clause_start(lower, pos);
    let end = clause_end(lower, pos);
    &lower[start..end]
}

fn find_phrase_from(haystack: &str, needle: &str, from: usize) -> Option<usize> {
    let mut start = from;
    loop {
        if start > haystack.len() {
            return None;
        }
        let rel = haystack.get(start..)?.find(needle)?;
        let pos = start + rel;
        let needs_boundary = needle
            .chars()
            .next()
            .map(char::is_alphanumeric)
            .unwrap_or(false);
        let before_ok = !needs_boundary
            || pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        if before_ok {
            return Some(pos);
        }
        start = pos + 1;
    }
}

fn find_word_from(haystack: &str, needle: &str, from: usize) -> Option<usize> {
    let mut start = from;
    loop {
        if start > haystack.len() {
            return None;
        }
        let rel = haystack.get(start..)?.find(needle)?;
        let pos = start + rel;
        let end = pos + needle.len();
        let before_ok = pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        let after_ok = end >= haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        if before_ok && after_ok {
            return Some(pos);
        }
        start = pos + 1;
    }
}

fn all_phrase_positions(haystack: &str, needle: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(pos) = find_phrase_from(haystack, needle, from) {
        out.push(pos);
        from = pos + needle.len().max(1);
        if out.len() >= 8 {
            break;
        }
    }
    out
}

fn has_word(haystack: &str, word: &str) -> bool {
    find_word_from(haystack, word, 0).is_some()
}

fn contains_all_words(haystack: &str, words: &[String]) -> bool {
    !words.is_empty() && words.iter().all(|w| has_word(haystack, w))
}

fn window_before(text: &str, pos: usize, n: usize) -> &str {
    let mut start = pos.saturating_sub(n);
    while start < pos && !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..pos.min(text.len())]
}

fn window_after(text: &str, pos: usize, n: usize) -> &str {
    let pos = pos.min(text.len());
    let mut end = (pos + n).min(text.len());
    while end > pos && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[pos..end]
}

fn next_word(text: &str, from: usize) -> Option<&str> {
    let tail = text.get(from..)?;
    let word = tail.trim_start().split_whitespace().next()?;
    Some(word.trim_matches(|c: char| !c.is_alphanumeric()))
}

fn negated_before(lower: &str, pos: usize) -> bool {
    let window = window_before(lower, pos, 24);
    [
        "no longer ",
        "not ",
        "n't ",
        "stopped being ",
        "used to be ",
        "gave up ",
        "quit ",
        "never ",
    ]
    .iter()
    .any(|m| window.contains(m))
}

const PLACE_LEADING_STOP: &[&str] = &[
    "the", "a", "an", "to", "in", "at", "from", "of", "my", "our", "their", "his", "her", "this",
    "that", "some", "any",
];

const PLACE_TAIL_STOP: &[&str] = &[
    "now",
    "too",
    "as",
    "well",
    "right",
    "currently",
    "for",
    "with",
    "because",
    "since",
    "to",
    "in",
    "and",
    "but",
    "until",
    "next",
    "last",
    "this",
    "before",
    "after",
    "again",
    "still",
    "already",
    "by",
    "on",
    "near",
    "around",
    "just",
    "really",
    "very",
    "so",
    "then",
    "permanently",
    "temporarily",
    "yesterday",
    "today",
    "tomorrow",
    "back",
    "when",
    "where",
    "which",
    "who",
    "i",
    "we",
    "they",
    "he",
    "she",
    "it",
];

fn capture_phrase(fragment: &str, max_words: usize) -> Option<String> {
    let mut words: Vec<String> = Vec::new();
    for raw in fragment.split_whitespace() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '\'')
            .collect();
        if cleaned.is_empty() {
            continue;
        }
        let word = cleaned.to_lowercase();
        if words.is_empty() {
            if PLACE_LEADING_STOP.contains(&word.as_str()) || word.len() < 2 {
                continue;
            }
        } else if PLACE_TAIL_STOP.contains(&word.as_str()) {
            break;
        }
        words.push(word);
        if words.len() >= max_words {
            break;
        }
    }
    if words.is_empty() {
        return None;
    }
    Some(words.join(" "))
}

const CONTENT_STOPWORDS: &[&str] = &[
    "i", "i'm", "im", "me", "my", "mine", "we", "us", "our", "you", "your", "it", "its", "them",
    "they", "their", "him", "her", "he", "she", "this", "that", "these", "those", "the", "a", "an",
    "and", "or", "but", "to", "for", "with", "of", "in", "on", "at", "from", "by", "as", "is",
    "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "not", "n't",
    "anymore", "any", "more", "now", "today", "just", "really", "very", "so", "then", "also",
    "still", "there", "here", "what", "which",
];

const CONTENT_VERBS: &[&str] = &[
    "use",
    "uses",
    "used",
    "using",
    "eat",
    "eats",
    "ate",
    "eating",
    "drink",
    "drinks",
    "drank",
    "drinking",
    "have",
    "has",
    "having",
    "had",
    "go",
    "goes",
    "going",
    "went",
    "work",
    "works",
    "working",
    "worked",
    "like",
    "likes",
    "liked",
    "want",
    "wants",
    "need",
    "needs",
    "get",
    "gets",
    "getting",
    "got",
    "buy",
    "buys",
    "buying",
    "play",
    "playing",
    "take",
    "taking",
    "started",
    "starting",
    "stopped",
    "stopping",
    "quit",
    "switched",
    "moved",
    "cancel",
    "canceled",
    "cancelled",
    "rescheduled",
    "think",
    "thinking",
    "feel",
    "feeling",
    "prefer",
    "stand",
    "love",
    "loved",
    "hate",
    "hated",
];

fn content_words(fragment: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for raw in fragment.split_whitespace() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '\'')
            .collect();
        let word = cleaned.trim_matches('\'').to_lowercase();
        if word.is_empty() {
            continue;
        }
        if CONTENT_STOPWORDS.contains(&word.as_str()) || CONTENT_VERBS.contains(&word.as_str()) {
            continue;
        }
        out.push(word);
        if out.len() >= 4 {
            break;
        }
    }
    out
}

fn capture_target(lower: &str, after: usize) -> Vec<String> {
    if after >= lower.len() {
        return Vec::new();
    }
    let end = clause_end(lower, after);
    if after >= end {
        return Vec::new();
    }
    content_words(&lower[after..end])
}

fn is_anecdotal(clause: &str) -> bool {
    if has_word(clause, "now")
        || has_word(clause, "today")
        || clause.contains("just moved")
        || clause.contains("these days")
        || clause.contains("right now")
    {
        return false;
    }
    const PHRASE_MARKERS: &[&str] = &[
        "years ago",
        "months ago",
        "weeks ago",
        "days ago",
        "used to",
        "when i was",
        "grew up",
        "back in 19",
        "back in 20",
        "previously",
        "in the past",
        "as a kid",
    ];
    PHRASE_MARKERS.iter().any(|m| clause.contains(m)) || has_word(clause, "ago")
}

// ---------------------------------------------------------------------------
// Rule 1: Residence
// ---------------------------------------------------------------------------

const RESIDENCE_CUES: &[&str] = &[
    "i currently live in ",
    "i now live in ",
    "i'm now living in ",
    "im now living in ",
    "i live in ",
    "i'm living in ",
    "im living in ",
    "i am living in ",
    "living in ",
    "i just moved to ",
    "i moved to ",
    "i relocated to ",
    "i'm based in ",
    "im based in ",
    "i am based in ",
    "my home is in ",
    "i reside in ",
    "lives in ",
    "resides in ",
    "is based in ",
];

fn extract_residence(lower: &str) -> Option<String> {
    let mut best: Option<(usize, String)> = None;

    for cue in RESIDENCE_CUES {
        let mut from = 0usize;
        while let Some(pos) = find_phrase_from(lower, cue, from) {
            from = pos + cue.len().max(1);
            let after = pos + cue.len();
            let end = clause_end(lower, after);
            if after >= end {
                continue;
            }
            if *cue == "living in " && !has_word(clause_slice(lower, pos), "now") {
                continue;
            }
            let Some(place) = capture_phrase(&lower[after..end], 3) else {
                continue;
            };
            if is_anecdotal(clause_slice(lower, pos)) {
                continue;
            }
            if best.as_ref().map(|(p, _)| *p <= pos).unwrap_or(false) {
                continue;
            }
            best = Some((pos, place));
        }
    }

    if let Some(hit) = move_target(lower) {
        if best.as_ref().map(|(p, _)| *p <= hit.0).unwrap_or(true) {
            best = Some(hit);
        }
    }

    best.map(|(_, place)| place)
}

/// Handles `moved/relocated ... to X`, including `moved from A to B`.
fn move_target(lower: &str) -> Option<(usize, String)> {
    for word in ["moved", "moving", "relocated", "relocating", "relocate"] {
        let mut from = 0usize;
        while let Some(pos) = find_word_from(lower, word, from) {
            from = pos + word.len();
            let end = clause_end(lower, pos);
            if pos >= end {
                continue;
            }
            let clause = &lower[pos..end];
            let Some(offset) = clause.find(" to ") else {
                continue;
            };
            let after = pos + offset + 4;
            if after >= end {
                continue;
            }
            let Some(place) = capture_phrase(&lower[after..end], 3) else {
                continue;
            };
            if is_anecdotal(clause_slice(lower, pos)) {
                continue;
            }
            return Some((pos, place));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Rule 2: Diet
// ---------------------------------------------------------------------------

const DIET_TERMS: &[(&str, &str)] = &[
    ("plant-based", "plant-based"),
    ("plant based", "plant-based"),
    ("pescatarian", "pescatarian"),
    ("vegetarian", "vegetarian"),
    ("ketogenic", "keto"),
    ("keto", "keto"),
    ("carnivore", "carnivore"),
    ("omnivore", "omnivore"),
    ("vegan", "vegan"),
];

fn extract_diet(lower: &str) -> Option<String> {
    let mut best: Option<(usize, &'static str)> = None;
    for &(needle, normalized) in DIET_TERMS {
        let mut from = 0usize;
        while let Some(pos) = find_word_from(lower, needle, from) {
            from = pos + needle.len();
            if negated_before(lower, pos) {
                continue;
            }
            if best.as_ref().map(|(p, _)| *p <= pos).unwrap_or(false) {
                break;
            }
            best = Some((pos, normalized));
            break;
        }
    }
    if let Some((_, normalized)) = best {
        return Some(normalized.to_string());
    }
    if lower.contains("started eating fish")
        || lower.contains("eating fish now")
        || lower.contains("eats fish now")
    {
        return Some("pescatarian".to_string());
    }
    None
}

// ---------------------------------------------------------------------------
// Rule 3: Employer
// ---------------------------------------------------------------------------

const EMPLOYER_CUES: &[&str] = &[
    "i started working at ",
    "i started working for ",
    "i just started at ",
    "i'm working at ",
    "im working at ",
    "i am working at ",
    "i work at ",
    "i work for ",
    "i switched jobs to ",
    "i've just joined ",
    "i just joined ",
    "i've joined ",
    "i joined ",
    "i started at ",
    "i am at ",
    "now at ",
];

fn is_non_org(org: &str) -> bool {
    let first = org.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "home"
            | "least"
            | "night"
            | "noon"
            | "here"
            | "there"
            | "all"
            | "last"
            | "first"
            | "most"
            | "better"
            | "worse"
            | "now"
            | "it"
            | "this"
            | "that"
    )
}

fn extract_employer(lower: &str) -> Option<String> {
    let job_context = [
        "job", "role", "company", "employer", "position", "team", "firm", "startup", "work",
    ]
    .iter()
    .any(|w| has_word(lower, w));

    let mut best: Option<(usize, String)> = None;
    for cue in EMPLOYER_CUES {
        let mut from = 0usize;
        while let Some(pos) = find_phrase_from(lower, cue, from) {
            from = pos + cue.len().max(1);
            if (*cue == "now at " || *cue == "i am at ") && !job_context {
                continue;
            }
            let after = pos + cue.len();
            let end = clause_end(lower, after);
            if after >= end {
                continue;
            }
            let Some(org) = capture_phrase(&lower[after..end], 4) else {
                continue;
            };
            if is_non_org(&org) || is_anecdotal(clause_slice(lower, pos)) {
                continue;
            }
            if best.as_ref().map(|(p, _)| *p <= pos).unwrap_or(false) {
                continue;
            }
            best = Some((pos, org));
        }
    }

    if job_context {
        if let Some(pos) = find_phrase_from(lower, "left ", 0) {
            let after = pos + "left ".len();
            let end = clause_end(lower, after);
            if after < end {
                let clause = &lower[after..end];
                if let Some(offset) = clause.find(" for ") {
                    let target_at = after + offset + " for ".len();
                    if target_at < end {
                        if let Some(org) = capture_phrase(&lower[target_at..end], 4) {
                            if !is_non_org(&org) {
                                if best.as_ref().map(|(p, _)| *p <= pos).unwrap_or(true) {
                                    best = Some((pos, org));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    best.map(|(_, org)| org)
}

// ---------------------------------------------------------------------------
// Rule 4: Tech preference (per-domain)
// ---------------------------------------------------------------------------

struct TechHit {
    domain: &'static str,
    tool: &'static str,
}

const TECH_TOOLS: &[(&str, &str)] = &[
    ("vs code", "editor"),
    ("vscode", "editor"),
    ("neovim", "editor"),
    ("jetbrains", "editor"),
    ("sublime", "editor"),
    ("cursor", "editor"),
    ("emacs", "editor"),
    ("helix", "editor"),
    ("vim", "editor"),
    ("zed", "editor"),
    ("postgresql", "database"),
    ("postgres", "database"),
    ("clickhouse", "database"),
    ("mongodb", "database"),
    ("dynamodb", "database"),
    ("duckdb", "database"),
    ("mysql", "database"),
    ("sqlite", "database"),
    ("graphql", "api_style"),
    ("trpc", "api_style"),
    ("grpc", "api_style"),
    ("rest", "api_style"),
    ("macos", "os"),
    ("windows", "os"),
    ("ubuntu", "os"),
    ("arch", "os"),
    ("linux", "os"),
    ("cloudflare", "cloud"),
    ("azure", "cloud"),
    ("aws", "cloud"),
    ("gcp", "cloud"),
    ("typescript", "language"),
    ("javascript", "language"),
    ("python", "language"),
    ("golang", "language"),
    ("rust", "language"),
    ("java", "language"),
    ("cpp", "language"),
    ("go", "language"),
];

fn tool_usage_ok(lower: &str, tool: &str, end: usize) -> bool {
    match tool {
        "go" => !matches!(
            next_word(lower, end).unwrap_or(""),
            "to" | "for"
                | "home"
                | "back"
                | "out"
                | "with"
                | "into"
                | "a"
                | "the"
                | "on"
                | "up"
                | "down"
                | "through"
                | "over"
                | "and"
        ),
        "rest" => next_word(lower, end).unwrap_or("") != "of",
        _ => true,
    }
}

fn is_old_tech_context(window: &str) -> bool {
    [
        "instead of ",
        "no longer ",
        "not use ",
        "don't use ",
        "dont use ",
        "stopped using ",
        "stopped ",
        " over ",
        "than ",
        "switched from ",
        "moved from ",
        "migrated from ",
        "changed from ",
        "from ",
        "quit ",
        "gave up ",
    ]
    .iter()
    .any(|m| window.contains(m))
}

fn is_new_tech_context(window: &str) -> bool {
    [
        " to ",
        "use ",
        "using ",
        "prefer ",
        "best for ",
        "moved to ",
        "switched to ",
        "migrated to ",
        "love ",
        "like ",
        "now ",
    ]
    .iter()
    .any(|m| window.contains(m))
}

fn extract_tech(lower: &str) -> Option<TechHit> {
    let mut best: Option<(usize, &'static str, &'static str)> = None;
    let mut best_new: Option<(usize, &'static str, &'static str)> = None;

    for &(tool, domain) in TECH_TOOLS {
        let mut from = 0usize;
        while let Some(pos) = find_word_from(lower, tool, from) {
            from = pos + tool.len().max(1);
            let end = pos + tool.len();
            if !tool_usage_ok(lower, tool, end) {
                continue;
            }
            let window = window_before(lower, pos, 28);
            if is_old_tech_context(window) {
                continue;
            }
            if best.as_ref().map(|(p, _, _)| pos < *p).unwrap_or(true) {
                best = Some((pos, domain, tool));
            }
            if is_new_tech_context(window)
                && best_new.as_ref().map(|(p, _, _)| pos < *p).unwrap_or(true)
            {
                best_new = Some((pos, domain, tool));
            }
        }
    }

    best_new
        .or(best)
        .map(|(_, domain, tool)| TechHit { domain, tool })
}

fn has_tech_framing(lower: &str) -> bool {
    [
        "prefer",
        "switched to",
        "switch to",
        "migrated to",
        "migrate to",
        "changed my mind",
        "instead of",
        "now use",
        "now using",
        "best for",
        "cleaner than",
        " over ",
        "no longer use",
        "started using",
        "love using",
        "moved to",
        "moved off",
        "going with",
    ]
    .iter()
    .any(|p| lower.contains(p))
}

// ---------------------------------------------------------------------------
// Rule 5: Relationship status
// ---------------------------------------------------------------------------

const RELATIONSHIP_PATTERNS: &[(&str, &str)] = &[
    ("we broke up", "broke_up"),
    ("i broke up with", "broke_up"),
    ("we are broken up", "broke_up"),
    ("we're broken up", "broke_up"),
    ("i got divorced", "divorced"),
    ("we got divorced", "divorced"),
    ("i'm divorced", "divorced"),
    ("im divorced", "divorced"),
    ("i am divorced", "divorced"),
    ("we got engaged", "engaged"),
    ("i got engaged", "engaged"),
    ("we're engaged", "engaged"),
    ("we are engaged", "engaged"),
    ("i'm engaged", "engaged"),
    ("im engaged", "engaged"),
    ("i am engaged", "engaged"),
    ("we got married", "married"),
    ("i got married", "married"),
    ("we're married", "married"),
    ("we are married", "married"),
    ("i'm married", "married"),
    ("im married", "married"),
    ("i am married", "married"),
    ("i'm now single", "single"),
    ("i'm single", "single"),
    ("im single", "single"),
    ("i am single", "single"),
];

fn extract_relationship(lower: &str) -> Option<String> {
    let mut best: Option<(usize, &'static str)> = None;
    for &(needle, status) in RELATIONSHIP_PATTERNS {
        let Some(pos) = find_phrase_from(lower, needle, 0) else {
            continue;
        };
        if negated_before(lower, pos) {
            continue;
        }
        if best.as_ref().map(|(p, _)| pos < *p).unwrap_or(true) {
            best = Some((pos, status));
        }
    }

    for cue in [
        "i'm dating ",
        "im dating ",
        "i am dating ",
        "now dating ",
        "started dating ",
    ] {
        let Some(pos) = find_phrase_from(lower, cue, 0) else {
            continue;
        };
        if negated_before(lower, pos) {
            continue;
        }
        let after = pos + cue.len();
        let end = clause_end(lower, after);
        if after >= end {
            continue;
        }
        let Some(name) = capture_phrase(&lower[after..end], 2) else {
            continue;
        };
        if best.as_ref().map(|(p, _)| pos < *p).unwrap_or(true) {
            return Some(format!("dating:{name}"));
        }
    }

    best.map(|(_, status)| status.to_string())
}

// ---------------------------------------------------------------------------
// Rule 6: Explicit replacement
// ---------------------------------------------------------------------------

fn push_target(out: &mut Vec<Vec<String>>, target: Vec<String>) {
    if target.is_empty() {
        return;
    }
    if !out.iter().any(|existing| existing == &target) {
        out.push(target);
    }
}

fn replacement_targets(lower: &str) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();

    for pos in all_phrase_positions(lower, "instead of ") {
        push_target(&mut out, capture_target(lower, pos + "instead of ".len()));
    }

    for cue in [
        "switched from ",
        "switch from ",
        "migrated from ",
        "migrate from ",
        "changed from ",
        "moved from ",
    ] {
        for pos in all_phrase_positions(lower, cue) {
            let after = pos + cue.len();
            let end = clause_end(lower, after);
            if after >= end {
                continue;
            }
            let clause = &lower[after..end];
            if let Some(offset) = clause.find(" to ") {
                push_target(&mut out, content_words(&clause[..offset]));
            }
        }
    }

    for pos in all_phrase_positions(lower, "replaced ") {
        let after = pos + "replaced ".len();
        let end = clause_end(lower, after);
        if after >= end {
            continue;
        }
        let clause = &lower[after..end];
        if let Some(offset) = clause.find(" with ") {
            push_target(&mut out, content_words(&clause[..offset]));
        }
    }

    for cue in [
        " over ",
        "cleaner than ",
        "simpler than ",
        "better than ",
        "faster than ",
    ] {
        for pos in all_phrase_positions(lower, cue) {
            push_target(&mut out, capture_target(lower, pos + cue.len()));
        }
    }

    for cue in [
        "no longer ",
        "stopped using ",
        "stopped ",
        "quit ",
        "canceled ",
        "cancelled ",
        "cancel ",
        "rescheduled ",
        "dropped ",
        "gave up ",
    ] {
        for pos in all_phrase_positions(lower, cue) {
            push_target(&mut out, capture_target(lower, pos + cue.len()));
        }
    }

    for cue in ["don't ", "dont ", "do not "] {
        for pos in all_phrase_positions(lower, cue) {
            let after = pos + cue.len();
            let end = clause_end(lower, after);
            if after >= end {
                continue;
            }
            let mut fragment = &lower[after..end];
            if let Some(offset) = fragment.find(" anymore") {
                fragment = &fragment[..offset];
            }
            if let Some(offset) = fragment.find(" any more") {
                fragment = &fragment[..offset];
            }
            push_target(&mut out, content_words(fragment));
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Rule 7: Polarity flip
// ---------------------------------------------------------------------------

struct PolarityHit {
    pos: usize,
    end: usize,
    positive: bool,
    target: Vec<String>,
}

const POSITIVE_VERBS: &[&str] = &[
    "love", "loves", "like", "likes", "prefer", "prefers", "enjoy", "enjoys",
];

const NEGATIVE_PHRASES: &[&str] = &[
    "can't stand",
    "cant stand",
    "cannot stand",
    "don't like",
    "dont like",
    "don't love",
    "dont love",
    "hate",
    "hates",
    "dislike",
    "dislikes",
];

fn target_after(lower: &str, from: usize) -> Vec<String> {
    if from >= lower.len() {
        return Vec::new();
    }
    let end = clause_end(lower, from);
    if from >= end {
        return Vec::new();
    }
    content_words(&lower[from..end])
}

fn collect_polarity_hits(lower: &str) -> Vec<PolarityHit> {
    let mut hits: Vec<PolarityHit> = Vec::new();
    let mut negative_spans: Vec<(usize, usize)> = Vec::new();

    for needle in NEGATIVE_PHRASES {
        let mut from = 0usize;
        while let Some(pos) = find_phrase_from(lower, needle, from) {
            from = pos + needle.len().max(1);
            let end = pos + needle.len();
            negative_spans.push((pos, end));
            hits.push(PolarityHit {
                pos,
                end,
                positive: false,
                target: target_after(lower, end),
            });
        }
    }

    for needle in POSITIVE_VERBS {
        let mut from = 0usize;
        while let Some(pos) = find_word_from(lower, needle, from) {
            from = pos + needle.len();
            if negative_spans
                .iter()
                .any(|&(start, end)| pos >= start && pos < end)
            {
                continue;
            }
            let before = window_before(lower, pos, 6);
            if before.contains("n't ") || before.contains("not ") {
                continue;
            }
            let end = pos + needle.len();
            hits.push(PolarityHit {
                pos,
                end,
                positive: true,
                target: target_after(lower, end),
            });
        }
    }

    hits.sort_by_key(|hit| hit.pos);
    hits
}

fn is_old_polarity_context(window: &str) -> bool {
    [
        "used to ",
        "previously ",
        "in the past ",
        "before i ",
        "as a kid",
        "when i was",
    ]
    .iter()
    .any(|m| window.contains(m))
}

fn is_new_polarity_context(window: &str) -> bool {
    has_word(window, "now")
        || has_word(window, "anymore")
        || has_word(window, "actually")
        || has_word(window, "lately")
        || has_word(window, "stopped")
        || window.contains("changed my mind")
        || window.contains("no longer")
        || window.contains("these days")
}

fn detect_incoming_polarity(lower: &str) -> Option<(Vec<String>, bool)> {
    let hits = collect_polarity_hits(lower);
    if hits.is_empty() {
        return None;
    }

    let mut chosen: Option<&PolarityHit> = None;
    for hit in &hits {
        let before = window_before(lower, hit.pos, 30);
        if is_old_polarity_context(&before) {
            continue;
        }
        if is_new_polarity_context(&before)
            || is_new_polarity_context(&window_after(lower, hit.end, 24))
        {
            chosen = Some(hit);
            break;
        }
    }

    let hit = chosen?;
    let mut target = hit.target.clone();
    if target.is_empty() {
        target = hits
            .iter()
            .find(|h| !h.target.is_empty())
            .map(|h| h.target.clone())
            .unwrap_or_default();
    }
    if target.is_empty() {
        return None;
    }
    Some((target, hit.positive))
}

fn polarity_of(lower: &str) -> Option<bool> {
    collect_polarity_hits(lower).first().map(|hit| hit.positive)
}

// ---------------------------------------------------------------------------
// Allergy safety
// ---------------------------------------------------------------------------

const ALLERGY_TERMS: &[&str] = &[
    "allergic",
    "allergy",
    "allergies",
    "intolerant",
    "anaphylaxis",
];

fn has_allergy_terms(lower: &str) -> bool {
    ALLERGY_TERMS.iter().any(|term| has_word(lower, term))
}

fn allergen_terms(lower: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for cue in [
        "allergic to ",
        "allergy to ",
        "intolerant to ",
        "intolerant of ",
        "anaphylaxis to ",
    ] {
        let mut from = 0usize;
        while let Some(pos) = find_phrase_from(lower, cue, from) {
            from = pos + cue.len().max(1);
            let after = pos + cue.len();
            let end = clause_end(lower, after);
            if after >= end {
                continue;
            }
            out.extend(content_words(&lower[after..end]).into_iter().take(3));
        }
    }
    out
}

fn allergy_negations(lower: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for cue in [
        "no longer allergic to ",
        "no longer intolerant to ",
        "not allergic to ",
        "no longer have allergies to ",
        "outgrew ",
        "cured of ",
    ] {
        let mut from = 0usize;
        while let Some(pos) = find_phrase_from(lower, cue, from) {
            from = pos + cue.len().max(1);
            let after = pos + cue.len();
            let end = clause_end(lower, after);
            if after >= end {
                continue;
            }
            out.extend(content_words(&lower[after..end]).into_iter().take(3));
        }
    }
    out
}

fn words_overlap(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    long.starts_with(short) && long.len() - short.len() <= 2
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(
        facet_id: &str,
        seq: i64,
        text: &str,
        speaker: &str,
        perspective: MemoryPerspective,
    ) -> ActiveFacetCandidate {
        ActiveFacetCandidate {
            facet_id: facet_id.to_string(),
            encounter_id: format!("enc-{seq}"),
            seq,
            text: text.to_string(),
            speaker: speaker.to_string(),
            perspective,
        }
    }

    fn run(
        text: &str,
        speaker: &str,
        candidates: &[ActiveFacetCandidate],
    ) -> Vec<ContradictionMatch> {
        find_contradicted_facets(text, speaker, MemoryPerspective::User, candidates)
    }

    #[test]
    fn contradiction_mode_roundtrip() {
        assert_eq!(ContradictionMode::default(), ContradictionMode::Auto);
        assert_eq!(ContradictionMode::Auto.as_str(), "auto");
        assert_eq!(ContradictionMode::Off.as_str(), "off");
        assert_eq!(ContradictionMode::from_str(" OFF "), ContradictionMode::Off);
        assert_eq!(
            ContradictionMode::from_str("disabled"),
            ContradictionMode::Off
        );
        assert_eq!(ContradictionMode::from_str("auto"), ContradictionMode::Auto);
        assert_eq!(ContradictionMode::from_str(""), ContradictionMode::Auto);
    }

    #[test]
    fn might_supersede_detects_state_flip_cues() {
        assert!(might_supersede_locally("I moved to Denver"));
        assert!(might_supersede_locally("I'm vegan now"));
        assert!(might_supersede_locally("I switched to Neovim"));
        assert!(might_supersede_locally("I'm married"));
        assert!(might_supersede_locally("I no longer use Postman"));
        assert!(might_supersede_locally("I cancelled my gym membership"));
        assert!(might_supersede_locally("I prefer typed REST over GraphQL"));
    }

    #[test]
    fn might_supersede_rejects_questions_and_chatter() {
        assert!(!might_supersede_locally("Are you vegetarian?"));
        assert!(!might_supersede_locally("What's the weather like today?"));
        assert!(!might_supersede_locally("The meeting is at noon"));
        assert!(!might_supersede_locally("Thanks, that sounds great"));
        assert!(!might_supersede_locally(""));
        assert!(!might_supersede_locally("   "));
    }

    #[test]
    fn might_supersede_stays_fast_on_repeated_calls() {
        let start = std::time::Instant::now();
        for _ in 0..5_000 {
            assert!(might_supersede_locally("Melanie: I just moved to Denver"));
            assert!(!might_supersede_locally("Are you vegetarian?"));
        }
        assert!(start.elapsed().as_secs() < 5);
    }

    #[test]
    fn residence_flip_seattle_to_denver() {
        let candidates = vec![cand(
            "f1",
            1,
            "I live in Seattle",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I moved from Seattle to Denver", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].facet_id, "f1");
        assert_eq!(out[0].encounter_id, "enc-1");
        assert!(out[0].reason.contains("denver"), "{}", out[0].reason);
    }

    #[test]
    fn residence_same_place_does_not_flip() {
        let candidates = vec![cand(
            "f1",
            1,
            "I live in Seattle",
            "Melanie",
            MemoryPerspective::User,
        )];
        assert!(run("I live in Seattle", "Melanie", &candidates).is_empty());
        assert!(run("I'm still in Seattle", "Melanie", &candidates).is_empty());
    }

    #[test]
    fn residence_move_back_austin_seattle_austin() {
        let candidates = vec![
            cand(
                "f1",
                1,
                "I live in Austin",
                "Melanie",
                MemoryPerspective::User,
            ),
            cand(
                "f2",
                2,
                "I live in Seattle",
                "Melanie",
                MemoryPerspective::User,
            ),
        ];
        let out = run("I just moved back to Austin", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].facet_id, "f2");
        assert!(out[0].reason.contains("austin"), "{}", out[0].reason);
    }

    #[test]
    fn compound_facets_only_residence_is_superseded() {
        let candidates = vec![
            cand(
                "f1",
                1,
                "I live in Seattle",
                "Melanie",
                MemoryPerspective::User,
            ),
            cand(
                "f2",
                2,
                "I'm allergic to tree nuts",
                "Melanie",
                MemoryPerspective::User,
            ),
            cand(
                "f3",
                3,
                "I'm training for a half-marathon",
                "Melanie",
                MemoryPerspective::User,
            ),
        ];
        let out = run("I moved from Seattle to Denver", "Melanie", &candidates);
        assert_eq!(out.len(), 1, "{:?}", out);
        assert_eq!(out[0].facet_id, "f1");
    }

    #[test]
    fn diet_flip_vegetarian_to_vegan() {
        let candidates = vec![cand(
            "f1",
            1,
            "I'm strictly vegetarian",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I'm vegan now", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("vegan"), "{}", out[0].reason);
        assert!(out[0].reason.contains("vegetarian"), "{}", out[0].reason);
    }

    #[test]
    fn diet_swap_never_touches_allergy_facet() {
        let candidates = vec![
            cand(
                "f1",
                1,
                "I'm allergic to dairy",
                "Melanie",
                MemoryPerspective::User,
            ),
            cand(
                "f2",
                2,
                "I'm vegetarian",
                "Melanie",
                MemoryPerspective::User,
            ),
        ];
        let out = run("I switched to vegan", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].facet_id, "f2");
    }

    #[test]
    fn employer_flip_google_to_stripe() {
        let candidates = vec![cand(
            "f1",
            1,
            "I work at Google",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I just joined Stripe", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("stripe"), "{}", out[0].reason);
    }

    #[test]
    fn employer_switch_jobs_cue() {
        let candidates = vec![cand(
            "f1",
            1,
            "I work for Notion",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I switched jobs to Figma", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("figma"), "{}", out[0].reason);
    }

    #[test]
    fn tech_editor_flip_vscode_to_neovim() {
        let candidates = vec![cand(
            "f1",
            1,
            "I prefer VS Code as my editor",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I switched to Neovim", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("neovim"), "{}", out[0].reason);
        assert!(out[0].reason.contains("editor"), "{}", out[0].reason);
    }

    #[test]
    fn tech_language_flip_rust_to_python() {
        let candidates = vec![cand(
            "f1",
            1,
            "I use Rust for everything",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I prefer Python for scripting now", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("python"), "{}", out[0].reason);
    }

    #[test]
    fn tech_requires_preference_framing() {
        let candidates = vec![cand(
            "f1",
            1,
            "I use Rust for everything",
            "Melanie",
            MemoryPerspective::User,
        )];
        assert!(run("Rust has great tooling", "Melanie", &candidates).is_empty());
    }

    #[test]
    fn tech_domains_do_not_cross_supersede() {
        let candidates = vec![cand(
            "f1",
            1,
            "I use Rust for everything",
            "Melanie",
            MemoryPerspective::User,
        )];
        assert!(run("I switched to Neovim", "Melanie", &candidates).is_empty());
    }

    #[test]
    fn agent_opinion_graphql_to_typed_rest() {
        let candidates = vec![cand(
            "f1",
            1,
            "GraphQL is the cleanest API style for me",
            "Agent",
            MemoryPerspective::AgentOpinion,
        )];
        let out = find_contradicted_facets(
            "Honestly I prefer typed REST over GraphQL now",
            "Agent",
            MemoryPerspective::AgentOpinion,
            &candidates,
        );
        assert_eq!(out.len(), 1, "{:?}", out);
        assert!(out[0].reason.contains("api_style"), "{}", out[0].reason);
        assert!(out[0].reason.contains("rest"), "{}", out[0].reason);
    }

    #[test]
    fn relationship_married_to_divorced() {
        let candidates = vec![cand(
            "f1",
            1,
            "I'm married",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I got divorced last month", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("divorced"), "{}", out[0].reason);
    }

    #[test]
    fn relationship_dating_flip() {
        let candidates = vec![cand(
            "f1",
            1,
            "I'm single",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I'm dating Alex now", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("dating:alex"), "{}", out[0].reason);
    }

    #[test]
    fn explicit_replacement_no_longer() {
        let candidates = vec![cand(
            "f1",
            1,
            "I drink coffee every morning",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I no longer drink coffee", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("coffee"), "{}", out[0].reason);
    }

    #[test]
    fn explicit_replacement_cancellation() {
        let candidates = vec![cand(
            "f1",
            1,
            "I use Jira daily",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I cancelled Jira", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("jira"), "{}", out[0].reason);
    }

    #[test]
    fn explicit_replacement_prefer_over() {
        let candidates = vec![cand(
            "f1",
            1,
            "I use YAML for config",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I prefer JSON over YAML now", "Melanie", &candidates);
        assert_eq!(out.len(), 1);
        assert!(out[0].reason.contains("yaml"), "{}", out[0].reason);
    }

    #[test]
    fn polarity_flip_love_to_hate() {
        let candidates = vec![cand(
            "f1",
            1,
            "I love oatmeal for breakfast",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run(
            "I used to love oatmeal, but now I hate it",
            "Melanie",
            &candidates,
        );
        assert_eq!(out.len(), 1, "{:?}", out);
        assert!(out[0].reason.contains("oatmeal"), "{}", out[0].reason);
    }

    #[test]
    fn polarity_requires_change_cue() {
        let candidates = vec![cand(
            "f1",
            1,
            "I love coffee",
            "Melanie",
            MemoryPerspective::User,
        )];
        assert!(run("I hate coffee", "Melanie", &candidates).is_empty());
        assert!(run("I love coffee", "Melanie", &candidates).is_empty());
    }

    #[test]
    fn speaker_lock_isolates_multi_speaker_dialogue() {
        let candidates = vec![
            cand(
                "f1",
                1,
                "I live in Seattle",
                "Melanie",
                MemoryPerspective::User,
            ),
            cand(
                "f2",
                2,
                "I live in Denver",
                "Caroline",
                MemoryPerspective::User,
            ),
        ];
        let out = find_contradicted_facets(
            "I'm moving to Austin",
            "Caroline",
            MemoryPerspective::User,
            &candidates,
        );
        assert_eq!(out.len(), 1, "{:?}", out);
        assert_eq!(out[0].facet_id, "f2");
    }

    #[test]
    fn perspective_lock_blocks_cross_perspective() {
        let candidates = vec![cand(
            "f1",
            1,
            "I live in Seattle",
            "Melanie",
            MemoryPerspective::AgentThought,
        )];
        assert!(run("I moved to Denver", "Melanie", &candidates).is_empty());
    }

    #[test]
    fn past_anecdote_guard_blocks_historical_move() {
        let candidates = vec![cand(
            "f1",
            1,
            "I live in Seattle",
            "Melanie",
            MemoryPerspective::User,
        )];
        assert!(might_supersede_locally("I moved from Sweden 4 years ago"));
        assert!(run("I moved from Sweden 4 years ago", "Melanie", &candidates).is_empty());
        assert!(run("I relocated to Denver back in 2021", "Melanie", &candidates).is_empty());
    }

    #[test]
    fn past_anecdote_guard_allows_recent_moves() {
        let candidates = vec![cand(
            "f1",
            1,
            "I live in Seattle",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("I relocated to Denver last week", "Melanie", &candidates);
        assert_eq!(out.len(), 1);

        let out = run(
            "I used to live in Seattle, now I live in Denver",
            "Melanie",
            &candidates,
        );
        assert_eq!(out.len(), 1, "{:?}", out);
    }

    #[test]
    fn question_and_hypothetical_are_rejected() {
        let candidates = vec![cand(
            "f1",
            1,
            "I live in Seattle",
            "Melanie",
            MemoryPerspective::User,
        )];
        assert!(run("What if I moved to Denver?", "Melanie", &candidates).is_empty());
        assert!(run("Maybe I should move to Denver", "Melanie", &candidates).is_empty());
        assert!(run("I wish I lived in Denver", "Melanie", &candidates).is_empty());
        assert!(run("Should I move to Denver?", "Melanie", &candidates).is_empty());
    }

    #[test]
    fn speaker_prefix_is_stripped_before_extraction() {
        let candidates = vec![cand(
            "f1",
            1,
            "Melanie: I live in Seattle",
            "Melanie",
            MemoryPerspective::User,
        )];
        let out = run("Melanie: I moved to Denver", "Melanie", &candidates);
        assert_eq!(out.len(), 1, "{:?}", out);
        assert!(out[0].reason.contains("denver"), "{}", out[0].reason);
    }

    #[test]
    fn allergy_lock_blocks_until_explicitly_negated() {
        let candidates = vec![cand(
            "f1",
            1,
            "I'm allergic to tree nuts",
            "Melanie",
            MemoryPerspective::User,
        )];
        assert!(run("I moved to Denver", "Melanie", &candidates).is_empty());
        assert!(run("I no longer eat tree nuts", "Melanie", &candidates).is_empty());

        let out = run(
            "I'm no longer allergic to tree nuts",
            "Melanie",
            &candidates,
        );
        assert_eq!(out.len(), 1, "{:?}", out);
        assert!(out[0].reason.contains("tree nuts"), "{}", out[0].reason);
    }

    #[test]
    fn empty_candidates_yield_nothing() {
        assert!(run("I moved to Denver", "Melanie", &[]).is_empty());
    }
}
