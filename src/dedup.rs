//! Reconsolidation-aware deduplication and guarded near-duplicate detection.
//!
//! Exact duplicates collapse on a content hash. Near duplicates are admitted only
//! when four independent locks agree, so a paraphrased restatement reinforces the
//! existing memory while a changed number, entity, or polarity stays distinct.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// How aggressively a new memory is collapsed into an existing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DedupMode {
    /// Content hash first, then guarded near-duplicate detection.
    #[default]
    Reinforce,
    /// Content hash only; near duplicates are stored as distinct memories.
    ExactOnly,
    /// Deduplication disabled entirely.
    Off,
}

impl DedupMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Reinforce => "reinforce",
            Self::ExactOnly => "exact_only",
            Self::Off => "off",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "exact_only" | "exact" | "exact_hash" => Self::ExactOnly,
            "off" | "none" | "disabled" => Self::Off,
            _ => Self::Reinforce,
        }
    }
}

/// Which detection arm accepted a near-duplicate pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DedupMatchKind {
    ExactHash,
    NearLexical,
    NearDense,
}

/// Negation cues. Contractions expand to their multi-token form before matching,
/// so `don't` and `cannot` both surface `not`.
const NEGATION_CUES: &[&str] = &[
    "not",
    "no",
    "never",
    "cannot",
    "no longer",
    "anymore",
    "stopped",
    "quit",
    "avoid",
];

/// Negative-preference cues.
const NEGATIVE_PREFERENCE_CUES: &[&str] = &[
    "hate",
    "hates",
    "hated",
    "dislike",
    "dislikes",
    "despise",
    "can not stand",
];

/// Medical / allergy cues.
const MEDICAL_CUES: &[&str] = &[
    "allergic",
    "allergy",
    "allergies",
    "intolerant",
    "anaphylaxis",
];

/// Lowercase, drop apostrophes so contractions glue, map `&` to `and`, then split
/// on everything except alphanumerics, `@`, and hyphens between two alphanumeric
/// characters.
fn tokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut buf = String::new();

    for (index, &c) in chars.iter().enumerate() {
        match c {
            '\'' | '\u{2019}' => {}
            '&' => {
                if !buf.is_empty() {
                    out.push(std::mem::take(&mut buf));
                }
                out.push("and".to_string());
            }
            '-' => {
                let prev_alnum = matches!(buf.chars().last(), Some(p) if p.is_alphanumeric());
                let next_alnum = matches!(chars.get(index + 1), Some(n) if n.is_alphanumeric());
                if prev_alnum && next_alnum {
                    buf.push('-');
                } else if !buf.is_empty() {
                    out.push(std::mem::take(&mut buf));
                }
            }
            _ => {
                if c.is_alphanumeric() || c == '@' {
                    buf.push(c);
                } else if !buf.is_empty() {
                    out.push(std::mem::take(&mut buf));
                }
            }
        }
    }

    if !buf.is_empty() {
        out.push(buf);
    }

    expand_contractions(out)
}

/// Expand common contractions into their canonical multi-token form.
fn expand_contractions(tokens: Vec<String>) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    for token in tokens {
        match token.as_str() {
            "im" => out.extend(["i", "am"].map(String::from)),
            "ive" => out.extend(["i", "have"].map(String::from)),
            "youre" => out.extend(["you", "are"].map(String::from)),
            "dont" => out.extend(["do", "not"].map(String::from)),
            "doesnt" => out.extend(["does", "not"].map(String::from)),
            "didnt" => out.extend(["did", "not"].map(String::from)),
            "wont" => out.extend(["will", "not"].map(String::from)),
            "cant" | "cannot" => out.extend(["can", "not"].map(String::from)),
            "isnt" => out.extend(["is", "not"].map(String::from)),
            "arent" => out.extend(["are", "not"].map(String::from)),
            "wasnt" => out.extend(["was", "not"].map(String::from)),
            "werent" => out.extend(["were", "not"].map(String::from)),
            "couldnt" => out.extend(["could", "not"].map(String::from)),
            "wouldnt" => out.extend(["would", "not"].map(String::from)),
            "shouldnt" => out.extend(["should", "not"].map(String::from)),
            _ => out.push(token),
        }
    }
    out
}

/// Canonical text form used for hashing and term overlap.
pub fn normalize_for_dedup(text: &str) -> String {
    tokenize(text).join(" ")
}

/// Stable content hash over the identity facets of a memory.
pub fn compute_content_hash(
    namespace: &str,
    perspective: &str,
    speaker: &str,
    effective_text: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(namespace.trim().as_bytes());
    hasher.update([0u8]);
    hasher.update(perspective.as_bytes());
    hasher.update([0u8]);
    hasher.update(speaker.trim().to_lowercase().as_bytes());
    hasher.update([0u8]);
    hasher.update(normalize_for_dedup(effective_text).as_bytes());

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// Split a 64-bit SimHash into four 16-bit band keys for candidate lookup.
pub fn simhash_bands(simhash: u64) -> [u16; 4] {
    [
        (simhash & 0xffff) as u16,
        ((simhash >> 16) & 0xffff) as u16,
        ((simhash >> 32) & 0xffff) as u16,
        ((simhash >> 48) & 0xffff) as u16,
    ]
}

/// Ordered multiset of tokens carrying at least one ASCII digit.
pub fn extract_numeric_signature(text: &str) -> Vec<String> {
    tokenize(text)
        .into_iter()
        .filter(|token| token.chars().any(|c| c.is_ascii_digit()))
        .collect()
}

/// Bit flags describing negation, negative preference, and medical constraints.
pub fn extract_polarity_flags(text: &str) -> u8 {
    let padded = format!(" {} ", tokenize(text).join(" "));
    let contains = |cue: &str| padded.contains(&format!(" {cue} "));

    let mut flags = 0u8;
    if NEGATION_CUES.iter().any(|cue| contains(cue)) {
        flags |= 1;
    }
    if NEGATIVE_PREFERENCE_CUES.iter().any(|cue| contains(cue)) {
        flags |= 2;
    }
    if MEDICAL_CUES.iter().any(|cue| contains(cue)) {
        flags |= 4;
    }
    flags
}

fn stem(token: &str) -> &str {
    if !token.is_ascii() {
        return token;
    }
    for suffix in ["ing", "ed", "es", "s"] {
        if token.len() >= suffix.len() + 3 && token.ends_with(suffix) {
            return &token[..token.len() - suffix.len()];
        }
    }
    token
}

/// Jaccard overlap of stemmed, deduplicated token sets.
pub fn token_jaccard(a: &[String], b: &[String]) -> f64 {
    let left: HashSet<&str> = a.iter().map(|token| stem(token)).collect();
    let right: HashSet<&str> = b.iter().map(|token| stem(token)).collect();

    if left.is_empty() && right.is_empty() {
        return 0.0;
    }

    let intersection = left.intersection(&right).count();
    let union = left.union(&right).count();
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

fn normalized_entities(entities: &[String]) -> Vec<String> {
    let mut out: Vec<String> = entities
        .iter()
        .map(|entity| entity.trim().to_lowercase())
        .filter(|entity| !entity.is_empty())
        .collect();
    out.sort();
    out.dedup();
    out
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let x = *x as f64;
        let y = *y as f64;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a <= 0.0 || norm_b <= 0.0 {
        return 0.0;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt())
}

/// Decide whether `incoming_text` restates the candidate closely enough to
/// reinforce it.
///
/// Every lock must pass before either similarity arm is considered, so a changed
/// identifier, entity, or polarity never collapses into an existing memory.
#[allow(clippy::too_many_arguments)]
pub fn is_near_duplicate(
    incoming_text: &str,
    incoming_terms: &[String],
    incoming_entities: &[String],
    incoming_simhash: u64,
    incoming_emb: Option<&[f32]>,
    cand_text: &str,
    cand_terms: &[String],
    cand_entities: &[String],
    cand_simhash: u64,
    cand_emb: Option<&[f32]>,
) -> Option<(DedupMatchKind, f64)> {
    let incoming_words = incoming_text.split_whitespace().count();
    let cand_words = cand_text.split_whitespace().count();
    if incoming_words < 4 || cand_words < 4 {
        return None;
    }

    let min_words = incoming_words.min(cand_words) as f64;
    let max_words = incoming_words.max(cand_words) as f64;
    if max_words == 0.0 || min_words / max_words < 0.55 {
        return None;
    }

    if extract_numeric_signature(incoming_text) != extract_numeric_signature(cand_text) {
        return None;
    }

    if normalized_entities(incoming_entities) != normalized_entities(cand_entities) {
        return None;
    }

    if extract_polarity_flags(incoming_text) != extract_polarity_flags(cand_text) {
        return None;
    }

    let jaccard = token_jaccard(incoming_terms, cand_terms);
    let distance = (incoming_simhash ^ cand_simhash).count_ones();
    if distance <= 6 && jaccard >= 0.80 {
        return Some((DedupMatchKind::NearLexical, jaccard));
    }

    if let (Some(left), Some(right)) = (incoming_emb, cand_emb) {
        if !left.is_empty() && left.len() == right.len() {
            let cos = cosine_similarity(left, right);
            if cos >= 0.93 && jaccard >= 0.45 {
                return Some((DedupMatchKind::NearDense, cos));
            }
        }
    }

    None
}

/// Small, diminishing-returns salience bump for a reinforced memory.
pub fn reinforced_salience(current: f64, new_mention_count: usize) -> f64 {
    (current + 0.08 / (1.0 + 0.35 * (new_mention_count as f64))).min(0.99)
}

/// Promote a tier once a memory has been restated often enough.
pub fn reinforced_tier(
    current: crate::model::MemoryTier,
    new_mention_count: usize,
) -> crate::model::MemoryTier {
    use crate::model::MemoryTier;

    match current {
        MemoryTier::Passing if new_mention_count >= 2 => MemoryTier::Standard,
        MemoryTier::Standard if new_mention_count >= 3 => MemoryTier::Core,
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cortex::simhash_64;
    use crate::model::MemoryTier;

    fn terms(text: &str) -> Vec<String> {
        normalize_for_dedup(text)
            .split_whitespace()
            .map(str::to_string)
            .collect()
    }

    fn owned(entities: &[&str]) -> Vec<String> {
        entities.iter().map(|e| e.to_string()).collect()
    }

    fn check(
        incoming: &str,
        cand: &str,
        incoming_entities: &[&str],
        cand_entities: &[&str],
        incoming_emb: Option<&[f32]>,
        cand_emb: Option<&[f32]>,
    ) -> Option<(DedupMatchKind, f64)> {
        let incoming_terms = terms(incoming);
        let cand_terms = terms(cand);
        is_near_duplicate(
            incoming,
            &incoming_terms,
            &owned(incoming_entities),
            simhash_64(&incoming_terms),
            incoming_emb,
            cand,
            &cand_terms,
            &owned(cand_entities),
            simhash_64(&cand_terms),
            cand_emb,
        )
    }

    #[test]
    fn content_hash_is_deterministic_and_hex() {
        let a = compute_content_hash("user", "user", "Alice", "Loves hiking on Sundays.");
        let b = compute_content_hash("user", "user", "Alice", "Loves hiking on Sundays.");
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn normalize_strips_punctuation_and_collapses_whitespace() {
        assert_eq!(normalize_for_dedup("  Hello,   WORLD!!  "), "hello world");
        assert_eq!(
            normalize_for_dedup("Pizzeria 12 -- open late..."),
            "pizzeria 12 open late"
        );
    }

    #[test]
    fn normalize_keeps_internal_hyphens() {
        assert_eq!(
            normalize_for_dedup("Piece eng-4092 logged error E-103"),
            "piece eng-4092 logged error e-103"
        );
        assert_eq!(normalize_for_dedup("well - known"), "well known");
    }

    #[test]
    fn hash_isolates_namespace() {
        let a = compute_content_hash("alpha", "user", "alice", "same text here");
        let b = compute_content_hash("beta", "user", "alice", "same text here");
        assert_ne!(a, b);
    }

    #[test]
    fn hash_isolates_perspective() {
        let a = compute_content_hash("ns", "user", "alice", "same text here");
        let b = compute_content_hash("ns", "agent", "alice", "same text here");
        assert_ne!(a, b);
    }

    #[test]
    fn hash_isolates_speaker() {
        let a = compute_content_hash("ns", "user", "alice", "same text here");
        let b = compute_content_hash("ns", "user", "bob", "same text here");
        assert_ne!(a, b);
    }

    #[test]
    fn hash_ignores_speaker_case_and_padding() {
        let a = compute_content_hash(" ns ", "user", "  ALICE  ", "Same   Text...");
        let b = compute_content_hash("ns", "user", "alice", "same text");
        assert_eq!(a, b);
    }

    #[test]
    fn simhash_bands_split_into_four() {
        assert_eq!(
            simhash_bands(0x0001_0002_0003_0004),
            [0x0004, 0x0003, 0x0002, 0x0001]
        );
        assert_eq!(simhash_bands(u64::MAX), [0xffff, 0xffff, 0xffff, 0xffff]);
    }

    #[test]
    fn dedup_mode_roundtrips() {
        assert_eq!(DedupMode::default(), DedupMode::Reinforce);
        for mode in [DedupMode::Reinforce, DedupMode::ExactOnly, DedupMode::Off] {
            assert_eq!(DedupMode::from_str(mode.as_str()), mode);
        }
        assert_eq!(DedupMode::from_str("unknown"), DedupMode::Reinforce);
    }

    #[test]
    fn near_lexical_paraphrase_matches() {
        let hit = check(
            "I am allergic to peanuts and tree nuts",
            "I'm allergic to peanuts & tree nuts!",
            &[],
            &[],
            None,
            None,
        );
        let (kind, score) = hit.expect("paraphrase should reinforce");
        assert_eq!(kind, DedupMatchKind::NearLexical);
        assert!(score >= 0.80, "score was {score}");
    }

    #[test]
    fn near_dense_matches_when_embeddings_align() {
        let incoming_emb = [0.6f32, 0.8f32];
        let cand_emb = [0.8f32, 0.6f32];
        let hit = check(
            "The quarterly report covers revenue growth and hiring plans",
            "The quarterly report covers revenue growth but omits hiring plans",
            &[],
            &[],
            Some(&incoming_emb),
            Some(&cand_emb),
        );
        let (kind, score) = hit.expect("aligned embeddings should reinforce");
        assert_eq!(kind, DedupMatchKind::NearDense);
        assert!(score >= 0.93, "score was {score}");
    }

    #[test]
    fn near_dense_requires_lexical_support() {
        let emb = [1.0f32, 0.0f32];
        let incoming_terms = vec!["alpha".to_string(), "beta".to_string()];
        let cand_terms = vec!["gamma".to_string(), "delta".to_string()];
        let result = is_near_duplicate(
            "The quarterly report covers revenue growth and hiring plans",
            &incoming_terms,
            &[],
            simhash_64(&incoming_terms),
            Some(&emb),
            "The quarterly report covers revenue growth but omits hiring plans",
            &cand_terms,
            &[],
            simhash_64(&cand_terms),
            Some(&emb),
        );
        assert_eq!(result, None);
    }

    #[test]
    fn near_dense_requires_equal_length_embeddings() {
        let incoming_emb = [1.0f32, 0.0f32];
        let cand_emb = [1.0f32, 0.0f32, 0.0f32];
        let hit = check(
            "The quarterly report covers revenue growth and hiring plans",
            "The quarterly report covers revenue growth but omits hiring plans",
            &[],
            &[],
            Some(&incoming_emb),
            Some(&cand_emb),
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn number_lock_rejects_note_index_swap() {
        let hit = check(
            "Helios project note 0 mentions ClickHouse rollout detail 0",
            "Helios project note 1 mentions ClickHouse rollout detail 1",
            &[],
            &[],
            None,
            None,
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn number_lock_rejects_venue_swap() {
        let hit = check(
            "We ate at Pizzeria-0 downtown on Friday night",
            "We ate at Pizzeria-1 downtown on Friday night",
            &[],
            &[],
            None,
            None,
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn number_lock_rejects_error_code_swap() {
        let hit = check(
            "The deployment error E-101 blocked the staging release",
            "The deployment error E-102 blocked the staging release",
            &[],
            &[],
            None,
            None,
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn numeric_signature_preserves_order_and_duplicates() {
        assert_eq!(
            extract_numeric_signature("Deployment E-101 cost $42 at Pizzeria-0"),
            vec![
                "e-101".to_string(),
                "42".to_string(),
                "pizzeria-0".to_string()
            ]
        );
        assert_ne!(
            extract_numeric_signature("note 0 then detail 1"),
            extract_numeric_signature("note 1 then detail 0")
        );
    }

    #[test]
    fn entity_lock_rejects_city_swap() {
        let hit = check(
            "I moved to Austin last spring",
            "I moved to Boston last spring",
            &["Austin"],
            &["Boston"],
            None,
            None,
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn entity_lock_ignores_case_and_duplicates() {
        let hit = check(
            "I moved to Austin last spring",
            "I moved to austin last spring",
            &["Austin", "austin"],
            &["AUSTIN"],
            None,
            None,
        );
        assert!(hit.is_some());
    }

    #[test]
    fn polarity_lock_rejects_negation() {
        let hit = check(
            "I really love eating shellfish at restaurants",
            "I don't love eating shellfish at restaurants",
            &[],
            &[],
            None,
            None,
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn polarity_flags_capture_each_class() {
        assert_eq!(extract_polarity_flags("I am allergic to shellfish"), 4);
        assert_eq!(extract_polarity_flags("I hate mushrooms"), 2);
        assert_eq!(extract_polarity_flags("I don't eat mushrooms"), 1);
        assert_eq!(extract_polarity_flags("I no longer work there"), 1);
        assert_eq!(extract_polarity_flags("I love mushrooms"), 0);
    }

    #[test]
    fn polarity_lock_separates_medical_from_neutral() {
        let hit = check(
            "I am allergic to peanuts and tree nuts",
            "I enjoy peanuts and tree nuts",
            &[],
            &[],
            None,
            None,
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn distinct_multi_paragraph_texts_stay_distinct() {
        let left = "Quarterly planning memo covers the Helios project migration timeline, \
                    staffing, and the two vendor reviews scheduled before launch.";
        let right = "Weekend travel notes cover the Portland food crawl itinerary, the \
                     tucked-away bakery, and the three museums worth revisiting.";
        assert_eq!(check(left, right, &[], &[], None, None), None);
    }

    #[test]
    fn short_texts_are_never_near_duplicates() {
        let hit = check(
            "allergic to peanuts",
            "allergic to tree nuts",
            &[],
            &[],
            None,
            None,
        );
        assert_eq!(hit, None);
    }

    #[test]
    fn length_ratio_guard_rejects_skewed_lengths() {
        let long = "the quarterly report covers revenue growth hiring plans and headcount \
                    projections across every regional office for the next fiscal year";
        let short = "the quarterly report covers revenue growth and hiring plans";
        assert_eq!(check(long, short, &[], &[], None, None), None);
    }

    #[test]
    fn token_jaccard_stems_and_dedups() {
        let a = vec![
            "peanuts".to_string(),
            "peanut".to_string(),
            "peanuts".to_string(),
        ];
        let b = vec!["peanut".to_string()];
        assert!((token_jaccard(&a, &b) - 1.0).abs() < 1e-9);

        let empty: Vec<String> = Vec::new();
        assert_eq!(token_jaccard(&empty, &empty), 0.0);
    }

    #[test]
    fn reinforced_salience_has_diminishing_returns() {
        let first = reinforced_salience(0.5, 1);
        let tenth = reinforced_salience(0.5, 10);
        assert!(first > tenth, "{first} should exceed {tenth}");
        assert!(reinforced_salience(0.98, 0) <= 0.99);
        assert!(reinforced_salience(0.5, 0) > 0.5);
    }

    #[test]
    fn reinforced_tier_promotes_on_repetition() {
        assert_eq!(reinforced_tier(MemoryTier::Passing, 1), MemoryTier::Passing);
        assert_eq!(
            reinforced_tier(MemoryTier::Passing, 2),
            MemoryTier::Standard
        );
        assert_eq!(
            reinforced_tier(MemoryTier::Standard, 2),
            MemoryTier::Standard
        );
        assert_eq!(reinforced_tier(MemoryTier::Standard, 3), MemoryTier::Core);
        assert_eq!(reinforced_tier(MemoryTier::Core, 9), MemoryTier::Core);
        assert_eq!(reinforced_tier(MemoryTier::Noise, 9), MemoryTier::Noise);
    }
}
