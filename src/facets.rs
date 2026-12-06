use serde::{Deserialize, Serialize};

use crate::index::{extract_entities, extract_terms};

/// An atomic semantic clause extracted from a potentially compound conversational turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitFacet {
    pub clause_index: usize,
    pub text: String,
    pub entities: Vec<String>,
    pub terms: Vec<String>,
}

/// Tracks an unresolved assistant/user proposal that may be resolved by a terse follow-up turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenFrame {
    pub proposal_encounter_id: String,
    pub role: String,
    pub speaker: String,
    pub text: String,
    pub created_at: String,
}

/// Outcome of resolving a terse follow-up turn against an [`OpenFrame`] offline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfflineResolution {
    Confirmed,
    Declined,
    Modified,
    Unknown,
}

const GENERAL_PROPOSAL_CUES: &[&str] = &[
    "would you like",
    "want me to",
    "shall i",
    "should we",
    "should i",
    "do you want",
    "remind you",
    "sound good",
    "how about",
    "let me know if",
    "can i ",
];

const OFFER_FUTURE_PREFIXES: &[&str] = &[
    "would you like me to ",
    "would you like to ",
    "want me to ",
    "shall i ",
    "should we ",
    "should i ",
    "do you want me to ",
    "do you want to ",
    "can i ",
    "could i ",
    "i can ",
    "i'll ",
    "i will ",
    "we can ",
    "we could ",
    "we'll ",
    "let's ",
    "lets ",
    "ready to ",
    "ready for me to ",
    "going to ",
    "want to ",
    "like to ",
    "need me to ",
    "let me ",
];

const PREDICATE_WORDS: &[&str] = &[
    "am",
    "i'm",
    "'m",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "i've",
    "we've",
    "i'll",
    "we'll",
    "i'd",
    "we're",
    "they're",
    "he's",
    "she's",
    "it's",
    "that's",
    "there's",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "can't",
    "cannot",
    "wouldn't",
    "shouldn't",
    "couldn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "haven't",
    "hasn't",
    "love",
    "loves",
    "loved",
    "like",
    "likes",
    "liked",
    "hate",
    "hates",
    "hated",
    "prefer",
    "prefers",
    "preferred",
    "allergic",
    "want",
    "wants",
    "wanted",
    "need",
    "needs",
    "needed",
    "plan",
    "plans",
    "planned",
    "planning",
    "ordered",
    "order",
    "moved",
    "move",
    "switched",
    "switch",
    "canceled",
    "cancelled",
    "cancel",
    "live",
    "lives",
    "lived",
    "living",
    "work",
    "works",
    "worked",
    "working",
    "own",
    "owns",
    "owned",
    "use",
    "uses",
    "used",
    "using",
    "never",
    "always",
    "usually",
    "often",
    "rarely",
    "currently",
    "enjoy",
    "enjoys",
    "enjoyed",
    "avoid",
    "avoids",
    "avoided",
    "dislike",
    "dislikes",
    "eat",
    "eats",
    "ate",
    "drink",
    "drinks",
    "drank",
    "take",
    "takes",
    "took",
    "go",
    "goes",
    "went",
    "going",
    "bought",
    "buy",
    "booked",
    "book",
    "scheduled",
    "schedule",
    "started",
    "start",
    "stopped",
    "stop",
    "quit",
    "joined",
    "join",
    "speak",
    "speaks",
    "play",
    "plays",
    "played",
    "build",
    "built",
    "building",
    "make",
    "made",
    "making",
    "keep",
    "kept",
    "feel",
    "feels",
    "felt",
    "know",
    "knew",
    "think",
    "thought",
    "decided",
    "decide",
    "chose",
    "choose",
    "studied",
    "study",
    "graduated",
    "born",
    "training",
    "trained",
];

/// Return `true` when `text` appears to leave an open proposal, offer, or question on the floor.
pub fn has_open_proposal(role: &str, text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.ends_with('?') {
        return true;
    }

    let lower = trimmed.to_lowercase();
    let is_assistant = role.eq_ignore_ascii_case("assistant");

    if GENERAL_PROPOSAL_CUES.iter().any(|cue| lower.contains(cue)) {
        return true;
    }

    if lower.starts_with("ready for me to ")
        || (is_assistant && lower.contains("ready for me to"))
    {
        return true;
    }

    // Match standalone "confirm" (not past-tense "confirmed") when offered or requested.
    if contains_word(&lower, "confirm")
        && (is_assistant
            || lower.contains("please confirm")
            || lower.contains("to confirm")
            || lower.contains("just confirm")
            || lower.contains("confirm if")
            || lower.contains("confirm whether")
            || lower.contains("confirm that"))
    {
        return true;
    }

    // Avoid false positives on past-tense statements like "I booked a flight":
    // only match "book " / "schedule " when role is "assistant" or framed as an offer/future prompt.
    for verb in ["book ", "schedule "] {
        if contains_word_prefix(&lower, verb)
            && (is_assistant || is_offer_or_future_framed(&lower, verb))
        {
            return true;
        }
    }

    false
}

/// True when `text` is terse enough to likely be a follow-up resolution (<= 6 words or <= 36 chars).
pub fn is_short_response(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.split_whitespace().count() <= 6 || trimmed.chars().count() <= 36
}

/// Classify a terse follow-up turn against an open frame without calling any LLM.
pub fn classify_offline_resolution(text: &str) -> OfflineResolution {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return OfflineResolution::Unknown;
    }

    let has_thumbs_up = trimmed.contains('👍');
    let words = normalize_words(trimmed);
    let words_no_apos: Vec<String> = words.iter().map(|w| w.replace('\'', "")).collect();
    let joined = words.join(" ");
    let joined_no_apos = words_no_apos.join(" ");

    // 1. Modification cues take precedence (e.g., "Yes, actually make it 8pm").
    let mod_words = ["actually", "instead", "rather"];
    let mod_phrases = ["make it", "change it", "move it", "push it"];
    if mod_words.iter().any(|w| has_word(&words, w))
        || mod_phrases.iter().any(|p| has_phrase(&joined, p))
        || (is_short_response(trimmed)
            && ((joined.starts_with("at ") && words.len() >= 2)
                || (joined.starts_with("on ") && words.len() >= 2 && joined != "on it")))
    {
        return OfflineResolution::Modified;
    }

    // 2. Negative cues checked before affirmative cues so "Don't do it" -> Declined.
    let neg_words = [
        "no",
        "nope",
        "nah",
        "don't",
        "dont",
        "cancel",
        "skip",
        "nevermind",
        "pass",
    ];
    let neg_phrases = ["never mind", "not now"];
    if neg_words
        .iter()
        .any(|w| has_word(&words, w) || has_word(&words_no_apos, w))
        || neg_phrases
            .iter()
            .any(|p| has_phrase(&joined, p) || has_phrase(&joined_no_apos, p))
    {
        return OfflineResolution::Declined;
    }

    // 3. Affirmative cues.
    let pos_words = [
        "ok",
        "okay",
        "k",
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "confirm",
        "confirmed",
    ];
    let pos_phrases = [
        "do it",
        "go ahead",
        "please do",
        "sounds good",
        "book it",
        "yes please",
    ];
    if has_thumbs_up
        || pos_words.iter().any(|w| has_word(&words, w))
        || pos_phrases.iter().any(|p| has_phrase(&joined, p))
    {
        return OfflineResolution::Confirmed;
    }

    OfflineResolution::Unknown
}

/// Deterministically split compound multi-clause turns into atomic clauses (<0.05ms, $0).
pub fn split_atomic_facets(text: &str) -> Vec<SplitFacet> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let sentences = split_sentences(trimmed);
    let mut clauses = Vec::new();
    for sent in sentences {
        let mut sub = split_compound_sentence(&sent);
        clauses.append(&mut sub);
    }

    if clauses.is_empty() {
        clauses.push(trimmed.to_string());
    }

    clauses
        .into_iter()
        .enumerate()
        .map(|(clause_index, clause_text)| {
            let entities = extract_entities(&clause_text);
            let terms = extract_terms(&clause_text);
            SplitFacet {
                clause_index,
                text: clause_text,
                entities,
                terms,
            }
        })
        .collect()
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .any(|tok| tok == word)
}

fn contains_word_prefix(haystack: &str, phrase_with_trailing_space: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(phrase_with_trailing_space) {
        let abs = start + pos;
        let boundary_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .map(|c| c.is_alphanumeric())
                .unwrap_or(false);
        if boundary_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn is_offer_or_future_framed(lower: &str, verb_with_space: &str) -> bool {
    let verb = verb_with_space.trim();
    if OFFER_FUTURE_PREFIXES.iter().any(|prefix| {
        lower.contains(&format!("{prefix}{verb} "))
            || (lower.contains(prefix) && contains_word_prefix(lower, verb_with_space))
    }) {
        return true;
    }
    // Check direct imperative at start of message, e.g. "Book the flight for Friday"
    lower.starts_with(verb_with_space)
}

fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .filter_map(|raw| {
            let cleaned: String = raw
                .to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '\'')
                .collect();
            let trimmed = cleaned.trim_matches('\'').to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        })
        .collect()
}

fn has_word(words: &[String], target: &str) -> bool {
    words.iter().any(|w| w == target)
}

fn has_phrase(joined_words: &str, phrase: &str) -> bool {
    if joined_words == phrase {
        return true;
    }
    if joined_words.starts_with(&format!("{phrase} "))
        || joined_words.ends_with(&format!(" {phrase}"))
    {
        return true;
    }
    joined_words.contains(&format!(" {phrase} "))
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            push_clean_clause(&mut out, &text[start..i]);
            start = i + 1;
            i += 1;
            continue;
        }
        if matches!(b, b'.' | b';' | b'!' | b'?') && i + 1 < bytes.len() && bytes[i + 1] == b' ' {
            // Keep '?' or '!'? Split cleanly on sentence boundary.
            push_clean_clause(&mut out, &text[start..i]);
            start = i + 2;
            i += 2;
            continue;
        }
        i += 1;
    }

    if start < text.len() {
        push_clean_clause(&mut out, &text[start..]);
    }
    out
}

fn push_clean_clause(out: &mut Vec<String>, raw: &str) {
    let cleaned = trim_leading_conjunction(raw.trim().trim_end_matches(['.', ';']).trim());
    if !cleaned.is_empty() {
        out.push(cleaned.to_string());
    }
}

fn trim_leading_conjunction(mut s: &str) -> &str {
    loop {
        s = s.trim();
        let rest = if s.get(..4).map(|p| p.eq_ignore_ascii_case("and ")) == Some(true) {
            &s[4..]
        } else if s.get(..4).map(|p| p.eq_ignore_ascii_case("but ")) == Some(true) {
            &s[4..]
        } else if s.get(..5).map(|p| p.eq_ignore_ascii_case("also ")) == Some(true) {
            &s[5..]
        } else {
            break;
        };
        let rest_trimmed = rest.trim();
        if rest_trimmed.is_empty() {
            break;
        }
        s = rest_trimmed;
    }
    s
}

fn split_compound_sentence(sentence: &str) -> Vec<String> {
    const DELIMS: &[(&str, bool)] = &[
        (", and ", false),
        (", but ", false),
        (", also ", false),
        (" and ", false),
        (" but ", false),
        (" also ", false),
        (", ", true),
    ];

    let mut result = Vec::new();
    let mut remaining = trim_leading_conjunction(sentence.trim());

    while !remaining.is_empty() {
        // Every DELIMS entry is lowercase ASCII, so ASCII-only lowercasing keeps byte indices 1:1
        // with `remaining` for ALL Unicode input. Full Unicode lowercasing can change byte length
        // (e.g. Turkish 'İ' -> "i̇"), which would desynchronize delimiter positions from the
        // original string and slice at the wrong offsets.
        let lower = remaining.to_ascii_lowercase();
        // Collect all candidate boundary positions sorted by byte offset (longest match wins at same pos).
        let mut candidates: Vec<(usize, usize, bool)> = Vec::new();
        for &(delim, is_plain_comma) in DELIMS {
            let mut search_from = 0usize;
            while let Some(rel) = lower[search_from..].find(delim) {
                let pos = search_from + rel;
                // Ensure UTF-8 char boundary alignment on `remaining` (ASCII delims preserve ASCII indices).
                if remaining.is_char_boundary(pos) && remaining.is_char_boundary(pos + delim.len())
                {
                    // Symmetric interval overlap, not a one-sided containment test: an enclosing
                    // match found later in DELIMS (e.g. " also " around a prior " and ") must
                    // also be rejected, otherwise candidates can overlap and the right-hand slice
                    // end falls behind its start.
                    let overlaps = candidates
                        .iter()
                        .any(|&(p, l, _)| pos < p + l && p < pos + delim.len());
                    if !overlaps {
                        candidates.push((pos, delim.len(), is_plain_comma));
                    }
                }
                search_from = pos + delim.len();
            }
        }
        candidates.sort_by_key(|&(pos, len, _)| (pos, std::cmp::Reverse(len)));

        let mut split_at: Option<(usize, usize)> = None;
        for idx in 0..candidates.len() {
            let (pos, dlen, is_plain_comma) = candidates[idx];
            let left = remaining[..pos].trim();
            // Evaluate right side up to the next candidate boundary so a downstream clause doesn't
            // trick us into splitting a short noun phrase like "cats and dogs, and I live in NYC"
            // or a noun list like "apples, bananas, and oranges".
            let right_start = pos + dlen;
            let next_pos = candidates
                .get(idx + 1)
                .map(|&(np, _, _)| np)
                .unwrap_or(remaining.len())
                .max(right_start);
            let right_immediate = remaining[right_start..next_pos].trim();

            let right_ok = if is_plain_comma {
                is_comma_split_clause(right_immediate)
            } else {
                is_independent_clause(right_immediate)
            };

            if is_independent_clause(left) && right_ok {
                split_at = Some((pos, dlen));
                break;
            }
        }

        if let Some((pos, dlen)) = split_at {
            let left = trim_leading_conjunction(
                remaining[..pos].trim().trim_end_matches([',', ';', '.']).trim(),
            );
            if !left.is_empty() {
                result.push(left.to_string());
            }
            remaining = trim_leading_conjunction(remaining[pos + dlen..].trim());
        } else {
            let tail = trim_leading_conjunction(
                remaining.trim().trim_end_matches(['.', ';']).trim(),
            );
            if !tail.is_empty() {
                result.push(tail.to_string());
            }
            break;
        }
    }

    result
}

fn is_independent_clause(clause: &str) -> bool {
    let words: Vec<&str> = clause.split_whitespace().collect();
    if words.len() < 3 {
        return false;
    }
    has_predicate_word(&words) && has_clause_cue(&words)
}

fn is_comma_split_clause(clause: &str) -> bool {
    let words: Vec<&str> = clause.split_whitespace().collect();
    if words.len() < 3 {
        return false;
    }
    if starts_with_subordinator(&words) {
        return false;
    }
    has_predicate_word(&words) && has_clause_cue(&words)
}

fn clean_token(raw: &str) -> String {
    raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_lowercase()
}

fn starts_with_subordinator(words: &[&str]) -> bool {
    const SUBORDINATORS: &[&str] = &[
        "so", "because", "which", "who", "whom", "whose", "where", "when", "while",
        "although", "though", "since", "unless", "until", "if",
    ];
    words
        .first()
        .map(|w| SUBORDINATORS.contains(&clean_token(w).as_str()))
        .unwrap_or(false)
}

fn has_clause_cue(words: &[&str]) -> bool {
    const SUBJECT_OR_COPULA_CUES: &[&str] = &[
        "i", "i'm", "i've", "i'll", "i'd",
        "we", "we're", "we've", "we'll", "we'd",
        "my", "our",
        "you", "you're", "you've", "you'll",
        "he", "he's", "she", "she's",
        "they", "they're", "they've", "they'll",
        "it's", "that's", "there's",
        "am", "is", "are", "was", "were",
        "have", "has", "had",
        "don't", "doesn't", "didn't", "won't", "can't", "cannot",
        "wouldn't", "shouldn't", "couldn't", "isn't", "aren't",
        "wasn't", "weren't", "haven't", "hasn't",
    ];
    const UNAMBIGUOUS_PREDICATE_CUES: &[&str] = &[
        "allergic", "training", "trained", "living", "working", "planning",
        "moving", "building", "making", "graduated", "born",
    ];
    const CLAUSE_ADVERB_PREFIXES: &[&str] = &[
        "severely", "strictly", "mostly", "also", "never", "always",
        "usually", "often", "rarely", "currently",
    ];

    if let Some(first) = words.first() {
        let first_clean = clean_token(first);
        if PREDICATE_WORDS.contains(&first_clean.as_str()) {
            return true;
        }
        if CLAUSE_ADVERB_PREFIXES.contains(&first_clean.as_str())
            && words
                .get(1)
                .map(|w| PREDICATE_WORDS.contains(&clean_token(w).as_str()))
                .unwrap_or(false)
        {
            return true;
        }
    }

    for raw in words {
        let cleaned = clean_token(raw);
        if cleaned.is_empty() {
            continue;
        }
        if SUBJECT_OR_COPULA_CUES.contains(&cleaned.as_str())
            || UNAMBIGUOUS_PREDICATE_CUES.contains(&cleaned.as_str())
            || cleaned.ends_with("'m")
            || cleaned.ends_with("'re")
            || cleaned.ends_with("'ve")
            || cleaned.ends_with("'ll")
        {
            return true;
        }
    }
    false
}

fn has_predicate_word(words: &[&str]) -> bool {
    for raw in words {
        let cleaned = clean_token(raw);
        if cleaned.is_empty() {
            continue;
        }
        if PREDICATE_WORDS.contains(&cleaned.as_str()) {
            return true;
        }
        if cleaned.ends_with("'m")
            || cleaned.ends_with("'re")
            || cleaned.ends_with("'ve")
            || cleaned.ends_with("'ll")
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_proposal_detects_questions_and_offers_without_past_tense_false_positives() {
        assert!(has_open_proposal("user", "Can we meet at 6pm?"));
        assert!(has_open_proposal(
            "assistant",
            "Would you like me to book the table for 7pm."
        ));
        assert!(has_open_proposal(
            "assistant",
            "I can schedule the dentist appointment for Tuesday."
        ));
        assert!(has_open_proposal(
            "user",
            "Let me know if you want to grab coffee"
        ));
        assert!(has_open_proposal(
            "assistant",
            "Please confirm your flight reservation."
        ));

        // Past-tense statements and acknowledgments must NOT trigger open proposals.
        assert!(!has_open_proposal("user", "I booked a flight to Tokyo."));
        assert!(!has_open_proposal("user", "I scheduled the meeting yesterday."));
        assert!(!has_open_proposal("user", "I confirmed the reservation."));
        assert!(!has_open_proposal("user", "Sounds good"));
        assert!(!has_open_proposal("user", ""));
    }

    #[test]
    fn short_response_threshold_matches_words_and_chars() {
        assert!(is_short_response("Yes"));
        assert!(is_short_response("Sounds good, book it please"));
        assert!(is_short_response("at 7pm tomorrow"));
        assert!(!is_short_response(
            "Actually I think we should probably wait until next month when everyone is back"
        ));
    }

    #[test]
    fn offline_resolution_classifies_confirm_decline_modify_and_unknown() {
        assert_eq!(classify_offline_resolution("Yes!"), OfflineResolution::Confirmed);
        assert_eq!(
            classify_offline_resolution("Sounds good, book it."),
            OfflineResolution::Confirmed
        );
        assert_eq!(classify_offline_resolution("👍"), OfflineResolution::Confirmed);
        assert_eq!(classify_offline_resolution("k"), OfflineResolution::Confirmed);

        assert_eq!(classify_offline_resolution("Nope"), OfflineResolution::Declined);
        assert_eq!(
            classify_offline_resolution("Don't do it"),
            OfflineResolution::Declined
        );
        assert_eq!(
            classify_offline_resolution("never mind, skip"),
            OfflineResolution::Declined
        );

        assert_eq!(
            classify_offline_resolution("Actually, make it 8pm"),
            OfflineResolution::Modified
        );
        assert_eq!(
            classify_offline_resolution("at 7:30pm"),
            OfflineResolution::Modified
        );
        assert_eq!(
            classify_offline_resolution("on Friday"),
            OfflineResolution::Modified
        );

        assert_eq!(
            classify_offline_resolution("I booked a hotel near downtown"),
            OfflineResolution::Unknown
        );
    }

    #[test]
    fn split_atomic_facets_splits_compound_clauses_and_preserves_noun_phrases() {
        let facets = split_atomic_facets(
            "I'm strictly vegetarian and severely allergic to shellfish.",
        );
        assert_eq!(facets.len(), 2);
        assert_eq!(facets[0].text, "I'm strictly vegetarian");
        assert_eq!(facets[1].text, "severely allergic to shellfish");
        assert!(facets[0].terms.contains(&"vegetarian".to_string()));
        assert!(facets[1].terms.contains(&"shellfish".to_string()));

        // Single-clause noun phrases stay intact
        let single1 = split_atomic_facets("I love Neapolitan pizza with fresh basil.");
        assert_eq!(single1.len(), 1);
        assert_eq!(single1[0].text, "I love Neapolitan pizza with fresh basil");

        let single2 = split_atomic_facets("I have cats and dogs.");
        assert_eq!(single2.len(), 1);
        assert_eq!(single2[0].text, "I have cats and dogs");

        // Mixed noun-phrase + independent clause preserves noun phrase and splits clause
        let mixed = split_atomic_facets("I have cats and dogs, and I live in Seattle.");
        assert_eq!(mixed.len(), 2);
        assert_eq!(mixed[0].text, "I have cats and dogs");
        assert_eq!(mixed[1].text, "I live in Seattle");
        assert!(mixed[1].entities.contains(&"seattle".to_string()));
    }

    #[test]
    fn split_atomic_facets_handles_multi_sentence_and_fallback() {
        let multi = split_atomic_facets(
            "My name is Alice. I work at Acme Corp; I also prefer dark mode.",
        );
        assert_eq!(multi.len(), 3);
        assert_eq!(multi[0].clause_index, 0);
        assert_eq!(multi[1].clause_index, 1);
        assert_eq!(multi[2].clause_index, 2);

        let fallback = split_atomic_facets("...");
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].text, "...");

        assert!(split_atomic_facets("   ").is_empty());
    }

    #[test]
    fn split_atomic_facets_decomposes_three_clause_comma_compounds_and_preserves_noun_lists() {
        let three = split_atomic_facets(
            "I live in Seattle, I'm allergic to tree nuts, and I'm training for a half-marathon",
        );
        assert_eq!(three.len(), 3);
        assert_eq!(three[0].text, "I live in Seattle");
        assert_eq!(three[1].text, "I'm allergic to tree nuts");
        assert_eq!(three[2].text, "I'm training for a half-marathon");
        assert_eq!(three[0].clause_index, 0);
        assert_eq!(three[1].clause_index, 1);
        assert_eq!(three[2].clause_index, 2);

        // Comma-separated clauses without conjunction + sentence-leading conjunction trimming
        let mixed = split_atomic_facets(
            "I live in Seattle. And I'm allergic to tree nuts; also I prefer oat milk.",
        );
        assert_eq!(mixed.len(), 3);
        assert_eq!(mixed[0].text, "I live in Seattle");
        assert_eq!(mixed[1].text, "I'm allergic to tree nuts");
        assert_eq!(mixed[2].text, "I prefer oat milk");

        // Noun / item lists MUST stay intact as 1 facet
        let apples = split_atomic_facets("I like apples, bananas, and oranges");
        assert_eq!(apples.len(), 1);
        assert_eq!(apples[0].text, "I like apples, bananas, and oranges");

        let groceries = split_atomic_facets("I bought milk, eggs, and bread");
        assert_eq!(groceries.len(), 1);
        assert_eq!(groceries[0].text, "I bought milk, eggs, and bread");

        let pizza = split_atomic_facets("Neapolitan sourdough pizza with fresh basil and garlic");
        assert_eq!(pizza.len(), 1);
        assert_eq!(
            pizza[0].text,
            "Neapolitan sourdough pizza with fresh basil and garlic"
        );

        let noun_adjuncts =
            split_atomic_facets("I bought heavy work boots, thick study guides, and soft play mats");
        assert_eq!(noun_adjuncts.len(), 1);
    }

    #[test]
    fn split_compound_sentence_handles_nested_also_and_overlap() {
        // Regression: " also and " makes the shorter " and " appear inside the longer
        // " also " match. The old one-sided overlap test kept both, so the right-hand slice for
        // the earlier candidate ended *behind* its start and panicked on a 596-char
        // LongMemEval turn (question_id "6b168ec8", corpus_id "sharegpt_mWhypBl_0").
        let facets = split_compound_sentence("I am affectionate also and I have two dogs");
        assert!(!facets.is_empty());
        let rejoined = facets.join(" | ");
        assert!(rejoined.contains("affectionate") && rejoined.contains("two dogs"));

        // Same overlap shape with the comma-led variants.
        let comma_also_and = split_compound_sentence(", also and I have two dogs");
        assert!(!comma_also_and.is_empty());
        let also_comma = split_compound_sentence("I am affectionate, also, I have two dogs");
        assert!(!also_comma.is_empty());
        assert!(also_comma.join(" | ").contains("two dogs"));

        // Long repeated pattern that previously produced an out-of-bounds slice.
        let long = format!(
            "I am affectionate also and I have two dogs. {}",
            "I am affectionate also and I have two dogs. ".repeat(40)
        );
        let long_facets = split_compound_sentence(&long);
        assert!(!long_facets.is_empty());
    }

    #[test]
    fn split_compound_sentence_preserves_indices_for_multibyte_uppercase() {
        // Turkish dotted capital I lowercases to two code points ("i\u{307}"), which used to
        // shift every subsequent byte index when scanning the Unicode-lowercased copy.
        let facets = split_compound_sentence("\u{130}stanbul is huge and I live in Berlin");
        assert!(facets.iter().any(|f| f.contains("Istanbul") || f.contains("stanbul")));
        assert!(facets.iter().any(|f| f.contains("Berlin")));
        assert_eq!(facets.join(" | ").matches("Berlin").count(), 1);

        // Greek final sigma / full-width and other multi-byte uppercase must not panic either.
        for sentence in [
            "\u{130}stanbul and \u{13f}\u{131}sel and I am hungry",
            "\u{c6}ble and \u{d8}re are fruits and I like them",
            "\u{1e9e}trasse is long and I walk it daily",
        ] {
            let out = split_compound_sentence(sentence);
            assert!(!out.is_empty(), "no facets for {sentence:?}");
        }
    }

    #[test]
    fn open_proposal_handles_realistic_assistant_followups() {
        assert!(has_open_proposal(
            "assistant",
            "Should I set a reminder for 8am tomorrow."
        ));
        assert!(has_open_proposal(
            "assistant",
            "Do you want me to add that to your calendar."
        ));
        assert!(has_open_proposal("assistant", "Shall I send the invite."));
        assert!(has_open_proposal(
            "assistant",
            "Ready for me to book the table."
        ));
        assert!(has_open_proposal("assistant", "Want me to double check."));
        assert!(!has_open_proposal(
            "user",
            "They were ready for me to finish yesterday."
        ));
    }
}
