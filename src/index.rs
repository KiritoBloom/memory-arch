use std::collections::HashSet;

const STOP_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "will", "would", "could", "should", "may", "might", "can", "i", "me", "my",
    "we", "our", "you", "your", "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "this", "that", "these", "those", "what", "which", "who", "whom", "where", "when",
    "why", "how", "about", "into", "through", "during", "before", "after", "above", "below",
    "up", "down", "out", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "so", "than", "too", "very", "just", "now", "tell", "remember",
    "know", "think", "mentioned", "said", "talked", "something", "anything", "stuff", "thing",
];

const TRIVIAL_NOISE: &[&str] = &[
    "ok", "okay", "k", "kk", "yes", "yeah", "yep", "yup", "no", "nope", "nah", "sure", "thanks",
    "thank you", "thx", "ty", "lol", "lmao", "haha", "hahaha", "cool", "nice", "great", "awesome",
    "sounds good", "got it", "gotcha", "alright", "fine", "right", "true", "hi", "hello", "hey",
    "bye", "goodbye", "good morning", "good night", "gm", "gn", "np", "yw", "welcome", "hmm",
    "huh", "oh", "ah", "wow", "whoa", "interesting", "fair enough", "makes sense", "agreed",
    "thanks so much", "thank you so much", "haha yeah", "haha yeah totally", "sounds good to me",
    "no problem", "no problem at all", "youre welcome", "got it thanks", "see you later",
    "see you tomorrow", "good morning everyone", "hey how are you", "hey how are you doing",
    "sure thing", "appreciate it", "my pleasure", "all good", "will do", "talk soon", "take care",
    "cheers",
];

/// Fast deterministic pre-filter: returns `true` ONLY for obvious zero-information chatter
/// so we don't spend even $0.00002 calling Jev on "ok" or "thanks!".
/// Anything ambiguous (like "I'm bored" or "pizza sounds nice") returns `false` and goes to Jev.
pub fn is_trivial_noise(text: &str) -> bool {
    let cleaned: String = text
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return true;
    }
    if TRIVIAL_NOISE.contains(&collapsed.as_str()) {
        return true;
    }
    // Single 1-2 character interjection with no digits
    collapsed.len() <= 2 && !collapsed.chars().any(|c| c.is_ascii_digit())
}

/// Tokenize into normalized lowercase terms, stripping stop words.
pub fn extract_terms(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '@') {
        let term = raw.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
        if term.len() < 2 || is_stop_word(&term) {
            continue;
        }
        if seen.insert(term.clone()) {
            out.push(term);
        }
    }
    out
}

/// Stop-word test without building the lookup set on every call.
///
/// `extract_terms` runs several times per ingested turn, so a compile-time match beats
/// allocating and hashing a fresh 120-entry `HashSet` each time.
fn is_stop_word(term: &str) -> bool {
    matches!(
        term,
        "a" | "an" | "the" | "and" | "or" | "but" | "in" | "on" | "at" | "to" | "for" | "of"
            | "with" | "by" | "from" | "is" | "are" | "was" | "were" | "be" | "been" | "being"
            | "have" | "has" | "had" | "do" | "does" | "did" | "will" | "would" | "could"
            | "should" | "may" | "might" | "can" | "i" | "me" | "my" | "we" | "our" | "you"
            | "your" | "he" | "him" | "his" | "she" | "her" | "it" | "its" | "they" | "them"
            | "their" | "this" | "that" | "these" | "those" | "what" | "which" | "who" | "whom"
            | "where" | "when" | "why" | "how" | "about" | "into" | "through" | "during"
            | "before" | "after" | "above" | "below" | "up" | "down" | "out" | "off" | "over"
            | "under" | "again" | "further" | "then" | "once" | "here" | "there" | "all" | "any"
            | "both" | "each" | "few" | "more" | "most" | "other" | "some" | "such" | "only"
            | "own" | "same" | "so" | "than" | "too" | "very" | "just" | "now" | "tell"
            | "remember" | "know" | "think" | "mentioned" | "said" | "talked" | "something"
            | "anything" | "stuff" | "thing"
    )
}

/// Extract high-signal entities: capitalized proper nouns (mid-sentence or multi-word),
/// emails, URLs, handles, codes/IDs (alphanumeric with digits), and ISO dates.
pub fn extract_entities(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    let tokens: Vec<&str> = text.split_whitespace().collect();
    for (idx, raw) in tokens.iter().enumerate() {
        let trimmed = raw.trim_matches(|c: char| {
            matches!(c, ',' | '.' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']')
        });
        if trimmed.len() < 2 {
            continue;
        }

        // Identifiers / codes / emails / handles / numbers with context
        let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
        let has_alpha = trimmed.chars().any(|c| c.is_alphabetic());
        let is_code_or_id = (has_digit && has_alpha && trimmed.len() >= 4)
            || trimmed.contains('@')
            || trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || (trimmed.len() == 10
                && trimmed.chars().nth(4) == Some('-')
                && trimmed.chars().nth(7) == Some('-'));

        if is_code_or_id {
            let norm = trimmed.to_lowercase();
            if seen.insert(norm.clone()) {
                out.push(norm);
            }
            continue;
        }

        // Proper nouns: capitalized word not at start of sentence (or all-caps acronym >= 2 chars)
        let prev_ended_sentence = idx == 0
            || tokens[idx - 1].ends_with('.')
            || tokens[idx - 1].ends_with('!')
            || tokens[idx - 1].ends_with('?');
        let first_upper = trimmed
            .chars()
            .next()
            .map(|c| c.is_uppercase())
            .unwrap_or(false);
        let all_upper = trimmed.len() >= 2
            && trimmed.len() <= 8
            && trimmed.chars().all(|c| c.is_uppercase() || c.is_ascii_digit());

        if all_upper || (first_upper && !prev_ended_sentence && trimmed.len() >= 3) {
            let norm = trimmed.to_lowercase();
            if !STOP_WORDS.contains(&norm.as_str()) && seen.insert(norm.clone()) {
                out.push(norm);
            }
        }
    }
    out
}

/// Extract character trigrams for fast typo-tolerant & identifier fuzzy matching.
pub fn extract_trigrams(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for term in extract_terms(text) {
        let chars: Vec<char> = term.chars().collect();
        if chars.len() < 3 {
            continue;
        }
        for win in chars.windows(3) {
            let tri: String = win.iter().collect();
            if seen.insert(tri.clone()) {
                out.push(tri);
            }
        }
    }
    out
}

/// Build an FTS5 OR-query safely escaped from normalized terms.
pub fn build_fts_query(terms: &[String]) -> Option<String> {
    if terms.is_empty() {
        return None;
    }
    let parts: Vec<String> = terms
        .iter()
        .take(12)
        .map(|t| format!("\"{}\"", t.replace('"', "")))
        .collect();
    Some(parts.join(" OR "))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectAddress {
    EncounterId(String),
    ShelfPath(String),
    VaultSlug(String),
}

/// Detect if the query is a direct library address (handled in < 0.5ms by Rust with $0 Jev cost).
pub fn parse_direct_address(query: &str) -> Option<DirectAddress> {
    let q = query.trim();
    if let Some(rest) = q.strip_prefix("id:") {
        let id = rest.trim();
        if !id.is_empty() {
            return Some(DirectAddress::EncounterId(id.to_string()));
        }
    }
    if let Some(rest) = q.strip_prefix("shelf:") {
        let path = rest.trim().to_lowercase();
        if path.contains('/') {
            return Some(DirectAddress::ShelfPath(path));
        }
    }
    if let Some(rest) = q.strip_prefix("vault:") {
        let path = rest.trim().to_lowercase();
        if path.contains('/') {
            return Some(DirectAddress::ShelfPath(path));
        } else if !path.is_empty() {
            return Some(DirectAddress::VaultSlug(path));
        }
    }
    None
}

/// Heuristic: does this query contain an exact code/identifier (e.g. "PRJ-4092", "order-8821", email)?
pub fn extract_identifiers(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|raw| {
            raw.trim_matches(|c: char| {
                matches!(c, ',' | '.' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')')
            })
        })
        .filter(|t| {
            let has_digit = t.chars().any(|c| c.is_ascii_digit());
            let has_alpha = t.chars().any(|c| c.is_alphabetic());
            (t.len() >= 5 && has_digit && has_alpha) || t.contains('@')
        })
        .map(|t| t.to_lowercase())
        .collect()
}
