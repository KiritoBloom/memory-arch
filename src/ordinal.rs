use std::collections::HashSet;

/// Which occurrence a query points at, relative to the start or the end of a sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrdinalTarget {
    /// 1-based index from the oldest occurrence.
    NthFromStart(usize),
    /// Distance from the newest occurrence: `1` is the last/latest, `2` the penultimate.
    Last(usize),
    /// The event immediately preceding an explicit chronological anchor.
    BeforeAnchor,
    /// The event immediately following an explicit chronological anchor.
    AfterAnchor,
}

/// A resolved ordinal query: which occurrence is targeted plus the semantic focus it applies to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrdinalQuery {
    pub target: OrdinalTarget,
    pub focus_phrase: String,
    pub focus_terms: Vec<String>,
    pub is_explicit_indexed: bool,
}

const MAX_ORDINAL: usize = 50;

const DETERMINERS: &[&str] = &["the", "my", "our", "his", "her", "their", "your"];

const MONTHS: &[&str] = &[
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

const NON_OCCURRENCE_NOUNS: &[&str] = &[
    "birthday",
    "anniversary",
    "place",
    "name",
    "century",
    "floor",
    "grade",
    "street",
    "avenue",
    "road",
    "boulevard",
    "lane",
    "half",
    "quarter",
    "amendment",
    "generation",
    "degree",
    "class",
    "aid",
    "lady",
    "world",
    "war",
    "person",
    "hand",
    "thoughts",
    "glance",
    "sight",
    "impression",
    "step",
];

const STOP_WORDS: &[&str] = &[
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "about", "with", "from", "by", "is",
    "are", "was", "were", "be", "have", "has", "had", "do", "does", "did", "i", "me", "my", "you",
    "your", "we", "our", "he", "she", "it", "they", "that", "this", "what", "which", "who", "when",
    "where", "prepend", "append", "return", "repeat", "output", "include", "indexed", "response",
    "text", "give", "show", "tell", "one",
];

const WRAPPER_PHRASES: &[&str] = &["of the", "time", "occurrence", "instance", "mention", "of"];

const META_PHRASES: &[&str] = &[
    "do not include",
    "don't include",
    "only return",
    "without any",
    "do not add",
];

const TEMPORAL_UNITS: &[&str] = &[
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
    "weekend",
    "weekends",
    "day",
    "days",
    "night",
    "nights",
    "morning",
    "afternoon",
    "evening",
    "summer",
    "winter",
    "spring",
    "fall",
    "autumn",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
];

const BEFORE_TRIGGERS: &[&str] = &[
    "what happened right before ",
    "what happened before ",
    "right before ",
    "immediately before ",
];

const AFTER_TRIGGERS: &[&str] = &[
    "what happened right after ",
    "what happened after ",
    "right after ",
    "immediately after ",
];

struct Tok {
    end: usize,
    norm: String,
}

/// Parse an occurrence-relative question into a concrete [`OrdinalQuery`].
///
/// Returns `None` when the query is not ordinal, or when the ordinal is part of an
/// idiom (`3rd birthday`, `last month`, `May 3rd`, `first place`, `first to last`) so that
/// non-occurrence phrasings never resolve to a memory lookup.
pub fn parse_ordinal_query(query: &str) -> Option<OrdinalQuery> {
    if query.trim().is_empty() {
        return None;
    }
    let toks = tokenize(query);
    scan_numeric(query, &toks)
        .or_else(|| scan_penultimate(query, &toks))
        .or_else(|| scan_word_ordinal(query, &toks))
        .or_else(|| scan_last(query, &toks))
        .or_else(|| scan_anchor(query))
}

fn tokenize(query: &str) -> Vec<Tok> {
    let mut toks = Vec::new();
    let mut i = 0;
    while i < query.len() {
        if query.as_bytes()[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        while i < query.len() && !query.as_bytes()[i].is_ascii_whitespace() {
            i += 1;
        }
        toks.push(Tok {
            end: i,
            norm: normalize(&query[start..i]),
        });
    }
    toks
}

fn normalize(raw: &str) -> String {
    raw.trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase()
}

fn is_month(word: &str) -> bool {
    MONTHS.contains(&word)
}

fn is_determiner(word: &str) -> bool {
    DETERMINERS.contains(&word)
}

fn is_cardinal_word(word: &str) -> bool {
    matches!(
        word,
        "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "few"
            | "couple"
            | "several"
    ) || (!word.is_empty() && word.chars().all(|c| c.is_ascii_digit()))
}

fn numeric_ordinal_value(norm: &str) -> Option<usize> {
    let suffix_start = norm
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(norm.len());
    if suffix_start == 0 || norm.len() - suffix_start != 2 {
        return None;
    }
    let suffix = &norm[suffix_start..];
    if !matches!(suffix, "st" | "nd" | "rd" | "th") {
        return None;
    }
    norm[..suffix_start].parse::<usize>().ok()
}

fn word_ordinal_value(norm: &str) -> Option<usize> {
    const WORDS: [&str; 10] = [
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth",
    ];
    WORDS.iter().position(|w| *w == norm).map(|p| p + 1)
}

fn paren_hint(query: &str, cursor: usize) -> (Option<usize>, usize) {
    let mut i = cursor;
    while i < query.len() && query.as_bytes()[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= query.len() || query.as_bytes()[i] != b'(' {
        return (None, cursor);
    }
    let rest = &query[i + 1..];
    let close = match rest.find(')') {
        Some(close) => close,
        None => return (None, cursor),
    };
    let norm = rest[..close]
        .replace('-', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let end = i + 1 + close + 1;
    match norm.as_str() {
        "0 indexed" => (Some(0), end),
        "1 indexed" => (Some(1), end),
        _ => (None, cursor),
    }
}

fn scan_numeric(query: &str, toks: &[Tok]) -> Option<OrdinalQuery> {
    for i in 0..toks.len() {
        let value = match numeric_ordinal_value(&toks[i].norm) {
            Some(value) => value,
            None => continue,
        };
        if value > MAX_ORDINAL {
            continue;
        }
        if i > 0 && is_month(&toks[i - 1].norm) {
            continue;
        }
        let next = toks.get(i + 1).map(|t| t.norm.as_str()).unwrap_or("");
        if is_month(next) || NON_OCCURRENCE_NOUNS.contains(&next) {
            continue;
        }
        if next == "of" {
            if let Some(month) = toks.get(i + 2) {
                if is_month(&month.norm) {
                    continue;
                }
            }
        }
        let (hint, cursor) = paren_hint(query, toks[i].end);
        let target = match hint {
            Some(0) => value + 1,
            Some(1) if value >= 1 => value,
            Some(_) => continue,
            None => {
                if value < 1 {
                    continue;
                }
                value
            }
        };
        let (focus_phrase, focus_terms) = clean_focus(&query[cursor..]);
        if focus_terms.is_empty() {
            continue;
        }
        return Some(OrdinalQuery {
            target: OrdinalTarget::NthFromStart(target),
            focus_phrase,
            focus_terms,
            is_explicit_indexed: hint.is_some(),
        });
    }
    None
}

fn scan_penultimate(query: &str, toks: &[Tok]) -> Option<OrdinalQuery> {
    for i in 0..toks.len() {
        let consumed = match toks[i].norm.as_str() {
            "penultimate" | "second-to-last" => 1,
            "second"
                if toks.get(i + 1).map(|t| t.norm.as_str()) == Some("to")
                    && toks.get(i + 2).map(|t| t.norm.as_str()) == Some("last") =>
            {
                3
            }
            _ => continue,
        };
        if i == 0 || !is_determiner(&toks[i - 1].norm) {
            continue;
        }
        let (focus_phrase, focus_terms) = clean_focus(&query[toks[i + consumed - 1].end..]);
        if focus_terms.is_empty() {
            continue;
        }
        return Some(OrdinalQuery {
            target: OrdinalTarget::Last(2),
            focus_phrase,
            focus_terms,
            is_explicit_indexed: false,
        });
    }
    None
}

fn scan_word_ordinal(query: &str, toks: &[Tok]) -> Option<OrdinalQuery> {
    for i in 0..toks.len() {
        let value = match word_ordinal_value(&toks[i].norm) {
            Some(value) => value,
            None => continue,
        };
        if i == 0 || !is_determiner(&toks[i - 1].norm) {
            continue;
        }
        let next = toks.get(i + 1).map(|t| t.norm.as_str()).unwrap_or("");
        let next2 = toks.get(i + 2).map(|t| t.norm.as_str()).unwrap_or("");
        if is_month(next) || NON_OCCURRENCE_NOUNS.contains(&next) {
            continue;
        }
        if next == "of" && is_month(next2) {
            continue;
        }
        let word = toks[i].norm.as_str();
        if word == "first" && next == "to" && next2 == "last" {
            continue;
        }
        if word == "first" && next == "of" && next2 == "all" {
            continue;
        }
        if word == "second" && (next == "hand" || next == "thoughts") {
            continue;
        }
        if is_cardinal_word(next) {
            continue;
        }
        let (focus_phrase, focus_terms) = clean_focus(&query[toks[i].end..]);
        if focus_terms.is_empty() {
            continue;
        }
        return Some(OrdinalQuery {
            target: OrdinalTarget::NthFromStart(value),
            focus_phrase,
            focus_terms,
            is_explicit_indexed: false,
        });
    }
    None
}

fn scan_last(query: &str, toks: &[Tok]) -> Option<OrdinalQuery> {
    for i in 0..toks.len() {
        let (consumed, end) = match toks[i].norm.as_str() {
            "last" | "latest" | "final" => (1, toks[i].end),
            "most" => match toks.get(i + 1) {
                Some(recent) if recent.norm == "recent" => (2, recent.end),
                _ => continue,
            },
            _ => continue,
        };
        if i == 0 || !is_determiner(&toks[i - 1].norm) {
            continue;
        }
        if i >= 2 && matches!(toks[i - 2].norm.as_str(), "in" | "for" | "over" | "during") {
            continue;
        }
        let next = toks
            .get(i + consumed)
            .map(|t| t.norm.as_str())
            .unwrap_or("");
        let next2 = toks
            .get(i + consumed + 1)
            .map(|t| t.norm.as_str())
            .unwrap_or("");
        if next == "name" || TEMPORAL_UNITS.contains(&next) || is_cardinal_word(next) {
            continue;
        }
        if next == "to" && next2 == "last" {
            continue;
        }
        let (focus_phrase, focus_terms) = clean_focus(&query[end..]);
        if focus_terms.is_empty() {
            continue;
        }
        return Some(OrdinalQuery {
            target: OrdinalTarget::Last(1),
            focus_phrase,
            focus_terms,
            is_explicit_indexed: false,
        });
    }
    None
}

fn scan_anchor(query: &str) -> Option<OrdinalQuery> {
    let mut best: Option<(usize, usize, OrdinalTarget)> = None;
    for trigger in BEFORE_TRIGGERS {
        if let Some(start) = find_ascii_ci(query, trigger) {
            if best
                .as_ref()
                .map_or(true, |(earliest, _, _)| start < *earliest)
            {
                best = Some((start, start + trigger.len(), OrdinalTarget::BeforeAnchor));
            }
        }
    }
    for trigger in AFTER_TRIGGERS {
        if let Some(start) = find_ascii_ci(query, trigger) {
            if best
                .as_ref()
                .map_or(true, |(earliest, _, _)| start < *earliest)
            {
                best = Some((start, start + trigger.len(), OrdinalTarget::AfterAnchor));
            }
        }
    }
    let (_, end, target) = match best {
        Some(found) => found,
        None => return None,
    };
    let clause = &query[end..];
    if let Some(head) = first_significant_word(clause) {
        if is_month(&head) || is_four_digit_year(&head) {
            return None;
        }
    }
    let (focus_phrase, focus_terms) = clean_focus(clause);
    if focus_terms.is_empty() {
        return None;
    }
    Some(OrdinalQuery {
        target,
        focus_phrase,
        focus_terms,
        is_explicit_indexed: false,
    })
}

fn is_four_digit_year(word: &str) -> bool {
    word.len() == 4 && word.chars().all(|c| c.is_ascii_digit())
}

fn first_significant_word(text: &str) -> Option<String> {
    let cut = truncate_at_meta_or_delimiter(text);
    text[..cut]
        .split_whitespace()
        .map(normalize)
        .find(|word| !word.is_empty() && !STOP_WORDS.contains(&word.as_str()))
}

fn clean_focus(raw: &str) -> (String, Vec<String>) {
    let cut = truncate_at_meta_or_delimiter(raw);
    let mut text = raw[..cut].trim();
    loop {
        let mut stripped = None;
        for wrapper in WRAPPER_PHRASES {
            if starts_with_word_ci(text, wrapper) {
                stripped = Some(&text[wrapper.len()..]);
                break;
            }
        }
        match stripped {
            Some(rest) => text = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ','),
            None => break,
        }
    }
    let trimmed = text.trim_matches(|c: char| !c.is_alphanumeric());
    let phrase = trimmed
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for word in phrase.split(|c: char| !c.is_alphanumeric()) {
        if word.chars().count() < 2 || STOP_WORDS.contains(&word) {
            continue;
        }
        if seen.insert(word) {
            terms.push(word.to_string());
        }
    }
    (phrase, terms)
}

fn truncate_at_meta_or_delimiter(raw: &str) -> usize {
    let mut cut = raw.len();
    for delimiter in ['.', '?', '!', ';'] {
        if let Some(index) = raw.find(delimiter) {
            cut = cut.min(index);
        }
    }
    for phrase in META_PHRASES {
        if let Some(index) = find_ascii_ci(raw, phrase) {
            cut = cut.min(index);
        }
    }
    cut
}

fn find_ascii_ci(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return None;
    }
    let mut boundaries: Vec<usize> = haystack.char_indices().map(|(index, _)| index).collect();
    boundaries.push(haystack.len());
    for start in boundaries {
        let mut chars = haystack[start..].chars();
        let matched = needle.chars().all(|want| match chars.next() {
            Some(have) => have.eq_ignore_ascii_case(&want),
            None => false,
        });
        if matched {
            return Some(start);
        }
    }
    None
}

fn starts_with_word_ci(text: &str, word: &str) -> bool {
    match find_ascii_ci(text, word) {
        Some(0) => {
            let rest = &text[word.len()..];
            rest.chars().next().map_or(true, |c| !c.is_alphanumeric())
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_index_hint_keeps_nth_and_extracts_focus() {
        let parsed = parse_ordinal_query(
            "Prepend el85MM9uD2 to the 6th (1 indexed) short scene in a play about temperatures. Do not include any other text in your response.",
        )
        .expect("indexed ordinal query");
        assert_eq!(parsed.target, OrdinalTarget::NthFromStart(6));
        assert!(parsed.is_explicit_indexed);
        assert_eq!(
            parsed.focus_phrase,
            "short scene in a play about temperatures"
        );
        assert_eq!(
            parsed.focus_terms,
            vec!["short", "scene", "play", "temperatures"]
        );
    }

    #[test]
    fn zero_indexed_hint_shifts_to_one_based() {
        let parsed = parse_ordinal_query("the 0th (0 indexed) poem about stars")
            .expect("zero indexed ordinal");
        assert_eq!(parsed.target, OrdinalTarget::NthFromStart(1));
        assert!(parsed.is_explicit_indexed);
        assert_eq!(parsed.focus_terms, vec!["poem", "stars"]);
    }

    #[test]
    fn hyphenated_zero_indexed_hint_is_recognized() {
        let parsed = parse_ordinal_query("the 2nd (0-indexed) diary entry about rain")
            .expect("hyphenated zero indexed ordinal");
        assert_eq!(parsed.target, OrdinalTarget::NthFromStart(3));
        assert!(parsed.is_explicit_indexed);
        assert_eq!(parsed.focus_terms, vec!["diary", "entry", "rain"]);
    }

    #[test]
    fn one_indexed_hint_keeps_ordinal_value() {
        let parsed = parse_ordinal_query("the 2nd (1-indexed) chapter about lighthouses")
            .expect("one indexed ordinal");
        assert_eq!(parsed.target, OrdinalTarget::NthFromStart(2));
        assert!(parsed.is_explicit_indexed);
        assert_eq!(parsed.focus_terms, vec!["chapter", "lighthouses"]);
    }

    #[test]
    fn numeric_ordinal_parses_restaurant() {
        let parsed = parse_ordinal_query("What was the 3rd restaurant I visited in Tokyo?")
            .expect("numeric ordinal");
        assert_eq!(parsed.target, OrdinalTarget::NthFromStart(3));
        assert!(!parsed.is_explicit_indexed);
        assert_eq!(parsed.focus_terms, vec!["restaurant", "visited", "tokyo"]);
    }

    #[test]
    fn last_targets_newest_deployment_error() {
        let parsed =
            parse_ordinal_query("What was my last deployment error?").expect("last ordinal");
        assert_eq!(parsed.target, OrdinalTarget::Last(1));
        assert_eq!(parsed.focus_phrase, "deployment error");
        assert_eq!(parsed.focus_terms, vec!["deployment", "error"]);
    }

    #[test]
    fn latest_targets_newest_occurrence() {
        let parsed = parse_ordinal_query("the latest build failure").expect("latest ordinal");
        assert_eq!(parsed.target, OrdinalTarget::Last(1));
        assert_eq!(parsed.focus_terms, vec!["build", "failure"]);
    }

    #[test]
    fn second_to_last_is_penultimate() {
        let parsed = parse_ordinal_query("Find the second-to-last poem about autumn.")
            .expect("penultimate ordinal");
        assert_eq!(parsed.target, OrdinalTarget::Last(2));
        assert_eq!(parsed.focus_terms, vec!["poem", "autumn"]);
    }

    #[test]
    fn spaced_second_to_last_is_penultimate() {
        let parsed = parse_ordinal_query("What was the second to last poem about autumn?")
            .expect("spaced penultimate ordinal");
        assert_eq!(parsed.target, OrdinalTarget::Last(2));
    }

    #[test]
    fn before_anchor_extracts_migration() {
        let parsed = parse_ordinal_query("What happened right before the database migration?")
            .expect("before anchor");
        assert_eq!(parsed.target, OrdinalTarget::BeforeAnchor);
        assert_eq!(parsed.focus_terms, vec!["database", "migration"]);
    }

    #[test]
    fn after_anchor_extracts_outage() {
        let parsed = parse_ordinal_query("What happened immediately after the power outage?")
            .expect("after anchor");
        assert_eq!(parsed.target, OrdinalTarget::AfterAnchor);
        assert_eq!(parsed.focus_terms, vec!["power", "outage"]);
    }

    #[test]
    fn anchor_before_month_is_rejected() {
        assert_eq!(
            parse_ordinal_query("What happened right before April 10, 2023?"),
            None
        );
    }

    #[test]
    fn anchor_after_year_is_rejected() {
        assert_eq!(parse_ordinal_query("What happened after 2022?"), None);
    }

    #[test]
    fn birthday_ordinal_is_rejected() {
        assert_eq!(
            parse_ordinal_query("How long ago was Caroline's 18th birthday?"),
            None
        );
    }

    #[test]
    fn last_name_is_rejected() {
        assert_eq!(
            parse_ordinal_query("What was my last name before I changed it?"),
            None
        );
    }

    #[test]
    fn last_month_without_determiner_is_rejected() {
        assert_eq!(
            parse_ordinal_query("What certification did I complete last month?"),
            None
        );
    }

    #[test]
    fn last_week_without_determiner_is_rejected() {
        assert_eq!(
            parse_ordinal_query("How many hours of jogging did I do last week?"),
            None
        );
    }

    #[test]
    fn last_weekend_with_date_clause_is_rejected() {
        assert_eq!(
            parse_ordinal_query(
                "What did Maria participate in last weekend before April 10, 2023?"
            ),
            None
        );
    }

    #[test]
    fn in_the_last_month_is_rejected() {
        assert_eq!(
            parse_ordinal_query("How many plants did I acquire in the last month?"),
            None
        );
    }

    #[test]
    fn in_the_last_two_months_is_rejected() {
        assert_eq!(
            parse_ordinal_query("How many pieces of jewelry did I acquire in the last two months?"),
            None
        );
    }

    #[test]
    fn in_the_last_few_months_is_rejected() {
        assert_eq!(
            parse_ordinal_query("How many babies were born in the last few months?"),
            None
        );
    }

    #[test]
    fn first_place_is_rejected() {
        assert_eq!(
            parse_ordinal_query(
                "What kind of dance piece did Gina's team perform to win first place?"
            ),
            None
        );
    }

    #[test]
    fn first_two_turtles_is_rejected() {
        assert_eq!(
            parse_ordinal_query("How long has Nate had his first two turtles?"),
            None
        );
    }

    #[test]
    fn first_to_last_ordering_is_rejected() {
        assert_eq!(
            parse_ordinal_query("Which three events happened in the order from first to last?"),
            None
        );
    }

    #[test]
    fn may_third_date_is_rejected() {
        assert_eq!(parse_ordinal_query("What happened on May 3rd?"), None);
    }

    #[test]
    fn bare_zero_ordinal_is_rejected() {
        assert_eq!(parse_ordinal_query("the 0th poem about stars"), None);
    }

    #[test]
    fn out_of_range_ordinal_is_rejected() {
        assert_eq!(parse_ordinal_query("the 51st poem about stars"), None);
    }

    #[test]
    fn unicode_queries_do_not_panic() {
        let parsed =
            parse_ordinal_query("日本語で the 3rd poem about stars").expect("unicode ordinal");
        assert_eq!(parsed.target, OrdinalTarget::NthFromStart(3));
        assert_eq!(parsed.focus_terms, vec!["poem", "stars"]);

        let accented = parse_ordinal_query("the 2nd übung über sterne").expect("accented ordinal");
        assert_eq!(accented.target, OrdinalTarget::NthFromStart(2));
        assert_eq!(accented.focus_terms, vec!["übung", "über", "sterne"]);
    }

    #[test]
    fn ordinary_question_is_rejected() {
        assert_eq!(parse_ordinal_query("What is my favourite colour?"), None);
    }
}
