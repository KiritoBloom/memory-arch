//! Anchored temporal resolution: turns relative expressions such as
//! "yesterday", "last weekend" or "in 3 days" into canonical dates and
//! deterministic, lowercase search tokens.

use std::collections::HashSet;

use chrono::{Datelike, DateTime, Duration, Months, NaiveDate, Weekday};

const MONTH_NAMES: [&str; 12] = [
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
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Resolved {
    Day(NaiveDate),
    Month(i32, u32),
    Year(i32),
}

fn month_name(month: u32) -> &'static str {
    let idx = (month as usize).saturating_sub(1).min(11);
    MONTH_NAMES[idx]
}

fn weekday_num(day: Weekday) -> u32 {
    day.num_days_from_monday()
}

fn weekday_from_name(name: &str) -> Option<u32> {
    match name {
        "monday" => Some(0),
        "tuesday" => Some(1),
        "wednesday" => Some(2),
        "thursday" => Some(3),
        "friday" => Some(4),
        "saturday" => Some(5),
        "sunday" => Some(6),
        _ => None,
    }
}

/// Parse a reference timestamp into a calendar date.
///
/// Accepts RFC 3339, or a leading `YYYY-MM-DD` / `YYYY/MM/DD` date.
pub fn parse_reference_date(ts: &str) -> Option<NaiveDate> {
    let s = ts.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.date_naive());
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 10 && s.is_char_boundary(10) {
        let head = &s[..10];
        if head.is_ascii() {
            let fmt = match (bytes[4], bytes[7]) {
                (b'-', b'-') => "%Y-%m-%d",
                (b'/', b'/') => "%Y/%m/%d",
                _ => return None,
            };
            return NaiveDate::parse_from_str(head, fmt).ok();
        }
    }
    None
}

fn parse_number_token(word: &str) -> Option<i64> {
    if !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit()) {
        return word.parse::<i64>().ok().filter(|n| (1..=100).contains(n));
    }
    match word {
        "a" | "an" | "one" => Some(1),
        "two" | "couple" => Some(2),
        "three" | "few" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => None,
    }
}


struct TokenSink {
    seen: HashSet<String>,
    out: Vec<String>,
}

impl TokenSink {
    fn new() -> Self {
        Self {
            seen: HashSet::new(),
            out: Vec::new(),
        }
    }

    fn push_str(&mut self, token: &str) {
        if self.seen.insert(token.to_string()) {
            self.out.push(token.to_string());
        }
    }

    fn push_owned(&mut self, token: String) {
        if self.seen.insert(token.clone()) {
            self.out.push(token);
        }
    }

    fn push_day(&mut self, date: NaiveDate) {
        let day = date.day();
        let mon = month_name(date.month());
        self.push_owned(format!("{:04}-{:02}-{:02}", date.year(), date.month(), day));
        self.push_owned(format!("{day} {mon}"));
        self.push_owned(format!("{mon} {day}"));
        self.push_owned(format!("{:04}-{:02}", date.year(), date.month()));
        self.push_str(mon);
        self.push_owned(format!("{}", date.year()));
    }

    fn push_month(&mut self, year: i32, month: u32) {
        self.push_owned(format!("{year:04}-{month:02}"));
        self.push_str(month_name(month));
        self.push_owned(format!("{year}"));
    }

    fn push_year(&mut self, year: i32) {
        self.push_owned(format!("{year}"));
    }
}

fn resolve_anchor(res: Resolved) -> String {
    match res {
        Resolved::Day(d) => format!("{:04}-{:02}-{:02}", d.year(), d.month(), d.day()),
        Resolved::Month(y, m) => format!("{y:04}-{m:02}"),
        Resolved::Year(y) => format!("{y:04}"),
    }
}

fn sink_resolved(res: Resolved, sink: &mut TokenSink) {
    match res {
        Resolved::Day(d) => sink.push_day(d),
        Resolved::Month(y, m) => sink.push_month(y, m),
        Resolved::Year(y) => sink.push_year(y),
    }
}

fn number_at(words: &[String], i: usize) -> Option<(i64, usize)> {
    let w = words.get(i)?.as_str();
    let (n, mut next) = if w == "a" || w == "an" {
        match words.get(i + 1).map(String::as_str) {
            Some("couple") => (2i64, i + 2),
            Some("few") => (3i64, i + 2),
            _ => (parse_number_token(w)?, i + 1),
        }
    } else {
        (parse_number_token(w)?, i + 1)
    };
    if words.get(next).map(String::as_str) == Some("of") {
        next += 1;
    }
    Some((n, next))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unit {
    Day,
    Week,
    Month,
    Year,
}

fn unit_kind(word: &str) -> Option<Unit> {
    match word {
        "day" | "days" => Some(Unit::Day),
        "week" | "weeks" => Some(Unit::Week),
        "month" | "months" => Some(Unit::Month),
        "year" | "years" => Some(Unit::Year),
        _ => None,
    }
}

fn shift_days(date: NaiveDate, n: i64, forward: bool) -> NaiveDate {
    if forward {
        date + Duration::days(n)
    } else {
        date - Duration::days(n)
    }
}

fn apply_unit(ref_date: NaiveDate, kind: Unit, n: i64, forward: bool) -> Option<Resolved> {
    let n = n.max(1);
    let res = match kind {
        Unit::Day => Resolved::Day(shift_days(ref_date, n, forward)),
        Unit::Week => Resolved::Day(shift_days(ref_date, n * 7, forward)),
        Unit::Month => {
            let months = Months::new(n as u32);
            let d = if forward {
                ref_date.checked_add_months(months)
            } else {
                ref_date.checked_sub_months(months)
            }?;
            Resolved::Month(d.year(), d.month())
        }
        Unit::Year => {
            let months = Months::new((n * 12) as u32);
            let d = if forward {
                ref_date.checked_add_months(months)
            } else {
                ref_date.checked_sub_months(months)
            }?;
            Resolved::Year(d.year())
        }
    };
    Some(res)
}

fn last_weekday(ref_date: NaiveDate, target_wd: u32) -> NaiveDate {
    let ref_wd = weekday_num(ref_date.weekday());
    let diff = (ref_wd + 7 - target_wd) % 7;
    let back = if diff == 0 { 7 } else { diff };
    ref_date - Duration::days(back as i64)
}

fn next_weekday(ref_date: NaiveDate, target_wd: u32) -> NaiveDate {
    let ref_wd = weekday_num(ref_date.weekday());
    let diff = (target_wd + 7 - ref_wd) % 7;
    let fwd = if diff == 0 { 7 } else { diff };
    ref_date + Duration::days(fwd as i64)
}

fn last_weekend(ref_date: NaiveDate) -> (NaiveDate, NaiveDate) {
    let ref_wd = weekday_num(ref_date.weekday());
    let sat_diff = (ref_wd + 7 - 5) % 7;
    let sat_back = if sat_diff == 0 {
        7
    } else if ref_wd == 6 {
        8
    } else {
        sat_diff
    };
    let sat = ref_date - Duration::days(sat_back as i64);
    (sat, sat + Duration::days(1))
}

fn next_weekend(ref_date: NaiveDate) -> (NaiveDate, NaiveDate) {
    let ref_wd = weekday_num(ref_date.weekday());
    let diff = (5 + 7 - ref_wd) % 7;
    let fwd = if diff == 0 { 7 } else { diff };
    let sat = ref_date + Duration::days(fwd as i64);
    (sat, sat + Duration::days(1))
}

fn tokenize(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() {
            cur.push(c);
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn word_is(words: &[String], i: usize, expected: &str) -> bool {
    words.get(i).map(String::as_str) == Some(expected)
}

fn scan<F: FnMut(Resolved)>(words: &[String], ref_date: NaiveDate, mut emit: F) {
    let mut i = 0usize;
    while i < words.len() {
        let w = words[i].as_str();

        if w == "day" && word_is(words, i + 1, "before") && word_is(words, i + 2, "yesterday") {
            emit(Resolved::Day(ref_date - Duration::days(2)));
            i += 3;
            continue;
        }
        if w == "yesterday" {
            emit(Resolved::Day(ref_date - Duration::days(1)));
            i += 1;
            continue;
        }
        if w == "tomorrow" {
            emit(Resolved::Day(ref_date + Duration::days(1)));
            i += 1;
            continue;
        }
        if w == "today" || w == "tonight" {
            emit(Resolved::Day(ref_date));
            i += 1;
            continue;
        }
        if w == "this" {
            if let Some(nx) = words.get(i + 1).map(String::as_str) {
                if matches!(nx, "morning" | "afternoon" | "evening") {
                    emit(Resolved::Day(ref_date));
                    i += 2;
                    continue;
                }
            }
        }
        if w == "the" && word_is(words, i + 1, "day") {
            if word_is(words, i + 2, "before") {
                emit(Resolved::Day(ref_date - Duration::days(1)));
                i += 3;
                continue;
            }
            if word_is(words, i + 2, "after") {
                emit(Resolved::Day(ref_date + Duration::days(1)));
                i += 3;
                continue;
            }
        }

        if w == "last" || w == "past" || w == "next" {
            if let Some(nx) = words.get(i + 1).map(String::as_str) {
                let forward = w == "next";
                match nx {
                    "week" => {
                        emit(Resolved::Day(shift_days(ref_date, 7, forward)));
                        i += 2;
                        continue;
                    }
                    "weekend" => {
                        let (sat, sun) = if forward {
                            next_weekend(ref_date)
                        } else {
                            last_weekend(ref_date)
                        };
                        emit(Resolved::Day(sat));
                        emit(Resolved::Day(sun));
                        i += 2;
                        continue;
                    }
                    "month" => {
                        if let Some(res) = apply_unit(ref_date, Unit::Month, 1, forward) {
                            emit(res);
                        }
                        i += 2;
                        continue;
                    }
                    "year" => {
                        if let Some(res) = apply_unit(ref_date, Unit::Year, 1, forward) {
                            emit(res);
                        }
                        i += 2;
                        continue;
                    }
                    other => {
                        if let Some(twd) = weekday_from_name(other) {
                            let target = if forward {
                                next_weekday(ref_date, twd)
                            } else {
                                last_weekday(ref_date, twd)
                            };
                            emit(Resolved::Day(target));
                            i += 2;
                            continue;
                        }
                    }
                }
            }
        }

        if w == "in" {
            if let Some((n, next)) = number_at(words, i + 1) {
                if let Some(kind) = words.get(next).and_then(|s| unit_kind(s)) {
                    if let Some(res) = apply_unit(ref_date, kind, n, true) {
                        emit(res);
                    }
                    i = next + 1;
                    continue;
                }
            }
        }

        if let Some((n, next)) = number_at(words, i) {
            if let Some(kind) = words.get(next).and_then(|s| unit_kind(s)) {
                let after = next + 1;
                match words.get(after).map(String::as_str) {
                    Some("ago") => {
                        if let Some(res) = apply_unit(ref_date, kind, n, false) {
                            emit(res);
                        }
                        i = after + 1;
                        continue;
                    }
                    Some("later") => {
                        if let Some(res) = apply_unit(ref_date, kind, n, true) {
                            emit(res);
                        }
                        i = after + 1;
                        continue;
                    }
                    _ => {}
                }
            }
        }

        i += 1;
    }
}

pub fn extract_anchored_dates(text: &str, reference_ts: &str) -> Vec<String> {
    let Some(ref_date) = parse_reference_date(reference_ts) else {
        return Vec::new();
    };
    let words = tokenize(text);
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    scan(&words, ref_date, |res| {
        let anchor = resolve_anchor(res);
        if seen.insert(anchor.clone()) {
            out.push(anchor);
        }
    });
    out
}

pub fn extract_anchored_temporal_tokens(text: &str, reference_ts: &str) -> Vec<String> {
    let Some(ref_date) = parse_reference_date(reference_ts) else {
        return Vec::new();
    };
    let words = tokenize(text);
    let mut sink = TokenSink::new();
    scan(&words, ref_date, |res| sink_resolved(res, &mut sink));
    sink.out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has(tokens: &[String], needle: &str) -> bool {
        tokens.iter().any(|t| t == needle)
    }

    #[test]
    fn parses_reference_date_formats() {
        assert_eq!(parse_reference_date("2023-05-08T13:56:00Z"), NaiveDate::from_ymd_opt(2023, 5, 8));
        assert_eq!(parse_reference_date("2023-05-08"), NaiveDate::from_ymd_opt(2023, 5, 8));
        assert_eq!(parse_reference_date("2023/05/08"), NaiveDate::from_ymd_opt(2023, 5, 8));
        assert_eq!(parse_reference_date("not a date"), None);
        assert_eq!(parse_reference_date(""), None);
    }

    #[test]
    fn yesterday_emits_day_tokens_without_bare_digits() {
        let tokens = extract_anchored_temporal_tokens("yesterday", "2023-05-08T13:56:00Z");
        assert!(has(&tokens, "2023-05-07"));
        assert!(has(&tokens, "7 may"));
        assert!(has(&tokens, "may 7"));
        assert!(has(&tokens, "2023-05"));
        assert!(has(&tokens, "may"));
        assert!(!has(&tokens, "7"));
        assert!(!has(&tokens, "07"));
    }

    #[test]
    fn anchored_dates_yesterday() {
        let anchors = extract_anchored_dates("yesterday", "2023-05-08T13:56:00Z");
        assert_eq!(anchors, vec!["2023-05-07".to_string()]);
    }

    #[test]
    fn last_weekday() {
        let tokens = extract_anchored_temporal_tokens("last Saturday", "2023-05-25T13:14:00Z");
        assert!(has(&tokens, "2023-05-20"));
        assert!(has(&tokens, "20 may"));
        assert!(has(&tokens, "may 20"));
        assert_eq!(extract_anchored_dates("last Saturday", "2023-05-25T13:14:00Z"), vec!["2023-05-20".to_string()]);
    }

    #[test]
    fn past_weekday_resolves() {
        let tokens = extract_anchored_temporal_tokens("past Wednesday", "2023-05-25T13:14:00Z");
        assert!(has(&tokens, "2023-05-24"));
    }

    #[test]
    fn next_weekday_resolves() {
        let tokens = extract_anchored_temporal_tokens("next Monday", "2023-05-25T13:14:00Z");
        assert!(has(&tokens, "2023-05-29"));
    }

    #[test]
    fn next_month_resolves() {
        let tokens = extract_anchored_temporal_tokens("next month", "2023-05-25T13:14:00Z");
        assert!(has(&tokens, "2023-06"));
        assert!(has(&tokens, "june"));
        assert_eq!(extract_anchored_dates("next month", "2023-05-25T13:14:00Z"), vec!["2023-06".to_string()]);
    }

    #[test]
    fn ten_years_ago() {
        let tokens = extract_anchored_temporal_tokens("ten years ago", "2023-06-27T10:37:00Z");
        assert!(has(&tokens, "2013"));
        assert_eq!(extract_anchored_dates("ten years ago", "2023-06-27T10:37:00Z"), vec!["2013".to_string()]);
    }

    #[test]
    fn yesterday_crosses_year_boundary() {
        let tokens = extract_anchored_temporal_tokens("yesterday", "2023-01-01T09:00:00Z");
        assert!(has(&tokens, "2022-12-31"));
        assert!(has(&tokens, "31 december"));
        assert!(has(&tokens, "december 31"));
        assert!(has(&tokens, "2022"));
    }

    #[test]
    fn yesterday_on_leap_day() {
        let tokens = extract_anchored_temporal_tokens("yesterday", "2024-03-01");
        assert!(has(&tokens, "2024-02-29"));
        assert!(has(&tokens, "29 february"));
    }

    #[test]
    fn two_weeks_ago() {
        let tokens = extract_anchored_temporal_tokens("two weeks ago", "2023-05-25T13:14:00Z");
        assert!(has(&tokens, "2023-05-11"));
        assert_eq!(extract_anchored_dates("two weeks ago", "2023-05-25T13:14:00Z"), vec!["2023-05-11".to_string()]);
    }

    #[test]
    fn couple_of_weeks_ago() {
        let tokens = extract_anchored_temporal_tokens("a couple of weeks ago", "2023-05-25T13:14:00Z");
        assert!(has(&tokens, "2023-05-11"));
    }

    #[test]
    fn in_three_days() {
        let tokens = extract_anchored_temporal_tokens("in 3 days", "2023-05-25T13:14:00Z");
        assert!(has(&tokens, "2023-05-28"));
        assert!(has(&tokens, "28 may"));
        assert_eq!(extract_anchored_dates("in 3 days", "2023-05-25T13:14:00Z"), vec!["2023-05-28".to_string()]);
    }

    #[test]
    fn last_weekend_emits_both_days() {
        let tokens = extract_anchored_temporal_tokens("last weekend", "2023-05-08T13:56:00Z");
        assert!(has(&tokens, "2023-05-06"));
        assert!(has(&tokens, "2023-05-07"));
        assert!(has(&tokens, "6 may"));
        assert!(has(&tokens, "7 may"));
    }

    #[test]
    fn next_weekend_emits_both_days() {
        let tokens = extract_anchored_temporal_tokens("next weekend", "2023-05-08T13:56:00Z");
        assert!(has(&tokens, "2023-05-13"));
        assert!(has(&tokens, "2023-05-14"));
    }

    #[test]
    fn day_before_yesterday_and_day_after() {
        assert!(has(
            &extract_anchored_temporal_tokens("day before yesterday", "2023-05-08T13:56:00Z"),
            "2023-05-06"
        ));
        assert!(has(
            &extract_anchored_temporal_tokens("the day after", "2023-05-08T13:56:00Z"),
            "2023-05-09"
        ));
    }

    #[test]
    fn invalid_reference_returns_empty() {
        assert!(extract_anchored_dates("yesterday", "garbage").is_empty());
        assert!(extract_anchored_temporal_tokens("yesterday", "").is_empty());
    }

    #[test]
    fn multibyte_text_is_safe() {
        let tokens = extract_anchored_temporal_tokens("İstanbul Café — yesterday 😊", "2023-05-08T13:56:00Z");
        assert!(has(&tokens, "2023-05-07"));
        assert!(!has(&tokens, "7"));
    }
}
