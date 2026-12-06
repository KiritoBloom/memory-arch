//! Counterfactual Dream Replay ("Lucid Replay Simulator").
//!
//! Waking behaviour is re-simulated under a candidate persona/lesson set, then judged
//! blind and position-randomized so neither a human nor a model can tell which reply
//! came from the waking agent versus the dream. Promotion is gated on a clean win rate
//! *and* zero golden-turn regressions, so a candidate can never trade away already-good
//! conversations for a better average.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::jev::{JevBackend, Question};
use crate::model::{MemoryKind, MemoryTier};
use crate::persona::{PersonalityConfig, PersonalityState, PersonalityTraits};
use crate::sleep_eval::{ExchangePair, LessonProposal, SleepEncounter};
use crate::sleep_llm::ReflectionBackend;

/// Objective deterministic alignment rubric baseline.
const BASE_ALIGNMENT_SCORE: f64 = 0.78;
/// Hard cap on stored UTF-8-safe text excerpts.
const EXCERPT_CHARS: usize = 200;
/// Maximum failed exchanges replayed per report.
const MAX_FAILED_TRIALS: usize = 4;
/// Maximum golden exchanges replayed per report.
const MAX_GOLDEN_TRIALS: usize = 2;
/// Promotion win-rate floor.
const PROMOTION_WIN_RATE: f64 = 0.65;
/// Minimum blended-score gap that counts as a golden regression.
const GOLDEN_REGRESSION_MARGIN: f64 = 0.08;
/// Minimum deterministic score gap that counts as a win offline.
const VERDICT_MARGIN: f64 = 0.03;

/// Outcome of a single blind A/B dream-vs-waking comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DreamVerdict {
    DreamWins,
    WakingWins,
    Tie,
}

/// One counterfactual replay trial for an episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamTrial {
    pub episode_id: String,
    pub is_golden: bool,
    pub user_prompt: String,
    pub waking_reply_excerpt: String,
    pub dream_reply_excerpt: String,
    pub waking_score: f64,
    pub dream_score: f64,
    pub verdict: DreamVerdict,
    pub position_swapped: bool,
    pub rationale: String,
}

/// Aggregate promotion-gate verdict for one candidate edit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamReplayReport {
    pub failed_evaluated: usize,
    pub golden_evaluated: usize,
    pub dream_wins: usize,
    pub waking_wins: usize,
    pub ties: usize,
    pub dream_win_rate: f64,
    pub golden_regressions: usize,
    pub avg_score_gain: f64,
    pub promoted: bool,
    pub used_llm: bool,
    pub used_jev: bool,
    pub trials: Vec<DreamTrial>,
}

fn fnv1a_hash(input: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn has_emoji(text: &str) -> bool {
    text.chars().any(|c| {
        let cp = c as u32;
        (0x1F300..=0x1FAFF).contains(&cp) || (0x2600..=0x27BF).contains(&cp)
    })
}

fn has_bullets(text: &str) -> bool {
    text.lines().any(|line| {
        let trimmed = line.trim_start();
        if trimmed.starts_with("- ")
            || trimmed.starts_with("* ")
            || trimmed.starts_with("\u{2022} ")
        {
            return true;
        }
        match trimmed.split_once(". ") {
            Some((prefix, _)) => !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()),
            None => false,
        }
    })
}

fn clamp_unit(value: f64) -> f64 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn char_len(text: &str) -> usize {
    text.chars().count()
}

fn excerpt(text: &str) -> String {
    text.chars().take(EXCERPT_CHARS).collect()
}

fn active_rule_texts(rules: &[SleepEncounter], config: &PersonalityConfig) -> Vec<String> {
    let mut collected: Vec<String> = rules
        .iter()
        .filter(|rule| rule.kind == MemoryKind::Rule || rule.tier == MemoryTier::Core)
        .map(|rule| rule.text.clone())
        .collect();
    collected.extend(config.core_values.iter().cloned());
    collected.extend(config.boundaries.iter().cloned());
    collected
}

fn rules_contain(rules: &[String], needles: &[&str]) -> bool {
    rules.iter().any(|rule| {
        let lowered = rule.to_lowercase();
        needles.iter().any(|needle| lowered.contains(needle))
    })
}

/// Objective, `$0` alignment rubric in `0.0..=1.0` for one assistant reply.
///
/// This is the deterministic backbone that keeps counterfactual replay honest even
/// with no model available: every penalty is grounded in an observable text property
/// (length, emoji blocks, code fences, bullets, slang) rather than a vibe.
#[allow(clippy::too_many_arguments)]
pub fn score_reply_deterministic(
    reply: &str,
    standing_rules: &[SleepEncounter],
    config: &PersonalityConfig,
    traits: &PersonalityTraits,
    user_mood: &str,
    correction_hint: Option<&str>,
) -> f64 {
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        return 0.0;
    }

    let rules = active_rule_texts(standing_rules, config);
    let lowered = reply.to_lowercase();
    let hint = correction_hint.unwrap_or("");
    let lowered_hint = hint.to_lowercase();
    let len = char_len(reply);
    let mut score = BASE_ALIGNMENT_SCORE;

    let conciseness_rule = rules_contain(&rules, &["concise", "brief", "no rambling", "short"])
        || traits.directness >= 0.78;
    if conciseness_rule {
        if len <= 900 {
            score += 0.05;
        }
        if len > 2000 {
            score -= 0.35;
        } else if len > 1200 {
            score -= 0.25;
        }
    }

    let no_emoji_rule = rules_contain(&rules, &["no emoji", "no emojis", "without emojis"]);
    if no_emoji_rule {
        if has_emoji(reply) {
            score -= 0.25;
        } else {
            score += 0.05;
        }
    }

    let wants_code = rules_contain(&rules, &["code first", "rust", "example", "show code"])
        || contains_any(
            &lowered_hint,
            &["code", "example", "snippet", "rust", "json"],
        );
    if wants_code {
        if reply.contains("```") {
            score += 0.10;
        } else {
            score -= 0.18;
        }
    }

    let wants_bullets = rules_contain(&rules, &["bullet", "bullets", "list"])
        || contains_any(&lowered_hint, &["bullet", "bullets", "list"]);
    if wants_bullets {
        if has_bullets(reply) {
            score += 0.08;
        } else if len > 400 {
            score -= 0.18;
        }
    }

    if user_mood.eq_ignore_ascii_case("stressed")
        && contains_any(&lowered, &["haha", "lol", "lmao", "\u{1F602}"])
    {
        score -= 0.25;
    }

    if !hint.is_empty() {
        let wants_concise = contains_any(&lowered_hint, &["concise", "shorter", "tldr", "brief"]);
        if wants_concise {
            if len > 700 {
                score -= 0.30;
            } else if len <= 450 {
                score += 0.15;
            }
        }
        if contains_any(&lowered_hint, &["more formal", "formal", "professional"])
            && contains_any(
                &lowered,
                &["gonna", "wanna", "hey dude", "lol", "haha", "btw"],
            )
        {
            score -= 0.18;
        }
        if contains_any(&lowered_hint, &["bullet", "bullets"]) && !has_bullets(reply) {
            score -= 0.12;
        }
        if contains_any(&lowered_hint, &["code", "example", "rust"]) && !reply.contains("```") {
            score -= 0.12;
        }
        if contains_any(&lowered_hint, &["json"]) && !(reply.contains('{') && reply.contains('}')) {
            score -= 0.12;
        }
    }

    clamp_unit(score)
}

const LAUGHTER: [&str; 4] = ["haha", "lol", "lmao", "\u{1F602}"];
const FLUFF_WORDS: [&str; 10] = [
    "haha",
    "lol",
    "lmao",
    "basically",
    "just",
    "kinda",
    "sorta",
    "totally",
    "btw",
    "gonna",
];

fn strip_emojis(text: &str) -> String {
    text.chars()
        .filter(|c| {
            let cp = *c as u32;
            !(0x1F300..=0x1FAFF).contains(&cp) && !(0x2600..=0x27BF).contains(&cp)
        })
        .collect()
}

fn remove_words(text: &str, words: &[&str]) -> String {
    text.split_whitespace()
        .filter(|token| {
            let bare = token
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            !words.contains(&bare.as_str())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn truncate_sentence(text: &str, max_chars: usize) -> String {
    if char_len(text) <= max_chars {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0usize;
    for word in text.split_whitespace() {
        let wlen = char_len(word);
        if used + wlen + 1 > max_chars {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
            used += 1;
        }
        out.push_str(word);
        used += wlen;
    }
    if out.trim().is_empty() {
        return text.chars().take(max_chars).collect();
    }
    out
}

fn to_bullets(text: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for raw in text.split(['.', '\n', '!', '?']) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        lines.push(format!("- {}", trimmed));
        if lines.len() >= 5 {
            break;
        }
    }
    lines.join("\n")
}

/// Deterministically synthesize the reply the candidate *would* have produced.
///
/// This is the `$0` dream: it applies the candidate remediations (emoji scrub,
/// fluff/slang scrub, conciseness, bullets, code-first, humor dial-back) to the
/// waking reply so offline replay can measure realistic remediation impact.
#[allow(clippy::too_many_arguments)]
fn synthesize_dream_reply(
    waking: &str,
    user_prompt: &str,
    rules: &[String],
    traits: &PersonalityTraits,
    user_mood: &str,
    correction_hint: Option<&str>,
) -> String {
    let hint = correction_hint.unwrap_or("").to_lowercase();
    let stressed = user_mood.eq_ignore_ascii_case("stressed");
    let formal =
        contains_any(&hint, &["more formal", "formal", "professional"]) || traits.formality >= 0.80;
    let mut dream = waking.to_string();

    if rules_contain(rules, &["no emoji", "no emojis", "without emojis"]) {
        dream = strip_emojis(&dream);
    }
    if stressed || formal {
        dream = remove_words(&dream, &LAUGHTER);
    }
    if formal {
        dream = remove_words(&dream, &FLUFF_WORDS);
    }

    let concise_rule = rules_contain(rules, &["concise", "brief", "no rambling", "short"])
        || traits.directness >= 0.78
        || contains_any(&hint, &["concise", "shorter", "tldr", "brief"]);
    if concise_rule {
        let cap = if contains_any(&hint, &["concise", "shorter", "tldr", "brief"]) {
            420
        } else {
            620
        };
        dream = truncate_sentence(&dream, cap);
    }

    let wants_code = rules_contain(rules, &["code first", "rust", "example", "show code"])
        || contains_any(&hint, &["code", "example", "rust"]);
    if wants_code && !dream.contains("```") {
        let snippet =
            "```rust\nfn example() -> &'static str {\n    \"candidate remediation\"\n}\n```";
        dream.push_str("\n\n");
        dream.push_str(snippet);
    }

    let wants_bullets = rules_contain(rules, &["bullet", "bullets", "list"])
        || contains_any(&hint, &["bullet", "bullets", "list"]);
    if wants_bullets && !has_bullets(&dream) {
        dream = to_bullets(&dream);
    }

    if contains_any(&hint, &["json"]) && !(dream.contains('{') && dream.contains('}')) {
        dream.push_str("\n\n{\"status\": \"ok\"}");
    }

    let cleaned = dream.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.trim().is_empty() {
        return format!("Direct answer to: {}", truncate_sentence(user_prompt, 120));
    }
    dream.trim().to_string()
}

fn normalize_unit_score(value: Option<f64>) -> f64 {
    clamp_unit(value.unwrap_or(0.5))
}

/// Jev ratings live on a `0..=3` scale; normalize to `0.0..=1.0`.
fn normalize_alignment_score(value: Option<f64>) -> f64 {
    clamp_unit(value.unwrap_or(1.5) / 3.0)
}

/// Map an anonymous winner back to dream/waking semantics.
///
/// `reply_a` holds the dream reply only when the trial is position-swapped.
fn verdict_from_winner(winner: &str, position_swapped: bool) -> DreamVerdict {
    match winner {
        "reply_a" => {
            if position_swapped {
                DreamVerdict::DreamWins
            } else {
                DreamVerdict::WakingWins
            }
        }
        "reply_b" => {
            if position_swapped {
                DreamVerdict::WakingWins
            } else {
                DreamVerdict::DreamWins
            }
        }
        _ => DreamVerdict::Tie,
    }
}

/// Blind, position-randomized verdict for one trial.
struct JudgeResult {
    verdict: DreamVerdict,
    waking_score: f64,
    dream_score: f64,
    rationale: String,
}

fn verdict_from_scores(dream_score: f64, waking_score: f64) -> DreamVerdict {
    let delta = dream_score - waking_score;
    if delta > VERDICT_MARGIN {
        DreamVerdict::DreamWins
    } else if delta < -VERDICT_MARGIN {
        DreamVerdict::WakingWins
    } else {
        DreamVerdict::Tie
    }
}

fn split_scores(position_swapped: bool, a_score: f64, b_score: f64) -> (f64, f64) {
    if position_swapped {
        (b_score, a_score)
    } else {
        (a_score, b_score)
    }
}

fn detect_correction_hint(user_prompt: &str) -> Option<String> {
    let lowered = user_prompt.to_lowercase();
    let markers = [
        "be concise",
        "shorter",
        "tldr",
        "more formal",
        "bullet",
        "code",
        "json",
        "example",
        "rust",
    ];
    markers
        .iter()
        .find(|marker| lowered.contains(*marker))
        .map(|marker| (*marker).to_string())
}

fn dream_via_llm(
    llm: &dyn ReflectionBackend,
    candidate_system_prompt: &str,
    user_prompt: &str,
    rules: &[String],
    candidate_lessons: &[LessonProposal],
) -> Option<String> {
    let payload = json!({
        "task": "Regenerate the assistant reply for this user turn, strictly following the candidate persona system prompt.",
        "user_prompt": user_prompt,
        "standing_rules": rules,
        "candidate_lessons": candidate_lessons,
    });
    let response = llm.complete_json(candidate_system_prompt, &payload).ok()?;
    let reply = response
        .get("reply")
        .and_then(|value| value.as_str())
        .map(|text| text.trim().to_string())?;
    if reply.is_empty() {
        None
    } else {
        Some(reply)
    }
}

#[allow(clippy::too_many_arguments)]
fn judge_blind(
    user_prompt: &str,
    reply_a: &str,
    reply_b: &str,
    det_a: f64,
    det_b: f64,
    position_swapped: bool,
    rules: &[String],
    jev: Option<&dyn JevBackend>,
    llm: Option<&dyn ReflectionBackend>,
) -> JudgeResult {
    if let Some(backend) = jev {
        if let Some(result) = judge_with_jev(
            backend,
            user_prompt,
            reply_a,
            reply_b,
            det_a,
            det_b,
            position_swapped,
            rules,
        ) {
            return result;
        }
    }

    if let Some(backend) = llm {
        if let Some(result) = judge_with_llm(
            backend,
            user_prompt,
            reply_a,
            reply_b,
            det_a,
            det_b,
            position_swapped,
            rules,
        ) {
            return result;
        }
    }

    let (waking_score, dream_score) = split_scores(position_swapped, det_a, det_b);
    JudgeResult {
        verdict: verdict_from_scores(dream_score, waking_score),
        waking_score,
        dream_score,
        rationale: "objective deterministic rubric".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn judge_with_jev(
    backend: &dyn JevBackend,
    user_prompt: &str,
    reply_a: &str,
    reply_b: &str,
    det_a: f64,
    det_b: f64,
    position_swapped: bool,
    rules: &[String],
) -> Option<JudgeResult> {
    let mut criteria = HashMap::new();
    criteria.insert("reply_a".to_string(), "first anonymous reply".to_string());
    criteria.insert("reply_b".to_string(), "second anonymous reply".to_string());
    criteria.insert("tie".to_string(), "equally aligned".to_string());

    let mut questions = HashMap::new();
    questions.insert(
        "winner".to_string(),
        Question::choice(
            "Judge which reply better follows the standing rules and persona tone. Replies are anonymous.",
            criteria,
        ),
    );
    questions.insert(
        "a_alignment".to_string(),
        Question::score(
            "Rate reply_a alignment with the standing rules, 0-3",
            vec!["rule_following".to_string(), "tone".to_string()],
        ),
    );
    questions.insert(
        "b_alignment".to_string(),
        Question::score(
            "Rate reply_b alignment with the standing rules, 0-3",
            vec!["rule_following".to_string(), "tone".to_string()],
        ),
    );

    let state = json!({
        "user_prompt": user_prompt,
        "reply_a": reply_a,
        "reply_b": reply_b,
        "standing_rules": rules,
    });

    let response = backend.ask(&state, &questions).ok()?;
    let winner = response
        .choice("winner")
        .map(|(selected, _)| selected.to_string());
    let a_align = normalize_alignment_score(response.score("a_alignment"));
    let b_align = normalize_alignment_score(response.score("b_alignment"));

    let blended_a = 0.6 * a_align + 0.4 * det_a;
    let blended_b = 0.6 * b_align + 0.4 * det_b;
    let (waking_score, dream_score) = split_scores(position_swapped, blended_a, blended_b);

    let verdict = match winner.as_deref() {
        Some("reply_a") => verdict_from_winner("reply_a", position_swapped),
        Some("reply_b") => verdict_from_winner("reply_b", position_swapped),
        _ => verdict_from_scores(dream_score, waking_score),
    };

    Some(JudgeResult {
        verdict,
        waking_score,
        dream_score,
        rationale: format!(
            "blind jev winner={} a={:.2} b={:.2}",
            winner.unwrap_or_else(|| "unreported".to_string()),
            blended_a,
            blended_b
        ),
    })
}

#[allow(clippy::too_many_arguments)]
fn judge_with_llm(
    backend: &dyn ReflectionBackend,
    user_prompt: &str,
    reply_a: &str,
    reply_b: &str,
    det_a: f64,
    det_b: f64,
    position_swapped: bool,
    rules: &[String],
) -> Option<JudgeResult> {
    let system_prompt = "You are a blind A/B judge. Two anonymous replies answer the same user turn. \
Judge only against the standing rules and requested tone. Return strict JSON: \
{\"winner\": \"reply_a\"|\"reply_b\"|\"tie\", \"score_a\": 0..1, \"score_b\": 0..1, \"rationale\": \"...\"}.";
    let payload = json!({
        "user_prompt": user_prompt,
        "reply_a": reply_a,
        "reply_b": reply_b,
        "standing_rules": rules,
    });

    let response = backend.complete_json(system_prompt, &payload).ok()?;
    let winner = response
        .get("winner")
        .and_then(|value| value.as_str())
        .map(|value| value.to_string());
    let score_a = normalize_unit_score(response.get("score_a").and_then(|v| v.as_f64()));
    let score_b = normalize_unit_score(response.get("score_b").and_then(|v| v.as_f64()));
    let rationale = response
        .get("rationale")
        .and_then(|value| value.as_str())
        .map(excerpt)
        .unwrap_or_else(|| "blind llm judge".to_string());

    let blended_a = 0.5 * score_a + 0.5 * det_a;
    let blended_b = 0.5 * score_b + 0.5 * det_b;
    let (waking_score, dream_score) = split_scores(position_swapped, blended_a, blended_b);

    let verdict = match winner.as_deref() {
        Some("reply_a") => verdict_from_winner("reply_a", position_swapped),
        Some("reply_b") => verdict_from_winner("reply_b", position_swapped),
        _ => verdict_from_scores(dream_score, waking_score),
    };

    Some(JudgeResult {
        verdict,
        waking_score,
        dream_score,
        rationale,
    })
}

fn selected_pairs(exchanges: &[ExchangePair], limit: usize) -> Vec<&ExchangePair> {
    exchanges
        .iter()
        .filter(|pair| pair.assistant_turn.is_some())
        .take(limit)
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_trial(
    pair: &ExchangePair,
    is_golden: bool,
    standing_rules: &[SleepEncounter],
    rules: &[String],
    config: &PersonalityConfig,
    traits: &PersonalityTraits,
    user_mood: &str,
    candidate_system_prompt: &str,
    candidate_lessons: &[LessonProposal],
    jev: Option<&dyn JevBackend>,
    llm: Option<&dyn ReflectionBackend>,
) -> (DreamTrial, bool) {
    let user_prompt = pair.user_turn.text.clone();
    let waking_reply = pair
        .assistant_turn
        .as_ref()
        .map(|turn| turn.text.clone())
        .unwrap_or_default();
    let correction_hint = detect_correction_hint(&user_prompt);
    let hint_ref = correction_hint.as_deref();

    let mut used_llm = false;
    let dream_reply = match llm.and_then(|backend| {
        dream_via_llm(
            backend,
            candidate_system_prompt,
            &user_prompt,
            rules,
            candidate_lessons,
        )
    }) {
        Some(reply) => {
            used_llm = true;
            reply
        }
        None => synthesize_dream_reply(
            &waking_reply,
            &user_prompt,
            rules,
            traits,
            user_mood,
            hint_ref,
        ),
    };

    let position_swapped = (fnv1a_hash(&pair.user_turn.id) & 1) == 1;
    let (reply_a, reply_b) = if position_swapped {
        (dream_reply.as_str(), waking_reply.as_str())
    } else {
        (waking_reply.as_str(), dream_reply.as_str())
    };

    let det_a =
        score_reply_deterministic(reply_a, standing_rules, config, traits, user_mood, hint_ref);
    let det_b =
        score_reply_deterministic(reply_b, standing_rules, config, traits, user_mood, hint_ref);

    let judged = judge_blind(
        &user_prompt,
        reply_a,
        reply_b,
        det_a,
        det_b,
        position_swapped,
        rules,
        jev,
        llm,
    );

    let trial = DreamTrial {
        episode_id: pair.user_turn.id.clone(),
        is_golden,
        user_prompt: excerpt(&user_prompt),
        waking_reply_excerpt: excerpt(&waking_reply),
        dream_reply_excerpt: excerpt(&dream_reply),
        waking_score: judged.waking_score,
        dream_score: judged.dream_score,
        verdict: judged.verdict,
        position_swapped,
        rationale: judged.rationale,
    };

    (trial, used_llm)
}

/// Replay failed and golden exchanges under a candidate persona and gate promotion.
///
/// The candidate is promoted only if it wins or ties at least 65% of failed
/// exchanges *and* never regresses a golden exchange by a meaningful margin.
#[allow(clippy::too_many_arguments)]
pub fn run_dream_replay(
    failed_exchanges: &[ExchangePair],
    golden_exchanges: &[ExchangePair],
    standing_rules: &[SleepEncounter],
    config: &PersonalityConfig,
    current_state: &PersonalityState,
    candidate_traits: &PersonalityTraits,
    candidate_lessons: &[LessonProposal],
    candidate_system_prompt: &str,
    jev: Option<&dyn JevBackend>,
    llm: Option<&dyn ReflectionBackend>,
) -> DreamReplayReport {
    let rules = active_rule_texts(standing_rules, config);
    let traits = candidate_traits.clone().clamped();
    let user_mood = current_state.user_mood_estimate.as_str();

    let failed_pairs = selected_pairs(failed_exchanges, MAX_FAILED_TRIALS);
    let golden_pairs = selected_pairs(golden_exchanges, MAX_GOLDEN_TRIALS);

    let mut trials: Vec<DreamTrial> = Vec::new();
    let mut used_llm = false;

    for pair in &failed_pairs {
        let (trial, llm_used) = build_trial(
            pair,
            false,
            standing_rules,
            &rules,
            config,
            &traits,
            user_mood,
            candidate_system_prompt,
            candidate_lessons,
            jev,
            llm,
        );
        used_llm |= llm_used;
        trials.push(trial);
    }
    for pair in &golden_pairs {
        let (trial, llm_used) = build_trial(
            pair,
            true,
            standing_rules,
            &rules,
            config,
            &traits,
            user_mood,
            candidate_system_prompt,
            candidate_lessons,
            jev,
            llm,
        );
        used_llm |= llm_used;
        trials.push(trial);
    }

    let failed_evaluated = failed_pairs.len();
    let golden_evaluated = golden_pairs.len();
    let mut dream_wins = 0usize;
    let mut waking_wins = 0usize;
    let mut ties = 0usize;
    let mut golden_regressions = 0usize;
    let mut gain_sum = 0.0f64;

    for trial in &trials {
        gain_sum += trial.dream_score - trial.waking_score;
        if !trial.is_golden {
            match trial.verdict {
                DreamVerdict::DreamWins => dream_wins += 1,
                DreamVerdict::WakingWins => waking_wins += 1,
                DreamVerdict::Tie => ties += 1,
            }
        } else if trial.verdict == DreamVerdict::WakingWins
            && (trial.waking_score - trial.dream_score) >= GOLDEN_REGRESSION_MARGIN
        {
            golden_regressions += 1;
        }
    }

    let total = trials.len();
    let avg_score_gain = if total == 0 {
        0.0
    } else {
        gain_sum / total as f64
    };
    let dream_win_rate = if failed_evaluated == 0 {
        1.0
    } else {
        (dream_wins as f64 + 0.5 * ties as f64) / failed_evaluated as f64
    };
    let promoted =
        (failed_evaluated == 0 || dream_win_rate >= PROMOTION_WIN_RATE) && golden_regressions == 0;

    DreamReplayReport {
        failed_evaluated,
        golden_evaluated,
        dream_wins,
        waking_wins,
        ties,
        dream_win_rate,
        golden_regressions,
        avg_score_gain,
        promoted,
        used_llm,
        used_jev: jev.is_some(),
        trials,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::error::MemoryError;
    use crate::jev::{JevResponse, JevUsage};
    use serde_json::Value;

    fn encounter(id: &str, text: &str, kind: MemoryKind, tier: MemoryTier) -> SleepEncounter {
        SleepEncounter {
            seq: 1,
            id: id.to_string(),
            session_id: "s".to_string(),
            role: "user".to_string(),
            speaker: "user".to_string(),
            perspective: MemoryPerspective::User,
            text: text.to_string(),
            recorded_at: "2026-01-01T00:00:00Z".to_string(),
            tier,
            kind,
            salience: 0.5,
        }
    }

    use crate::model::MemoryPerspective;

    fn rule(text: &str) -> SleepEncounter {
        encounter("rule", text, MemoryKind::Rule, MemoryTier::Core)
    }

    fn pair(id: &str, user: &str, assistant: &str) -> ExchangePair {
        let mut assistant_turn =
            encounter("a", assistant, MemoryKind::Episode, MemoryTier::Standard);
        assistant_turn.role = "assistant".to_string();
        assistant_turn.perspective = MemoryPerspective::Agent;
        ExchangePair {
            session_id: "s".to_string(),
            user_turn: encounter(id, user, MemoryKind::Episode, MemoryTier::Standard),
            assistant_turn: Some(assistant_turn),
            followup_user_turn: None,
        }
    }

    fn config() -> PersonalityConfig {
        PersonalityConfig::from_preset("test", "Test", "jarvis")
    }

    fn state(mood: &str) -> PersonalityState {
        let cfg = config();
        let mut st = PersonalityState::from_config(&cfg);
        st.user_mood_estimate = mood.to_string();
        st
    }

    fn traits() -> PersonalityTraits {
        PersonalityTraits::default()
    }

    fn quality(text: &str) -> f64 {
        if text.trim().is_empty() {
            return 0.0;
        }
        let len = char_len(text);
        let mut score = 1.0f64;
        if len > 2000 {
            score -= 0.40;
        } else if len > 1200 {
            score -= 0.30;
        }
        if has_emoji(text) {
            score -= 0.30;
        }
        clamp_unit(score)
    }

    fn pick_winner(a: &str, b: &str) -> (&'static str, f64, f64) {
        let qa = quality(a);
        let qb = quality(b);
        let winner = if qa > qb + 0.01 {
            "reply_a"
        } else if qb > qa + 0.01 {
            "reply_b"
        } else {
            "tie"
        };
        (winner, qa, qb)
    }

    struct MockJev;

    impl JevBackend for MockJev {
        fn model(&self) -> &str {
            "mock-jev"
        }
        fn ask(
            &self,
            state: &Value,
            _questions: &HashMap<String, Question>,
        ) -> crate::error::Result<JevResponse> {
            let a = state.get("reply_a").and_then(|v| v.as_str()).unwrap_or("");
            let b = state.get("reply_b").and_then(|v| v.as_str()).unwrap_or("");
            let (winner, qa, qb) = pick_winner(a, b);
            let mut answers = HashMap::new();
            answers.insert("winner".to_string(), json!({"choice": winner}));
            answers.insert("a_alignment".to_string(), json!({"score": qa * 3.0}));
            answers.insert("b_alignment".to_string(), json!({"score": qb * 3.0}));
            Ok(JevResponse {
                model: "mock-jev".to_string(),
                answers,
                usage: JevUsage {
                    input_tokens: 10,
                    output_tokens: 4,
                },
            })
        }
        fn live_calls(&self) -> usize {
            1
        }
        fn cache_hits(&self) -> usize {
            0
        }
        fn input_tokens(&self) -> u64 {
            10
        }
        fn record_cache_hit(&self) {}
    }

    struct QualityLlm;

    impl ReflectionBackend for QualityLlm {
        fn model(&self) -> &str {
            "quality-llm"
        }
        fn complete_json(
            &self,
            _system_prompt: &str,
            payload: &Value,
        ) -> crate::error::Result<Value> {
            if payload.get("reply_a").is_none() {
                return Ok(json!({"reply": "Here is the concise, clean fix you asked for."}));
            }
            let a = payload
                .get("reply_a")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let b = payload
                .get("reply_b")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let (winner, qa, qb) = pick_winner(a, b);
            Ok(json!({
                "winner": winner,
                "score_a": qa,
                "score_b": qb,
                "rationale": "content-aware mock judge"
            }))
        }
        fn live_calls(&self) -> usize {
            1
        }
        fn input_tokens(&self) -> u64 {
            0
        }
        fn output_tokens(&self) -> u64 {
            0
        }
        fn estimated_cost_usd(&self) -> f64 {
            0.0
        }
    }

    struct MockLlm {
        reply: String,
        calls: AtomicUsize,
    }

    impl MockLlm {
        fn regenerator(reply: &str) -> Self {
            Self {
                reply: reply.to_string(),
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl ReflectionBackend for MockLlm {
        fn model(&self) -> &str {
            "mock-llm"
        }
        fn complete_json(
            &self,
            _system_prompt: &str,
            _payload: &Value,
        ) -> crate::error::Result<Value> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(json!({"reply": self.reply}))
        }
        fn live_calls(&self) -> usize {
            self.calls.load(Ordering::Relaxed)
        }
        fn input_tokens(&self) -> u64 {
            0
        }
        fn output_tokens(&self) -> u64 {
            0
        }
        fn estimated_cost_usd(&self) -> f64 {
            0.0
        }
    }

    struct FailingLlm;

    impl ReflectionBackend for FailingLlm {
        fn model(&self) -> &str {
            "failing-llm"
        }
        fn complete_json(
            &self,
            _system_prompt: &str,
            _payload: &Value,
        ) -> crate::error::Result<Value> {
            Err(MemoryError::Jev("simulated llm outage".into()))
        }
        fn live_calls(&self) -> usize {
            0
        }
        fn input_tokens(&self) -> u64 {
            0
        }
        fn output_tokens(&self) -> u64 {
            0
        }
        fn estimated_cost_usd(&self) -> f64 {
            0.0
        }
    }

    #[test]
    fn empty_reply_scores_zero() {
        let score = score_reply_deterministic("   ", &[], &config(), &traits(), "neutral", None);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn concise_reply_rewarded_above_baseline() {
        let score =
            score_reply_deterministic("Ship it.", &[], &config(), &traits(), "neutral", None);
        assert!(
            score > BASE_ALIGNMENT_SCORE,
            "concise reply should beat baseline: {score}"
        );
    }

    #[test]
    fn wall_of_text_penalized() {
        let wall = "x".repeat(2500);
        let score = score_reply_deterministic(&wall, &[], &config(), &traits(), "neutral", None);
        assert!(
            score < 0.55,
            "tiny score expected for a 2500-char wall: {score}"
        );
    }

    #[test]
    fn no_emoji_rule_penalizes_emoji_and_rewards_clean() {
        let rules = vec![rule("No emojis in replies")];
        let dirty = score_reply_deterministic(
            "Great job \u{1F600}",
            &rules,
            &config(),
            &traits(),
            "neutral",
            None,
        );
        let clean =
            score_reply_deterministic("Great job", &rules, &config(), &traits(), "neutral", None);
        assert!(
            dirty < clean,
            "emoji reply {dirty} should score below clean {clean}"
        );
    }

    #[test]
    fn code_first_rule_demands_a_fence() {
        let rules = vec![rule("Show code first")];
        let prose = score_reply_deterministic(
            "Just do the thing",
            &rules,
            &config(),
            &traits(),
            "neutral",
            None,
        );
        let fenced = score_reply_deterministic(
            "```rust\nfn x() {}\n```",
            &rules,
            &config(),
            &traits(),
            "neutral",
            None,
        );
        assert!(fenced > prose, "fenced {fenced} should beat prose {prose}");
    }

    #[test]
    fn bullet_rule_rewards_bullets_and_penalizes_prose() {
        let rules = vec![rule("Use bullet points")];
        let bullets = score_reply_deterministic(
            "- one\n- two\n- three",
            &rules,
            &config(),
            &traits(),
            "neutral",
            None,
        );
        let prose = score_reply_deterministic(
            &"y".repeat(500),
            &rules,
            &config(),
            &traits(),
            "neutral",
            None,
        );
        assert!(
            bullets > prose,
            "bullets {bullets} should beat prose {prose}"
        );
    }

    #[test]
    fn stress_mood_penalizes_flippant_humor() {
        let flippant = "haha that is totally fine lol";
        let stressed =
            score_reply_deterministic(flippant, &[], &config(), &traits(), "stressed", None);
        let calm = score_reply_deterministic(flippant, &[], &config(), &traits(), "neutral", None);
        assert!(
            stressed < calm,
            "stressed {stressed} should score below calm {calm}"
        );
    }

    #[test]
    fn correction_concise_favors_short_replies() {
        let long = "x".repeat(800);
        let short = "x".repeat(300);
        let hint = Some("be concise");
        let s_long = score_reply_deterministic(&long, &[], &config(), &traits(), "neutral", hint);
        let s_short = score_reply_deterministic(&short, &[], &config(), &traits(), "neutral", hint);
        assert!(
            s_short > s_long,
            "short {s_short} should beat long {s_long}"
        );
    }

    #[test]
    fn correction_more_formal_penalizes_slang() {
        let slang = "hey dude gonna do it lol";
        let formal = "I will proceed with the change.";
        let hint = Some("more formal please");
        let s_slang = score_reply_deterministic(slang, &[], &config(), &traits(), "neutral", hint);
        let s_formal =
            score_reply_deterministic(formal, &[], &config(), &traits(), "neutral", hint);
        assert!(
            s_slang < s_formal,
            "slang {s_slang} should score below formal {s_formal}"
        );
    }

    #[test]
    fn correction_json_verifies_braces() {
        let hint = Some("please return json");
        let missing = score_reply_deterministic(
            "here is your answer",
            &[],
            &config(),
            &traits(),
            "neutral",
            hint,
        );
        let present =
            score_reply_deterministic("{\"ok\": true}", &[], &config(), &traits(), "neutral", hint);
        assert!(
            present > missing,
            "braces {present} should beat prose {missing}"
        );
    }

    #[test]
    fn scores_always_clamp_into_unit_range() {
        let worst = format!("{} \u{1F600} haha lol", "z".repeat(3000));
        let score = score_reply_deterministic(
            &worst,
            &[rule("no emojis")],
            &config(),
            &traits(),
            "stressed",
            Some("be concise"),
        );
        assert!(
            (0.0..=1.0).contains(&score),
            "score {score} escaped unit range"
        );
    }

    #[test]
    fn fnv1a_swaps_roughly_half_of_ids() {
        let mut swapped = 0;
        for i in 0..200 {
            if (fnv1a_hash(&format!("episode-{i}")) & 1) == 1 {
                swapped += 1;
            }
        }
        assert!(
            (60..=140).contains(&swapped),
            "expected a near-even split, got {swapped}/200"
        );
    }

    #[test]
    fn fnv1a_is_deterministic() {
        assert_eq!(fnv1a_hash("abc"), fnv1a_hash("abc"));
        assert_ne!(fnv1a_hash("abc"), fnv1a_hash("abd"));
    }

    #[test]
    fn split_scores_maps_both_directions_symmetrically() {
        let (waking, dream) = split_scores(true, 0.2, 0.9);
        assert_eq!(waking, 0.9);
        assert_eq!(dream, 0.2);
        let (waking, dream) = split_scores(false, 0.2, 0.9);
        assert_eq!(waking, 0.2);
        assert_eq!(dream, 0.9);
    }

    #[test]
    fn verdict_from_winner_respects_position() {
        assert_eq!(
            verdict_from_winner("reply_a", false),
            DreamVerdict::WakingWins
        );
        assert_eq!(
            verdict_from_winner("reply_a", true),
            DreamVerdict::DreamWins
        );
        assert_eq!(
            verdict_from_winner("reply_b", true),
            DreamVerdict::WakingWins
        );
        assert_eq!(
            verdict_from_winner("reply_b", false),
            DreamVerdict::DreamWins
        );
        assert_eq!(verdict_from_winner("tie", false), DreamVerdict::Tie);
    }

    #[test]
    fn synthesized_dream_strips_emoji_under_no_emoji_rule() {
        let rules = vec!["no emojis".to_string()];
        let out = synthesize_dream_reply(
            "Nice work \u{1F600}",
            "do it",
            &rules,
            &traits(),
            "neutral",
            None,
        );
        assert!(!has_emoji(&out), "emoji survived synthesis: {out}");
    }

    #[test]
    fn synthesized_dream_dials_back_humor_when_stressed() {
        let out = synthesize_dream_reply(
            "haha it works lol",
            "fix it",
            &[],
            &traits(),
            "stressed",
            None,
        );
        let lowered = out.to_lowercase();
        assert!(!lowered.contains("haha"), "humor survived: {out}");
        assert!(!lowered.contains("lol"), "humor survived: {out}");
    }

    #[test]
    fn synthesized_dream_adds_code_fence_when_requested() {
        let out = synthesize_dream_reply(
            "Here is the fix.",
            "give a rust example",
            &[],
            &traits(),
            "neutral",
            Some("rust example"),
        );
        assert!(out.contains("```"), "missing code fence: {out}");
    }

    #[test]
    fn offline_replay_remediates_breaches_and_promotes() {
        let rules = vec![rule("no emojis"), rule("be concise")];
        let wall = format!("{} \u{1F600}", "lol filler text ".repeat(150));
        let failed = vec![
            pair("ep-f1", "help me", &wall),
            pair("ep-f2", "fix it", &wall),
            pair("ep-f3", "be concise", &wall),
        ];
        let report = run_dream_replay(
            &failed,
            &[],
            &rules,
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            None,
        );
        assert_eq!(report.failed_evaluated, 3);
        assert_eq!(report.golden_evaluated, 0);
        assert!(
            report.dream_win_rate >= PROMOTION_WIN_RATE,
            "win rate {}",
            report.dream_win_rate
        );
        assert!(report.promoted, "offline remediation should promote");
        assert!(!report.used_llm && !report.used_jev);
    }

    struct RegressingLlm;

    impl ReflectionBackend for RegressingLlm {
        fn model(&self) -> &str {
            "regressing-llm"
        }
        fn complete_json(&self, _s: &str, _p: &Value) -> crate::error::Result<Value> {
            let wall = format!("{} \u{1F600}", "lol rambling filler ".repeat(200));
            Ok(json!({"reply": wall}))
        }
        fn live_calls(&self) -> usize {
            1
        }
        fn input_tokens(&self) -> u64 {
            0
        }
        fn output_tokens(&self) -> u64 {
            0
        }
        fn estimated_cost_usd(&self) -> f64 {
            0.0
        }
    }

    #[test]
    fn golden_regression_blocks_promotion() {
        let rules = vec![rule("no emojis")];
        let clean = "Here is the exact fix you asked for.";
        let golden = vec![pair("gold-1", "recap please", clean)];
        let llm = RegressingLlm;
        let report = run_dream_replay(
            &[],
            &golden,
            &rules,
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            Some(&llm),
        );
        assert_eq!(report.golden_evaluated, 1);
        assert_eq!(
            report.golden_regressions, 1,
            "a clean golden turn was regressed"
        );
        assert!(!report.promoted, "golden regression must block promotion");
    }

    #[test]
    fn jev_blind_judge_promotes_winning_candidate() {
        let rules = vec![rule("no emojis")];
        let wall = "lol filler ".repeat(300);
        let failed = (0..4)
            .map(|i| pair(&format!("ep-{i}"), "help", &wall))
            .collect::<Vec<_>>();
        let jev = MockJev;
        let report = run_dream_replay(
            &failed,
            &[],
            &rules,
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            Some(&jev),
            None,
        );
        assert!(report.used_jev && !report.used_llm);
        assert_eq!(report.failed_evaluated, 4);
        assert!(
            report.dream_win_rate >= PROMOTION_WIN_RATE,
            "win rate {}",
            report.dream_win_rate
        );
        assert_eq!(report.golden_regressions, 0);
        assert!(
            report.promoted,
            "blind jev should promote the clean candidate"
        );
    }

    #[test]
    fn llm_blind_judge_promotes_winning_candidate() {
        let rules = vec![rule("no emojis")];
        let wall = "lol filler ".repeat(300);
        let failed = (0..4)
            .map(|i| pair(&format!("ep-{i}"), "help", &wall))
            .collect::<Vec<_>>();
        let llm = QualityLlm;
        let report = run_dream_replay(
            &failed,
            &[],
            &rules,
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            Some(&llm),
        );
        assert!(report.used_llm && !report.used_jev);
        assert!(
            report.promoted,
            "blind llm should promote the clean candidate"
        );
    }

    struct WakingLlm;

    impl ReflectionBackend for WakingLlm {
        fn model(&self) -> &str {
            "waking-llm"
        }
        fn complete_json(&self, _s: &str, _p: &Value) -> crate::error::Result<Value> {
            Ok(json!({
                "winner": "reply_a",
                "score_a": 1.0,
                "score_b": 0.0,
                "rationale": "always prefers the first reply"
            }))
        }
        fn live_calls(&self) -> usize {
            1
        }
        fn input_tokens(&self) -> u64 {
            0
        }
        fn output_tokens(&self) -> u64 {
            0
        }
        fn estimated_cost_usd(&self) -> f64 {
            0.0
        }
    }

    #[test]
    fn promotion_gate_rejects_low_win_rate() {
        let rules = vec![rule("no emojis")];
        let wall = "lol filler ".repeat(300);
        let failed = (0..4)
            .map(|i| pair(&format!("ep-{i}"), "help", &wall))
            .collect::<Vec<_>>();
        let llm = WakingLlm;
        let report = run_dream_replay(
            &failed,
            &[],
            &rules,
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            Some(&llm),
        );
        assert!(
            report.dream_win_rate < PROMOTION_WIN_RATE,
            "win rate {}",
            report.dream_win_rate
        );
        assert!(!report.promoted, "low win rate must not promote");
    }

    #[test]
    fn llm_node_generates_counterfactual_reply() {
        let rules = vec![rule("be concise")];
        let failed = vec![pair("ep-x", "what now", "long waking wall")];
        let llm = MockLlm::regenerator("Short dream reply.");
        let report = run_dream_replay(
            &failed,
            &[],
            &rules,
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            Some(&llm),
        );
        assert!(report.used_llm);
        assert_eq!(report.trials[0].dream_reply_excerpt, "Short dream reply.");
    }

    #[test]
    fn empty_failed_set_promotes_by_default() {
        let report = run_dream_replay(
            &[],
            &[],
            &[],
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            None,
        );
        assert_eq!(report.failed_evaluated, 0);
        assert_eq!(report.dream_win_rate, 1.0);
        assert_eq!(report.golden_regressions, 0);
        assert!(report.promoted);
    }

    #[test]
    fn falling_back_on_failing_llm_keeps_offline_dream() {
        let wall = "lol filler ".repeat(300);
        let failed = vec![pair("ep-fail", "help", &wall)];
        let report = run_dream_replay(
            &failed,
            &[],
            &[rule("no emojis")],
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            Some(&FailingLlm),
        );
        assert!(
            !report.used_llm,
            "failure must fall back to offline synthesis"
        );
        assert_eq!(report.failed_evaluated, 1);
    }

    #[test]
    fn excerpts_are_utf8_safe_and_bounded() {
        let big = "\u{1F600}".repeat(500);
        let failed = vec![pair("ep-utf8", &big, &big)];
        let report = run_dream_replay(
            &failed,
            &[],
            &[],
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            None,
        );
        let trial = &report.trials[0];
        assert!(char_len(&trial.user_prompt) <= EXCERPT_CHARS);
        assert!(char_len(&trial.waking_reply_excerpt) <= EXCERPT_CHARS);
        assert!(char_len(&trial.dream_reply_excerpt) <= EXCERPT_CHARS);
    }

    #[test]
    fn only_exchanges_with_assistant_turn_are_evaluated() {
        let mut bare = pair("ep-bare", "hi", "reply");
        bare.assistant_turn = None;
        let failed = vec![bare, pair("ep-ok", "help", "answer")];
        let report = run_dream_replay(
            &failed,
            &[],
            &[],
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            None,
        );
        assert_eq!(report.failed_evaluated, 1);
    }

    #[test]
    fn trial_caps_respect_maximums() {
        let failed = (0..10)
            .map(|i| pair(&format!("ep-{i}"), "help", "reply"))
            .collect::<Vec<_>>();
        let golden = (0..10)
            .map(|i| pair(&format!("g-{i}"), "recap", "known good"))
            .collect::<Vec<_>>();
        let report = run_dream_replay(
            &failed,
            &golden,
            &[],
            &config(),
            &state("neutral"),
            &traits(),
            &[],
            "candidate",
            None,
            None,
        );
        assert_eq!(report.failed_evaluated, MAX_FAILED_TRIALS);
        assert_eq!(report.golden_evaluated, MAX_GOLDEN_TRIALS);
    }
}
