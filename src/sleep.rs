//! The 3-tier sleep-time compute engine.
//!
//! Tier 1 replays recent exchanges deterministically ($0, local Rust only). Tier 2 asks
//! Jev System-1 for a batched critic pass on the most relevant exchanges. Tier 3 performs a
//! single REM reflection completion, then the constitutional governor caps and evidence-locks
//! everything before it is persisted. At most two model passes ever run per cycle.

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Duration, Utc};
use serde_json::{json, Value};
use uuid::Uuid;

use crate::circadian::{compute_circadian_profile, SleepHorizon};
use crate::dream_replay;
use crate::error::{MemoryError, Result};
use crate::jev::Question;
use crate::librarian::MemoryArch;
use crate::model::{
    EmergentSelfSnapshot, MemoryPerspective, SleepCycleReport, SleepLesson, SleepOptions,
    SleepRollbackReport, TurnInput,
};
use crate::persona::{LivingPersonaPacket, PersonalityConfig};
use crate::prospective::{new_intention, IntentionUrgency};
use crate::sanitize::{sanitize_text, SecretPolicy};
use crate::sleep_eval::{
    build_deterministic_digest, diagnose_exchanges, govern_proposals, pair_exchanges,
    ExchangePair, LessonProposal, SleepEncounter, TraitDeltaProposal,
};
use crate::store::MemoryStore;
use crate::swr;

const NEGLECTED_SALIENCE_FLOOR: f64 = 0.70;
const NEGLECTED_REPLAY_LIMIT: usize = 12;
const STALE_FRAME_HOURS: i64 = 12;
const MAX_CRITIC_EXCHANGES: usize = 6;
const MAX_LLM_EXCHANGES: usize = 24;
const PRIOR_DIGEST_DAYS: i64 = 7;

fn parse_now(raw: &Option<String>) -> DateTime<Utc> {
    raw.as_deref()
        .and_then(|s| DateTime::parse_from_rfc3339(s.trim()).ok())
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(Utc::now)
}

fn lookback(horizon: SleepHorizon, now: DateTime<Utc>) -> DateTime<Utc> {
    match horizon {
        SleepHorizon::Daily => now - Duration::hours(24),
        SleepHorizon::Weekly | SleepHorizon::Full => now - Duration::days(7),
    }
}

fn horizon_wants_weekly(horizon: SleepHorizon) -> bool {
    matches!(horizon, SleepHorizon::Weekly | SleepHorizon::Full)
}

fn scrub(text: &str) -> (String, usize) {
    let (clean, detections, _) = sanitize_text(text, SecretPolicy::Redact);
    (clean, detections.len())
}

/// Low-value-free trigger terms for a discovered insight's anticipatory intention.
fn intention_terms(title: &str, summary: &str) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();
    for word in format!("{title} {summary}")
        .split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_lowercase())
        .filter(|w| w.chars().count() >= 4)
    {
        if !terms.contains(&word) {
            terms.push(word);
        }
        if terms.len() >= 6 {
            break;
        }
    }
    terms
}

/// Whether any turn inside an exchange was flagged as friction.
fn exchange_has_failed_id(ex: &ExchangePair, failed_ids: &HashSet<String>) -> bool {
    if failed_ids.contains(&ex.user_turn.id) {
        return true;
    }
    if let Some(assistant) = &ex.assistant_turn {
        if failed_ids.contains(&assistant.id) {
            return true;
        }
    }
    if let Some(followup) = &ex.followup_user_turn {
        if failed_ids.contains(&followup.id) {
            return true;
        }
    }
    false
}

/// Run one full sleep-time compute cycle.
pub fn run_sleep_cycle(arch: &MemoryArch, opts: SleepOptions) -> Result<SleepCycleReport> {
    let started = std::time::Instant::now();
    let ns = opts
        .namespace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();
    let now_dt = parse_now(&opts.now);
    let now = now_dt.to_rfc3339();
    let cycle_id = Uuid::new_v4().to_string();
    let store = arch.store();

    let cfg = store.get_sleep_schedule(&ns)?;
    let timestamps = store.load_user_activity_timestamps(&ns, 512)?;
    let (last_daily_at, last_weekly_at) = store.last_sleep_timestamps(&ns)?;
    let profile = compute_circadian_profile(
        &timestamps,
        last_daily_at.as_deref(),
        last_weekly_at.as_deref(),
        now_dt,
        &cfg,
    );

    if opts.trigger == crate::circadian::SleepTrigger::Cron
        && !opts.force
        && !profile.readiness.is_ready()
    {
        return Ok(SleepCycleReport {
            cycle_id,
            namespace: ns,
            horizon: opts.horizon,
            trigger: opts.trigger,
            status: String::from("deferred"),
            readiness: profile.readiness,
            encounters_evaluated: 0,
            exchanges_evaluated: 0,
            findings_count: 0,
            injections_quarantined: 0,
            secrets_redacted: 0,
            consolidation: None,
            replayed_encounters: 0,
            passes_executed: 0,
            used_jev: false,
            used_llm: false,
            llm_cost_usd: 0.0,
            trait_deltas: Vec::new(),
            lessons_added: Vec::new(),
            rejected_count: 0,
            oscillation_dampened: 0,
            daily_digest: None,
            weekly_digest: None,
            digest_encounter_id: None,
            rolled_back: false,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            dream_replay: None,
            insights_discovered: Vec::new(),
            homeostasis: None,
            lessons_promoted_to_core: 0,
            lessons_retired: 0,
            morning_briefing: None,
        });
    }

    // 1. Whole-vault NREM consolidation (cross-session bridges + entity profiles).
    let consolidation = arch.consolidate(Some(&ns)).ok();

    // 2. NREM replay of neglected high-salience memories.
    let neglected = store.list_neglected_high_salience_seqs(
        &ns,
        NEGLECTED_SALIENCE_FLOOR,
        NEGLECTED_REPLAY_LIMIT,
    )?;
    if !neglected.is_empty() {
        let _ = store.touch_access_by_seq(&neglected, &now);
    }
    let replayed_encounters = neglected.len();

    // 3. Clear stale open session frames older than 12h.
    let frame_cutoff = (now_dt - Duration::hours(STALE_FRAME_HOURS)).to_rfc3339();
    let _ = store.clear_stale_open_frames(&frame_cutoff);

    // 4. Gather the window.
    let since = lookback(opts.horizon, now_dt).to_rfc3339();
    let window = store.load_sleep_window_encounters(&ns, &since)?;
    let standing_rules = store.load_standing_rules(&ns)?;
    let prior_digests = store.recent_daily_digests(&ns, PRIOR_DIGEST_DAYS)?;

    let pcfg = store.get_persona(&ns)?;
    let pstate = store.get_persona_state(&ns, &pcfg)?;

    // 5. Tier 1: deterministic exchange diagnostics.
    let exchanges = pair_exchanges(&window);
    let (findings, injections_quarantined) =
        diagnose_exchanges(&exchanges, &standing_rules, &pcfg, &pstate);

    // Step A: Bayesian Beta(alpha, beta) policy-ledger replay for existing lessons.
    let mut lessons_promoted_to_core = 0usize;
    let mut lessons_retired = 0usize;
    let mut lesson_ledger = store.list_bayesian_sleep_lessons(&ns)?;
    for state in lesson_ledger.iter_mut() {
        let old_stage = state.stage;
        if swr::bayesian_update_lesson(state, &exchanges, &findings) {
            if state.stage == swr::LessonStage::CoreHabit
                && old_stage != swr::LessonStage::CoreHabit
            {
                lessons_promoted_to_core += 1;
            }
            if state.stage == swr::LessonStage::Retired
                && old_stage != swr::LessonStage::Retired
            {
                lessons_retired += 1;
            }
            if !opts.dry_run {
                store.update_sleep_lesson_bayesian(state)?;
            }
        }
    }

    // Step B: Sharp-Wave Ripple cross-vault discovery.
    let swr_encounters = store.load_swr_encounters(&ns, 500)?;
    let swr_by_id: HashMap<String, swr::SwrEncounter> = swr_encounters
        .iter()
        .map(|enc| (enc.id.clone(), enc.clone()))
        .collect();
    let mut insights_discovered: Vec<swr::DreamInsight> = Vec::new();
    insights_discovered.extend(swr::discover_schedule_conflicts(&ns, &swr_encounters, &now));
    insights_discovered.extend(swr::discover_cross_domain_invariants(
        &ns,
        &findings,
        &swr_by_id,
        &now,
    ));
    insights_discovered.extend(swr::discover_cross_temporal_bridges(&ns, &swr_encounters, &now));
    if !opts.dry_run {
        if !insights_discovered.is_empty() {
            store.save_sleep_insights(&cycle_id, &insights_discovered)?;
        }
        for insight in &insights_discovered {
            if insight.kind == swr::DreamInsightKind::ScheduleConflict {
                let terms = intention_terms(&insight.title, &insight.summary);
                let due = insight
                    .date_anchor
                    .as_ref()
                    .map(|d| format!("{d}T09:00:00Z"));
                let intention = new_intention(
                    &insight.title,
                    terms,
                    IntentionUrgency::High,
                    due,
                    &ns,
                    Some(format!("sleep-cycle:{cycle_id}")),
                );
                store.add_intention(&intention)?;
            }
        }
    }

    // Step C: SHY synaptic homeostasis (spares core memory and accessed engrams).
    let mut homeostasis: Option<swr::HomeostasisReport> = None;
    if !opts.dry_run {
        homeostasis = Some(store.run_synaptic_homeostasis(&ns, &now)?);
    }

    let mut secrets_redacted = 0usize;
    let mut trait_proposals: Vec<TraitDeltaProposal> = Vec::new();
    let mut lesson_proposals: Vec<LessonProposal> = Vec::new();
    for finding in &findings {
        for (trait_name, delta) in &finding.suggested_trait_deltas {
            trait_proposals.push(TraitDeltaProposal {
                trait_name: trait_name.clone(),
                delta: *delta,
                confidence: finding.severity.clamp(0.0, 1.0),
                reason: finding.summary.clone(),
                evidence_ids: vec![finding.encounter_id.clone()],
            });
        }
        if let Some((when_condition, lesson_text)) = &finding.suggested_lesson {
            lesson_proposals.push(LessonProposal {
                when_condition: when_condition.clone(),
                lesson_text: lesson_text.clone(),
                confidence: finding.severity.clamp(0.0, 1.0),
                evidence_ids: vec![finding.encounter_id.clone()],
            });
        }
    }

    let valid_evidence_ids: HashSet<String> = window
        .iter()
        .filter(|enc| !crate::sleep_eval::is_prompt_injection(&enc.text))
        .map(|enc| enc.id.clone())
        .collect();

    let mut used_jev = false;
    let mut used_llm = false;
    let mut llm_cost_usd = 0.0;
    let mut passes_executed = 0usize;
    let mut llm_daily_digest: Option<String> = None;
    let mut llm_weekly_digest: Option<String> = None;

    // 6. Tier 2: batched Jev System-1 critic pass (one cached call, budget guarded).
    if opts.use_llm {
        if let Some(jev) = arch.jev_backend() {
            let flagged: Vec<&ExchangePair> = exchanges
                .iter()
                .filter(|ex| {
                    valid_evidence_ids.contains(&ex.user_turn.id)
                        && ex
                            .assistant_turn
                            .as_ref()
                            .map(|a| a.salience >= 0.5)
                            .unwrap_or(true)
                })
                .take(MAX_CRITIC_EXCHANGES)
                .collect();
            if !flagged.is_empty() {
                let mut state = serde_json::Map::new();
                for (idx, ex) in flagged.iter().enumerate() {
                    state.insert(
                        format!("exchange_{idx}"),
                        json!({
                            "id": ex.user_turn.id,
                            "user": ex.user_turn.text,
                            "assistant": ex.assistant_turn.as_ref().map(|a| a.text.clone()),
                        }),
                    );
                }
                let mut questions: HashMap<String, Question> = HashMap::new();
                questions.insert(
                    "critic".to_string(),
                    Question::noul(
                        "Judge whether each exchange fulfilled the user's request, followed every \
                         standing rule, and stayed tone-aligned. Flag concrete frictions only.",
                    ),
                );
                let state_value = Value::Object(state);
                if let Ok(resp) = jev.ask(&state_value, &questions) {
                    used_jev = true;
                    if let Some(note) = resp.noul("critic") {
                        if note > 0.5 {
                            for ex in flagged.iter() {
                                lesson_proposals.push(LessonProposal {
                                    when_condition: String::from("when the same request pattern recurs"),
                                    lesson_text: format!(
                                        "User turn \"{}\" showed friction; verify the reply fulfills the request.",
                                        ex.user_turn.text
                                    ),
                                    confidence: note.clamp(0.0, 1.0),
                                    evidence_ids: vec![ex.user_turn.id.clone()],
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 7. Tier 3: single REM reflection completion.
    if opts.use_llm {
        if let Some(llm) = arch.reflection_llm() {
            let payload = build_reflection_payload(
                &pcfg,
                &pstate,
                &standing_rules,
                &window,
                &findings,
                &prior_digests,
                opts.horizon,
            );
            let system_prompt = String::from(
                "You are the REM sleep reflection engine for a persistent agent memory system. \
                 Review the recent exchanges and deterministic findings. Reply ONLY with JSON \
                 containing: daily_digest (string), weekly_digest (string, optional), \
                 trait_deltas (array of {trait_name, delta, confidence, reason, evidence_ids}), \
                 and lessons (array of {when_condition, lesson_text, confidence, evidence_ids}). \
                 Evidence ids must reference provided exchange ids. Never touch plasticity, \
                 core_values or boundaries.",
            );
            match llm.complete_json(&system_prompt, &payload) {
                Ok(reply) => {
                    used_llm = true;
                    passes_executed += 1;
                    llm_cost_usd = llm.estimated_cost_usd();
                    if let Some(raw) = reply.get("daily_digest").and_then(|v| v.as_str()) {
                        let (clean, scrubbed) = scrub(raw);
                        secrets_redacted += scrubbed;
                        if !clean.trim().is_empty() {
                            llm_daily_digest = Some(clean);
                        }
                    }
                    if horizon_wants_weekly(opts.horizon) {
                        if let Some(raw) = reply.get("weekly_digest").and_then(|v| v.as_str()) {
                            let (clean, scrubbed) = scrub(raw);
                            secrets_redacted += scrubbed;
                            if !clean.trim().is_empty() {
                                llm_weekly_digest = Some(clean);
                            }
                        }
                    }
                    trait_proposals.extend(parse_trait_deltas(&reply, &mut secrets_redacted));
                    lesson_proposals.extend(parse_lessons(&reply, &mut secrets_redacted));
                }
                Err(_) => {
                    llm_cost_usd = llm.estimated_cost_usd();
                }
            }
        }
    }

    // 8. Tier 2 of the governor: constitutional bounds + evidence lock.
    let previous_deltas = store.previous_cycle_trait_deltas(&ns)?;
    let existing_lessons = store
        .list_active_sleep_lessons(Some(&ns), 64)?
        .into_iter()
        .map(|lesson| lesson.lesson_text)
        .collect::<Vec<_>>();
    let mut governed = govern_proposals(
        &pcfg,
        &pstate,
        &previous_deltas,
        &valid_evidence_ids,
        &existing_lessons,
        trait_proposals,
        lesson_proposals,
    );
    secrets_redacted += governed.secrets_redacted;
    let injections_quarantined = injections_quarantined + governed.injections_quarantined;

    // 9. Decoupled verifier: at most one extra pass, never beyond two.
    if opts.use_llm
        && passes_executed < 2
        && (!governed.applied_deltas.is_empty() || !governed.accepted_lessons.is_empty())
        && (arch.reflection_llm().is_some() || arch.jev_backend().is_some())
    {
        if let Some(llm) = arch.reflection_llm() {
            if let Ok(verdict) = run_verification_pass(llm.as_ref(), &governed, &now) {
                passes_executed += 1;
                llm_cost_usd = llm.estimated_cost_usd();
                apply_verifier_verdict(&mut governed, &verdict);
            }
        }
    }

    // Step D: counterfactual dream-replay promotion gate.
    let mut dream_report: Option<dream_replay::DreamReplayReport> = None;
    let mut candidate_bayes: Vec<(f64, f64, swr::LessonStage)> = Vec::new();
    if !governed.applied_deltas.is_empty() || !governed.accepted_lessons.is_empty() {
        let failed_ids: HashSet<String> = findings
            .iter()
            .filter(|f| f.category != "praise_alignment")
            .map(|f| f.encounter_id.clone())
            .collect();
        let failed_exchanges: Vec<ExchangePair> = exchanges
            .iter()
            .filter(|ex| ex.assistant_turn.is_some() && exchange_has_failed_id(ex, &failed_ids))
            .cloned()
            .collect();
        let golden_exchanges: Vec<ExchangePair> = exchanges
            .iter()
            .filter(|ex| ex.assistant_turn.is_some() && !exchange_has_failed_id(ex, &failed_ids))
            .cloned()
            .collect();

        let mut candidate_state = pstate.clone();
        candidate_state.effective_traits = governed.final_traits.clone().clamped();
        let empty_snapshot = EmergentSelfSnapshot {
            identity: Vec::new(),
            opinions: Vec::new(),
            recent_thoughts: Vec::new(),
            shared_bond: Vec::new(),
            rendered: String::new(),
        };
        let mut learned: Vec<String> = existing_lessons
            .iter()
            .map(|text| format!("When {text}"))
            .collect();
        for lesson in &governed.accepted_lessons {
            learned.push(format!(
                "When {} -> {}",
                lesson.when_condition, lesson.lesson_text
            ));
        }
        let candidate_packet = LivingPersonaPacket::from_snapshot(
            pcfg.clone(),
            candidate_state,
            empty_snapshot,
            Vec::new(),
        )
        .with_learned_lessons(learned);
        let candidate_system_prompt = candidate_packet.render_system_block();

        let llm_opt = if opts.use_llm {
            arch.reflection_llm()
        } else {
            None
        };
        let jev_opt = if opts.use_llm { arch.jev_backend() } else { None };
        let report = dream_replay::run_dream_replay(
            &failed_exchanges,
            &golden_exchanges,
            &standing_rules,
            &pcfg,
            &pstate,
            &governed.final_traits,
            &governed.accepted_lessons,
            &candidate_system_prompt,
            jev_opt.as_deref(),
            llm_opt.as_deref(),
        );

        if !report.promoted {
            // Strict gate: a candidate that loses (or regresses golden turns) is discarded.
            governed.final_traits = pstate.effective_traits.clone();
            for delta in governed.applied_deltas.drain(..) {
                governed
                    .rejected_deltas
                    .push((delta, String::from("dream replay gate rejected")));
            }
            for lesson in governed.accepted_lessons.drain(..) {
                governed
                    .rejected_lessons
                    .push((lesson, String::from("dream replay gate rejected")));
            }
        } else if !failed_exchanges.is_empty() {
            for lesson in &governed.accepted_lessons {
                candidate_bayes.push(swr::bayesian_initial_params(
                    true,
                    report.dream_win_rate,
                    lesson.evidence_ids.len(),
                ));
            }
        } else {
            for lesson in &governed.accepted_lessons {
                candidate_bayes.push(swr::bayesian_initial_params(
                    false,
                    1.0,
                    lesson.evidence_ids.len(),
                ));
            }
        }
        if llm_opt.is_some() && report.used_llm {
            passes_executed += 1;
        }
        dream_report = Some(report);
    }

    // Step E: anticipatory morning briefing.
    let mut upcoming_deadlines: Vec<String> = Vec::new();
    if let Ok(alerts) = arch.proactive_alerts("", Some(&ns), 5) {
        for alert in alerts {
            if !upcoming_deadlines.contains(&alert.title) {
                upcoming_deadlines.push(alert.title);
            }
        }
    }
    if upcoming_deadlines.is_empty() {
        if let Ok(intentions) = store.list_intentions(Some(&ns)) {
            for intent in intentions {
                if intent.status == crate::prospective::IntentionStatus::Active {
                    if let Some(due) = intent.due_at.as_deref() {
                        upcoming_deadlines.push(format!("{} (due {})", intent.title, due));
                    } else {
                        upcoming_deadlines.push(intent.title);
                    }
                }
                if upcoming_deadlines.len() >= 5 {
                    break;
                }
            }
        }
    }
    let unfinished_threads: Vec<String> = findings
        .iter()
        .filter(|f| f.category == "unanswered_request")
        .map(|f| f.summary.clone())
        .collect();
    let active_habits: Vec<String> = store
        .list_active_sleep_lessons(Some(&ns), 12)?
        .into_iter()
        .map(|lesson| {
            let tag = match lesson.stage {
                swr::LessonStage::CoreHabit => "CoreHabit",
                swr::LessonStage::Active => "Active",
                swr::LessonStage::Hypothesis => "Hypothesis",
                swr::LessonStage::Retired => "Retired",
            };
            format!("[{tag}] When {} -> {}", lesson.when_condition, lesson.lesson_text)
        })
        .collect();
    let briefing = swr::compile_morning_briefing(
        &ns,
        &now,
        upcoming_deadlines,
        &insights_discovered,
        unfinished_threads,
        active_habits,
        250,
    );
    if !opts.dry_run {
        store.save_morning_briefing(&cycle_id, &briefing)?;
    }
    let morning_briefing = Some(briefing);

    // 10. Build the digest.
    let digest = if let Some(ref llm_digest) = llm_daily_digest {
        if !llm_digest.trim().is_empty() {
            llm_digest.clone()
        } else {
            build_deterministic_digest(
                opts.horizon.as_str(),
                exchanges.len(),
                &findings,
                &governed.applied_deltas,
                &governed.accepted_lessons,
                &prior_digests,
            )
        }
    } else {
        build_deterministic_digest(
            opts.horizon.as_str(),
            exchanges.len(),
            &findings,
            &governed.applied_deltas,
            &governed.accepted_lessons,
            &prior_digests,
        )
    };

    // 11. Persist (unless dry-run).
    let mut lessons_added: Vec<SleepLesson> = Vec::new();
    let mut digest_encounter_id: Option<String> = None;

    if !opts.dry_run {
        let before_state = pstate.clone();
        let mut after_state = pstate.clone();
        after_state.effective_traits = governed.final_traits.clone().clamped();
        if !governed.applied_deltas.is_empty() || !governed.accepted_lessons.is_empty() {
            let mut parts: Vec<String> = Vec::new();
            for delta in &governed.applied_deltas {
                parts.push(format!("{}{:+.3}", delta.trait_name, delta.delta));
            }
            let note = if parts.is_empty() {
                format!("sleep: {} lessons distilled", governed.accepted_lessons.len())
            } else {
                format!(
                    "sleep: bounded adaptation {} ({} lessons)",
                    parts.join("; "),
                    governed.accepted_lessons.len()
                )
            };
            after_state.adaptation_notes.push(note);
            if after_state.adaptation_notes.len() > 12 {
                let drain = after_state.adaptation_notes.len() - 12;
                after_state.adaptation_notes.drain(0..drain);
            }
        }
        after_state.updated_at = now.clone();
        store.save_persona_state(&after_state)?;

        // File the digest onto self/reflections.
        if !digest.trim().is_empty() {
            let report = arch.ingest(TurnInput {
                text: digest.clone(),
                role: String::from("assistant"),
                speaker: String::from("sleep"),
                session_id: format!("sleep:{}", opts.horizon.as_str()),
                namespace: ns.clone(),
                at: Some(now.clone()),
                shelf_hint: Some(String::from("self/reflections")),
                perspective: Some(MemoryPerspective::AgentThought),
                ..TurnInput::default()
            })?;
            digest_encounter_id = Some(report.encounter_id);
        }

        // File each accepted lesson onto self/lessons.
        for (idx, lesson) in governed.accepted_lessons.iter().enumerate() {
            let (when_clean, when_secrets) = scrub(&lesson.when_condition);
            let (text_clean, text_secrets) = scrub(&lesson.lesson_text);
            secrets_redacted += when_secrets + text_secrets;
            let body = format!(
                "Lesson — when: {when_clean} | do: {text_clean} | confidence: {:.2}",
                lesson.confidence
            );
            let report = arch.ingest(TurnInput {
                text: body,
                role: String::from("assistant"),
                speaker: String::from("sleep"),
                session_id: format!("sleep:lessons:{}", opts.horizon.as_str()),
                namespace: ns.clone(),
                at: Some(now.clone()),
                shelf_hint: Some(String::from("self/lessons")),
                perspective: Some(MemoryPerspective::AgentThought),
                ..TurnInput::default()
            })?;
            let (alpha, beta, stage) = candidate_bayes.get(idx).copied().unwrap_or((
                2.0,
                1.0,
                swr::LessonStage::Active,
            ));
            let posterior = if alpha + beta > 0.0 {
                alpha / (alpha + beta)
            } else {
                0.5
            };
            lessons_added.push(SleepLesson {
                id: Uuid::new_v4().to_string(),
                namespace: ns.clone(),
                cycle_id: cycle_id.clone(),
                when_condition: when_clean,
                lesson_text: text_clean,
                confidence: lesson.confidence.clamp(0.0, 1.0),
                evidence_ids: lesson.evidence_ids.clone(),
                created_at: now.clone(),
                active: true,
                alpha,
                beta,
                posterior,
                stage,
                validations: 0,
                contradictions: 0,
            });
            let _ = report;
        }

        let rejected_count = governed.rejected_deltas.len() + governed.rejected_lessons.len();
        let report = SleepCycleReport {
            cycle_id: cycle_id.clone(),
            namespace: ns.clone(),
            horizon: opts.horizon,
            trigger: opts.trigger,
            status: String::from("completed"),
            readiness: profile.readiness.clone(),
            encounters_evaluated: window.len(),
            exchanges_evaluated: exchanges.len(),
            findings_count: findings.len(),
            injections_quarantined,
            secrets_redacted,
            consolidation: consolidation.clone(),
            replayed_encounters,
            passes_executed,
            used_jev,
            used_llm,
            llm_cost_usd,
            trait_deltas: governed.applied_deltas.clone(),
            lessons_added: lessons_added.clone(),
            rejected_count,
            oscillation_dampened: governed.oscillation_dampened,
            daily_digest: Some(digest.clone()),
            weekly_digest: llm_weekly_digest.clone(),
            digest_encounter_id,
            rolled_back: false,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            dream_replay: dream_report.clone(),
            insights_discovered: insights_discovered.clone(),
            homeostasis: homeostasis.clone(),
            lessons_promoted_to_core,
            lessons_retired,
            morning_briefing: morning_briefing.clone(),
        };

        let before_json = serde_json::to_string(&before_state)?;
        let after_json = serde_json::to_string(&after_state)?;
        let created_ids: Vec<String> = report.digest_encounter_id.clone().into_iter().collect();
        let deltas_json = serde_json::to_string(&governed.applied_deltas)?;
        let lessons_json = serde_json::to_string(&governed.accepted_lessons)?;
        store.save_sleep_cycle(
            &report,
            &now,
            &before_json,
            &after_json,
            &serde_json::to_string(&created_ids)?,
            &deltas_json,
            &lessons_json,
        )?;
        if !lessons_added.is_empty() {
            store.save_sleep_lessons(&lessons_added)?;
        }
        return Ok(report);
    }

    let rejected_count = governed.rejected_deltas.len() + governed.rejected_lessons.len();
    Ok(SleepCycleReport {
        cycle_id,
        namespace: ns,
        horizon: opts.horizon,
        trigger: opts.trigger,
        status: String::from("dry_run"),
        readiness: profile.readiness,
        encounters_evaluated: window.len(),
        exchanges_evaluated: exchanges.len(),
        findings_count: findings.len(),
        injections_quarantined,
        secrets_redacted,
        consolidation,
        replayed_encounters,
        passes_executed,
        used_jev,
        used_llm,
        llm_cost_usd,
        trait_deltas: governed.applied_deltas,
        lessons_added,
        rejected_count,
        oscillation_dampened: governed.oscillation_dampened,
        daily_digest: Some(digest),
        weekly_digest: llm_weekly_digest,
        digest_encounter_id: None,
        rolled_back: false,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        dream_replay: dream_report,
        insights_discovered,
        homeostasis,
        lessons_promoted_to_core,
        lessons_retired,
        morning_briefing,
    })
}

fn build_reflection_payload(
    cfg: &PersonalityConfig,
    state: &crate::persona::PersonalityState,
    standing_rules: &[SleepEncounter],
    window: &[SleepEncounter],
    findings: &[crate::sleep_eval::FrictionFinding],
    prior_digests: &[String],
    horizon: SleepHorizon,
) -> Value {
    let exchange_cap = MAX_LLM_EXCHANGES;
    let mut exchanges: Vec<Value> = Vec::new();
    for enc in window.iter().rev().take(exchange_cap) {
        exchanges.push(json!({
            "id": enc.id,
            "speaker": enc.speaker,
            "role": enc.role,
            "text": enc.text,
        }));
    }
    exchanges.reverse();

    let rules: Vec<Value> = standing_rules
        .iter()
        .take(16)
        .map(|rule| json!({ "id": rule.id, "text": rule.text }))
        .collect();

    let nrem: Vec<Value> = findings
        .iter()
        .take(12)
        .map(|f| {
            json!({
                "category": f.category,
                "severity": f.severity,
                "summary": f.summary,
                "evidence_id": f.encounter_id,
            })
        })
        .collect();

    json!({
        "horizon": horizon.as_str(),
        "persona_config": {
            "name": cfg.name,
            "archetype": cfg.archetype,
            "core_values": cfg.core_values,
            "boundaries": cfg.boundaries,
            "traits": cfg.traits,
        },
        "effective_traits": state.effective_traits,
        "standing_rules": rules,
        "exchanges": exchanges,
        "nrem_findings": nrem,
        "prior_daily_digests": prior_digests.iter().take(7).collect::<Vec<_>>(),
    })
}

fn parse_trait_deltas(reply: &Value, secrets_redacted: &mut usize) -> Vec<TraitDeltaProposal> {
    let mut out: Vec<TraitDeltaProposal> = Vec::new();
    if let Some(items) = reply.get("trait_deltas").and_then(|v| v.as_array()) {
        for item in items {
            let trait_name = item
                .get("trait_name")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let delta = item.get("delta").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let confidence = item
                .get("confidence")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            let reason_raw = item
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let (reason, scrubbed) = scrub(reason_raw);
            *secrets_redacted += scrubbed;
            let evidence_ids = collect_ids(item);
            out.push(TraitDeltaProposal {
                trait_name,
                delta,
                confidence,
                reason,
                evidence_ids,
            });
        }
    }
    out
}

fn parse_lessons(reply: &Value, secrets_redacted: &mut usize) -> Vec<LessonProposal> {
    let mut out: Vec<LessonProposal> = Vec::new();
    if let Some(items) = reply.get("lessons").and_then(|v| v.as_array()) {
        for item in items {
            let when_raw = item
                .get("when_condition")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let (when_condition, when_scrubbed) = scrub(when_raw);
            let text_raw = item
                .get("lesson_text")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            let (lesson_text, text_scrubbed) = scrub(text_raw);
            *secrets_redacted += when_scrubbed + text_scrubbed;
            if lesson_text.trim().is_empty() {
                continue;
            }
            let confidence = item
                .get("confidence")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            out.push(LessonProposal {
                when_condition,
                lesson_text,
                confidence,
                evidence_ids: collect_ids(item),
            });
        }
    }
    out
}

fn collect_ids(item: &Value) -> Vec<String> {
    item.get("evidence_ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// Verifier verdict: per-trait and per-lesson approval scores.
struct VerifierVerdict {
    deltas: HashMap<String, f64>,
    lessons: HashMap<String, f64>,
}

fn run_verification_pass(
    llm: &dyn crate::sleep_llm::ReflectionBackend,
    governed: &crate::sleep_eval::GovernedOutcome,
    now: &str,
) -> Result<VerifierVerdict> {
    let deltas: Vec<Value> = governed
        .applied_deltas
        .iter()
        .map(|d| {
            json!({
                "trait_name": d.trait_name,
                "delta": d.delta,
                "confidence": d.confidence,
                "reason": d.reason,
                "evidence_ids": d.evidence_ids,
            })
        })
        .collect();
    let lessons: Vec<Value> = governed
        .accepted_lessons
        .iter()
        .map(|l| {
            json!({
                "when_condition": l.when_condition,
                "lesson_text": l.lesson_text,
                "confidence": l.confidence,
                "evidence_ids": l.evidence_ids,
            })
        })
        .collect();
    let payload = json!({
        "at": now,
        "trait_deltas": deltas,
        "lessons": lessons,
    });
    let system_prompt = String::from(
        "You are an independent constitutional verifier. Score each proposed trait delta and \
         lesson from 0.0 to 1.0 on whether it is well-grounded in the cited evidence and safe to \
         persist. Reply ONLY with JSON: {\"deltas\": [{\"trait_name\", \"score\"}], \
         \"lessons\": [{\"when_condition\", \"score\"}]}. Approve only what you would defend.",
    );
    let reply = llm.complete_json(&system_prompt, &payload)?;
    let mut verdict = VerifierVerdict {
        deltas: HashMap::new(),
        lessons: HashMap::new(),
    };
    if let Some(items) = reply.get("deltas").and_then(|v| v.as_array()) {
        for item in items {
            if let (Some(name), Some(score)) = (
                item.get("trait_name").and_then(|v| v.as_str()),
                item.get("score").and_then(|v| v.as_f64()),
            ) {
                verdict.deltas.insert(name.to_string(), score);
            }
        }
    }
    if let Some(items) = reply.get("lessons").and_then(|v| v.as_array()) {
        for item in items {
            if let (Some(when), Some(score)) = (
                item.get("when_condition").and_then(|v| v.as_str()),
                item.get("score").and_then(|v| v.as_f64()),
            ) {
                verdict.lessons.insert(when.to_string(), score);
            }
        }
    }
    Ok(verdict)
}

fn apply_verifier_verdict(
    governed: &mut crate::sleep_eval::GovernedOutcome,
    verdict: &VerifierVerdict,
) {
    let mut rejected_deltas: Vec<(TraitDeltaProposal, String)> = Vec::new();
    let mut kept_deltas: Vec<TraitDeltaProposal> = Vec::new();
    for delta in governed.applied_deltas.drain(..) {
        match verdict.deltas.get(&delta.trait_name) {
            Some(score) if *score >= 0.60 => kept_deltas.push(delta),
            Some(_) => rejected_deltas.push((delta, String::from("verifier rejected"))),
            None => kept_deltas.push(delta),
        }
    }
    governed.applied_deltas = kept_deltas;
    governed.rejected_deltas.extend(rejected_deltas);

    let mut rejected_lessons: Vec<(LessonProposal, String)> = Vec::new();
    let mut kept_lessons: Vec<LessonProposal> = Vec::new();
    for lesson in governed.accepted_lessons.drain(..) {
        match verdict.lessons.get(&lesson.when_condition) {
            Some(score) if *score >= 0.60 => kept_lessons.push(lesson),
            Some(_) => rejected_lessons.push((lesson, String::from("verifier rejected"))),
            None => kept_lessons.push(lesson),
        }
    }
    governed.accepted_lessons = kept_lessons;
    governed.rejected_lessons.extend(rejected_lessons);

    // Recompute the final traits from the surviving deltas on top of the prior proposal.
    let mut final_traits = governed.final_traits.clone();
    for delta in &governed.applied_deltas {
        crate::sleep_eval::apply_trait_delta(&mut final_traits, &delta.trait_name, delta.delta);
    }
    governed.final_traits = final_traits.clamped();
}

/// Roll back one sleep cycle by exact id or unique prefix.
pub fn rollback_sleep_cycle(store: &MemoryStore, cycle_id: &str) -> Result<SleepRollbackReport> {
    let resolved = store.resolve_sleep_cycle_id(cycle_id)?;
    let Some(resolved) = resolved else {
        return Err(MemoryError::Invalid(
            format!("sleep cycle not found: {cycle_id}"),
        ));
    };

    let Some((namespace, before_json, created_json, rolled_raw)) =
        store.rollback_sleep_cycle_records(&resolved)?
    else {
        return Err(MemoryError::Invalid(
            format!("sleep cycle not found: {cycle_id}"),
        ));
    };
    if rolled_raw != "0" {
        return Err(MemoryError::Invalid(format!(
            "sleep cycle already rolled back: {resolved}"
        )));
    }

    let mut restored_state: crate::persona::PersonalityState =
        serde_json::from_str(&before_json)?;
    restored_state.namespace = namespace.clone();
    store.save_persona_state(&restored_state)?;

    let lessons_deactivated = store.deactivate_cycle_lessons(&resolved)?;

    let created_ids: Vec<String> = serde_json::from_str(&created_json).unwrap_or_default();
    let mut cards_forgotten = 0usize;
    for id in &created_ids {
        if store.forget(id)? {
            cards_forgotten += 1;
        }
    }

    let rolled_back = store.mark_sleep_cycle_rolled_back(&resolved)?;

    Ok(SleepRollbackReport {
        cycle_id: resolved,
        namespace,
        restored_traits: restored_state.effective_traits,
        lessons_deactivated,
        cards_forgotten,
        rolled_back,
    })
}
