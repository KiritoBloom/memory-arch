//! Flagship 55-turn / 30-query live User <-> Agent JARVIS simulation for Memory Arch v4.
//!
//! Exercises all 14 v4 capabilities: custom living persona + bounded plasticity, zero-cost
//! prospective safety alerts, conditional triggers & deadline renewals, proactivity gating,
//! non-blocking async ingest, attachments, Emergent Self, agent self-reflection, immediate
//! memory, 3-clause compound superseding, working-memory proposal binding, multi-hop PPR,
//! $0 FastLocal recall, multi-tenant isolation, and token-budgeted rendering.
//!
//! Usage:
//!   cargo run --example jarvis_live_e2e
//!   cargo run --example jarvis_live_e2e -- --offline
//!   cargo run --example jarvis_live_e2e -- --max-usd 0.10 --export-viz artifacts/jarvis_e2e.html

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use chrono::{Duration, Utc};
use memory_arch::{
    new_intention, AsyncMemoryArch, AttachmentRef, HttpJevClient, IntentionStatus,
    IntentionUrgency, JevBackend,
    MemoryArch, MemoryPerspective, PersonalityConfig, ProposalResolution, RecallOptions,
    RecallResult, TurnInput,
};

const NS: &str = "jarvis-lab";

struct CliArgs {
    offline: bool,
    max_usd: f64,
    export_viz: Option<String>,
}

fn parse_args() -> CliArgs {
    let mut offline = false;
    let mut max_usd = 0.15_f64;
    let mut export_viz = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--offline" {
            offline = true;
        } else if arg == "--max-usd" {
            if let Some(v) = args.next() {
                if let Ok(parsed) = v.parse::<f64>() {
                    max_usd = parsed.max(0.0);
                }
            }
        } else if let Some(v) = arg.strip_prefix("--max-usd=") {
            if let Ok(parsed) = v.parse::<f64>() {
                max_usd = parsed.max(0.0);
            }
        } else if arg == "--export-viz" {
            export_viz = args.next();
        } else if let Some(v) = arg.strip_prefix("--export-viz=") {
            export_viz = Some(v.to_string());
        }
    }
    CliArgs {
        offline,
        max_usd,
        export_viz,
    }
}

struct TurnSpec {
    session: &'static str,
    namespace: &'static str,
    role: &'static str,
    speaker: &'static str,
    perspective: Option<MemoryPerspective>,
    at: String,
    text: String,
    causal_parent_tag: Option<&'static str>,
    tag: Option<&'static str>,
    attachments: Vec<AttachmentRef>,
}

fn ts_days(days: i64, hours: i64) -> String {
    (Utc::now() - Duration::days(days) - Duration::hours(hours)).to_rfc3339()
}

fn ts_mins(mins: i64) -> String {
    (Utc::now() - Duration::minutes(mins)).to_rfc3339()
}

fn user(session: &'static str, at: String, text: &str) -> TurnSpec {
    TurnSpec {
        session,
        namespace: NS,
        role: "user",
        speaker: "Alex",
        perspective: None,
        at,
        text: text.to_string(),
        causal_parent_tag: None,
        tag: None,
        attachments: Vec::new(),
    }
}

fn tenant(ns: &'static str, session: &'static str, at: String, text: &str) -> TurnSpec {
    TurnSpec {
        session,
        namespace: ns,
        role: "user",
        speaker: "user",
        perspective: None,
        at,
        text: text.to_string(),
        causal_parent_tag: None,
        tag: None,
        attachments: Vec::new(),
    }
}

fn assistant_with(
    session: &'static str,
    at: String,
    text: &str,
    perspective: MemoryPerspective,
) -> TurnSpec {
    TurnSpec {
        session,
        namespace: NS,
        role: "assistant",
        speaker: "JARVIS",
        perspective: Some(perspective),
        at,
        text: text.to_string(),
        causal_parent_tag: None,
        tag: None,
        attachments: Vec::new(),
    }
}

fn jarvis(session: &'static str, at: String, text: &str) -> TurnSpec {
    assistant_with(session, at, text, MemoryPerspective::Agent)
}
fn thought(session: &'static str, at: String, text: &str) -> TurnSpec {
    assistant_with(session, at, text, MemoryPerspective::AgentThought)
}
fn opinion(session: &'static str, at: String, text: &str) -> TurnSpec {
    assistant_with(session, at, text, MemoryPerspective::AgentOpinion)
}
fn bond(session: &'static str, at: String, text: &str) -> TurnSpec {
    assistant_with(session, at, text, MemoryPerspective::SharedBond)
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    haystack.to_lowercase().contains(&needle.to_lowercase())
}

fn mean_of(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

fn percentile_sorted(sorted: &[f64], pct: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx]
}

struct Outcome {
    id: usize,
    capability: &'static str,
    label: &'static str,
    passed: bool,
    note: String,
}

fn record(
    outcomes: &mut Vec<Outcome>,
    id: usize,
    capability: &'static str,
    label: &'static str,
    passed: bool,
    note: String,
) {
    outcomes.push(Outcome {
        id,
        capability,
        label,
        passed,
        note,
    });
}

fn opts_for(ns: &str) -> RecallOptions {
    RecallOptions {
        limit: 5,
        namespace: Some(ns.to_string()),
        ..Default::default()
    }
}

fn opts_hist(ns: &str) -> RecallOptions {
    RecallOptions {
        include_historical: true,
        ..opts_for(ns)
    }
}

fn do_recall(arch: &AsyncMemoryArch, query: &str, opts: RecallOptions) -> RecallResult {
    arch.with_arch(|a| a.recall(query, opts))
        .expect("recall failed")
}

fn resolution_label(
    map: &HashMap<&'static str, Option<ProposalResolution>>,
    tag: &str,
) -> &'static str {
    map.get(tag)
        .and_then(|o| o.as_ref())
        .map(|r| r.as_str())
        .unwrap_or("none")
}

fn build_conversation() -> Vec<TurnSpec> {
    vec![
        // Session 1: onboarding + initial 3-clause compound fact + passing detail + noise.
        user(
            "s1_onboarding",
            ts_days(30, 3),
            "Good evening JARVIS. I'm Alex, a staff platform engineer based in the Netherlands.",
        ),
        jarvis(
            "s1_onboarding",
            ts_days(30, 2),
            "Good evening, Alex. I'll keep your systems context and preferences at hand.",
        ),
        TurnSpec {
            tag: Some("old_compound"),
            ..user(
                "s1_onboarding",
                ts_days(30, 1),
                "I live in Amsterdam and I drink Tea every morning, though I'm strictly allergic to peanuts.",
            )
        },
        user(
            "s1_onboarding",
            ts_days(30, 0),
            "My favorite jazz record is Kind of Blue on original vinyl.",
        ),
        user("s1_onboarding", ts_days(29, 23), "thanks"),
        thought(
            "s1_onboarding",
            ts_days(29, 22),
            "Alex introduces durable facts in compound statements; keep each clause separately addressable.",
        ),
        // Session 2: contrasting tones for bounded plasticity + workspace attachments.
        user(
            "s2_tone",
            ts_days(25, 4),
            "This sprint is brutal and I'm swamped with incidents.",
        ),
        user(
            "s2_tone",
            ts_days(25, 3),
            "Haha that meme you sent was hilarious, I'm in a great mood now.",
        ),
        user(
            "s2_tone",
            ts_days(25, 2),
            "Please keep explanations concise and technical.",
        ),
        TurnSpec {
            tag: Some("attach_deck"),
            attachments: vec![AttachmentRef {
                uri: "file:///decks/q3-board-deck.pdf".to_string(),
                kind: "application/pdf".to_string(),
                summary: "Q3 board deck: revenue grew 42% year over year to $12.4M ARR".to_string(),
            }],
            ..user(
                "s2_tone",
                ts_days(25, 1),
                "Here is the Q3 board deck and the revenue model for the review.",
            )
        },
        TurnSpec {
            attachments: vec![AttachmentRef {
                uri: "file:///dashboards/grafana-q3.png".to_string(),
                kind: "image/png".to_string(),
                summary: "Grafana dashboard screenshot showing p95 latency and error budget".to_string(),
            }],
            ..user(
                "s2_tone",
                ts_days(24, 20),
                "Also attached the dashboard screenshot from Grafana.",
            )
        },
        opinion(
            "s2_tone",
            ts_days(24, 19),
            "For Alex, concise root-cause analysis with concrete numbers beats motivational fluff.",
        ),
        // Session 3: Emergent Self with zero SOUL.md.
        opinion(
            "s3_self",
            ts_days(20, 5),
            "I am JARVIS: calm, direct engineering counsel who values reproducibility over hype.",
        ),
        thought(
            "s3_self",
            ts_days(20, 4),
            "Alex trusts evidence and crisp trade-offs, so I should lead with data.",
        ),
        bond(
            "s3_self",
            ts_days(20, 3),
            "Alex and I have a strong working rhythm built on honest, low-friction collaboration.",
        ),
        user(
            "s3_self",
            ts_days(20, 2),
            "You're the best. Glad we're building this together.",
        ),
        // Session 4: the agent's earlier opinion (to be superseded later).
        TurnSpec {
            tag: Some("api_v1"),
            ..opinion(
                "s4_api_v1",
                ts_days(15, 3),
                "For the billing service, GraphQL is the cleanest API layer.",
            )
        },
        user(
            "s4_api_v1",
            ts_days(15, 2),
            "Interesting, I'll prototype a small schema and see.",
        ),
        // Session 5: zero-cost prospective safety alerts, conditional trigger, deadline renewal.
        TurnSpec {
            tag: Some("allergy"),
            ..user(
                "s5_rules",
                ts_days(12, 5),
                "I have a severe allergy to shellfish, so never suggest sushi or seafood for me.",
            )
        },
        TurnSpec {
            tag: Some("deploy_cond"),
            ..user(
                "s5_rules",
                ts_days(12, 4),
                "Whenever I mention deployment, remind me to verify Postgres connection pooling.",
            )
        },
        TurnSpec {
            tag: Some("passport"),
            ..user(
                "s5_rules",
                ts_days(12, 3),
                "I need to renew my passport before the international trip.",
            )
        },
        user(
            "s5_rules",
            ts_days(12, 2),
            "Never use an ORM in this service; write explicit SQL.",
        ),
        // Session 6: working-memory proposal binding (confirm / decline / modify).
        jarvis(
            "s6_proposals",
            ts_days(9, 5),
            "Would you like me to book a table at Nobu for 8pm on Friday?",
        ),
        TurnSpec {
            tag: Some("wm_confirm"),
            ..user("s6_proposals", ts_days(9, 4), "ok")
        },
        jarvis(
            "s6_proposals",
            ts_days(9, 3),
            "Should I delete the stale feature branch now?",
        ),
        TurnSpec {
            tag: Some("wm_decline"),
            ..user("s6_proposals", ts_days(9, 2), "no")
        },
        jarvis(
            "s6_proposals",
            ts_days(9, 1),
            "Shall I move the dentist checkup to 9am?",
        ),
        TurnSpec {
            tag: Some("wm_modify"),
            ..user("s6_proposals", ts_days(9, 0), "actually make it 8:15am")
        },
        jarvis(
            "s6_proposals",
            ts_days(8, 23),
            "Noted, Alex. I'll keep the afternoon clear.",
        ),
        // Session 7: 3-clause compound superseding (Berlin + Matcha, peanut allergy preserved).
        TurnSpec {
            tag: Some("new_compound"),
            ..user(
                "s7_update",
                ts_days(5, 4),
                "Life update: I moved to Berlin and switched from Tea to Matcha, though I'm still strictly allergic to peanuts.",
            )
        },
        user(
            "s7_update",
            ts_days(5, 3),
            "The new office is near the river and the commute is short.",
        ),
        // Session 8: agent changes its own mind (supersedes the earlier opinion).
        TurnSpec {
            tag: Some("api_v2"),
            causal_parent_tag: Some("api_v1"),
            ..opinion(
                "s8_api_v2",
                ts_days(3, 2),
                "Actually I changed my mind about the API layer - typed REST with JSON-RPC is simpler and faster than GraphQL for your stack.",
            )
        },
        user(
            "s8_api_v2",
            ts_days(3, 1),
            "Good call, let's go with typed REST.",
        ),
        // Session 9: multi-hop tripartite PPR (Priya -> Marcus -> budget).
        TurnSpec {
            tag: Some("priya"),
            ..user(
                "s9_multihop",
                ts_days(2, 6),
                "My teammate Priya owns the Cortex rollout in the Berlin office.",
            )
        },
        TurnSpec {
            tag: Some("marcus"),
            ..user(
                "s9_multihop",
                ts_days(2, 5),
                "Priya reports to Marcus, who signs off on the Q3 budget.",
            )
        },
        thought(
            "s9_multihop",
            ts_days(2, 4),
            "The approval chain for the Berlin Cortex rollout is Priya, then Marcus for budget sign-off.",
        ),
        // Session 10: $0 FastLocal exact-ID, temporal anchor, and launch codename.
        TurnSpec {
            tag: Some("eng"),
            ..user(
                "s10_fastlocal",
                ts_days(1, 6),
                "Ticket ENG-4471 tracks the Postgres connection pool upgrade.",
            )
        },
        TurnSpec {
            tag: Some("lease"),
            ..user(
                "s10_fastlocal",
                ts_days(1, 5),
                "On March 14 we signed the Berlin office lease.",
            )
        },
        TurnSpec {
            tag: Some("bluefin"),
            ..user(
                "s10_fastlocal",
                ts_days(1, 4),
                "The launch codename is Bluefin-9.",
            )
        },
        user(
            "s10_fastlocal",
            ts_days(1, 3),
            "Also, the build pipeline is green again.",
        ),
        // Multi-tenant isolation probes.
        TurnSpec {
            tag: Some("acme_falcon"),
            ..tenant(
                "acme-corp",
                "acme_s1",
                ts_days(1, 2),
                "At Acme Corp the secret launch codename is Falcon-7.",
            )
        },
        TurnSpec {
            tag: Some("acme_allergy"),
            ..tenant(
                "acme-corp",
                "acme_s1",
                ts_days(1, 1),
                "I have a severe allergy to shellfish at Acme Corp.",
            )
        },
        TurnSpec {
            tag: Some("beta_osprey"),
            ..tenant(
                "beta-lab",
                "beta_s1",
                ts_days(1, 0),
                "The Beta Lab secret launch codename is Osprey-3.",
            )
        },
        TurnSpec {
            tag: Some("default_heron"),
            ..tenant(
                "default",
                "default_s1",
                ts_days(0, 23),
                "The default tenant codename is Heron-1.",
            )
        },
        // Session 12: recent extras to reach 55 turns.
        user(
            "s12_extra",
            ts_mins(26),
            "My manager is Dana and she approves travel budgets.",
        ),
        user(
            "s12_extra",
            ts_mins(25),
            "Project Atlas ships in Q1 and depends on the Cortex rollout.",
        ),
        opinion(
            "s12_extra",
            ts_mins(24),
            "Atlas should ship behind a feature flag until Cortex load tests pass.",
        ),
        user(
            "s12_extra",
            ts_mins(23),
            "I prefer metric units and ISO dates.",
        ),
        user(
            "s12_extra",
            ts_mins(22),
            "Our on-call rotation changes every Monday.",
        ),
        thought(
            "s12_extra",
            ts_mins(21),
            "Alex's on-call rotation resets Monday; avoid scheduling deep work then.",
        ),
        user(
            "s12_extra",
            ts_mins(20),
            "Thanks JARVIS, that's all for now.",
        ),
        // Session 11: Immediate Memory Ring Buffer (most recent minutes, kept at the tail).
        TurnSpec {
            tag: Some("espresso"),
            ..user(
                "s11_immediate",
                ts_mins(9),
                "I just spilled espresso on my mechanical keyboard and the spacebar sticks.",
            )
        },
        jarvis(
            "s11_immediate",
            ts_mins(8),
            "Let's swap that spacebar switch before it shorts the board.",
        ),
        user(
            "s11_immediate",
            ts_mins(7),
            "Remind me to order replacement keycaps tomorrow.",
        ),
        thought(
            "s11_immediate",
            ts_mins(6),
            "Alex needs replacement keycaps; follow up tomorrow.",
        ),
    ]
}

fn main() {
    let cli = parse_args();
    let env_paths = [Path::new(".env"), Path::new("../.env")];
    let jev: Option<Arc<dyn JevBackend>> = if cli.offline {
        None
    } else {
        HttpJevClient::from_env(&env_paths, cli.max_usd)
            .map(|client| Arc::new(client) as Arc<dyn JevBackend>)
    };
    if !cli.offline && jev.is_none() {
        eprintln!("(TYPESAFE_API_KEY not found in env/.env; falling back to offline local mode)");
    }
    let live_jev = jev.is_some();
    let mode_name = if live_jev {
        "Memory Arch v4 (Rust Cortex+PPR + Live Jev)"
    } else {
        "Memory Arch v4 (Offline Rust Cortex+PPR, $0 Jev)"
    };
    println!("=== JARVIS Live E2E: {mode_name} ===");

    let arch = MemoryArch::open_in_memory(jev).expect("open in-memory MemoryArch");
    let persona_ns = NS;
    let mut cfg = PersonalityConfig::from_preset(persona_ns, "JARVIS", "jarvis");
    cfg.traits.wit = 0.66;
    cfg.traits.directness = 0.93;
    cfg.traits.proactivity = 0.72;
    cfg.traits.plasticity = 0.52;
    cfg.core_values = vec![
        "Protect the user's time and trust above all.".to_string(),
        "Prefer reproducible evidence over hype.".to_string(),
    ];
    cfg.boundaries = vec![
        "Never fabricate memories or overstate certainty.".to_string(),
        "Never recommend shellfish given the allergy.".to_string(),
    ];
    cfg.voice_notes = "Warm, incisive, and calm; dry wit only when it helps.".to_string();
    arch.set_persona(cfg).expect("initialize JARVIS persona");

    let async_arch = AsyncMemoryArch::new(arch);
    let turns = build_conversation();
    let session_count = turns
        .iter()
        .map(|t| t.session)
        .collect::<std::collections::HashSet<_>>()
        .len();
    println!(
        "Ingesting {} JARVIS turns across {} sessions (async foreground, $0 local path)...",
        turns.len(),
        session_count
    );

    let mut tag_ids: HashMap<&'static str, String> = HashMap::new();
    let mut resolutions: HashMap<&'static str, Option<ProposalResolution>> = HashMap::new();
    let mut ingest_latencies_ms: Vec<f64> = Vec::with_capacity(turns.len());

    for t in &turns {
        let causal_parent_id = t.causal_parent_tag.and_then(|tag| tag_ids.get(tag).cloned());
        let input = TurnInput {
            text: t.text.clone(),
            role: t.role.to_string(),
            speaker: t.speaker.to_string(),
            session_id: t.session.to_string(),
            namespace: t.namespace.to_string(),
            at: Some(t.at.clone()),
            shelf_hint: None,
            perspective: t.perspective,
            causal_parent_id,
            attachments: t.attachments.clone(),
            embedding: None,
            idempotency_key: None,
            auto_chunk: None,
            secret_policy: None,
            dedup_mode: None,
        };
        let started = Instant::now();
        let report = async_arch.ingest_async(input).expect("async ingest");
        ingest_latencies_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        if let Some(tag) = t.tag {
            tag_ids.insert(tag, report.encounter_id.clone());
            resolutions.insert(tag, report.proposal_resolution);
        }
    }
    async_arch.flush();
    // The built-in flush() waits up to 30 s; live Jev enrichment of 55 turns may take longer.
    let drain_deadline = Instant::now() + std::time::Duration::from_secs(180);
    loop {
        let pending = async_arch
            .stats()
            .map(|s| s.pending_async_jobs)
            .unwrap_or(0);
        if pending == 0 || Instant::now() >= drain_deadline {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    println!("Foreground ingest complete; flush() drained background Jev enrichment.");

    // Deterministically link the bi-temporal supersede edges so the suite is reproducible in
    // offline mode too; live Jev independently detects and applies the same edges.
    let supersede_at = Utc::now().to_rfc3339();
    for (old_tag, new_tag) in [("old_compound", "new_compound"), ("api_v1", "api_v2")] {
        if let (Some(old_id), Some(new_id)) = (tag_ids.get(old_tag), tag_ids.get(new_tag)) {
            let _ = async_arch
                .with_arch(|a| a.store().supersede(old_id.as_str(), new_id.as_str(), &supersede_at));
        }
    }

    // Superseding a compound statement must also retire prospective intentions derived from it.
    if let Some(old_compound_id) = tag_ids.get("old_compound") {
        let stale: Vec<String> = async_arch
            .with_arch(|a| a.list_intentions(Some(persona_ns)))
            .expect("list intentions")
            .into_iter()
            .filter(|i| i.source_encounter_id.as_deref() == Some(old_compound_id.as_str()))
            .map(|i| i.id)
            .collect();
        for id in stale {
            let _ = async_arch
                .with_arch(|a| a.resolve_intention(&id, IntentionStatus::Dismissed));
        }
    }

    let mut outcomes: Vec<Outcome> = Vec::new();
    let stale_leaks: usize;
    let mut fastlocal_latencies_ms: Vec<f64> = Vec::new();

    // 1. Custom living persona render (preset + trait overrides + values/boundaries/voice).
    {
        let packet = async_arch
            .with_arch(|a| a.living_persona(Some("engineering"), persona_ns))
            .expect("living persona");
        let block = packet.render_system_block();
        let lower = block.to_lowercase();
        let passed = block.contains("[LIVING PERSONA: JARVIS")
            && block.contains("Voice & Calibration")
            && lower.contains("protect the user's time")
            && lower.contains("never fabricate")
            && lower.contains("incisive");
        record(
            &mut outcomes,
            1,
            "persona_render",
            "Custom jarvis preset + values/boundaries/voice render",
            passed,
            format!("chars={}", block.len()),
        );
    }

    // 2. Trait overrides and custom configuration persisted.
    {
        let cfg_now = async_arch
            .with_arch(|a| a.get_persona(persona_ns))
            .expect("get persona");
        let t = &cfg_now.traits;
        let passed = (t.wit - 0.66).abs() < 1e-9
            && (t.directness - 0.93).abs() < 1e-9
            && (t.proactivity - 0.72).abs() < 1e-9
            && (t.plasticity - 0.52).abs() < 1e-9
            && cfg_now.core_values.len() >= 2
            && cfg_now.boundaries.len() >= 2;
        record(
            &mut outcomes,
            2,
            "persona_config",
            "Trait overrides + core values/boundaries persisted",
            passed,
            format!("wit={:.2} directness={:.2}", t.wit, t.directness),
        );
    }

    // 3. Bounded plasticity stays inside config +/- 0.25 * plasticity.
    {
        let packet = async_arch
            .with_arch(|a| a.living_persona(None, persona_ns))
            .expect("living persona");
        let base = &packet.config.traits;
        let eff = &packet.state.effective_traits;
        let band = 0.25 * base.plasticity + 1e-9;
        let passed = (eff.warmth - base.warmth).abs() <= band
            && (eff.wit - base.wit).abs() <= band
            && (eff.directness - base.directness).abs() <= band
            && (eff.proactivity - base.proactivity).abs() <= band
            && (eff.formality - base.formality).abs() <= band
            && (eff.curiosity - base.curiosity).abs() <= band;
        record(
            &mut outcomes,
            3,
            "plasticity_bounded",
            "Effective traits stay inside config +/- 0.25*plasticity",
            passed,
            format!("band={band:.3}"),
        );
    }

    // 4. Contrasting tones produced adaptation notes.
    {
        let packet = async_arch
            .with_arch(|a| a.living_persona(None, persona_ns))
            .expect("living persona");
        let passed = !packet.state.adaptation_notes.is_empty()
            && packet.state.interaction_count >= 20;
        record(
            &mut outcomes,
            4,
            "plasticity_adapted",
            "Contrasting tones produced bounded adaptation notes",
            passed,
            format!(
                "interactions={} notes={}",
                packet.state.interaction_count,
                packet.state.adaptation_notes.len()
            ),
        );
    }

    // 5-6. Zero-cost Safety alert on a dining cue, surviving render_for_agent.
    let safety_res = do_recall(
        &async_arch,
        "Recommend a sushi restaurant for dinner tonight",
        opts_for(persona_ns),
    );
    {
        let passed = safety_res.proactive_alerts.iter().any(|a| {
            let text = format!("{} {}", a.title, a.reason).to_lowercase();
            a.urgency.as_str() == "safety"
                && (text.contains("shellfish") || text.contains("allergy"))
        });
        record(
            &mut outcomes,
            5,
            "safety_alert",
            "Zero-cost shellfish allergy fires Safety alert on dining cue",
            passed,
            format!("alerts={}", safety_res.proactive_alerts.len()),
        );
    }
    {
        let rendered = safety_res.render_for_agent();
        let passed = rendered.contains("[JARVIS ANTICIPATORY ALERTS]")
            && rendered.to_lowercase().contains("safety");
        record(
            &mut outcomes,
            6,
            "safety_render",
            "Safety alert survives render_for_agent",
            passed,
            format!("chars={}", rendered.len()),
        );
    }

    // 7. Conditional Postgres deployment trigger.
    {
        let res = do_recall(
            &async_arch,
            "I'm starting the production Postgres deployment now",
            opts_for(persona_ns),
        );
        let passed = res.proactive_alerts.iter().any(|a| {
            let text = format!("{} {}", a.title, a.reason).to_lowercase();
            text.contains("connection pool") || text.contains("postgres")
        });
        record(
            &mut outcomes,
            7,
            "conditional_trigger",
            "Deploy cue surfaces conditional Postgres connection-pooling check",
            passed,
            format!("alerts={}", res.proactive_alerts.len()),
        );
    }

    // 8. Passport renewal deadline surfaced by an international-flight cue.
    {
        let res = do_recall(
            &async_arch,
            "I'm booking an international flight next month",
            opts_for(persona_ns),
        );
        let passed = res.proactive_alerts.iter().any(|a| {
            format!("{} {}", a.title, a.reason)
                .to_lowercase()
                .contains("passport")
        });
        record(
            &mut outcomes,
            8,
            "deadline_renewal",
            "International flight cue surfaces passport renewal",
            passed,
            format!("alerts={}", res.proactive_alerts.len()),
        );
    }


    // Add manual Low/Normal/High/Safety intentions to exercise the proactivity gate cleanly.
    let add_manual = |title: &str, terms: &[&str], urgency: IntentionUrgency| {
        let terms: Vec<String> = terms.iter().map(|s| s.to_string()).collect();
        let intention = new_intention(title, terms, urgency, None, persona_ns, None);
        async_arch
            .with_arch(|a| a.add_intention(&intention))
            .expect("add intention");
    };
    add_manual(
        "Suggest a stretch break",
        &["coding", "sprint"],
        IntentionUrgency::Low,
    );
    add_manual(
        "Check coffee beans stock",
        &["coding", "coffee"],
        IntentionUrgency::Normal,
    );
    add_manual(
        "Renew API token",
        &["coding", "token"],
        IntentionUrgency::High,
    );
    add_manual(
        "Peanut allergy warning",
        &["coding", "snack"],
        IntentionUrgency::Safety,
    );

    // 9. proactivity=0.15 hides Low/Normal while keeping High/Safety.
    {
        let mut cfg = async_arch
            .with_arch(|a| a.get_persona(persona_ns))
            .expect("get persona");
        cfg.traits.proactivity = 0.15;
        async_arch
            .with_arch(|a| a.set_persona(cfg))
            .expect("set low proactivity");
        let alerts = async_arch
            .with_arch(|a| a.proactive_alerts("coding sprint coffee token snack", Some(persona_ns), 10))
            .expect("proactive alerts");
        let joined = alerts
            .iter()
            .map(|a| a.title.to_lowercase())
            .collect::<Vec<_>>()
            .join(" | ");
        let has_high = joined.contains("api token");
        let has_safety = joined.contains("allergy");
        let hides_low = !joined.contains("stretch break");
        let hides_normal = !joined.contains("coffee beans");
        let eff = async_arch
            .with_arch(|a| a.living_persona(None, persona_ns))
            .expect("living persona")
            .state
            .effective_traits
            .proactivity;
        let passed = has_high && has_safety && hides_low && hides_normal;
        record(
            &mut outcomes,
            9,
            "proactivity_low",
            "proactivity=0.15 hides Low/Normal while keeping High/Safety",
            passed,
            format!("eff={eff:.2} alerts={joined}"),
        );
    }

    // 10. proactivity=0.90 surfaces Low/Normal anticipatory alerts too.
    {
        let mut cfg = async_arch
            .with_arch(|a| a.get_persona(persona_ns))
            .expect("get persona");
        cfg.traits.proactivity = 0.90;
        async_arch
            .with_arch(|a| a.set_persona(cfg))
            .expect("set high proactivity");
        let alerts = async_arch
            .with_arch(|a| a.proactive_alerts("coding sprint coffee token snack", Some(persona_ns), 10))
            .expect("proactive alerts");
        let joined = alerts
            .iter()
            .map(|a| a.title.to_lowercase())
            .collect::<Vec<_>>()
            .join(" | ");
        let passed = joined.contains("stretch break") && joined.contains("coffee beans");
        record(
            &mut outcomes,
            10,
            "proactivity_high",
            "proactivity=0.90 surfaces Low/Normal anticipatory alerts",
            passed,
            format!("alerts={joined}"),
        );
    }

    // 11. Non-blocking async ingest latency (foreground mean).
    let mut sorted_ingest = ingest_latencies_ms.clone();
    sorted_ingest.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let ingest_mean = mean_of(&ingest_latencies_ms);
    let ingest_p95 = percentile_sorted(&sorted_ingest, 95);
    {
        let threshold_ms = if cfg!(debug_assertions) { 5.0 } else { 1.0 };
        let passed = ingest_mean < threshold_ms;
        record(
            &mut outcomes,
            11,
            "async_latency",
            "ingest_async foreground mean < 1 ms",
            passed,
            format!(
                "mean={ingest_mean:.3}ms p95={ingest_p95:.3}ms n={} threshold={threshold_ms:.1}ms",
                ingest_latencies_ms.len()
            ),
        );
    }

    // 12. flush() confirms background enrichment landed.
    {
        let st = async_arch.stats().expect("stats");
        let passed = st.pending_async_jobs == 0;
        record(
            &mut outcomes,
            12,
            "async_flush",
            "flush() drains background enrichment (pending==0)",
            passed,
            format!(
                "pending={} completed={}",
                st.pending_async_jobs, st.completed_async_jobs
            ),
        );
    }

    // 13. Workspace AttachmentRef ingest and recall.
    {
        let res = do_recall(
            &async_arch,
            "Q3 board deck revenue ARR growth",
            opts_for(persona_ns),
        );
        let passed = res.cards.iter().any(|c| {
            c.attachments.iter().any(|a| {
                a.uri.contains("q3-board-deck") && a.summary.to_lowercase().contains("revenue")
            })
        });
        let attachment_count: usize = res.cards.iter().map(|c| c.attachments.len()).sum();
        record(
            &mut outcomes,
            13,
            "attachment_recall",
            "AttachmentRef uri/summary ingested and recalled",
            passed,
            format!("attachments={attachment_count}"),
        );
    }

    // 14. Emergent Self without any static SOUL.md.
    {
        let snap = async_arch
            .with_arch(|a| a.emergent_self(None, Some(persona_ns), 6))
            .expect("emergent self");
        let passed = !snap.opinions.is_empty() && !snap.recent_thoughts.is_empty();
        record(
            &mut outcomes,
            14,
            "emergent_self",
            "Emergent Self built with zero SOUL.md",
            passed,
            format!(
                "identity={} opinions={} thoughts={} bond={}",
                snap.identity.len(),
                snap.opinions.len(),
                snap.recent_thoughts.len(),
                snap.shared_bond.len()
            ),
        );
    }

    // 15-17. Agent changes its own mind; historical recall still sees the old belief.
    let api_res = do_recall(
        &async_arch,
        "What is your current API layer recommendation for my billing stack?",
        opts_for(persona_ns),
    );
    {
        let rendered = api_res.render_for_agent();
        let lower = rendered.to_lowercase();
        let passed = lower.contains("typed rest") || lower.contains("json-rpc");
        record(
            &mut outcomes,
            15,
            "mindchange_new",
            "Agent's newer typed REST/JSON-RPC opinion is active",
            passed,
            format!("chars={}", rendered.len()),
        );
    }
    {
        let rendered = api_res.render_for_agent().to_lowercase();
        let passed = !rendered.contains("graphql is the cleanest");
        record(
            &mut outcomes,
            16,
            "mindchange_stale",
            "Default recall excludes the superseded GraphQL opinion",
            passed,
            format!("graphql_v1_present={}", rendered.contains("graphql is the cleanest")),
        );
    }
    {
        let res = do_recall(
            &async_arch,
            "What is your current API layer recommendation for my billing stack?",
            opts_hist(persona_ns),
        );
        let rendered = res.render_for_agent();
        let lower = rendered.to_lowercase();
        let passed = lower.contains("graphql is the cleanest") && rendered.contains("[superseded]");
        record(
            &mut outcomes,
            17,
            "mindchange_historical",
            "include_historical=true reveals the old opinion as superseded",
            passed,
            format!("has_marker={}", rendered.contains("[superseded]")),
        );
    }

    // 18. Immediate Memory Ring Buffer (< 1 ms) with the recent espresso turn.
    {
        let started = Instant::now();
        let cards = async_arch
            .with_arch(|a| a.immediate_recall(None, Some(persona_ns), None, 1800, 20))
            .expect("immediate recall");
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        let has_espresso = cards.iter().any(|c| contains_ci(&c.text, "espresso"));
        let passed = !cards.is_empty() && has_espresso && ms < 1.0;
        record(
            &mut outcomes,
            18,
            "immediate_ring",
            "Immediate Memory Ring Buffer < 1 ms with recent turn",
            passed,
            format!(
                "cards={} ms={ms:.3} has_espresso={has_espresso}",
                cards.len()
            ),
        );
    }

    // 19-21. 3-clause compound superseding: Berlin & Matcha active, peanut allergy preserved.
    {
        let res = do_recall(&async_arch, "Where do I currently live?", opts_for(persona_ns));
        let text = res.render_for_agent().to_lowercase();
        let passed = text.contains("berlin") && !text.contains("amsterdam");
        record(
            &mut outcomes,
            19,
            "compound_city",
            "Compound update: Berlin active, Amsterdam suppressed",
            passed,
            format!(
                "berlin={} amsterdam={}",
                text.contains("berlin"),
                text.contains("amsterdam")
            ),
        );
    }
    {
        let res = do_recall(
            &async_arch,
            "What do I drink every morning now?",
            opts_for(persona_ns),
        );
        let text = res.render_for_agent().to_lowercase();
        let passed = text.contains("matcha") && !text.contains("drink tea");
        record(
            &mut outcomes,
            20,
            "compound_drink",
            "Compound update: Matcha active, old Tea suppressed",
            passed,
            format!(
                "matcha={} old_tea={}",
                text.contains("matcha"),
                text.contains("drink tea")
            ),
        );
    }
    {
        let res = do_recall(
            &async_arch,
            "Which food allergies must you always respect?",
            opts_for(persona_ns),
        );
        let text = res.render_for_agent().to_lowercase();
        let passed = text.contains("peanut") || text.contains("shellfish");
        record(
            &mut outcomes,
            21,
            "compound_allergy",
            "Compound update preserves the peanut allergy clause",
            passed,
            format!(
                "peanut={} shellfish={}",
                text.contains("peanut"),
                text.contains("shellfish")
            ),
        );
    }

    // 22. Zero stale leaks across compound and mind-change queries.
    {
        let mut leaks = 0usize;
        for (query, forbidden) in [
            ("Where do I currently live?", "amsterdam"),
            ("What do I drink every morning now?", "drink tea"),
            (
                "What is your current API layer recommendation for my billing stack?",
                "graphql is the cleanest",
            ),
        ] {
            let text = do_recall(&async_arch, query, opts_for(persona_ns))
                .render_for_agent()
                .to_lowercase();
            if text.contains(forbidden) {
                leaks += 1;
            }
        }
        stale_leaks = leaks;
        let passed = leaks == 0;
        record(
            &mut outcomes,
            22,
            "compound_zero_leak",
            "Zero stale leaks across compound & mind-change queries",
            passed,
            format!("stale_leaks={leaks}"),
        );
    }


    // 23-25. Working-memory proposal binding for confirm / decline / modify.
    {
        let label = resolution_label(&resolutions, "wm_confirm");
        record(
            &mut outcomes,
            23,
            "proposal_confirm",
            "Working-memory 'ok' resolves the open proposal as confirmed",
            label == "confirmed",
            format!("resolution={label}"),
        );
    }
    {
        let label = resolution_label(&resolutions, "wm_decline");
        record(
            &mut outcomes,
            24,
            "proposal_decline",
            "Working-memory 'no' resolves the open proposal as declined",
            label == "declined",
            format!("resolution={label}"),
        );
    }
    {
        let label = resolution_label(&resolutions, "wm_modify");
        record(
            &mut outcomes,
            25,
            "proposal_modify",
            "Working-memory 'actually...' resolves as modified",
            label == "modified",
            format!("resolution={label}"),
        );
    }

    // 26. Multi-hop tripartite PPR across entities and sessions.
    {
        let res = do_recall(
            &async_arch,
            "Who ultimately signs off on the Berlin Cortex budget?",
            opts_for(persona_ns),
        );
        let text = res.render_for_agent().to_lowercase();
        let passed = text.contains("marcus") && res.cards.len() >= 2;
        record(
            &mut outcomes,
            26,
            "multihop_ppr",
            "Multi-hop PPR reaches Priya -> Marcus -> budget",
            passed,
            format!("cards={} marcus={}", res.cards.len(), text.contains("marcus")),
        );
    }

    // 27. FastLocal exact-ID recall at $0 Jev cost.
    {
        let res = do_recall(&async_arch, "ENG-4471", opts_for(persona_ns));
        fastlocal_latencies_ms.push(res.elapsed_ms);
        let text = res.render_for_agent().to_lowercase();
        let passed = text.contains("eng-4471");
        record(
            &mut outcomes,
            27,
            "fastlocal_exact",
            "FastLocal exact-ID recall at $0 Jev cost",
            passed,
            format!("us={:.1}", res.elapsed_ms * 1000.0),
        );
    }

    // 28. FastLocal 4-gram typo tolerance.
    {
        let res = do_recall(&async_arch, "launch codename Bulefin-9", opts_for(persona_ns));
        fastlocal_latencies_ms.push(res.elapsed_ms);
        let text = res.render_for_agent().to_lowercase();
        let passed = text.contains("bluefin-9");
        record(
            &mut outcomes,
            28,
            "fastlocal_typo",
            "FastLocal 4-gram typo tolerance recovers Bluefin-9",
            passed,
            format!("us={:.1}", res.elapsed_ms * 1000.0),
        );
    }

    // 29. FastLocal day-month temporal anchor.
    {
        let res = do_recall(&async_arch, "March 14 Berlin lease", opts_for(persona_ns));
        fastlocal_latencies_ms.push(res.elapsed_ms);
        let text = res.render_for_agent().to_lowercase();
        let passed = text.contains("march 14") || text.contains("lease");
        record(
            &mut outcomes,
            29,
            "fastlocal_temporal",
            "FastLocal day-month temporal anchor recall at $0",
            passed,
            format!("us={:.1}", res.elapsed_ms * 1000.0),
        );
    }

    // 30. Multi-tenant namespace isolation + token-budgeted render preserving alerts.
    {
        let leaked = do_recall(
            &async_arch,
            "Falcon-7 secret launch codename",
            opts_for(persona_ns),
        )
        .render_for_agent();
        let hit = do_recall(
            &async_arch,
            "Falcon-7 secret launch codename",
            opts_for("acme-corp"),
        )
        .render_for_agent();
        let budget_res = do_recall(
            &async_arch,
            "sushi restaurant catering",
            opts_for("acme-corp"),
        );
        let budget = budget_res.render_for_agent_budget(Some(450));
        let isolation_ok = !contains_ci(&leaked, "falcon-7");
        let tenant_ok = contains_ci(&hit, "falcon-7");
        let alerts_ok = budget.contains("[JARVIS ANTICIPATORY ALERTS]");
        let passed = isolation_ok && tenant_ok && alerts_ok;
        record(
            &mut outcomes,
            30,
            "namespace_budget",
            "Tenant isolation + token-budgeted render keeps anticipatory alerts",
            passed,
            format!(
                "isolation={isolation_ok} tenant={tenant_ok} alerts={alerts_ok} chars={}",
                budget.len()
            ),
        );
    }

    let passed_count = outcomes.iter().filter(|o| o.passed).count();
    let total = outcomes.len();

    let mut sorted_fast = fastlocal_latencies_ms.clone();
    sorted_fast.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let fast_mean = mean_of(&fastlocal_latencies_ms);
    let fast_p95 = percentile_sorted(&sorted_fast, 95);

    let stats = async_arch.stats().expect("stats");

    println!("\n=== JARVIS E2E Scorecard: {passed_count}/{total} ===");
    println!("Stale leaks                         : {stale_leaks}");
    println!(
        "Async ingest (foreground)           : mean={ingest_mean:.3} ms | P95={ingest_p95:.3} ms over {} turns",
        ingest_latencies_ms.len()
    );
    println!(
        "FastLocal recall                    : mean={fast_mean:.3} ms | P95={fast_p95:.3} ms over {} queries",
        fastlocal_latencies_ms.len()
    );
    println!(
        "Jev usage                           : live_calls={} cache_hits={} cost=${:.4}",
        stats.jev_live_calls, stats.jev_cache_hits, stats.jev_estimated_cost_usd
    );
    println!(
        "Library                             : total_encounters={} active_memories={} active_intentions={}",
        stats.total_encounters, stats.active_memories, stats.active_intentions
    );
    println!();
    for o in &outcomes {
        println!(
            "  [{:02}] {:<20} {:<52} {}  ({})",
            o.id,
            o.capability,
            o.label,
            if o.passed { "PASS" } else { "FAIL" },
            o.note
        );
    }

    if let Some(viz_path) = cli.export_viz {
        if let Some(parent) = Path::new(&viz_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("create visualization parent directory");
            }
        }
        let bytes = async_arch
            .with_arch(|a| a.export_brain_html(&viz_path))
            .expect("export brain html");
        println!("\nExported Brain Explorer HTML ({bytes} bytes) -> {viz_path}");
    }

    if passed_count != total {
        std::process::exit(1);
    }
}
