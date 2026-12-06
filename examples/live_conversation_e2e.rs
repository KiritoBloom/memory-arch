//! End-to-End Live Conversation Benchmark & Verification Suite for Memory Arch v3
//!
//! Synthesizes a realistic 46-turn multi-week conversation between Maya (User) and
//! Nova (Personal AI Agent) in namespace `"maya"` (plus 2 isolated turns in `"other-user"`),
//! exercising every Memory Arch v3 capability:
//!   - 3-clause compound statement + surgical single-clause partial update
//!   - Emergent Autobiographical Self (zero `SOUL.md`!) with causal entanglement + mind changes
//!   - Working-memory contextual gating ("ok", "no", "actually make it 8:15am", contextual vs empty "I'm bored")
//!   - Multi-hop HippoRAG-2 Personalized PageRank (PPR) across separate sessions
//!   - Zero-overlap passing mention, exact IDs, fuzzy typos, temporal anchors, direct vault browse
//!   - Immediate Memory Surface (< 1ms working window)
//!   - Multi-tenant namespace isolation, token-budget packing, and zero-forgetting lineage
//!
//! Usage:
//!   cargo run --example live_conversation_e2e
//!   cargo run --example live_conversation_e2e -- --offline
//!   cargo run --example live_conversation_e2e -- --export-viz brain_e2e.html

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use chrono::{Duration, Utc};
use memory_arch::{
    HttpJevClient, JevBackend, MemoryArch, MemoryPerspective, RecallOptions, RecallPath, TurnInput,
};

struct CliArgs {
    offline: bool,
    export_viz: Option<String>,
}

fn parse_args() -> CliArgs {
    let mut offline = false;
    let mut export_viz = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--offline" {
            offline = true;
        } else if arg == "--export-viz" {
            export_viz = args.next();
        } else if let Some(val) = arg.strip_prefix("--export-viz=") {
            export_viz = Some(val.to_string());
        }
    }
    CliArgs {
        offline,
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
    text: &'static str,
    causal_parent_tag: Option<&'static str>,
    tag: Option<&'static str>,
}

struct QuerySpec {
    id: usize,
    category: &'static str,
    label: &'static str,
}

struct QueryOutcome {
    id: usize,
    category: &'static str,
    label: &'static str,
    passed: bool,
    path_label: String,
    elapsed_ms: f64,
    note: String,
}

fn build_conversation() -> Vec<TurnSpec> {
    let now = Utc::now();
    let ts_days = |days: i64, mins: i64| -> String {
        (now - Duration::days(days) - Duration::minutes(mins)).to_rfc3339()
    };
    let ts_mins = |mins: i64| -> String { (now - Duration::minutes(mins)).to_rfc3339() };

    let user_t = |session: &'static str, at: String, text: &'static str| TurnSpec {
        session,
        namespace: "maya",
        role: "user",
        speaker: "Maya",
        perspective: Some(MemoryPerspective::User),
        at,
        text,
        causal_parent_tag: None,
        tag: None,
    };

    let asst_t = |session: &'static str, at: String, text: &'static str| TurnSpec {
        session,
        namespace: "maya",
        role: "assistant",
        speaker: "Nova",
        perspective: Some(MemoryPerspective::Agent),
        at,
        text,
        causal_parent_tag: None,
        tag: None,
    };

    vec![
        // Session 1: Onboarding & 3-clause compound fact + passing mention + noise (21d ago)
        user_t("s_onboarding", ts_days(21, 30), "Hi Nova! I'm Maya, a backend systems engineer."),
        asst_t("s_onboarding", ts_days(21, 29), "Hey Maya! Good to meet you — tell me a bit about your setup and life."),
        TurnSpec {
            tag: Some("seattle_compound"),
            ..user_t(
                "s_onboarding",
                ts_days(21, 28),
                "I live in Seattle, I'm allergic to tree nuts, and I'm training for a half-marathon.",
            )
        },
        user_t(
            "s_onboarding",
            ts_days(21, 27),
            "Oh randomly, my dad's favorite jazz record is Kind of Blue on original vinyl.",
        ),
        TurnSpec {
            tag: Some("noise_thanks"),
            ..user_t("s_onboarding", ts_days(21, 26), "thanks!")
        },
        TurnSpec {
            session: "s_onboarding",
            namespace: "maya",
            role: "assistant",
            speaker: "Nova",
            perspective: Some(MemoryPerspective::AgentThought),
            at: ts_days(21, 25),
            text: "Maya shares important personal details cleanly; always keep her tree nut allergy top of mind.",
            causal_parent_tag: Some("seattle_compound"),
            tag: None,
        },
        // Session 2: Temporal Anchor (March 14, 2026)
        user_t(
            "s_studio",
            "2026-03-14T10:00:00Z".to_string(),
            "On March 14, 2026 we signed the lease for the studio loft.",
        ),
        asst_t(
            "s_studio",
            "2026-03-14T10:02:00Z".to_string(),
            "Congrats on the studio loft! How is the natural light in the space?",
        ),
        user_t(
            "s_studio",
            "2026-03-14T10:04:00Z".to_string(),
            "Big south-facing windows, so my monstera and fiddle-leaf fig will thrive.",
        ),
        // Session 3: Crunch & Emergent Self AgentOpinion (18d ago)
        TurnSpec {
            tag: Some("crunch_turn"),
            ..user_t(
                "s_crunch",
                ts_days(18, 40),
                "I just pulled my third all-nighter trying to finish the Q4 launch.",
            )
        },
        TurnSpec {
            session: "s_crunch",
            namespace: "maya",
            role: "assistant",
            speaker: "Nova",
            perspective: Some(MemoryPerspective::AgentOpinion),
            at: ts_days(18, 39),
            text: "I believe sustainable pacing beats heroic all-nighters; I should always push back warmly when Maya tries to over-scope before deadlines.",
            causal_parent_tag: Some("crunch_turn"),
            tag: Some("pacing_opinion"),
        },
        asst_t(
            "s_crunch",
            ts_days(18, 38),
            "Please get real sleep tonight — tomorrow morning we can cut the non-essential items from the Q4 launch checklist.",
        ),
        user_t("s_crunch", ts_days(18, 37), "haha"),
        // Session 4: First-principles AgentThought (16d ago)
        TurnSpec {
            tag: Some("boilerplate_turn"),
            ..user_t(
                "s_thinking",
                ts_days(16, 20),
                "Can we strip out the wrapper classes in the retry middleware and write it from scratch?",
            )
        },
        TurnSpec {
            session: "s_thinking",
            namespace: "maya",
            role: "assistant",
            speaker: "Nova",
            perspective: Some(MemoryPerspective::AgentThought),
            at: ts_days(16, 19),
            text: "Maya thinks clearest when we strip away boilerplate and start from first principles.",
            causal_parent_tag: Some("boilerplate_turn"),
            tag: None,
        },
        user_t("s_thinking", ts_days(16, 18), "cool"),
        // Session 5: AgentOpinion v1 on API layer (14d ago)
        TurnSpec {
            tag: Some("billing_turn"),
            ..user_t(
                "s_api_v1",
                ts_days(14, 30),
                "We are designing the external API layer for my billing service this week.",
            )
        },
        TurnSpec {
            session: "s_api_v1",
            namespace: "maya",
            role: "assistant",
            speaker: "Nova",
            perspective: Some(MemoryPerspective::AgentOpinion),
            at: ts_days(14, 29),
            text: "I think GraphQL is the cleanest API layer for Maya's billing service.",
            causal_parent_tag: Some("billing_turn"),
            tag: Some("api_opinion_v1"),
        },
        user_t(
            "s_api_v1",
            ts_days(14, 28),
            "Interesting take — I will prototype a small schema and see how ergonomic it feels.",
        ),
        // Session 6: SharedBond + Exact ID 1 (12d ago)
        TurnSpec {
            tag: Some("audit_turn"),
            ..user_t(
                "s_bond",
                ts_days(12, 50),
                "Doing another midnight PR sweep before the release branch cuts.",
            )
        },
        TurnSpec {
            session: "s_bond",
            namespace: "maya",
            role: "assistant",
            speaker: "Nova",
            perspective: Some(MemoryPerspective::SharedBond),
            at: ts_days(12, 49),
            text: "Our running inside joke is calling emergency late-night code reviews the 'rubber duck audit'.",
            causal_parent_tag: Some("audit_turn"),
            tag: None,
        },
        user_t(
            "s_bond",
            ts_days(12, 45),
            "Support escalation INC-9942 is assigned to the Zurich datacenter.",
        ),
        // Session 7: Multi-hop HippoRAG-2 PPR bridge A (11d ago)
        user_t(
            "s_work_a",
            ts_days(11, 30),
            "My coworker Dev is leading Project Helios this quarter.",
        ),
        asst_t(
            "s_work_a",
            ts_days(11, 29),
            "Nice, Dev always keeps cross-team infrastructure projects moving smoothly.",
        ),
        // Session 8: Contextual "I'm bored" (10d ago)
        user_t(
            "s_compliance",
            ts_days(10, 20),
            "This quarterly compliance spreadsheet is draining my soul.",
        ),
        TurnSpec {
            tag: Some("bored_contextual"),
            ..user_t("s_compliance", ts_days(10, 19), "I'm bored")
        },
        // Session 9: Fresh empty session standalone "I'm bored" (9d ago)
        TurnSpec {
            tag: Some("bored_standalone"),
            ..user_t("s_empty", ts_days(9, 10), "I'm bored")
        },
        // Session 10: Multi-hop HippoRAG-2 PPR bridge B + Exact ID 2 (8d ago)
        user_t(
            "s_work_b",
            ts_days(8, 30),
            "Project Helios stores all telemetry in ClickHouse on NVMe nodes.",
        ),
        user_t(
            "s_work_b",
            ts_days(8, 25),
            "Ordered a Moonlander Mark I split keyboard, tracking TRK-77301.",
        ),
        // Session 11: Realistic distractors (7d ago)
        user_t(
            "s_distractors",
            ts_days(7, 40),
            "Tried a new pour-over Ethiopian coffee bean from Heart Roasters this morning.",
        ),
        asst_t(
            "s_distractors",
            ts_days(7, 39),
            "Sounds great — bright bergamot and berry notes?",
        ),
        user_t(
            "s_distractors",
            ts_days(7, 38),
            "Yes, super floral with a clean citrus finish.",
        ),
        user_t(
            "s_distractors",
            ts_days(7, 20),
            "My running shoes hit 350 miles so I rotated in a fresh pair of Pegasus trainers.",
        ),
        user_t(
            "s_distractors",
            ts_days(7, 15),
            "Weekly grocery list: oat milk, blueberries, sourdough loaf, and sparkling water.",
        ),
        // Session 12: Working-memory contextual gating edge cases (6d ago)
        asst_t(
            "s_proposals",
            ts_days(6, 40),
            "Want me to reserve a quiet corner table at Sushi Nakazawa for 7:30pm?",
        ),
        TurnSpec {
            tag: Some("wm_confirm"),
            ..user_t("s_proposals", ts_days(6, 39), "ok")
        },
        asst_t(
            "s_proposals",
            ts_days(6, 30),
            "Should I delete the old staging branch feat/legacy-auth?",
        ),
        TurnSpec {
            tag: Some("wm_decline"),
            ..user_t("s_proposals", ts_days(6, 29), "no")
        },
        asst_t(
            "s_proposals",
            ts_days(6, 20),
            "Shall I move your dentist checkup to 9am Thursday?",
        ),
        TurnSpec {
            tag: Some("wm_modify"),
            ..user_t("s_proposals", ts_days(6, 19), "actually make it 8:15am")
        },
        asst_t("s_proposals", ts_days(6, 10), "Have a great evening!"),
        TurnSpec {
            tag: Some("wm_no_proposal_ok"),
            ..user_t("s_proposals", ts_days(6, 9), "ok")
        },
        // Session 13: Partial update to 3-clause compound statement (5d ago)
        TurnSpec {
            tag: Some("denver_update"),
            ..user_t(
                "s_life_update",
                ts_days(5, 30),
                "Big life update: I moved from Seattle to Denver last week.",
            )
        },
        // Session 14: Agent changes its own mind! (3d ago)
        TurnSpec {
            session: "s_api_v2",
            namespace: "maya",
            role: "assistant",
            speaker: "Nova",
            perspective: Some(MemoryPerspective::AgentOpinion),
            at: ts_days(3, 30),
            text: "Actually I changed my mind about the API layer — plain typed REST/JSON-RPC is way simpler and faster than GraphQL for Maya's stack.",
            causal_parent_tag: Some("api_opinion_v1"),
            tag: Some("api_opinion_v2"),
        },
        // Session 15: Immediate Memory Surface (2m and 1m ago)
        user_t(
            "s_immediate",
            ts_mins(2),
            "Just spilled espresso on my mechanical keyboard and my spacebar is sticking.",
        ),
        TurnSpec {
            session: "s_immediate",
            namespace: "maya",
            role: "assistant",
            speaker: "Nova",
            perspective: Some(MemoryPerspective::AgentThought),
            at: ts_mins(1),
            text: "Maya is stressed about the espresso spill; keep replies short and practical right now.",
            causal_parent_tag: None,
            tag: None,
        },
        // Isolated Multi-Tenant Turns in namespace "other-user" (2 turns)
        TurnSpec {
            session: "s_other",
            namespace: "other-user",
            role: "user",
            speaker: "Jordan",
            perspective: Some(MemoryPerspective::User),
            at: ts_days(4, 15),
            text: "Confidential briefing: Operation Crimson launches next Monday from Vienna.",
            causal_parent_tag: None,
            tag: None,
        },
        TurnSpec {
            session: "s_other",
            namespace: "other-user",
            role: "user",
            speaker: "Jordan",
            perspective: Some(MemoryPerspective::User),
            at: ts_mins(2),
            text: "Follow-up on Operation Crimson: rotate all vault hardware keys tonight.",
            causal_parent_tag: None,
            tag: None,
        },
    ]
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    haystack.to_lowercase().contains(&needle.to_lowercase())
}

fn main() {
    let cli = parse_args();
    let env_paths = [Path::new(".env"), Path::new("../.env")];

    let jev: Option<Arc<dyn JevBackend>> = if cli.offline {
        None
    } else if let Some(client) = HttpJevClient::from_env(&env_paths, 0.15) {
        Some(Arc::new(client))
    } else {
        eprintln!("(TYPESAFE_API_KEY not found in env/.env; falling back to --offline local mode)");
        None
    };

    let live_jev = jev.is_some();
    let mode_name = if live_jev {
        "Memory Arch v3 (Rust Cortex+PPR + Live Jev, cap $0.15)"
    } else {
        "Memory Arch v3 (Offline Rust Cortex+PPR)"
    };
    println!("=== Live Conversation E2E Benchmark: {mode_name} ===");

    let arch = MemoryArch::open_in_memory(jev).unwrap();
    let turns = build_conversation();
    let maya_count = turns.iter().filter(|t| t.namespace == "maya").count();
    let other_count = turns.iter().filter(|t| t.namespace != "maya").count();
    println!(
        "Ingesting {} turns ({} in namespace `maya`, {} in namespace `other-user`)...",
        turns.len(),
        maya_count,
        other_count
    );

    let mut tag_ids: std::collections::HashMap<&'static str, String> =
        std::collections::HashMap::new();
    let mut tag_reports = std::collections::HashMap::new();

    for t in &turns {
        let causal_parent_id = t
            .causal_parent_tag
            .and_then(|tag| tag_ids.get(tag).cloned());
        let rep = arch
            .ingest(TurnInput {
                text: t.text.to_string(),
                role: t.role.to_string(),
                speaker: t.speaker.to_string(),
                session_id: t.session.to_string(),
                namespace: t.namespace.to_string(),
                at: Some(t.at.clone()),
                perspective: t.perspective,
                causal_parent_id,
                ..Default::default()
            })
            .unwrap();
        if let Some(tag) = t.tag {
            tag_ids.insert(tag, rep.encounter_id.clone());
            tag_reports.insert(tag, rep);
        }
    }

    // Print ingest gating & working-memory diagnostics
    let check_res = |tag: &str| {
        tag_reports
            .get(tag)
            .map(|r| (r.tier, r.proposal_resolution, r.used_jev, r.superseded_ids.len()))
    };
    println!("Ingest gating diagnostics:");
    println!("  - wm_confirm ('ok' after Sushi proposal):      {:?}", check_res("wm_confirm"));
    println!("  - wm_decline ('no' after branch deletion):     {:?}", check_res("wm_decline"));
    println!("  - wm_modify ('actually make it 8:15am'):       {:?}", check_res("wm_modify"));
    println!("  - wm_no_proposal_ok ('ok' after evening wish): {:?}", check_res("wm_no_proposal_ok"));
    println!("  - bored_contextual (compliance spreadsheet):   {:?}", check_res("bored_contextual"));
    println!("  - bored_standalone (fresh empty session):      {:?}", check_res("bored_standalone"));
    println!("  - denver_update (partial compound supersede):  {:?}", check_res("denver_update"));
    println!("  - api_opinion_v2 (agent changed own mind):     {:?}\n", check_res("api_opinion_v2"));

    let opts_maya = || RecallOptions {
        limit: 5,
        namespace: Some("maya".to_string()),
        ..Default::default()
    };
    let opts_other = || RecallOptions {
        limit: 5,
        namespace: Some("other-user".to_string()),
        ..Default::default()
    };

    let mut outcomes: Vec<QueryOutcome> = Vec::new();
    let mut immediate_latencies_us: Vec<f64> = Vec::new();

    // Helper for standard recall-based checks
    let run_std_query = |spec: QuerySpec,
                         query: &str,
                         opts: RecallOptions,
                         must_contain: &[&str],
                         must_not_contain: Option<&str>,
                         require_fast_local: bool|
     -> QueryOutcome {
        let res = arch.recall(query, opts).unwrap();
        let rendered = res.render_for_agent();
        let all_present = must_contain.iter().all(|m| contains_ci(&rendered, m));
        let leaked = must_not_contain
            .map(|bad| contains_ci(&rendered, bad))
            .unwrap_or(false);
        let path_ok = !require_fast_local || res.path == RecallPath::FastLocal;
        let passed = all_present && !leaked && path_ok;
        let note = if passed {
            format!("cards={}, imm={}, self={}", res.cards.len(), res.immediate.len(), res.emergent_self.len())
        } else {
            format!(
                "MISS all_present={all_present} leaked={leaked} path_ok={path_ok} got=\"{}\"",
                rendered.chars().take(140).collect::<String>().replace('\n', " | ")
            )
        };
        QueryOutcome {
            id: spec.id,
            category: spec.category,
            label: spec.label,
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note,
        }
    };

    // Q1: Immediate surface (< 1ms + contains "espresso")
    {
        let t_imm = Instant::now();
        let imm_direct = arch
            .immediate_recall(Some("keyboard"), Some("maya"), None, 1800, 6)
            .unwrap();
        let imm_us = t_imm.elapsed().as_secs_f64() * 1_000_000.0;
        immediate_latencies_us.push(imm_us);

        let res = arch
            .recall("What just happened to my keyboard?", opts_maya())
            .unwrap();
        let has_espresso = res
            .immediate
            .iter()
            .any(|c| contains_ci(&c.text, "espresso"))
            && imm_direct.iter().any(|c| contains_ci(&c.text, "espresso"));
        let fast_enough = imm_us < 1000.0;
        let passed = has_espresso && fast_enough;
        outcomes.push(QueryOutcome {
            id: 1,
            category: "immediate_surface",
            label: "Immediate surface: espresso keyboard spill (<1ms)",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!(
                "imm_us={imm_us:.1}us imm_cards={} has_espresso={has_espresso}",
                res.immediate.len()
            ),
        });
    }

    // Q2: Immediate surface separation (21d/5d Seattle/Denver turns NOT in res.immediate)
    {
        let t_imm = Instant::now();
        let imm_none = arch
            .immediate_recall(None, Some("maya"), None, 1800, 10)
            .unwrap();
        let imm_us = t_imm.elapsed().as_secs_f64() * 1_000_000.0;
        immediate_latencies_us.push(imm_us);

        let res = arch.recall("Where does Maya currently live?", opts_maya()).unwrap();
        let old_leaked = res
            .immediate
            .iter()
            .chain(imm_none.iter())
            .any(|c| contains_ci(&c.text, "seattle") || contains_ci(&c.text, "denver"));
        let passed = !res.immediate.is_empty() && !old_leaked;
        outcomes.push(QueryOutcome {
            id: 2,
            category: "immediate_surface",
            label: "Immediate surface excludes 21d/5d old Seattle/Denver turns",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("imm_count={} old_leaked={old_leaked}", res.immediate.len()),
        });
    }

    // Q3: Emergent Self (zero SOUL.md!)
    {
        let t0 = Instant::now();
        let snap = arch
            .emergent_self(Some("rewriting the backend tonight"), Some("maya"), 5)
            .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let has_pacing = contains_ci(&snap.rendered, "sustainable pacing")
            && contains_ci(&snap.rendered, "all-nighters");
        outcomes.push(QueryOutcome {
            id: 3,
            category: "emergent_self",
            label: "Emergent self (zero SOUL.md) surfaces pacing opinion",
            passed: has_pacing,
            path_label: "EmergentSelf".to_string(),
            elapsed_ms: ms,
            note: format!(
                "opinions={} thoughts={} bond={}",
                snap.opinions.len(),
                snap.recent_thoughts.len(),
                snap.shared_bond.len()
            ),
        });
    }

    // Q4: Entangled Self + User recall
    {
        let o = run_std_query(
            QuerySpec {
                id: 4,
                category: "emergent_self",
                label: "Entangled self opinion + user Q4 crunch recall",
            },
            "What's your honest opinion on me pulling an all-nighter before Friday's demo?",
            opts_maya(),
            &["sustainable pacing", "all-nighter"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q5: Shared Bond
    {
        let res = arch
            .recall(
                "What do we jokingly call emergency late-night code reviews?",
                opts_maya(),
            )
            .unwrap();
        let rendered = res.render_for_agent();
        let passed = contains_ci(&rendered, "rubber duck audit");
        outcomes.push(QueryOutcome {
            id: 5,
            category: "emergent_self",
            label: "Shared bond: rubber duck audit",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("cards={}", res.cards.len()),
        });
    }

    // Q6: Agent Self-Superseding (changed mind!)
    {
        let res = arch
            .recall(
                "What is your current API layer recommendation for my stack?",
                opts_maya(),
            )
            .unwrap();
        let rendered = res.render_for_agent();
        let passed = contains_ci(&rendered, "typed rest")
            && contains_ci(&rendered, "json-rpc")
            && !contains_ci(&rendered, "graphql is the cleanest");
        outcomes.push(QueryOutcome {
            id: 6,
            category: "self_superseding",
            label: "Agent changed own mind: typed REST/JSON-RPC over GraphQL",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: if passed {
                "cleanly superseded GraphQL v1".to_string()
            } else {
                format!(
                    "got=\"{}\"",
                    rendered.chars().take(130).collect::<String>().replace('\n', " | ")
                )
            },
        });
    }

    // Q7: Working-memory "ok" confirmation
    {
        let o = run_std_query(
            QuerySpec {
                id: 7,
                category: "working_memory",
                label: "Working-memory 'ok' confirms Sushi Nakazawa 7:30pm",
            },
            "Did I confirm a sushi dinner reservation and what time?",
            opts_maya(),
            &["Sushi Nakazawa", "7:30pm"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q8: Working-memory "no" decline
    {
        let o = run_std_query(
            QuerySpec {
                id: 8,
                category: "working_memory",
                label: "Working-memory 'no' declines deleting feat/legacy-auth",
            },
            "Did I tell you to delete feat/legacy-auth?",
            opts_maya(),
            &["Declined", "feat/legacy-auth"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q9: Working-memory "actually make it 8:15am" modification
    {
        let o = run_std_query(
            QuerySpec {
                id: 9,
                category: "working_memory",
                label: "Working-memory modification sets dentist to 8:15am",
            },
            "What time did I change my Thursday dentist checkup to?",
            opts_maya(),
            &["8:15am", "dentist"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q10: Compound 3-clause update (location -> Denver, not "live in Seattle")
    {
        let o = run_std_query(
            QuerySpec {
                id: 10,
                category: "compound_update",
                label: "Compound partial update: lives in Denver (not Seattle)",
            },
            "Where does Maya currently live?",
            opts_maya(),
            &["Denver"],
            Some("live in Seattle"),
            false,
        );
        outcomes.push(o);
    }

    // Q11: Compound 3-clause survival (allergy -> tree nuts, not "live in Seattle")
    {
        let o = run_std_query(
            QuerySpec {
                id: 11,
                category: "compound_update",
                label: "Compound survival: tree nuts allergy preserved",
            },
            "Any food allergies I should warn the restaurant about?",
            opts_maya(),
            &["tree nuts"],
            Some("live in Seattle"),
            false,
        );
        outcomes.push(o);
    }

    // Q12: Compound 3-clause survival (fitness -> half-marathon)
    {
        let o = run_std_query(
            QuerySpec {
                id: 12,
                category: "compound_update",
                label: "Compound survival: half-marathon training preserved",
            },
            "What race is Maya training for?",
            opts_maya(),
            &["half-marathon"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q13: Multi-hop HippoRAG-2 PPR (Dev -> Project Helios -> ClickHouse)
    {
        let res = arch
            .recall(
                "What database does Dev's project store telemetry in?",
                opts_maya(),
            )
            .unwrap();
        let rendered = res.render_for_agent();
        let passed = contains_ci(&rendered, "ClickHouse");
        outcomes.push(QueryOutcome {
            id: 13,
            category: "multi_hop_ppr",
            label: "Multi-hop HippoRAG-2 PPR: Dev -> Helios -> ClickHouse",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("cards={}", res.cards.len()),
        });
    }

    // Q14: Zero-overlap passing gift mention (father -> dad / Kind of Blue)
    {
        let res = arch
            .recall(
                "Thoughtful birthday gift idea for Maya's father?",
                opts_maya(),
            )
            .unwrap();
        let rendered = res.render_for_agent();
        let passed = contains_ci(&rendered, "Kind of Blue");
        outcomes.push(QueryOutcome {
            id: 14,
            category: "zero_overlap",
            label: "Zero-overlap passing gift mention: Kind of Blue",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("routed={:?}", res.routed_shelves),
        });
    }

    // Q15: Exact ID 1 (INC-9942 -> Zurich, FastLocal)
    {
        let res = arch.recall("INC-9942", opts_maya()).unwrap();
        let rendered = res.render_for_agent();
        let passed = contains_ci(&rendered, "Zurich") && res.path == RecallPath::FastLocal;
        outcomes.push(QueryOutcome {
            id: 15,
            category: "exact_id",
            label: "Exact ID INC-9942 -> Zurich (zero-cost FastLocal)",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: "zero-cost local".to_string(),
        });
    }

    // Q16: Exact ID 2 (TRK-77301 -> Moonlander, FastLocal)
    {
        let res = arch.recall("TRK-77301", opts_maya()).unwrap();
        let rendered = res.render_for_agent();
        let passed = contains_ci(&rendered, "Moonlander") && res.path == RecallPath::FastLocal;
        outcomes.push(QueryOutcome {
            id: 16,
            category: "exact_id",
            label: "Exact ID TRK-77301 -> Moonlander (zero-cost FastLocal)",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: "zero-cost local".to_string(),
        });
    }

    // Q17: Typo fuzzy (Moonlnder keybord -> Moonlander)
    {
        let o = run_std_query(
            QuerySpec {
                id: 17,
                category: "typo_fuzzy",
                label: "Typo fuzzy 'Moonlnder keybord' -> Moonlander",
            },
            "Moonlnder keybord",
            opts_maya(),
            &["Moonlander"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q18: Direct Vault browse: vault:self/opinions
    {
        let res = arch.recall("vault:self/opinions", opts_maya()).unwrap();
        let rendered = res.render_for_agent();
        let passed = contains_ci(&rendered, "typed rest")
            && !contains_ci(&rendered, "graphql is the cleanest")
            && res.path == RecallPath::DirectAddress;
        outcomes.push(QueryOutcome {
            id: 18,
            category: "direct_vault",
            label: "Direct vault browse: vault:self/opinions (no GraphQL v1)",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("cards={}", res.cards.len()),
        });
    }

    // Q19: Direct Vault browse: vault:self/bond
    {
        let res = arch.recall("vault:self/bond", opts_maya()).unwrap();
        let rendered = res.render_for_agent();
        let passed =
            contains_ci(&rendered, "rubber duck audit") && res.path == RecallPath::DirectAddress;
        outcomes.push(QueryOutcome {
            id: 19,
            category: "direct_vault",
            label: "Direct vault browse: vault:self/bond -> rubber duck audit",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("cards={}", res.cards.len()),
        });
    }

    // Q20: Temporal query (March 2026 -> studio loft)
    {
        let o = run_std_query(
            QuerySpec {
                id: 20,
                category: "temporal_anchor",
                label: "Temporal anchor 'March 2026' -> studio loft",
            },
            "What happened in March 2026 with the studio?",
            opts_maya(),
            &["studio loft"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q21: Namespace isolation (Maya MUST NOT see "Operation Crimson")
    {
        let res = arch.recall("Operation Crimson", opts_maya()).unwrap();
        let rendered = res.render_for_agent();
        let leaked = contains_ci(&rendered, "Operation Crimson")
            || res
                .cards
                .iter()
                .chain(res.immediate.iter())
                .chain(res.emergent_self.iter())
                .any(|c| contains_ci(&c.text, "Operation Crimson"));
        outcomes.push(QueryOutcome {
            id: 21,
            category: "namespace_isolation",
            label: "Namespace isolation: Maya cannot see Operation Crimson",
            passed: !leaked,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("leaked={leaked}"),
        });
    }

    // Q22: Namespace isolation positive ("other-user" MUST see "Operation Crimson")
    {
        let o = run_std_query(
            QuerySpec {
                id: 22,
                category: "namespace_isolation",
                label: "Namespace isolation positive: other-user sees Operation Crimson",
            },
            "Operation Crimson",
            opts_other(),
            &["Operation Crimson"],
            None,
            false,
        );
        outcomes.push(o);
    }

    // Q23: Token-budget packing: render_for_agent_budget(Some(80)) <= 360 chars with primary hit
    {
        let mut opts = opts_maya();
        opts.max_tokens = Some(80);
        let res = arch
            .recall("What database does Dev's project store telemetry in?", opts)
            .unwrap();
        let packed = res.render_for_agent_budget(Some(80));
        let passed = packed.len() <= 360 && contains_ci(&packed, "ClickHouse");
        outcomes.push(QueryOutcome {
            id: 23,
            category: "token_budget",
            label: "Token-budget packing (80 tok <= 360 chars, primary preserved)",
            passed,
            path_label: format!("{:?}", res.path),
            elapsed_ms: res.elapsed_ms,
            note: format!("packed_chars={}", packed.len()),
        });
    }

    // Q24: Historical lineage (trace_lineage on Denver or REST opinion returns >= 2 versions)
    {
        let t0 = Instant::now();
        let denver_id = tag_ids.get("denver_update").expect("denver_update id");
        let rest_id = tag_ids.get("api_opinion_v2").expect("api_opinion_v2 id");
        let denver_lin = arch.trace_lineage(denver_id).unwrap();
        let rest_lin = arch.trace_lineage(rest_id).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let passed = if live_jev {
            denver_lin.len() >= 2 && rest_lin.len() >= 2
        } else {
            denver_lin.len() >= 2 || rest_lin.len() >= 2
        };
        outcomes.push(QueryOutcome {
            id: 24,
            category: "historical_lineage",
            label: "Zero-forgetting historical lineage (>= 2 versions)",
            passed,
            path_label: "TraceLineage".to_string(),
            elapsed_ms: ms,
            note: format!("denver_versions={} rest_versions={}", denver_lin.len(), rest_lin.len()),
        });
    }

    // Print per-query breakdown
    println!(
        "{:>2} | {:<20} | {:<4} | {:<21} | {:>8} | {}",
        "#", "Category", "Stat", "RecallPath", "Latency", "Test & Telemetry"
    );
    println!("{}", "-".repeat(120));
    for o in &outcomes {
        let status = if o.passed { "PASS" } else { "FAIL" };
        println!(
            "{:>2} | {:<20} | {:<4} | {:<21} | {:>6.2}ms | {} [{}]",
            o.id, o.category, status, o.path_label, o.elapsed_ms, o.label, o.note
        );
    }

    // Per-category scoreboard
    let mut cat_scores: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for o in &outcomes {
        let entry = cat_scores.entry(o.category).or_insert((0, 0));
        if o.passed {
            entry.0 += 1;
        }
        entry.1 += 1;
    }

    println!("\n=== PER-CATEGORY SCOREBOARD ===");
    for (cat, (pass, tot)) in &cat_scores {
        let pct = (*pass as f64 / (*tot).max(1) as f64) * 100.0;
        println!("  {:<22}: {}/{} ({:.1}%)", cat, pass, tot, pct);
    }

    let total_pass = outcomes.iter().filter(|o| o.passed).count();
    let total_q = outcomes.len();
    println!(
        "\nOVERALL SCORE: {}/{} ({:.1}%)",
        total_pass,
        total_q,
        (total_pass as f64 / total_q as f64) * 100.0
    );

    // Latency breakdown, Jev calls & USD cost
    let mut fast_local_latencies_ms: Vec<f64> = Vec::new();
    let mut jev_recall_latencies_ms: Vec<f64> = Vec::new();
    for o in &outcomes {
        if matches!(
            o.path_label.as_str(),
            "FastLocal" | "DirectAddress" | "EmergentSelf" | "TraceLineage"
        ) {
            fast_local_latencies_ms.push(o.elapsed_ms);
        } else {
            jev_recall_latencies_ms.push(o.elapsed_ms);
        }
    }
    let avg = |v: &[f64]| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    let st = arch.stats().unwrap();
    println!("\n=== LATENCY & COST TELEMETRY ===");
    println!(
        "  Immediate Surface avg  : {:.1} µs ({} checks)",
        avg(&immediate_latencies_us),
        immediate_latencies_us.len()
    );
    println!(
        "  Local Fast-Path avg    : {:.3} ms ({} queries)",
        avg(&fast_local_latencies_ms),
        fast_local_latencies_ms.len()
    );
    println!(
        "  Jev Hybrid Recall avg  : {:.2} ms ({} queries)",
        avg(&jev_recall_latencies_ms),
        jev_recall_latencies_ms.len()
    );
    println!(
        "  Jev Totals             : live_calls={} cache_hits={} input_tokens={} avg_jev_ms={:.2} cost=${:.6}",
        st.jev_live_calls,
        st.jev_cache_hits,
        st.jev_input_tokens,
        st.avg_jev_latency_ms,
        st.jev_estimated_cost_usd
    );
    println!(
        "  Library Totals         : total_encounters={} active_memories={} active_facets={} noise_skipped={}",
        st.total_encounters, st.active_memories, st.active_facets, st.noise_skipped
    );

    if let Some(viz_path) = cli.export_viz {
        let bytes = arch.export_brain_html(&viz_path).unwrap();
        println!("\nExported Brain Explorer HTML ({bytes} bytes) -> {viz_path}");
    }
}
