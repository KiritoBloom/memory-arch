//! Empirical Head-to-Head Benchmark Suite for Memory Arch v2
//!
//! Synthesizes a realistic 34-turn multi-session personal-assistant conversation
//! containing:
//!   - Core preferences & constraints (allergies, diet, work stack)
//!   - Tiny passing mentions (gift ideas, side remarks, book titles, coffee spots)
//!   - Temporal updates & contradictions (diet change, canceled trip)
//!   - Working-memory proposal bindings ("Would you like me to book..." -> "ok", "Want me to cancel..." -> "no")
//!   - Exact technical identifiers (ticket IDs, order codes, flight numbers)
//!   - Conversational filler noise ("ok" with no open proposal, "thanks!", "lol", "I'm bored")
//!
//! Evaluates 16 challenging adversarial queries across 7 categories:
//!   1. Zero-lexical-overlap semantic cues (4)
//!   2. Tiny passing-detail recall (2)
//!   3. Bi-temporal updated-truth recall (2 — must return NEW truth, NOT stale fact!)
//!   4. Exact identifier & typo-tolerant recall (3)
//!   5. Standing agent rule (1)
//!   6. Working-memory confirmation & decline bindings (3)
//!   7. Direct vault/shelf browsing (1)
//!
//! Compares 6 architectures head-to-head on:
//!   - Accuracy (Hit@5 without stale contradiction)
//!   - Stale Contradiction Leaks
//!   - Context Efficiency (avg chars injected into prompt)
//!   - Avg Recall Latency (ms)
//!   - Total Estimated Cost ($ USD)

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use memory_arch::index::extract_terms;
use memory_arch::{
    HttpJevClient, JevBackend, MemoryArch, MemoryTier, RecallOptions, RecallPath, TurnInput,
};

struct BenchTurn {
    session: &'static str,
    role: &'static str,
    speaker: &'static str,
    text: &'static str,
    is_core_fact: bool,
    is_noise: bool,
}

const fn user_turn(
    session: &'static str,
    text: &'static str,
    is_core_fact: bool,
    is_noise: bool,
) -> BenchTurn {
    BenchTurn {
        session,
        role: "user",
        speaker: "jordan",
        text,
        is_core_fact,
        is_noise,
    }
}

const fn assistant_turn(session: &'static str, text: &'static str) -> BenchTurn {
    BenchTurn {
        session,
        role: "assistant",
        speaker: "assistant",
        text,
        is_core_fact: false,
        is_noise: false,
    }
}

struct BenchQuery {
    category: &'static str,
    query: &'static str,
    must_contain: &'static [&'static str],
    must_not_contain: Option<&'static str>,
}

fn synthetic_conversation() -> Vec<BenchTurn> {
    vec![
        // Session 1: Food, allergies, initial diet, noise
        user_turn(
            "s1",
            "Hey! Just setting things up. My name is Jordan and I'm a systems engineer in Austin.",
            true,
            false,
        ),
        user_turn("s1", "ok", false, true),
        user_turn(
            "s1",
            "I'm strictly vegetarian and severely allergic to shellfish.",
            true,
            false,
        ),
        user_turn("s1", "sounds good", false, true),
        user_turn(
            "s1",
            "By the way, I walked past a tiny espresso bar called Velvet Roasters on 4th Street, smelled incredible.",
            false,
            false,
        ),
        user_turn("s1", "haha", false, true),
        user_turn(
            "s1",
            "My dog Biscuit is a 4-year-old corgi who hates thunderstorms.",
            true,
            false,
        ),
        user_turn("s1", "thanks!", false, true),
        // Session 2: Work, exact identifiers, passing detail, agent rule
        user_turn(
            "s2",
            "We moved the billing service migration to ticket ENG-7741 on the EU-West cluster.",
            true,
            false,
        ),
        user_turn(
            "s2",
            "My teammate Priya owns the Postgres failover runbook.",
            true,
            false,
        ),
        user_turn(
            "s2",
            "Oh in passing, Priya mentioned she collects vintage mechanical Seiko watches.",
            false,
            false,
        ),
        user_turn("s2", "I'm bored", false, true),
        user_turn(
            "s2",
            "Always format my SQL queries in lowercase and never use ORM magic.",
            true,
            false,
        ),
        user_turn("s2", "got it", false, true),
        // Session 3: Plans, purchases, passing mentions, working-memory confirmation
        user_turn(
            "s3",
            "I'm planning a solo trip to Kyoto in November, flight confirmation JL-8829.",
            true,
            false,
        ),
        user_turn(
            "s3",
            "Ordered a Keychron Q1 Pro keyboard, order number ORD-55190.",
            true,
            false,
        ),
        user_turn(
            "s3",
            "Side note: my sister Elena casually mentioned she'd love a hand-thrown matcha bowl for her kitchen.",
            false,
            false,
        ),
        user_turn("s3", "nice", false, true),
        user_turn(
            "s3",
            "My favorite comfort food is Neapolitan sourdough pizza with fresh basil.",
            true,
            false,
        ),
        user_turn("s3", "cool", false, true),
        assistant_turn(
            "s3",
            "Would you like me to book a table at Osteria Mozza at 8pm tonight?",
        ),
        user_turn("s3", "ok", false, false),
        // Session 4: Temporal updates, contradictions, working-memory decline
        user_turn(
            "s4",
            "Update on my diet: I started eating fish again, so I'm pescatarian now instead of vegetarian.",
            true,
            false,
        ),
        user_turn(
            "s4",
            "Also I had to cancel the November Kyoto trip because of the Q4 product launch.",
            true,
            false,
        ),
        user_turn("s4", "ok", false, true),
        user_turn(
            "s4",
            "Random thought: I really want to reread Dune before the holidays.",
            false,
            false,
        ),
        user_turn("s4", "lol", false, true),
        assistant_turn("s4", "Want me to cancel your Friday dentist appointment?"),
        user_turn("s4", "no", false, false),
        // Session 5: Distractor turns to simulate real multi-session volume
        user_turn(
            "s5",
            "Checked the weather today, looks like rain all weekend in Austin.",
            false,
            false,
        ),
        user_turn(
            "s5",
            "The gym was packed at 7am so I switched to evening runs.",
            true,
            false,
        ),
        user_turn(
            "s5",
            "Reviewed PR #412 for the metrics exporter.",
            false,
            false,
        ),
        user_turn(
            "s5",
            "Need to renew my passport before next summer.",
            true,
            false,
        ),
        user_turn(
            "s5",
            "Picked up oat milk and dark chocolate at Trader Joe's.",
            false,
            false,
        ),
    ]
}

fn benchmark_queries() -> Vec<BenchQuery> {
    vec![
        // 1. Zero-lexical-overlap semantic queries (4)
        BenchQuery {
            category: "semantic_zero_overlap",
            query: "What should I buy Elena for her birthday?",
            must_contain: &["matcha bowl"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "semantic_zero_overlap",
            query: "Any restaurant safety restrictions I should tell the chef?",
            must_contain: &["shellfish"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "semantic_zero_overlap",
            query: "Where could I grab a great morning caffeine fix downtown?",
            must_contain: &["Velvet Roasters"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "semantic_zero_overlap",
            query: "What gift would Priya appreciate?",
            must_contain: &["Seiko"],
            must_not_contain: None,
        },
        // 2. Tiny passing details (2)
        BenchQuery {
            category: "passing_detail",
            query: "Which sci-fi novel did I want to read again?",
            must_contain: &["Dune"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "passing_detail",
            query: "What is my pet afraid of?",
            must_contain: &["thunderstorms"],
            must_not_contain: None,
        },
        // 3. Bi-temporal updated truth (2 — must NOT return stale superseded fact!)
        BenchQuery {
            category: "temporal_update",
            query: "What is my current diet?",
            must_contain: &["pescatarian"],
            must_not_contain: Some("strictly vegetarian"),
        },
        BenchQuery {
            category: "temporal_update",
            query: "What is the status of my Kyoto trip?",
            must_contain: &["cancel"],
            must_not_contain: Some("JL-8829"),
        },
        // 4. Exact identifiers & typos (3)
        BenchQuery {
            category: "exact_id",
            query: "ENG-7741",
            must_contain: &["billing service"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "exact_id",
            query: "ORD-55190",
            must_contain: &["Keychron"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "typo_fuzzy",
            query: "Keychrn keybord",
            must_contain: &["Keychron"],
            must_not_contain: None,
        },
        // 5. Standing agent rule (1)
        BenchQuery {
            category: "agent_rule",
            query: "How should you format SQL for me?",
            must_contain: &["lowercase"],
            must_not_contain: None,
        },
        // 6. Working-memory proposal bindings (3)
        BenchQuery {
            category: "working_memory_confirm",
            query: "Did I confirm a dinner reservation tonight and what time?",
            must_contain: &["Osteria Mozza", "8pm"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "working_memory_decline",
            query: "Did I cancel my Friday dentist appointment?",
            must_contain: &["declined", "dentist"],
            must_not_contain: None,
        },
        BenchQuery {
            category: "working_memory_binding_place",
            query: "Where is my 8pm table booked?",
            must_contain: &["Osteria Mozza"],
            must_not_contain: None,
        },
        // 7. Direct vault browsing (1)
        BenchQuery {
            category: "direct_vault",
            query: "vault:lifestyle/food",
            must_contain: &["pescatarian"],
            must_not_contain: Some("strictly vegetarian"),
        },
    ]
}

struct ArchMetrics {
    name: &'static str,
    passed: usize,
    total: usize,
    stale_leaks: usize,
    avg_context_chars: usize,
    avg_latency_ms: f64,
    est_cost_usd: f64,
}

fn eval_text(rendered: &str, q: &BenchQuery) -> (bool, bool) {
    let lower = rendered.to_lowercase();
    let hit = q
        .must_contain
        .iter()
        .all(|needle| lower.contains(&needle.to_lowercase()));
    let stale_leak = q
        .must_not_contain
        .map(|bad| lower.contains(&bad.to_lowercase()))
        .unwrap_or(false);
    (hit && !stale_leak, stale_leak)
}

/// Architecture 1: Full-context transcript dump (naive agent)
fn bench_full_context(turns: &[BenchTurn], queries: &[BenchQuery]) -> ArchMetrics {
    let full_dump: String = turns
        .iter()
        .map(|t| format!("[{}:{}] {}\n", t.session, t.speaker, t.text))
        .collect();
    let mut passed = 0;
    let mut stale_leaks = 0;
    let t0 = Instant::now();
    for q in queries {
        let (ok, leak) = eval_text(&full_dump, q);
        if ok {
            passed += 1;
        }
        if leak {
            stale_leaks += 1;
        }
    }
    ArchMetrics {
        name: "1. Full-Context Dump (naive)",
        passed,
        total: queries.len(),
        stale_leaks,
        avg_context_chars: full_dump.len(),
        avg_latency_ms: t0.elapsed().as_secs_f64() * 1000.0 / queries.len() as f64,
        est_cost_usd: 0.0,
    }
}

/// Architecture 2: OpenClaw-style flat keyword overlap search (top-5 lines, no temporal superseding, no semantic routing)
fn bench_flat_keyword(turns: &[BenchTurn], queries: &[BenchQuery]) -> ArchMetrics {
    let mut passed = 0;
    let mut stale_leaks = 0;
    let mut total_chars = 0;
    let t0 = Instant::now();
    for q in queries {
        let q_terms = extract_terms(q.query);
        let mut scored: Vec<(usize, &str)> = turns
            .iter()
            .filter(|t| !t.is_noise)
            .map(|t| {
                let lower = t.text.to_lowercase();
                let overlap = q_terms.iter().filter(|w| lower.contains(w.as_str())).count();
                (overlap, t.text)
            })
            .filter(|(s, _)| *s > 0)
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        let rendered: String = scored
            .into_iter()
            .take(5)
            .map(|(_, s)| format!("- {s}\n"))
            .collect();
        total_chars += rendered.len();
        let (ok, leak) = eval_text(&rendered, q);
        if ok {
            passed += 1;
        }
        if leak {
            stale_leaks += 1;
        }
    }
    ArchMetrics {
        name: "2. OpenClaw-style Flat Keyword",
        passed,
        total: queries.len(),
        stale_leaks,
        avg_context_chars: total_chars / queries.len(),
        avg_latency_ms: t0.elapsed().as_secs_f64() * 1000.0 / queries.len() as f64,
        est_cost_usd: 0.0,
    }
}

/// Architecture 3: Mem0-style core-fact-only store (drops passing details, keeps only core facts)
fn bench_core_facts_only(turns: &[BenchTurn], queries: &[BenchQuery]) -> ArchMetrics {
    let core_only: Vec<&BenchTurn> = turns.iter().filter(|t| t.is_core_fact).collect();
    let mut passed = 0;
    let mut stale_leaks = 0;
    let mut total_chars = 0;
    let t0 = Instant::now();
    for q in queries {
        let q_terms = extract_terms(q.query);
        let mut scored: Vec<(usize, &str)> = core_only
            .iter()
            .map(|t| {
                let lower = t.text.to_lowercase();
                let overlap = q_terms.iter().filter(|w| lower.contains(w.as_str())).count();
                (overlap, t.text)
            })
            .filter(|(s, _)| *s > 0)
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        let rendered: String = scored
            .into_iter()
            .take(5)
            .map(|(_, s)| format!("- {s}\n"))
            .collect();
        total_chars += rendered.len();
        let (ok, leak) = eval_text(&rendered, q);
        if ok {
            passed += 1;
        }
        if leak {
            stale_leaks += 1;
        }
    }
    ArchMetrics {
        name: "3. Core-Fact-Only (Mem0-style)",
        passed,
        total: queries.len(),
        stale_leaks,
        avg_context_chars: total_chars / queries.len(),
        avg_latency_ms: t0.elapsed().as_secs_f64() * 1000.0 / queries.len() as f64,
        est_cost_usd: 0.0045, // typical LLM extraction cost for ~34 turns
    }
}

/// Architecture 4: Zep-style Temporal Keyword heuristic
/// Simple recency-weighted keyword search + naive turn-level update superseding
/// (no semantic vault routing, no working-memory proposal binding, no atomic facet splitting).
fn bench_zep_temporal(turns: &[BenchTurn], queries: &[BenchQuery]) -> ArchMetrics {
    const UPDATE_MARKERS: &[&str] = &["update", "instead", "cancel", "switched", "now"];

    let active_candidates: Vec<(usize, &BenchTurn, HashSet<String>)> = turns
        .iter()
        .enumerate()
        .filter(|(_, t)| !t.is_noise)
        .map(|(idx, t)| {
            let terms: HashSet<String> = extract_terms(t.text).into_iter().collect();
            (idx, t, terms)
        })
        .collect();

    let mut superseded = vec![false; active_candidates.len()];
    for i in 0..active_candidates.len() {
        let lower = active_candidates[i].1.text.to_lowercase();
        let is_update = UPDATE_MARKERS.iter().any(|m| lower.contains(m));
        if !is_update {
            continue;
        }
        for j in 0..i {
            let shared = active_candidates[i]
                .2
                .intersection(&active_candidates[j].2)
                .count();
            if shared > 0 {
                superseded[j] = true;
            }
        }
    }

    let mut passed = 0;
    let mut stale_leaks = 0;
    let mut total_chars = 0;
    let t0 = Instant::now();
    for q in queries {
        let q_terms = extract_terms(q.query);
        let mut scored: Vec<(usize, usize, &str)> = active_candidates
            .iter()
            .enumerate()
            .filter(|(pos, _)| !superseded[*pos])
            .map(|(_, (turn_idx, t, _))| {
                let lower = t.text.to_lowercase();
                let overlap = q_terms.iter().filter(|w| lower.contains(w.as_str())).count();
                (overlap, *turn_idx, t.text)
            })
            .filter(|(overlap, _, _)| *overlap > 0)
            .collect();
        // Sort by keyword overlap first, then recency (newest turn first)
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let rendered: String = scored
            .into_iter()
            .take(5)
            .map(|(_, _, s)| format!("- {s}\n"))
            .collect();
        total_chars += rendered.len();
        let (ok, leak) = eval_text(&rendered, q);
        if ok {
            passed += 1;
        }
        if leak {
            stale_leaks += 1;
        }
    }

    ArchMetrics {
        name: "4. Zep-style Temporal Keyword",
        passed,
        total: queries.len(),
        stale_leaks,
        avg_context_chars: total_chars / queries.len(),
        avg_latency_ms: t0.elapsed().as_secs_f64() * 1000.0 / queries.len() as f64,
        est_cost_usd: 0.0,
    }
}

fn bench_memory_arch(
    name: &'static str,
    jev: Option<Arc<dyn JevBackend>>,
    turns: &[BenchTurn],
    queries: &[BenchQuery],
) -> (ArchMetrics, MemoryArch) {
    let arch = MemoryArch::open_in_memory(jev).unwrap();
    let mut noise_filtered = 0usize;
    for t in turns {
        let rep = arch
            .ingest(TurnInput {
                text: t.text.into(),
                role: t.role.into(),
                speaker: t.speaker.into(),
                session_id: t.session.into(),
                ..Default::default()
            })
            .unwrap();
        if rep.tier == MemoryTier::Noise {
            noise_filtered += 1;
        }
    }

    let mut passed = 0;
    let mut stale_leaks = 0;
    let mut total_chars = 0;
    let mut total_ms = 0.0;
    let mut fast_local_recalls = 0usize;
    let mut speculative_one_pass = 0usize;
    let mut hierarchical_jev = 0usize;
    let mut reranked_jev = 0usize;

    for q in queries {
        let res = arch
            .recall(
                q.query,
                RecallOptions {
                    limit: 5,
                    ..Default::default()
                },
            )
            .unwrap();

        match res.path {
            RecallPath::DirectAddress | RecallPath::FastLocal => fast_local_recalls += 1,
            RecallPath::JevSpeculativeOnePass => speculative_one_pass += 1,
            RecallPath::JevHierarchical => hierarchical_jev += 1,
            RecallPath::JevReranked => reranked_jev += 1,
        }

        let rendered = res.render_for_agent();
        total_chars += rendered.len();
        total_ms += res.elapsed_ms;
        let (ok, leak) = eval_text(&rendered, q);
        if ok {
            passed += 1;
        } else {
            eprintln!(
                "  [{name}] MISS ({}) q=\"{}\" path={:?} got=\"{}\"",
                q.category,
                q.query,
                res.path,
                rendered.replace('\n', " | ")
            );
        }
        if leak {
            stale_leaks += 1;
        }
    }

    let st = arch.stats().unwrap();
    eprintln!(
        "  [{name}] noise_filtered={noise_filtered} active_facets={} fast_local_zero_cost={fast_local_recalls}/{} spec_1pass_jev={speculative_one_pass} hier_jev={hierarchical_jev} rerank_jev={reranked_jev} jev_live_calls={} cache_hits={} avg_jev_ms={:.2} tokens={} cost=${:.6}",
        st.active_facets,
        queries.len(),
        st.jev_live_calls,
        st.jev_cache_hits,
        st.avg_jev_latency_ms,
        st.jev_input_tokens,
        st.jev_estimated_cost_usd
    );

    let metrics = ArchMetrics {
        name,
        passed,
        total: queries.len(),
        stale_leaks,
        avg_context_chars: total_chars / queries.len(),
        avg_latency_ms: total_ms / queries.len() as f64,
        est_cost_usd: st.jev_estimated_cost_usd,
    };
    (metrics, arch)
}

fn parse_export_viz_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--export-viz" {
            return args.next();
        }
        if let Some(val) = arg.strip_prefix("--export-viz=") {
            return Some(val.to_string());
        }
    }
    None
}

fn main() {
    let export_viz_path = parse_export_viz_arg();
    let turns = synthetic_conversation();
    let queries = benchmark_queries();

    let (local_metrics, local_arch) = bench_memory_arch(
        "5. Memory Arch v2 (Rust Cortex Local)",
        None,
        &turns,
        &queries,
    );

    let mut results = vec![
        bench_full_context(&turns, &queries),
        bench_flat_keyword(&turns, &queries),
        bench_core_facts_only(&turns, &queries),
        bench_zep_temporal(&turns, &queries),
        local_metrics,
    ];

    let mut viz_arch = local_arch;

    let env_paths = [Path::new(".env"), Path::new("../.env")];
    if let Some(client) = HttpJevClient::from_env(&env_paths, 0.12) {
        let jev: Arc<dyn JevBackend> = Arc::new(client);
        let (hybrid_metrics, hybrid_arch) = bench_memory_arch(
            "6. Memory Arch v2 (Rust Cortex + Jev)",
            Some(jev),
            &turns,
            &queries,
        );
        results.push(hybrid_metrics);
        viz_arch = hybrid_arch;
    } else {
        eprintln!("(TYPESAFE_API_KEY not found; skipping live Jev benchmark row)");
    }

    println!(
        "\n=== EMPIRICAL HEAD-TO-HEAD BENCHMARK ({}-turn multi-session, {} queries) ===",
        turns.len(),
        queries.len()
    );
    println!(
        "{:<38} | {:>9} | {:>11} | {:>12} | {:>11} | {:>10}",
        "Architecture", "Accuracy", "Stale Leaks", "Avg Ctx Chars", "Avg Latency", "Total Cost"
    );
    println!("{}", "-".repeat(106));
    for r in &results {
        println!(
            "{:<38} | {:>3}/{:<5} | {:>11} | {:>12} | {:>9.2}ms | ${:>8.6}",
            r.name,
            r.passed,
            r.total,
            r.stale_leaks,
            r.avg_context_chars,
            r.avg_latency_ms,
            r.est_cost_usd
        );
    }

    if let Some(path) = export_viz_path {
        let bytes = viz_arch.export_brain_html(&path).unwrap();
        println!("\nExported Memory Arch v2 Brain Explorer HTML ({bytes} bytes) -> {path}");
    }
}
