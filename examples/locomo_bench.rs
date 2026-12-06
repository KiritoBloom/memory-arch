//! LoCoMo Long-Conversation Evidence Retrieval Benchmark for Memory Arch v3
//!
//! Evaluates strict labeled-source evidence retrieval (`Hit@5`) on the pinned
//! LoCoMo pilot dataset (`../research/locomo-pilot-frozen.json` or `--file <path>`).
//!
//! Compares per-scope and aggregate performance across:
//!   1. OpenClaw-style Flat Keyword (top-5 term overlap)
//!   2. Memory Arch v3 (Rust Cortex+PPR Local Engine)
//!   3. Optional `--live-jev` (with `--live-limit <N>`, default 15, capped at $0.06 USD):
//!      Memory Arch v3 within-shelf Cortex+PPR + Jev precision rerank.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use uuid::Uuid;

use memory_arch::index::extract_terms;
use memory_arch::{HttpJevClient, JevBackend, MemoryArch, RecallOptions, RecallPath, TurnInput};

#[derive(Debug, Deserialize)]
struct LoCoMoDataset {
    histories: Vec<LoCoMoHistory>,
    queries: Vec<LoCoMoQuery>,
}

#[derive(Debug, Deserialize)]
struct LoCoMoHistory {
    scope: String,
    events: Vec<LoCoMoEvent>,
}

#[derive(Debug, Deserialize)]
struct LoCoMoEvent {
    id: String,
    text: String,
    at: String,
    role: String,
    episode: String,
}

#[derive(Debug, Deserialize)]
struct LoCoMoQuery {
    #[allow(dead_code)]
    id: String,
    scope: String,
    query: String,
    #[allow(dead_code)]
    at: String,
    #[allow(dead_code)]
    category: String,
    gold_groups: Vec<Vec<String>>,
    unanswerable: bool,
}

struct CliArgs {
    file_path: PathBuf,
    live_jev: bool,
    live_limit: usize,
    verbose: bool,
}

fn parse_args() -> CliArgs {
    let mut file_path: Option<PathBuf> = None;
    let mut live_jev = false;
    let mut live_limit: usize = 15;
    let mut verbose = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--file" {
            if let Some(p) = args.next() {
                file_path = Some(PathBuf::from(p));
            }
        } else if let Some(p) = arg.strip_prefix("--file=") {
            file_path = Some(PathBuf::from(p));
        } else if arg == "--live-jev" {
            live_jev = true;
        } else if arg == "--verbose" {
            verbose = true;
        } else if arg == "--live-limit" {
            if let Some(n) = args.next() {
                if let Ok(parsed) = n.parse::<usize>() {
                    live_limit = parsed.max(1);
                }
            }
        } else if let Some(n) = arg.strip_prefix("--live-limit=") {
            if let Ok(parsed) = n.parse::<usize>() {
                live_limit = parsed.max(1);
            }
        }
    }

    let resolved = file_path.unwrap_or_else(|| {
        let default = PathBuf::from("../research/locomo-pilot-frozen.json");
        if default.exists() {
            default
        } else {
            PathBuf::from("research/locomo-pilot-frozen.json")
        }
    });

    CliArgs {
        file_path: resolved,
        live_jev,
        live_limit,
        verbose,
    }
}

fn infer_speaker(text: &str, fallback_role: &str) -> String {
    if let Some((prefix, _)) = text.split_once(": ") {
        let trimmed = prefix.trim();
        if !trimmed.is_empty() && trimmed.len() <= 24 && !trimmed.contains('\n') {
            return trimmed.to_string();
        }
    }
    fallback_role.to_string()
}

fn percentile_sorted(sorted: &[f64], pct: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) * pct) / 100;
    sorted[idx]
}

struct EvalStats {
    label: String,
    hits: usize,
    total: usize,
    avg_ctx_chars: f64,
    compression_pct: f64,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    cost_usd: f64,
}

fn summarize_stats(
    label: String,
    hits: usize,
    total: usize,
    total_ctx_chars: usize,
    total_full_conv_chars: usize,
    mut latencies_ms: Vec<f64>,
    cost_usd: f64,
) -> EvalStats {
    latencies_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = total.max(1) as f64;
    let avg_ctx_chars = total_ctx_chars as f64 / n;
    let avg_full_chars = total_full_conv_chars as f64 / n;
    let compression_pct = if avg_full_chars > 0.0 {
        (1.0 - (avg_ctx_chars / avg_full_chars)) * 100.0
    } else {
        0.0
    };
    let mean_ms = if latencies_ms.is_empty() {
        0.0
    } else {
        latencies_ms.iter().sum::<f64>() / latencies_ms.len() as f64
    };
    EvalStats {
        label,
        hits,
        total,
        avg_ctx_chars,
        compression_pct,
        mean_ms,
        p50_ms: percentile_sorted(&latencies_ms, 50),
        p95_ms: percentile_sorted(&latencies_ms, 95),
        cost_usd,
    }
}

fn eval_flat_keyword_scope(
    events: &[LoCoMoEvent],
    queries: &[&LoCoMoQuery],
) -> (usize, usize, usize, Vec<f64>) {
    let lower_events: Vec<(&str, &str, String)> = events
        .iter()
        .map(|ev| (ev.id.as_str(), ev.text.as_str(), ev.text.to_lowercase()))
        .collect();

    let mut hits = 0usize;
    let mut total_ctx_chars = 0usize;
    let mut latencies = Vec::with_capacity(queries.len());

    for q in queries {
        let gold_ids: HashSet<&str> = q
            .gold_groups
            .iter()
            .flat_map(|g| g.iter().map(|s| s.as_str()))
            .collect();

        let t0 = Instant::now();
        let q_terms = extract_terms(&q.query);
        let mut scored: Vec<(usize, &str, &str)> = lower_events
            .iter()
            .map(|(id, text, lower)| {
                let overlap = q_terms.iter().filter(|w| lower.contains(w.as_str())).count();
                (overlap, *id, *text)
            })
            .filter(|(overlap, _, _)| *overlap > 0)
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        let top5: Vec<(&str, &str)> = scored
            .into_iter()
            .take(5)
            .map(|(_, id, text)| (id, text))
            .collect();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        latencies.push(elapsed_ms);

        let rendered: String = top5.iter().map(|(_, text)| format!("- {text}\n")).collect();
        total_ctx_chars += rendered.len();

        if top5.iter().any(|(id, _)| gold_ids.contains(id)) {
            hits += 1;
        }
    }

    (hits, queries.len(), total_ctx_chars, latencies)
}

fn ingest_into_arch(
    arch: &MemoryArch,
    events: &[LoCoMoEvent],
) -> HashMap<String, String> {
    let mut enc_to_locomo = HashMap::with_capacity(events.len());
    for ev in events {
        let rep = arch
            .ingest(TurnInput {
                text: ev.text.clone(),
                role: ev.role.clone(),
                speaker: infer_speaker(&ev.text, &ev.role),
                session_id: ev.episode.clone(),
                at: Some(ev.at.clone()),
                ..Default::default()
            })
            .unwrap();
        enc_to_locomo.insert(rep.encounter_id, ev.id.clone());
    }
    enc_to_locomo
}

fn eval_arch_scope(
    arch: &MemoryArch,
    enc_to_locomo: &HashMap<String, String>,
    queries: &[&LoCoMoQuery],
    verbose: bool,
    label: &str,
) -> (usize, usize, usize, Vec<f64>, usize, usize) {
    let mut hits = 0usize;
    let mut total_ctx_chars = 0usize;
    let mut latencies = Vec::with_capacity(queries.len());
    let mut fast_local = 0usize;
    let mut jev_routed = 0usize;

    for q in queries {
        let gold_ids: HashSet<&str> = q
            .gold_groups
            .iter()
            .flat_map(|g| g.iter().map(|s| s.as_str()))
            .collect();

        let res = arch
            .recall(
                &q.query,
                RecallOptions {
                    limit: 5,
                    immediate_window_secs: None,
                    include_self: false,
                    ..Default::default()
                },
            )
            .unwrap();

        match res.path {
            RecallPath::DirectAddress | RecallPath::FastLocal => fast_local += 1,
            _ => jev_routed += 1,
        }

        latencies.push(res.elapsed_ms);
        let rendered = res.render_for_agent();
        total_ctx_chars += rendered.len();

        let hit = res.cards.iter().take(5).any(|card| {
            enc_to_locomo
                .get(&card.id)
                .map(|orig| gold_ids.contains(orig.as_str()))
                .unwrap_or(false)
                || card
                    .parent_encounter_id
                    .as_ref()
                    .and_then(|pid| enc_to_locomo.get(pid))
                    .map(|orig| gold_ids.contains(orig.as_str()))
                    .unwrap_or(false)
        });
        if hit {
            hits += 1;
        } else if verbose {
            let top_preview: Vec<String> = res
                .cards
                .iter()
                .take(3)
                .map(|c| format!("[{:.3}|{}|{}] {}", c.score, c.recorded_at, c.shelves.first().map(|s| s.as_str()).unwrap_or("-"), c.text.chars().take(70).collect::<String>()))
                .collect();
            println!("  MISS[{label}] ({}) q={:?} path={:?} shelves={:?} got={:?}", q.category, q.query, res.path, res.routed_shelves, top_preview);
        }
    }

    (
        hits,
        queries.len(),
        total_ctx_chars,
        latencies,
        fast_local,
        jev_routed,
    )
}

fn main() {
    let cli = parse_args();
    let raw = std::fs::read_to_string(&cli.file_path).unwrap_or_else(|e| {
        panic!(
            "Failed to read LoCoMo dataset at {}: {e}",
            cli.file_path.display()
        )
    });
    let dataset: LoCoMoDataset = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("Failed to parse LoCoMo JSON: {e}"));

    println!(
        "=== LoCoMo Evidence Retrieval Benchmark ({}) ===",
        cli.file_path.display()
    );
    println!(
        "Loaded {} conversation scopes, {} total queries.\n",
        dataset.histories.len(),
        dataset.queries.len()
    );

    let mut flat_hits = 0usize;
    let mut flat_total = 0usize;
    let mut flat_ctx_chars = 0usize;
    let mut flat_latencies = Vec::new();

    let mut cortex_hits = 0usize;
    let mut cortex_total = 0usize;
    let mut cortex_ctx_chars = 0usize;
    let mut cortex_latencies = Vec::new();

    let mut total_full_conv_chars = 0usize;
    let mut per_scope_rows: Vec<EvalStats> = Vec::new();

    for history in &dataset.histories {
        let scope_queries: Vec<&LoCoMoQuery> = dataset
            .queries
            .iter()
            .filter(|q| q.scope == history.scope && !q.unanswerable && !q.gold_groups.is_empty())
            .collect();
        if scope_queries.is_empty() {
            continue;
        }

        let full_conv_chars: usize = history.events.iter().map(|e| e.text.len() + 1).sum();
        let scope_full_chars_total = full_conv_chars * scope_queries.len();
        total_full_conv_chars += scope_full_chars_total;

        // 1. OpenClaw-style Flat Keyword
        let (fh, ft, fc, fl) = eval_flat_keyword_scope(&history.events, &scope_queries);
        flat_hits += fh;
        flat_total += ft;
        flat_ctx_chars += fc;
        flat_latencies.extend(fl.iter().copied());
        per_scope_rows.push(summarize_stats(
            format!("{} | OpenClaw Flat Keyword", history.scope),
            fh,
            ft,
            fc,
            scope_full_chars_total,
            fl,
            0.0,
        ));

        // 2. Memory Arch v2 (Rust Cortex Local Engine)
        let arch = MemoryArch::open_in_memory(None).unwrap();
        let enc_map = ingest_into_arch(&arch, &history.events);
        let (ch, ct, cc, cl, _, _) = eval_arch_scope(&arch, &enc_map, &scope_queries, cli.verbose, &history.scope);
        cortex_hits += ch;
        cortex_total += ct;
        cortex_ctx_chars += cc;
        cortex_latencies.extend(cl.iter().copied());
        per_scope_rows.push(summarize_stats(
            format!("{} | Memory Arch v3 (Cortex+PPR)", history.scope),
            ch,
            ct,
            cc,
            scope_full_chars_total,
            cl,
            0.0,
        ));

        let st = arch.stats().unwrap();
        println!(
            "Scope `{}`: {} events ({full_conv_chars} chars), {} answerable queries | vaults={} shelves={} active_memories={} facets={} noise_skipped={}",
            history.scope,
            history.events.len(),
            scope_queries.len(),
            st.vaults,
            st.shelves,
            st.active_memories,
            st.active_facets,
            st.noise_skipped
        );
    }

    let mut aggregate_rows = vec![
        summarize_stats(
            "AGGREGATE | OpenClaw-style Flat Keyword".into(),
            flat_hits,
            flat_total,
            flat_ctx_chars,
            total_full_conv_chars,
            flat_latencies,
            0.0,
        ),
        summarize_stats(
            "AGGREGATE | Memory Arch v3 (Rust Cortex+PPR)".into(),
            cortex_hits,
            cortex_total,
            cortex_ctx_chars,
            total_full_conv_chars,
            cortex_latencies,
            0.0,
        ),
    ];

    if cli.live_jev {
        let env_paths = [Path::new(".env"), Path::new("../.env")];
        if let Some(client) = HttpJevClient::from_env(&env_paths, 0.06) {
            let jev: Arc<dyn JevBackend> = Arc::new(client);
            let mut remaining = cli.live_limit;
            let mut j_hits = 0usize;
            let mut j_total = 0usize;
            let mut j_ctx_chars = 0usize;
            let mut j_full_chars = 0usize;
            let mut j_latencies = Vec::new();
            let mut j_fast_local = 0usize;
            let mut j_jev_routed = 0usize;
            let mut last_stats = None;

            for history in &dataset.histories {
                if remaining == 0 {
                    break;
                }
                let scope_queries: Vec<&LoCoMoQuery> = dataset
                    .queries
                    .iter()
                    .filter(|q| {
                        q.scope == history.scope && !q.unanswerable && !q.gold_groups.is_empty()
                    })
                    .take(remaining)
                    .collect();
                if scope_queries.is_empty() {
                    continue;
                }
                remaining -= scope_queries.len();

                let full_conv_chars: usize =
                    history.events.iter().map(|e| e.text.len() + 1).sum();
                j_full_chars += full_conv_chars * scope_queries.len();

                // Populate SQLite store locally ($0) so the entire $0.06 Jev budget
                // is dedicated to live recall routing & within-shelf reranking on the first `live_limit` queries.
                let tmp_db = std::env::temp_dir()
                    .join(format!("memory_arch_locomo_{}.db", Uuid::new_v4()));
                let enc_map = {
                    let local_arch = MemoryArch::open(&tmp_db, None).unwrap();
                    ingest_into_arch(&local_arch, &history.events)
                };

                let hybrid_arch = MemoryArch::open(&tmp_db, Some(jev.clone())).unwrap();
                let (jh, jt, jc, jl, fl, jr) =
                    eval_arch_scope(&hybrid_arch, &enc_map, &scope_queries, cli.verbose, "live-jev");
                j_hits += jh;
                j_total += jt;
                j_ctx_chars += jc;
                j_latencies.extend(jl);
                j_fast_local += fl;
                j_jev_routed += jr;
                last_stats = hybrid_arch.stats().ok();

                let _ = std::fs::remove_file(&tmp_db);
            }

            let cost_usd = jev.estimated_cost_usd();
            if let Some(st) = last_stats {
                println!(
                    "Live Jev (first {} queries): fast_local={} jev_routed={} live_calls={} cache_hits={} tokens={} avg_jev_ms={:.2} cost=${:.6}",
                    j_total,
                    j_fast_local,
                    j_jev_routed,
                    st.jev_live_calls,
                    st.jev_cache_hits,
                    st.jev_input_tokens,
                    st.avg_jev_latency_ms,
                    cost_usd
                );
            }

            aggregate_rows.push(summarize_stats(
                format!("FIRST-{j_total} | Memory Arch v3 (Rust + Live Jev)"),
                j_hits,
                j_total,
                j_ctx_chars,
                j_full_chars,
                j_latencies,
                cost_usd,
            ));
        } else {
            eprintln!("(--live-jev requested, but TYPESAFE_API_KEY not found in env/.env)");
        }
    }

    println!("\n{:<48} | {:>13} | {:>9} | {:>11} | {:>10} | {:>10} | {:>10} | {:>9}",
        "Architecture / Scope",
        "Hit@5",
        "Avg Ctx",
        "Compress %",
        "Mean (ms)",
        "P50 (ms)",
        "P95 (ms)",
        "Cost USD"
    );
    println!("{}", "-".repeat(138));
    for r in per_scope_rows.iter().chain(aggregate_rows.iter()) {
        let pct = if r.total > 0 {
            (r.hits as f64 / r.total as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "{:<48} | {:>3}/{:<3} ({:>4.1}%) | {:>7.0}ch | {:>9.2}% | {:>8.3}ms | {:>8.3}ms | {:>8.3}ms | ${:>7.5}",
            r.label,
            r.hits,
            r.total,
            pct,
            r.avg_ctx_chars,
            r.compression_pct,
            r.mean_ms,
            r.p50_ms,
            r.p95_ms,
            r.cost_usd
        );
    }
}
