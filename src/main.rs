use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand};

use memory_arch::server::{serve_blocking_with_config, ServerConfig};
use memory_arch::tools::run_mcp_stdio;
use memory_arch::{
    new_intention, Embedder, FallbackJevBackend, HttpEmbedder, HttpJevClient, IntentionUrgency,
    JevBackend, MemoryArch, MemoryPerspective, OpenAiCompatBackend, RecallOptions, TurnInput,
};

#[derive(Parser)]
#[command(
    name = "memory-arch",
    version,
    about = "Ultra-fast hierarchical Vault & Jev-Librarian memory engine for AI agents"
)]
struct Cli {
    /// Path to the Memory Arch SQLite database
    #[arg(long, default_value = "memory-arch.sqlite", global = true)]
    db: PathBuf,

    /// Disable live Jev calls (pure sub-millisecond local Rust mode)
    #[arg(long, global = true)]
    offline: bool,

    /// Maximum USD spend ceiling for Jev calls in this invocation
    #[arg(long, default_value_t = 0.25, global = true)]
    max_usd: f64,

    /// Optional HTTP embedding endpoint (OpenAI-compatible /v1/embeddings)
    #[arg(long, global = true)]
    embed_url: Option<String>,

    /// Embedding model name used with --embed-url
    #[arg(long, global = true, default_value = "multi-qa-MiniLM-L6-cos-v1")]
    embed_model: String,

    /// Secret & PII firewall policy: redact | block | allow
    #[arg(long, global = true, default_value = "redact")]
    secret_policy: String,

    /// Reconsolidation-aware dedup mode: reinforce | exact_only | exact | off
    #[arg(long, global = true, default_value = "reinforce")]
    dedup_mode: String,

    /// Split long documents into a parent summary plus linked child chunks
    #[arg(long, global = true)]
    auto_chunk: bool,

    /// Offline bi-temporal contradiction mode: auto | off
    #[arg(long, global = true, default_value = "auto")]
    contradiction_mode: String,

    /// Shadow coreference resolution mode: auto | off
    #[arg(long, global = true, default_value = "auto")]
    coref_mode: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Save a message/turn (Rust filters trivial noise; Jev gates & files onto Vaults/Shelves)
    Ingest {
        text: String,
        #[arg(long, default_value = "user")]
        role: String,
        #[arg(long, default_value = "user")]
        speaker: String,
        #[arg(long, default_value = "default")]
        session: String,
        #[arg(long, default_value = "default")]
        namespace: String,
        #[arg(long)]
        perspective: Option<String>,
        #[arg(long)]
        shelf: Option<String>,
        /// Replay-safe write key; a repeated key returns the original encounter untouched
        #[arg(long)]
        idempotency_key: Option<String>,
    },
    /// Recall exact memories (supports natural queries or direct addresses like vault:lifestyle/food)
    Recall {
        query: String,
        #[arg(long, default_value_t = 5)]
        limit: usize,
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        historical: bool,
        #[arg(long)]
        force_jev: bool,
        #[arg(long)]
        max_tokens: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Show the Vault & Shelf library catalog
    Catalog,
    /// Create a custom Vault
    CreateVault {
        slug: String,
        title: String,
        description: String,
    },
    /// Create a custom Shelf inside a Vault
    CreateShelf {
        vault: String,
        slug: String,
        description: String,
    },
    /// Logically delete a memory by ID
    Forget { id: String },
    /// Export the entire Vault hierarchy to human-readable Markdown files
    ExportMd { dir: PathBuf },
    /// Export an interactive self-contained HTML Brain & Vault Explorer
    Visualize { out: PathBuf },
    /// View chronological episodic timeline for a session
    Timeline {
        #[arg(default_value = "default")]
        session: String,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Trace bi-temporal superseding lineage for an encounter ID or prefix
    Lineage { id: String },
    /// Show library statistics, Jev calls, cache hits, and estimated cost
    Stats,
    /// Run a sleep-consolidation pass (cross-session bridges + entity profiles)
    Consolidate {
        #[arg(long)]
        namespace: Option<String>,
    },
    /// List durable per-entity summary profiles
    Entities {
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Run a local throughput & P50/P95/P99 latency micro-benchmark
    Bench {
        #[arg(long, default_value_t = 1000)]
        count: usize,
    },
    /// Start the stdio MCP server for AI agents (Claude, OpenClaw, Codex, etc.)
    McpServe,
    /// Start the pure-std HTTP/JSON server (/v1/ingest, /v1/recall, /v1/immediate, /v1/self, /v1/brain)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 7742)]
        port: u16,
        /// Bearer token required on every endpoint except GET /health (falls back to MEMORY_ARCH_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        /// Maximum requests per peer IP per rolling minute (0 disables limiting)
        #[arg(long, default_value_t = 600)]
        rate_limit: usize,
        /// Run the circadian auto-sleep watcher alongside the daemon
        #[arg(long, default_value_t = false)]
        sleep_auto: bool,
        /// Idle minutes forced onto every discovered schedule before auto-sleeping
        #[arg(long)]
        sleep_idle_minutes: Option<i64>,
        /// Seconds between circadian auto-sleep sweeps
        #[arg(long, default_value_t = 300)]
        sleep_poll_secs: u64,
    },
    /// Inspect recent memories from the Baddeley immediate buffer
    Immediate {
        cue: Option<String>,
        #[arg(long, default_value_t = 1800)]
        window: i64,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        namespace: Option<String>,
    },
    /// Inspect the agent's Emergent Self snapshot (identity, opinions, thoughts, shared bond)
    #[command(name = "self")]
    SelfView {
        cue: Option<String>,
        #[arg(long, default_value_t = 6)]
        limit: usize,
        #[arg(long)]
        namespace: Option<String>,
    },
    /// Inspect or update the living persona for a namespace
    Persona {
        #[arg(long, default_value = "default")]
        namespace: String,
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        cue: Option<String>,
    },
    /// Inspect or register anticipatory proactive intentions
    Proactive {
        #[arg(default_value = "")]
        cue: String,
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 6)]
        limit: usize,
        #[arg(long)]
        add_title: Option<String>,
        #[arg(long, default_value = "normal")]
        urgency: String,
    },
    /// Ingest a whole document from a UTF-8 file (auto-chunked on demand)
    IngestDoc {
        path: PathBuf,
        #[arg(long)]
        title: Option<String>,
        #[arg(long, default_value = "default")]
        session: String,
        #[arg(long, default_value = "default")]
        namespace: String,
        #[arg(long)]
        shelf: Option<String>,
    },
    /// Ingest a whole conversation from a UTF-8 file (turns JSON or raw transcript)
    IngestConversation {
        path: PathBuf,
        #[arg(long, default_value = "default")]
        session: String,
        #[arg(long, default_value = "default")]
        namespace: String,
        #[arg(long)]
        consolidate: bool,
    },
    /// Hot-backup the SQLite database to a destination path
    Backup { dest: PathBuf },
    /// Run, inspect, schedule and roll back sleep-time compute cycles
    Sleep {
        #[command(subcommand)]
        action: SleepAction,
    },
}

#[derive(Subcommand, Debug)]
enum SleepAction {
    /// Run one 3-tier sleep-time compute cycle
    Run {
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value = "daily")]
        horizon: String,
        #[arg(long, default_value = "manual")]
        trigger: String,
        #[arg(long)]
        now: Option<String>,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        no_llm: bool,
    },
    /// List historical sleep cycles, newest first
    History {
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// List active distilled behavioral lessons
    Lessons {
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Roll back one sleep cycle by exact id or unique prefix
    Rollback { cycle_id: String },
    /// Inspect or update the sleep schedule for a namespace
    Schedule {
        #[arg(long, default_value = "default")]
        namespace: String,
        #[arg(long)]
        enabled: Option<bool>,
        #[arg(long)]
        idle_minutes: Option<i64>,
        #[arg(long)]
        quiet_start: Option<u8>,
        #[arg(long)]
        quiet_end: Option<u8>,
        #[arg(long)]
        min_hours_daily: Option<i64>,
        #[arg(long)]
        min_days_weekly: Option<i64>,
        #[arg(long)]
        tz_offset: Option<i32>,
    },
    /// Print the latest anticipatory morning briefing
    Briefing {
        #[arg(long, default_value = "default")]
        namespace: String,
    },
    /// List active SWR dream insights
    Insights {
        #[arg(long)]
        namespace: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
}

fn load_jev(offline: bool, max_usd: f64) -> Option<Arc<dyn JevBackend>> {
    if offline {
        return None;
    }
    let env_candidates = [Path::new(".env"), Path::new("../.env")];
    let typesafe = HttpJevClient::from_env(&env_candidates, max_usd);
    let compat = OpenAiCompatBackend::from_env();
    match (typesafe, compat) {
        (Some(t), Some(c)) => {
            let primary: Arc<dyn JevBackend> = Arc::new(t);
            let secondary: Arc<dyn JevBackend> = Arc::new(c);
            Some(Arc::new(FallbackJevBackend::new(primary, secondary)))
        }
        (Some(t), None) => Some(Arc::new(t) as Arc<dyn JevBackend>),
        (None, Some(c)) => Some(Arc::new(c) as Arc<dyn JevBackend>),
        (None, None) => None,
    }
}

fn load_reflection_llm(
    offline: bool,
    max_usd: f64,
) -> Option<Arc<dyn memory_arch::ReflectionBackend>> {
    if offline {
        return None;
    }
    memory_arch::HttpReflectionClient::from_env(&[Path::new(".env"), Path::new("../.env")], max_usd)
        .map(|c| Arc::new(c) as Arc<dyn memory_arch::ReflectionBackend>)
}

fn load_embedder(
    embed_url: Option<String>,
    embed_model: Option<String>,
) -> Option<Arc<dyn Embedder>> {
    let model = embed_model
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| "multi-qa-MiniLM-L6-cos-v1".to_string());
    if let Some(url) = embed_url
        .map(|u| u.trim().to_string())
        .filter(|u| !u.is_empty())
    {
        let api_key = std::env::var("MEMORY_ARCH_EMBED_API_KEY").ok();
        return Some(Arc::new(HttpEmbedder::new(url, model, api_key)) as Arc<dyn Embedder>);
    }
    HttpEmbedder::from_env().map(|e| Arc::new(e) as Arc<dyn Embedder>)
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> memory_arch::Result<()> {
    let jev = load_jev(cli.offline, cli.max_usd);
    let reflection_llm = load_reflection_llm(cli.offline, cli.max_usd);
    let embedder = load_embedder(cli.embed_url.clone(), Some(cli.embed_model.clone()));
    let ingress_cfg = memory_arch::IngressConfig {
        secret_policy: memory_arch::SecretPolicy::from_str(&cli.secret_policy),
        dedup_mode: memory_arch::DedupMode::from_str(&cli.dedup_mode),
        contradiction_mode: memory_arch::ContradictionMode::from_str(&cli.contradiction_mode),
        coref_mode: memory_arch::CorefMode::from_str(&cli.coref_mode),
        auto_chunk: cli.auto_chunk,
        chunk_config: Default::default(),
    };
    let arch = MemoryArch::open(&cli.db, jev)?
        .with_embedder(embedder)
        .with_reflection_llm(reflection_llm)
        .with_ingress_config(ingress_cfg);

    match cli.command {
        Commands::Ingest {
            text,
            role,
            speaker,
            session,
            namespace,
            perspective,
            shelf,
            idempotency_key,
        } => {
            let report = arch.ingest(TurnInput {
                text,
                role,
                speaker,
                session_id: session,
                namespace,
                at: None,
                shelf_hint: shelf,
                perspective: perspective.as_deref().map(MemoryPerspective::from_str),
                causal_parent_id: None,
                idempotency_key,
                ..Default::default()
            })?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Commands::IngestDoc {
            path,
            title,
            session,
            namespace,
            shelf,
        } => {
            let text = std::fs::read_to_string(&path)?;
            let report = arch.ingest_document(memory_arch::DocumentInput {
                text,
                title,
                session_id: session,
                namespace,
                shelf_hint: shelf,
                ..Default::default()
            })?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Commands::IngestConversation {
            path,
            session,
            namespace,
            consolidate,
        } => {
            let raw = std::fs::read_to_string(&path)?;
            let mut input = memory_arch::ConversationInput {
                session_id: session,
                namespace,
                consolidate,
                ..Default::default()
            };
            match serde_json::from_str::<serde_json::Value>(&raw).ok() {
                Some(serde_json::Value::Array(items)) => {
                    let turns: Vec<TurnInput> = items
                        .into_iter()
                        .filter_map(|v| serde_json::from_value::<TurnInput>(v).ok())
                        .collect();
                    if turns.is_empty() {
                        input.transcript = Some(raw);
                    } else {
                        input.turns = turns;
                    }
                }
                Some(serde_json::Value::Object(obj)) => {
                    let parsed = serde_json::from_value::<memory_arch::ConversationInput>(
                        serde_json::Value::Object(obj),
                    )
                    .unwrap_or_default();
                    input.turns = parsed.turns;
                    input.transcript = parsed.transcript;
                    input.at = parsed.at;
                    input.secret_policy = parsed.secret_policy;
                    input.dedup_mode = parsed.dedup_mode;
                    input.auto_chunk = parsed.auto_chunk;
                }
                _ => input.transcript = Some(raw),
            }
            let report = arch.ingest_conversation(input)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Commands::Recall {
            query,
            limit,
            namespace,
            scope,
            historical,
            force_jev,
            max_tokens,
            json,
        } => {
            let out = arch.recall(
                &query,
                RecallOptions {
                    limit,
                    include_historical: historical,
                    include_passing: true,
                    force_jev,
                    scope_path: scope,
                    at: None,
                    max_tokens,
                    namespace,
                    ..Default::default()
                },
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "path={:?} jev_calls={} elapsed={:.2}ms shelves={:?}\n{}",
                    out.path,
                    out.jev_calls,
                    out.elapsed_ms,
                    out.routed_shelves,
                    out.render_for_agent_budget(max_tokens)
                );
            }
            Ok(())
        }
        Commands::Catalog => {
            for v in arch.catalog()? {
                let total: usize = v.shelves.iter().map(|s| s.item_count).sum();
                println!("VAULT [{}] {} ({} items) — {}", v.slug, v.title, total, v.description);
                for s in v.shelves {
                    println!("  ├─ {} ({}) — {}", s.path, s.item_count, s.description);
                }
            }
            Ok(())
        }
        Commands::CreateVault {
            slug,
            title,
            description,
        } => {
            arch.create_vault(&slug, &title, &description)?;
            println!("created vault '{slug}'");
            Ok(())
        }
        Commands::CreateShelf {
            vault,
            slug,
            description,
        } => {
            let path = arch.create_shelf(&vault, &slug, &description)?;
            println!("created shelf '{path}'");
            Ok(())
        }
        Commands::Forget { id } => {
            let ok = arch.forget(&id)?;
            println!("{{\"deleted\": {ok}}}");
            Ok(())
        }
        Commands::ExportMd { dir } => {
            let n = arch.export_markdown(&dir)?;
            println!("exported {n} shelf markdown files to {}", dir.display());
            Ok(())
        }
        Commands::Visualize { out } => {
            let bytes = arch.export_brain_html(&out)?;
            println!(
                "exported interactive Brain & Vault Explorer ({bytes} bytes) to {}",
                out.display()
            );
            Ok(())
        }
        Commands::Timeline { session, limit } => {
            let cards = arch.session_timeline(&session, limit)?;
            println!("{}", serde_json::to_string_pretty(&cards)?);
            Ok(())
        }
        Commands::Lineage { id } => {
            let cards = arch.trace_lineage(&id)?;
            println!("{}", serde_json::to_string_pretty(&cards)?);
            Ok(())
        }
        Commands::Stats => {
            println!("{}", serde_json::to_string_pretty(&arch.stats()?)?);
            Ok(())
        }
        Commands::Consolidate { namespace } => {
            let report = arch.consolidate(namespace.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Commands::Entities { namespace, limit } => {
            let profiles = arch.entity_profiles(namespace.as_deref(), limit)?;
            println!("{}", serde_json::to_string_pretty(&profiles)?);
            Ok(())
        }
        Commands::Bench { count } => {
            let mem = MemoryArch::open_in_memory(None)?;
            let t0 = Instant::now();
            for i in 0..count {
                let text = match i % 5 {
                    0 => format!("I love Neapolitan pizza at Pizzeria-{} with extra basil", i),
                    1 => format!(
                        "Working on Rust project memory-arch ticket ENG-{} with Sarah",
                        1000 + i
                    ),
                    2 => format!("Remind me to book the Kyoto flight FL-{} next Tuesday", 2000 + i),
                    3 => format!(
                        "Mentioned in passing that my dog Milo loves squeaky blue toys #{}",
                        i
                    ),
                    _ => "ok".to_string(),
                };
                mem.ingest(TurnInput {
                    text,
                    role: "user".into(),
                    speaker: "user".into(),
                    session_id: "bench".into(),
                    ..Default::default()
                })?;
            }
            let ingest_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let sample_id_1 = 1000 + ((count / 5).max(1) * 5 + 1).min(count.saturating_sub(1));
            let sample_id_2 = 2000 + ((count / 10).max(1) * 5 + 2).min(count.saturating_sub(1));
            let q1 = format!("ENG-{sample_id_1}");
            let q2 = format!("Kyoto flight FL-{sample_id_2}");
            let queries = [
                q1.as_str(),
                "vault:lifestyle/food",
                "Milo squeaky blue toys",
                q2.as_str(),
                "Sarah Rust project",
                "Neapolitan pizza basil",
            ];

            let mut latencies_us: Vec<f64> = Vec::with_capacity(60);
            for round in 0..10 {
                for q in &queries {
                    let qt = Instant::now();
                    let r = mem.recall(q, RecallOptions::default())?;
                    let us = qt.elapsed().as_secs_f64() * 1_000_000.0;
                    if round == 0 {
                        assert!(!r.cards.is_empty(), "expected hits for {q}");
                    }
                    latencies_us.push(us);
                }
            }
            latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let n = latencies_us.len();
            let mean_us = latencies_us.iter().sum::<f64>() / n as f64;
            let p50_us = latencies_us[n / 2];
            let p95_us = latencies_us[(n * 95 / 100).min(n - 1)];
            let p99_us = latencies_us[(n * 99 / 100).min(n - 1)];

            println!(
                "Ingested {} turns in {:.1}ms ({:.3}ms/turn) | {} Cortex recalls -> mean={:.1}us ({:.3}ms) | P50={:.1}us ({:.3}ms) | P95={:.1}us ({:.3}ms) | P99={:.1}us ({:.3}ms)",
                count,
                ingest_ms,
                ingest_ms / count as f64,
                n,
                mean_us,
                mean_us / 1000.0,
                p50_us,
                p50_us / 1000.0,
                p95_us,
                p95_us / 1000.0,
                p99_us,
                p99_us / 1000.0,
            );
            Ok(())
        }
        Commands::McpServe => run_mcp_stdio(&arch),
        Commands::Serve {
            host,
            port,
            api_key,
            rate_limit,
            sleep_auto,
            sleep_idle_minutes,
            sleep_poll_secs,
        } => {
            let bind_addr = format!("{host}:{port}");
            let config = ServerConfig {
                api_key: api_key
                    .or_else(|| std::env::var("MEMORY_ARCH_API_KEY").ok())
                    .map(|k| k.trim().to_string())
                    .filter(|k| !k.is_empty()),
                rate_limit_per_min: rate_limit,
                sleep_auto,
                sleep_idle_minutes,
                sleep_poll_secs,
                ..Default::default()
            };
            if config.api_key.is_some()
                && !matches!(host.as_str(), "127.0.0.1" | "::1" | "localhost")
            {
                eprintln!(
                    "warning: --api-key is configured over plain HTTP on non-loopback host {bind_addr}; terminate TLS in front of memory-arch (e.g., Caddy or Nginx) so Bearer tokens are not sent in cleartext."
                );
            }
            eprintln!("memory-arch HTTP server listening on http://{bind_addr}");
            serve_blocking_with_config(arch, &bind_addr, config)
        }
        Commands::Persona {
            namespace,
            preset,
            name,
            cue,
        } => {
            if preset.is_some() || name.is_some() {
                let mut patch = serde_json::json!({ "namespace": namespace });
                if let Some(p) = preset {
                    patch["preset"] = serde_json::json!(p);
                }
                if let Some(n) = name {
                    patch["name"] = serde_json::json!(n);
                }
                let cfg = arch.patch_persona(&patch)?;
                println!("{}", serde_json::to_string_pretty(&cfg)?);
            } else {
                let packet = arch.living_persona(cue.as_deref(), &namespace)?;
                let mut val = serde_json::to_value(&packet)?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert(
                        "system_prompt".to_string(),
                        serde_json::json!(packet.render_system_block()),
                    );
                }
                println!("{}", serde_json::to_string_pretty(&val)?);
            }
            Ok(())
        }
        Commands::Proactive {
            cue,
            namespace,
            limit,
            add_title,
            urgency,
        } => {
            if let Some(title) = add_title {
                let ns = namespace.as_deref().unwrap_or("default");
                let intention = new_intention(
                    &title,
                    Vec::new(),
                    IntentionUrgency::from_str(&urgency),
                    None,
                    ns,
                    None,
                );
                arch.add_intention(&intention)?;
                println!("{}", serde_json::to_string_pretty(&intention)?);
            } else {
                let alerts = arch.proactive_alerts(&cue, namespace.as_deref(), limit)?;
                println!("{}", serde_json::to_string_pretty(&alerts)?);
            }
            Ok(())
        }
        Commands::Backup { dest } => {
            arch.hot_backup(&dest)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "backed_up": true,
                    "path": dest.to_string_lossy(),
                }))?
            );
            Ok(())
        }
        Commands::Sleep { action } => match action {
            SleepAction::Run {
                namespace,
                horizon,
                trigger,
                now,
                force,
                dry_run,
                no_llm,
            } => {
                let report = arch.sleep_run(memory_arch::SleepOptions {
                    namespace,
                    horizon: memory_arch::SleepHorizon::from_str(&horizon),
                    trigger: memory_arch::SleepTrigger::from_str(&trigger),
                    now,
                    force,
                    dry_run,
                    use_llm: !no_llm,
                })?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(())
            }
            SleepAction::History { namespace, limit } => {
                let rows = arch.sleep_history(namespace.as_deref(), limit)?;
                println!("{}", serde_json::to_string_pretty(&rows)?);
                Ok(())
            }
            SleepAction::Lessons { namespace, limit } => {
                let rows = arch.sleep_lessons(namespace.as_deref(), limit)?;
                println!("{}", serde_json::to_string_pretty(&rows)?);
                Ok(())
            }
            SleepAction::Rollback { cycle_id } => {
                let report = arch.sleep_rollback(&cycle_id)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                Ok(())
            }
            SleepAction::Schedule {
                namespace,
                enabled,
                idle_minutes,
                quiet_start,
                quiet_end,
                min_hours_daily,
                min_days_weekly,
                tz_offset,
            } => {
                let has_patch = enabled.is_some()
                    || idle_minutes.is_some()
                    || quiet_start.is_some()
                    || quiet_end.is_some()
                    || min_hours_daily.is_some()
                    || min_days_weekly.is_some()
                    || tz_offset.is_some();
                if has_patch {
                    let mut cfg = arch.sleep_schedule_get(&namespace)?.config;
                    if let Some(v) = enabled {
                        cfg.enabled = v;
                    }
                    if let Some(v) = idle_minutes {
                        cfg.idle_minutes = v;
                    }
                    if let Some(v) = quiet_start {
                        cfg.preferred_quiet_start_hour = Some(v.min(23));
                    }
                    if let Some(v) = quiet_end {
                        cfg.preferred_quiet_end_hour = Some(v.min(23));
                    }
                    if let Some(v) = min_hours_daily {
                        cfg.min_hours_between_daily = v;
                    }
                    if let Some(v) = min_days_weekly {
                        cfg.min_days_between_weekly = v;
                    }
                    if let Some(v) = tz_offset {
                        cfg.timezone_offset_minutes = v;
                    }
                    cfg.updated_at = chrono::Utc::now().to_rfc3339();
                    let status = arch.sleep_schedule_set(cfg)?;
                    println!("{}", serde_json::to_string_pretty(&status)?);
                } else {
                    let status = arch.sleep_schedule_get(&namespace)?;
                    println!("{}", serde_json::to_string_pretty(&status)?);
                }
                Ok(())
            }
            SleepAction::Briefing { namespace } => {
                let briefing = arch.sleep_briefing(Some(&namespace))?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "namespace": namespace,
                        "briefing": briefing,
                    }))?
                );
                Ok(())
            }
            SleepAction::Insights { namespace, limit } => {
                let rows = arch.sleep_insights(namespace.as_deref(), limit)?;
                println!("{}", serde_json::to_string_pretty(&rows)?);
                Ok(())
            }
        },
        Commands::Immediate {
            cue,
            window,
            limit,
            namespace,
        } => {
            let cards = arch.immediate_recall(
                cue.as_deref(),
                namespace.as_deref(),
                None,
                window,
                limit,
            )?;
            println!("{}", serde_json::to_string_pretty(&cards)?);
            Ok(())
        }
        Commands::SelfView {
            cue,
            limit,
            namespace,
        } => {
            let snap = arch.emergent_self(cue.as_deref(), namespace.as_deref(), limit)?;
            println!("{}", snap.rendered);
            Ok(())
        }
    }
}
