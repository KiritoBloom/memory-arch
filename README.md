# Memory Arch (`memory-arch`)

Local-first hierarchical memory, write refinery, and circadian sleep-time compute engine for AI agents, written in Rust over SQLite + FTS5.

[![Version](https://img.shields.io/badge/version-0.6.0-0f172a?style=flat-square)](Cargo.toml)
[![Rust Crates](https://img.shields.io/badge/dependencies-9%20crates-10b981?style=flat-square)](Cargo.toml)
[![Tests](https://img.shields.io/badge/tests-470%20passing-38bdf8?style=flat-square)](tests/)
[![License](https://img.shields.io/badge/license-MIT-64748b?style=flat-square)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KiritoBloom/memory-arch/blob/main/notebooks/full_benchmarks_colab.ipynb)

Memory Arch separates **deterministic structure in Rust** (indexing, deduplication, secret redaction, bi-temporal contradiction superseding, Personalized PageRank, sleep homeostasis) from **optional LLM / semantic verification** (TypeSafe Jev or any OpenAI-compatible reflection endpoint). It compiles into a single static binary with **no required vector database, graph database, or external API key** (`$0` offline mode runs out of the box).

---

## Core Architecture

Memory Arch combines four subsystems in one crate (`memory_arch`, v0.6.0):

1. **10-Channel In-Memory Cortex (`src/cortex.rs`, `src/ppr.rs`, `src/ordinal.rs`, `src/temporal.rs`)**
   Fuses Okapi BM25 with light stemming, O(1) IDF entity matching, 1-hop and 2-hop Hebbian synapses, trigram fuzzy matching, quadgram morphology + anchored dates (`YYYY-MM-DD`), 64-bit POPCNT SimHash, ACT-R base-level activation, per-namespace tripartite Personalized PageRank (`ppr_by_ns` + `ns_seq_range`), optional dense vector cosine RRF (`--embed-url`), and an ordinal/chronological occurrence selector ("the second restaurant", "the last deployment error").
2. **6-Stage Write Refinery (`src/sanitize.rs`, `src/dedup.rs`, `src/coref.rs`, `src/contradiction.rs`, `src/chunker.rs`)**
   Runs before storage: idempotency key deduplication, byte-scanning secret/PII firewall (`redact` / `block` / `allow` over 15 secret families), auto-chunking of long documents into parent summaries + linked child chunks, non-destructive shadow coreference binding, reconsolidation-aware paraphrase reinforcement, and clause-level bi-temporal facet superseding (`"moved to Denver"` retires `"live in Seattle"` while preserving `"allergic to tree nuts"` in the same sentence).
3. **Counterfactual Sleep-Time Compute (`src/sleep.rs`, `src/dream_replay.rs`, `src/swr.rs`, `src/circadian.rs`)**
   Runs manually, on cron (`scripts/sleep_cron.py`), or via background idle watcher (`serve --sleep-auto`):
   - **Circadian Readiness**: defers cron triggers while the user is active and runs inside idle / quiet hours (`force=true` overrides).
   - **Sharp-Wave Ripple (SWR) Discovery**: scans across isolated vaults and shelves to detect silent calendar date collisions (`High` urgency prospective alerts), cross-domain recurring friction invariants, and rare-entity bridges across older encounters.
   - **Synaptic Homeostasis (SHY)**: downscales `>14d` stale synaptic edges (`*0.90`, prunes `<0.25`) and unaccessed `Passing` salience while keeping `Core` and `Standard` engrams intact.
   - **Counterfactual Dream Replay Gate**: regenerates replies on failed and golden waking exchanges under candidate rules, runs position-swapped (`fnv1a_hash & 1`) blind A/B evaluation, and blocks promotion if `dream_win_rate < 0.65` or any golden turn regresses.
   - **Bayesian `Beta(alpha, beta)` Policy Ledger + Morning Briefing**: promotes validated lessons (`Hypothesis -> Active -> CoreHabit`), retires contradicted ones (`Retired`), and caches a pre-computed `[MORNING BRIEFING]` for sub-millisecond wakeup recall.
   - **Atomic Rollback**: every sleep cycle stores pre-sleep trait snapshots, lesson states, and generated insight/card IDs for clean reversal via CLI, HTTP, or MCP.
4. **Living Persona, Prospective Alerts & Interfaces (`src/persona.rs`, `src/prospective.rs`, `src/server.rs`, `src/tools.rs`)**
   Five persona presets with trait drift strictly clamped to `baseline +/- 0.25 * plasticity` (`core_values`, `boundaries`, and `plasticity` are immutable during sleep), automatic extraction of safety/renewal/conditional prospective intentions, a loopback-first HTTP/1.1 daemon with Prometheus `/metrics` and `VACUUM INTO` backups, a 25-tool stdio MCP server, and Python / TypeScript SDKs.

```mermaid
flowchart LR
  IN["Turn / Document / Transcript"] --> REF["6-Stage Write Refinery (Sanitize, Chunk, Coref, Dedup, Contradict)"]
  REF --> STORE["SQLite WAL + FTS5 + Atomic Facets"]
  STORE --> IDX["10-Channel CortexIndex + Per-Tenant PPR"]
  IDX --> RECALL["Sub-ms Local Recall + Prospective Alerts"]
  STORE --> SLEEP["Circadian Sleep Engine (Idle / Quiet Gate)"]
  SLEEP --> SWR["SWR Conflict & Bridge Discovery + SHY Decay"]
  SLEEP --> DREAM["Dream Replay Gate (Position-Swapped Blind A/B + Golden Check)"]
  DREAM -->|"win >= 0.65 & 0 regressions"| PERSONA["Bayesian Policy Ledger + Morning Briefing + Rollback Snapshot"]
```

---

## Full-Scale Empirical Benchmarks (Reproducible Artifacts)

Every table and SVG chart below comes directly from checked-in JSON artifacts under [artifacts/](artifacts/), produced on a Colab Tesla T4 runtime from the unmodified vendor harnesses pinned in [MANIFEST.json](benchmarks/official_vendors/MANIFEST.json) (dataset SHAs verified against HuggingFace). You can re-run the complete suite via [notebooks/full_benchmarks_colab.ipynb](notebooks/full_benchmarks_colab.ipynb).

### 1. Official Retrieval Suites (Full Dataset Scale)

![Retrieval Benchmarks](docs/assets/retrieval-benchmarks.svg)

#### LongMemEval-S (500 / 500 Questions Total, 428 Evaluable)

Official `xiaowu0162/LongMemEval` session-granularity retrieval harness. Abstention items (`_abs`) and assistant-only items produce empty `correct_docs` in the official evaluator, so both the 500-question total and the 428-question evaluable subset are shown. Dense runs use `multi-qa-MiniLM-L6-cos-v1` on CUDA T4. Source: [official_longmemeval_results.json](artifacts/official_longmemeval_results.json).

| Subset | System | Recall_Any@1 | Recall_Any@5 | Recall_Any@10 | NDCG@10 | Query P95 |
|---|---|---:|---:|---:|---:|---:|
| **All 500** | `flat-bm25` | 0.6040 | 0.7600 | 0.7920 | 0.6813 | 10.93 ms |
| **All 500** | `flat-dense` | 0.6680 | 0.7960 | 0.8320 | 0.7283 | 396.67 ms |
| **All 500** | `memory-arch-v4` | 0.7480 | 0.8260 | 0.8320 | 0.7830 | 10.08 ms |
| **All 500** | `memory-arch-v5-pure` ($0) | 0.7500 | **0.8280** | 0.8320 | 0.7831 | 12.33 ms |
| **All 500** | **`memory-arch-v5-hybrid`** | **0.7580** | 0.8240 | **0.8400** | **0.7933** | 23.03 ms |
| **Evaluable 428** | `flat-bm25` | 0.7056 | 0.8879 | 0.9252 | 0.7959 | 10.53 ms |
| **Evaluable 428** | `flat-dense` | 0.7804 | 0.9299 | 0.9720 | 0.8508 | 395.50 ms |
| **Evaluable 428** | `memory-arch-v4` | 0.8738 | 0.9650 | 0.9720 | 0.9147 | **9.89 ms** |
| **Evaluable 428** | `memory-arch-v5-pure` ($0) | 0.8762 | **0.9673** | 0.9720 | 0.9148 | 12.20 ms |
| **Evaluable 428** | **`memory-arch-v5-hybrid`** | **0.8855** | 0.9626 | **0.9813** | **0.9267** | 22.82 ms |

#### LoCoMo-10 (1,540 / 1,540 Answerable QAs, Categories 1-4)

Identical `[date] speaker: text` ingestion across all five local systems (446 Category 5 adversarial questions excluded cleanly). Source: [locomo10_results.json](artifacts/locomo10_results.json).

| System | QAs | Recall@5 | Recall@10 | MRR@10 | Substring Ans@5 | Query P50 | Query P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `openclaw_flat_keyword` | 1540 | 0.5545 | 0.6364 | 0.4301 | 0.2149 | 3.02 ms | 5.77 ms |
| `dense_vector_rag` | 1540 | 0.4182 | 0.5091 | 0.2829 | 0.1532 | 6.41 ms | 9.84 ms |
| `dense_cross_encoder_rerank` | 1540 | 0.5591 | 0.5929 | 0.4796 | 0.2110 | 29.23 ms | 39.78 ms |
| `memory_arch_v5_pure_rust` ($0) | 1540 | 0.6519 | 0.7266 | **0.5153** | 0.2370 | **3.04 ms** | **6.67 ms** |
| **`memory_arch_v5_hybrid_dense`** | 1540 | **0.6604** | **0.7370** | 0.5140 | **0.2396** | 10.79 ms | 16.60 ms |

#### OpenAI MRCR Needle Retrieval (1,200 / 1,200 Rows Across 2/4/8-Needle Shards)

Important methodological note: this benchmark evaluates **needle turn-pair retrieval** (`openai/mrcr`, 513,209 total indexed chunks), not end-to-end LLM answer synthesis. Memory Arch hits `1.0000` here because MRCR queries ask for ordinal occurrences (*"2nd poem"*, *"4th email"*) which map directly to Channel 10 (`src/ordinal.rs`) chronological selection over turn-pair chunks. Raw `flat-bm25` scores `0.0000` R@1 because chunk `0` is the ~15K-char few-shot preamble; both raw and preamble-excluded BM25 views are reported below. Source: [official_openai_mrcr_results.json](artifacts/official_openai_mrcr_results.json).

| System | R@1 (raw) | R@5 (raw) | R@1 (excl. preamble) | R@5 (excl. preamble) | MRCR Best-of-5 Sim | Top-1 Token Ratio | Query P50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat-bm25` | 0.0000 | 0.2425 | 0.1000 | 0.2808 | 0.2782 | 0.0379 (2,134 / 164,242 tok) | 45.96 ms |
| **`memory-arch` (Pure Rust)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.9291** | **0.0070** (384 / 164,242 tok) | **17.61 ms** |

---

### 2. Hippocampal Write Refinery (255 Cases, $0 Offline)

![Ingress Write Refinery](docs/assets/ingress-refinery.svg)

Measured across two isolated loopback daemons (`Refinery` vs policy-off `Raw Append Baseline`). Source: [ingress_v5_1_results.json](artifacts/ingress_v5_1_results.json).

| Pillar (Cases) | Measured Outcome (`Refinery` vs `Raw Baseline`) |
|---|---|
| 1. Idempotency & Dedup (32) | Paraphrase suppression **`1.000`** vs `0.000`; false collapses **`0.000`**; 6/6 tier promotions |
| 2. Surgical Contradiction (35) | Stale fact leak **`0.000`** vs `1.000`; surviving clauses retained **`1.000`** |
| 3. Shadow Coreference (60) | Recall@1 **`0.960`** vs `0.760` (`+0.200`); coref binding **`1.000`**; verbatim text **`1.000`** |
| 4. Secret & PII Firewall (45) | 15 secret families detected (`1.000`); **`0`** leaks on disk (`redact`/`block`) vs **`30`** raw |
| 5. Long-Doc Chunking (10) | Both `1.000` R@1; refinery shrinks top-5 context **`2,187` vs `20,685` chars** (`9.5x` smaller) |
| 6. Noise, WM & HTTP (73) | Phatic F1 **`1.000`** (30/30 gated, 0/30 false positives); HTTP P50 `1.41 ms` (`428.5 rps`) |

---

### 3. Sleep-Time Compute v0.6 (Live LLM + Live Jev, 7 Pillars)

![Sleep-Time Compute Evolution](docs/assets/sleep-evolution.svg)

Executed live against `deepseek-v4.1-flash-1017` + TypeSafe Jev (`max_usd = $0.08`, total benchmark spend **$0.0153**). Source: [sleep_v6_results.json](artifacts/sleep_v6_results.json).

| Pillar | Measured Result |
|---|---|
| 1. Closed-Loop Held-Out Eval (12 unseen prompts) | Objective adherence **`0.7059 -> 0.8824`** (`+0.1765`); mean length **`1,329 -> 896` chars**; position-swapped blind A/B judge **`9 wins / 2 losses / 1 tie`** (`81.8%` non-tie, `79.2%` effective) |
| 2. Counterfactual Dream Replay Gate | `2` replay trials (`1` failed, `1` golden); `dream_win_rate = 1.000`; **`0`** golden regressions; gate promoted |
| 3. SWR Schedule Conflicts & Morning Briefing | `14` labeled scenarios (`8` conflicts, `6` decoys): **`1.000` precision / recall / F1**; morning briefing HTTP P50 **`0.443 ms`** |
| 4. Bayesian Policy Ledger (7 simulated nights) | Validated rule posterior `0.714 -> 0.895` (promoted to **`CoreHabit`** day 3); contradicted rule decayed & **`Retired`** (dropped from `living_persona`) |
| 5. Synaptic Homeostasis (SHY) | Core recall `5 -> 5` (**`0`** drop); `122` `>14d` edges downscaled (`x0.90`); `2` stale `Passing` engrams decayed; caveat: `0` edges pruned in a single night because weights start `>= 1.0` |
| 6. Injection Quarantine & Rollback | **`10 / 10`** prompt injections quarantined; **`0.0%`** boundary/core drift; `0` secret leaks on disk; rollback fidelity **`1.000`** |
| 7. Circadian Gate & Economics | **`10 / 10`** readiness scenarios matched; offline sleep **`4.1 ms`**; live sleep `11.93 s` at **`$0.001687`** (`~$0.0506/month` projected for 30 nights) |

---

### 4. Transparent Latency & Throughput Profile

Performance depends strongly on workload size, transport path, and external API calls. Here are the measured numbers from each regime rather than a single headline figure:

| Path | Workload / Transport | Measured Latency | Source |
|---|---|---:|---|
| In-process offline recall (P50 / P95) | 10,000 indexed turns, zero HTTP/LLM | **0.444 ms / 2.431 ms** | [micro_bench_10k.json](artifacts/micro_bench_10k.json) |
| In-process offline ingest | 10,000 turns batched locally | **0.658 ms / turn** | [micro_bench_10k.json](artifacts/micro_bench_10k.json) |
| Loopback HTTP ingest (short turn) | 200 turns over TCP (`POST /v1/ingest`) | **1.411 ms** P50 (`428.5 rps`) | [ingress_v5_1_results.json](artifacts/ingress_v5_1_results.json) |
| Loopback HTTP ingest (multi-KB chunks) | 513,209 MRCR chunks (`POST /v1/ingest_batch`) | **7.941 ms / chunk** | [official_openai_mrcr_results.json](artifacts/official_openai_mrcr_results.json) |
| LongMemEval session recall (P50 / P95) | Pure Rust / CUDA Hybrid over 23.8k sessions | **7.3 / 12.3 ms** pure, **15.0 / 23.0 ms** hybrid | [official_longmemeval_results.json](artifacts/official_longmemeval_results.json) |
| Morning briefing HTTP fetch | `GET /v1/sleep/briefing` (20 samples) | **0.443 ms** P50 | [sleep_v6_results.json](artifacts/sleep_v6_results.json) |
| Sleep cycle (offline vs live LLM+Jev) | Full NREM+SWR+SHY vs REM+Dream+Verifier | **4.1 ms** offline / **11.93 s** live | [sleep_v6_results.json](artifacts/sleep_v6_results.json) |

---

## Quick Start (30 Seconds)

### Build & Run Locally (`$0`, Offline)

```bash
cargo build --release
./target/release/memory-arch --offline ingest "Prefer Rust over Python for systems tooling; no emojis."
./target/release/memory-arch --offline recall "what language does the user prefer?"
./target/release/memory-arch --offline sleep run --force
```

### Enable Optional Live Jev & Sleep Reflection LLM

Copy [.env.example](.env.example) to `.env` (or parent `../.env` so it stays outside git) and fill only the keys you use:

```bash
cp .env.example .env
# Edit TYPESAFE_API_KEY, MEMORY_ARCH_LLM_API_KEY, MEMORY_ARCH_LLM_BASE_URL, MEMORY_ARCH_LLM_MODEL
```

### Always-On Circadian Sleep & HTTP Server

The built-in daemon is **loopback-first** (`127.0.0.1`). If you expose it over a network interface with `--api-key`, terminate TLS in front of it with a reverse proxy (Caddy or Nginx):

```bash
# Built-in circadian auto-sleep watcher (checks active namespaces for user idle + quiet hours)
./target/release/memory-arch serve --host 127.0.0.1 --port 8787 --sleep-auto --sleep-idle-minutes 45

# Or schedule externally via crontab / Windows Task Scheduler
python scripts/sleep_cron.py --print-crontab
python scripts/sleep_cron.py --mode http --url http://127.0.0.1:8787
```

### Connect as an MCP Server (25 Tools)

Add to Claude Desktop, Cursor, Windsurf, or OpenClaw MCP config:

```json
{
  "mcpServers": {
    "memory-arch": {
      "command": "/path/to/memory-arch",
      "args": ["--db", "/path/to/memory-arch.sqlite", "mcp-serve"]
    }
  }
}
```

Available MCP tools cover memory ingress/recall (`memory_ingest`, `memory_ingest_document`, `memory_ingest_conversation`, `memory_recall`, `memory_immediate`, `memory_self`, `memory_catalog`, `memory_forget`, `memory_timeline`, `memory_lineage`, `memory_stats`, `memory_consolidate`, `memory_entities`), persona/proactive state (`memory_persona_get`, `memory_persona_set`, `memory_proactive`, `memory_add_intention`), and sleep-time compute (`memory_sleep_run`, `memory_sleep_history`, `memory_sleep_lessons`, `memory_sleep_rollback`, `memory_sleep_schedule_get`, `memory_sleep_schedule_set`, `memory_sleep_briefing`, `memory_sleep_insights`).

### Python & TypeScript SDKs

```python
from sdk.python.memory_arch_client import MemoryArchClient

client = MemoryArchClient("http://127.0.0.1:8787", namespace="agent")
client.ingest("Prefer concise answers without emojis.", role="user")
report = client.sleep_run(force=True)
briefing = client.sleep_briefing()
```

TypeScript/Node client with full sleep types lives in [sdk/typescript/memory-arch.ts](sdk/typescript/memory-arch.ts).

---

## Reproducibility & Test Matrix

All 470 offline tests pass serially in both debug and release builds:

```bash
cargo test -- --test-threads=1
# Optional live test (requires TYPESAFE_API_KEY + MEMORY_ARCH_LLM_* in .env / ../.env):
cargo test --test integration live_sleep_llm_e2e -- --ignored --nocapture

# Re-run the 7-pillar Sleep v0.6 benchmark & regenerate README charts from artifacts:
python benchmarks/sleep_cycle_bench.py --out-json artifacts/sleep_v6_results.json
python scripts/generate_readme_charts.py
```

Detailed subsystem specs and unmodified vendor benchmark tables live in:
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- [docs/OFFICIAL_BENCHMARKS.md](docs/OFFICIAL_BENCHMARKS.md)
- [benchmarks/official_vendors/MANIFEST.json](benchmarks/official_vendors/MANIFEST.json)

---

## Project Status & Honest Limitations

- **Pre-1.0 research/engineering codebase (`0.6.0`)**: interfaces and SQLite schemas are forward-migrated automatically on open, though major refactors may still occur before `1.0`.
- **No built-in TLS**: the HTTP server speaks plain HTTP/1.1 with optional Bearer token auth (`MEMORY_ARCH_API_KEY`), per-IP rate limiting, and body size caps. Run it bound to `127.0.0.1` or behind a TLS-terminating reverse proxy (Caddy, Nginx, Tailscale). The CLI emits a warning if `--api-key` is bound to a non-loopback address.
- **Single-node SQLite**: designed for single-agent / multi-namespace local-first workloads rather than distributed multi-writer clusters.
- **SHY edge pruning across nights**: in a single sleep cycle, `>14d` unreinforced edges decay by `0.90x`; edges initialized at `1.0` drop below the `0.25` prune threshold after multiple inactive cycles rather than one night.
- **Vendor dataset storage**: large HuggingFace datasets (~850 MB total across MRCR parquets and LongMemEval) are excluded from git and verified by SHA-256 on download via [notebooks/full_benchmarks_colab.ipynb](notebooks/full_benchmarks_colab.ipynb) and [MANIFEST.json](benchmarks/official_vendors/MANIFEST.json).

## License

MIT - see [LICENSE](LICENSE).
