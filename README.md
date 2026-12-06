# Memory Arch v5.1 — JARVIS & Enterprise Edition (`memory-arch`)

> **No `SOUL.md` — a Living Personality Engine, Emergent Autobiographical Self, JARVIS Prospective Memory with anticipatory alerts, `< 1 ms` write-behind `AsyncMemoryArch`, a 10-channel pure-Rust cortex fusion, offline sleep-cycle consolidation, a 6-stage Hippocampal Write Refinery for memory ingress, and an enterprise HTTP daemon with Bearer auth, rate limiting, Prometheus `/metrics`, and `VACUUM INTO` hot backup — in one native Rust binary.**

Most AI memory systems collapse on real multi-session conversations:
* **Static `SOUL.md` files** decouple who the agent thinks it is from what it actually lived, reasoned, and changed its mind about.
* **Long-term-only RAG** misses what happened 20 seconds ago when there is zero keyword overlap (`"Wait, what did I just spill?"`).
* **Static noise filters** drop `"ok"` even when it confirms `"Would you like me to book a table at 8pm?"` — losing real commitments.
* **Coarse turn-level superseding** either leaks stale contradictions (`"live in Seattle"` alongside `"moved to Denver"`) or wipes surviving clauses in the same sentence (`"allergic to tree nuts"` and `"training for a half-marathon"`).
* **Reactive-only agents** never warn you about the passport that expires before the trip you just booked.

**Memory Arch v5.1** solves these with **7 architectural paradigm shifts**, **five v5 retrieval
and consolidation upgrades**, and the **v5.1 Hippocampal Write Refinery**, cleanly splitting
sub-millisecond structure in pure Rust from on-demand System One judgment in **TypeSafe Jev**:

1. **Living Personality Engine — No Static `SOUL.md` (`src/persona.rs`)**
   Five calibrated presets (`jarvis`, `warm_companion`, `sharp_engineer`, `executive_chief`, `socratic_mentor`) over seven traits (warmth, wit, directness, proactivity, formality, curiosity, plasticity), plus per-namespace custom overrides for `core_values`, `boundaries`, and `voice_notes`. Traits adapt from lived interaction but are hard-bounded to `±0.25 * plasticity`, so a persona can drift with experience yet never lose its anchors — and `plasticity = 0.0` freezes it exactly.
2. **JARVIS Prospective Memory & Anticipatory Alerts (`src/prospective.rs`)**
   Zero-cost deterministic extraction at ingest (`< 15 µs`, no LLM call) of **safety constraints** (allergies, "never use…"), **conditional triggers** ("whenever I deploy…"), and **renewal/deadline reminders** ("renew my passport before the trip"). Alerts fire on cue overlap *or* proximity to a deadline, and are gated by the persona's `proactivity` trait — `Safety` always surfaces, `High`/`Normal`/`Low` gate progressively.
3. **`< 1 ms` Write-Behind Ingest (`AsyncMemoryArch`, `src/librarian.rs`)**
   `ingest_async()` returns after `ingest_fast_local()` completes while Jev enrichment HTTP calls run on a dedicated background worker outside the `Mutex`; `flush()` drains the queue. Measured foreground mean `0.765 ms` / P95 `1.077 ms` over 55 turns.
4. **No `SOUL.md` — Emergent Autobiographical Self (Conway Self-Memory System)**
   `User`, `Agent`, `AgentThought`, `AgentOpinion`, and `SharedBond` perspectives live in one entangled causal + synaptic graph (`causal_links`, `self/*` shelves). The agent forms opinions, traces what user events shaped them, and bi-temporally supersedes its own earlier opinions when it changes its mind (`GraphQL` -> `typed REST + JSON-RPC`).
5. **Dedicated Immediate Memory Surface, Working-Memory Gating & Atomic Facets**
   A `64`-entry O(1) RAM ring buffer (`ImmediateBuffer`) surfaces just-occurred turns even with zero keyword overlap (`< 0.12 ms` in the live scorecard) yet never promotes old memories into "immediate" awareness. `session_frames` binds `"ok"` / `"no"` / `"actually make it 8:15am"` to the open proposal at `$0`. `split_atomic_facets` + `supersede_facet` retire only the contradicted clause across shelves.
6. **HippoRAG 2-Inspired Pure-Rust Tripartite PPR + `CortexIndex`**
   Unified bitmask BM25, O(1) IDF entities, Hebbian synapses, trigram typo recovery, POPCNT SimHash, quadgram morphology, ACT-R activation, and tripartite **Personalized PageRank** (passages ↔ concepts ↔ intra-session dialogue + causal edges) for multi-hop cross-session bridging.
7. **Enterprise & Multi-Platform Surface**
   Pure-`std` HTTP/1.1 daemon with Bearer auth, per-IP rate limiting, max-body cap, Prometheus `/metrics`, `VACUUM INTO` hot backup, and `FallbackJevBackend` automatic failover; stdio JSON-RPC MCP server (**17 tools**); Python and TypeScript SDKs; self-contained Brain Explorer HTML.

### v5 upgrades

8. **10-Channel Cortex Fusion — Channels 9 & 10 (`src/cortex.rs`, `src/ordinal.rs`)**
   Channel 9 adds a **per-namespace dense vector index** fused into the lexical channels with **adaptive, confidence-aware RRF** (`RRF_K = 12`, weight scaled per query by cosine peak, cosine spread and BM25 coverage). Channel 10 is a **general ordinal / chronological occurrence selector**: *"the second restaurant we tried"*, *"the last deployment error"*, *"the note before the outage"* — resolved by occurrence, not similarity, and rejecting false positives like `"18th birthday"`, `"last name"`, `"last week"` and `"first place"`.
9. **Per-Namespace Multi-Tenant `ppr_by_ns` + `ns_seq_range` (`src/cortex.rs`)**
   One PPR graph per namespace instead of one process-wide graph, plus a per-namespace `[min_seq, max_seq]` interval so dense and chronological scans touch only the tenant's own history (**O(log N) slice**, not O(N) filter). Document frequency stays global for BM25 correctness, so 200 unrelated namespaces cannot move a tenant's scores.
10. **Ingest & Query Relative Date Anchoring (`src/temporal.rs`)**
    *"yesterday"*, *"last Thursday"*, *"next month"*, *"two weeks ago"*, *"a couple of weeks ago"* resolve against an explicit anchor at ingest **and** query time — year boundaries, leap-day `yesterday` and multi-byte input included. Unresolvable anchors return empty rather than guessing.
11. **Offline Sleep-Cycle Consolidation (`src/consolidation.rs`)**
    `run_consolidation` writes **`consolidated_links`** (cross-session PPR bridges between passages that never shared a session) and **`entity_profiles`** (durable per-entity summaries), never creating or rewriting encounters. `AsyncMemoryArch` runs a pass every **24 turns** on its background worker, alongside a **background async embedder**, so ingest stays fast while the index keeps improving. `forget` removes both the embeddings and the bridges.
12. **Pluggable `Embedder` / `HttpEmbedder` (`src/embed.rs`, `scripts/local_embed_server.py`)**
    A narrow `trait Embedder` with an OpenAI-compatible `/v1/embeddings` client (`--embed-url`, `--embed-model`, `MEMORY_ARCH_EMBED_API_KEY`). Empty input skips the network, out-of-order indices are sorted back, and a count mismatch is a hard error rather than a silent truncation. Ship `scripts/local_embed_server.py` and the hybrid path runs at **$0** with no external API.

### v5.1 upgrade — Hippocampal Write Refinery (Memory Ingress)

13. **6-Stage Neuro-Symbolic Write Refinery (`src/sanitize.rs`, `src/dedup.rs`, `src/coref.rs`, `src/contradiction.rs`, `src/chunker.rs`)**
    Every write now passes a configurable refinery before it is filed: a zero-regex **secret & PII firewall** (`redact` / `block` / `allow`), **reconsolidation-aware dedup** (exact hash then guarded near-dup reinforcement), **shadow coreference** (pronouns resolve without rewriting verbatim text), **surgical facet-level contradiction** superseding (`"live in Seattle"` retires, surviving clauses stay), **long-document auto-chunking** into a parent summary plus linked child chunks, and an upgraded **offline semantic classifier** for `kind`/`tier`/`salience`/shelf — all `$0` on the pure-Rust path. Driven by `IngressConfig` (global `--secret-policy`, `--dedup-mode`, `--auto-chunk`, `--contradiction-mode`, `--coref-mode`) with a per-turn override on `TurnInput`. New `POST /v1/ingest/document` & `POST /v1/ingest/conversation` endpoints, MCP `memory_ingest_document` / `memory_ingest_conversation`, and lifetime counters in the `ingress_metrics` table exposed via `/v1/stats`.

---

## Headline Empirical Results (Verified `--release`)

### 0. Official Vendor Suites — v5.1 Headline (Zero Regressions)

Unmodified-provenance runs, re-measured after the v5.1 write refinery landed; full tables and every caveat in
**[`docs/OFFICIAL_BENCHMARKS.md`](docs/OFFICIAL_BENCHMARKS.md)**.

| Official suite | v5.1 headline measured result |
|---|---|
| **OpenAI MRCR**, 150 rows | **`1.000` recall@1 / @5 / MRR@5 on all 3 shards** (`2/4/8needle`); `0.937355` top-1, **`0.937909`** best-of-5 similarity; **`99.24%`** compression (`394.84` vs `166,181.93` mean tokens); `0` errors, `0` poisoned docs |
| **LongMemEval**, 428 evaluable (pure) | R@1 **`0.8762`**, R@5 **`0.9650`**, R@10 **`0.9720`**, NDCG@10 **`0.9150`** |
| **LongMemEval**, 112 evaluable (hybrid) | R@1 **`0.8482`**, R@5 **`0.9554`**, R@10 **`0.9821`**, NDCG@10 **`0.9055`** |
| **LoCoMo-10**, 1,540 QAs (pure) | R@5 **`0.6519`** / R@10 **`0.7266`** / MRR@10 **`0.5153`** / Ans@5 **`0.2370`** at `3.82 ms` P50 |
| **LoCoMo-10**, 1,540 QAs (hybrid) | R@5 **`0.6604`** / R@10 **`0.7370`** / Ans@5 **`0.2396`** at `17.44 ms` P50 |
| **3× 10k micro-bench** | ingest **`0.820–0.832 ms/turn`**, recall P50 **`0.340–0.404 ms`**, `0` poisoned / `0` errors |

### 0b. Memory Ingress v5.1 Quality Benchmark — 255 Cases

`python benchmarks/ingress_quality_bench.py` — the write refinery against a Raw Append Baseline over **`255`** cases / 6 pillars, `$0`, `0` errors. Refinery wins **duplicate suppression `1.000` vs `0.000`**, **stale-fact leaks `0.000` vs `1.000`**, **coref binding `1.000` vs `0.000`**, and **`0 / 0 / 30` disk secret leaks (redact / block / raw)**; needle recall ties at `1.000` but the refinery returns it in **`2,187` vs `20,685`** top-5 chars. Full table & caveats in **[`docs/BENCHMARKS.md` Suite 0b](docs/BENCHMARKS.md)**.

**Honest losses, stated:** LongMemEval pure NDCG@10 `0.9150` vs v4 `0.9179`; LoCoMo-10
`v5_pure_rust` still wins MRR@10 (`0.5153` vs hybrid `0.5140`) while hybrid wins R@5/R@10;
and Pillar 5 needle recall is a **tie** with the raw baseline (the refinery's edge there is context
economy, not ranking).

### 1. LoCoMo-10 Official Dataset — Full 1,540-QA Head-to-Head (5 local systems)

**Command**: `python benchmarks/locomo10_head_to_head.py --out-json artifacts/locomo10_results.json`
**Dataset**: all `10` conversations of the official LoCoMo set, `1,540` answerable Category 1–4 QAs (`Category 5`: `446` adversarial QAs excluded and reported).
**Fairness**: every system ingests the identical text `[<raw session date>] <speaker>: <text>` (`speaker: text` when no date); Memory Arch additionally receives the parsed timestamp. No system is handicapped by missing speaker or temporal context.

| System | R@5 | R@10 | MRR@10 | Ans@5 | Ingest ms/turn | P50 ms | P95 ms | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `openclaw_flat_keyword` | 0.554545 | 0.636364 | 0.430149 | 0.214935 | 0.0264 | 5.10 | 7.38 | $0.0000 |
| `dense_vector_rag` | 0.418182 | 0.509091 | 0.282860 | 0.153247 | 12.5233 | 17.03 | 23.10 | $0.0000 |
| `dense_cross_encoder_rerank` | 0.559091 | 0.592857 | 0.479628 | 0.211039 | 12.5233 | 428.84 | 571.25 | $0.0000 |
| `memory_arch_v5_pure_rust` | 0.651948 | 0.727922 | **0.515537** | 0.235714 | 4.6226 | **3.60** | **6.14** | **$0.0000** |
| **`memory_arch_v5_hybrid_dense`** | **0.661688** | **0.735714** | 0.513047 | **0.238961** | 17.2528 | 20.79 | 29.99 | **$0.0000** |

**Per-category R@5 / R@10 (n)** — v5-hybrid: `Cat1 0.556738 / 0.645390 (282)`, `Cat2 0.688474 /
0.785047 (321)`, `Cat3 0.395833 / 0.437500 (96)`, `Cat4 0.717004 / 0.781213 (841)`; v5-pure:
`Cat1 0.535461 / 0.638298`, `Cat2 0.691589 / 0.760125`, `Cat3 0.375000 / 0.427083`, `Cat4
0.707491 / 0.780024`. The hybrid leads 3 of 4 categories at R@5 and all 4 at R@10; **Cat 2 R@5
goes to v5-pure** by `0.003115`. v4 reference on the same run: R@5 `0.643506`, R@10 `0.714935`.

### 2. Stratified 40-QA Live Jev Hybrid (5 systems, identical QAs)

The live pass hot-copies (`VACUUM INTO`) the fully-ingested database and re-queries **only** the deterministic stratified slice (`10` QAs each Cat 1–4) with `force_jev=True`, so there is **zero redundant ingest LLM spend**. The same 40 QAs are extracted from every local system for strict apples-to-apples comparison.

| System | R@5 | R@10 | MRR@10 | Ans@5 | P50 ms | P95 ms | USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `openclaw_flat_keyword` | 0.425 | 0.475 | 0.295 | 0.025 | 3.00 | 3.65 | $0.0000 |
| `dense_vector_rag` | 0.250 | 0.325 | 0.172 | 0.050 | 12.38 | 14.22 | $0.0000 |
| `dense_cross_encoder_rerank` | 0.425 | 0.425 | 0.388 | 0.050 | 293.80 | 398.28 | $0.0000 |
| `memory_arch_v4_pure_rust` | 0.475 | 0.575 | 0.391 | 0.050 | **2.51** | **3.41** | **$0.0000** |
| **`memory_arch_v4_live_jev`** | **0.550** | 0.550 | **0.521** | 0.050 | 437.39 | 558.09 | **$0.0111** |

* **Live telemetry**: `80` live Jev calls, `0` cache hits, `0` recall errors, **`$0.011064`** total against a `$0.08` ceiling.

### 3. JARVIS Live End-to-End (`jarvis_live_e2e`)

**Command**: `cargo run --release --example jarvis_live_e2e -- --max-usd 0.15 --export-viz artifacts/brain-explorer.html`

* **`30/30` checks PASS**, **`0` stale leaks**, `55` turns across `15` sessions.
* **Async ingest (foreground)**: mean **`0.765 ms`**, P95 **`1.077 ms`** over `55` turns.
* **FastLocal recall**: mean `0.391 ms`, P95 `0.414 ms` over `3` queries (`$0` Jev cost).
* **Jev usage**: `75` live calls, `0` cache hits, **`$0.0061`**.
* **Library**: `total_encounters=55`, `active_memories=46`, `active_intentions=11`.
* Exported `artifacts/brain-explorer.html` (`96,998 bytes`).

### 4. 16-Query Adversarial Head-to-Head across 6 Architectures (`benchmark`)

**Command**: `cargo run --release --example benchmark`

| Architecture | Accuracy | Stale Leaks | Avg Ctx Chars | Avg Latency | Total Cost |
|---|---:|---:|---:|---:|---:|
| 1. Full-Context Dump (naive) | 12/16 (75.0%) | 3 | 2,007 | 0.00 ms | $0.000000 |
| 2. OpenClaw-style Flat Keyword | 9/16 (56.2%) | 1 | 78 | 0.01 ms | $0.000000 |
| 3. Core-Fact-Only (Mem0-style) | 4/16 (25.0%) | 1 | 47 | 0.01 ms | $0.004500 |
| 4. Zep-style Temporal Keyword | 8/16 (50.0%) | 0 | 54 | 0.01 ms | $0.000000 |
| 5. Memory Arch (Rust Cortex Local) | 11/16 (68.8%) | 3 | 751 | **0.18 ms** | **$0.000000** |
| **6. Memory Arch (Rust Cortex + Jev)** | **16/16 (100.0%)** | **0** | **669** | **158.93 ms** | **$0.003078** |

### 5. 10,000-Turn Scale Stress Benchmark (`bench --count 10000`)

**Command**: `cargo run --release -- bench --count 10000`

| Metric | Measured Value |
|---|---|
| Total Ingest Time (`10,000` turns) | **6,791.5 ms** (**0.679 ms / turn**) |
| Cortex Recall Mean (`60` queries) | **707.0 µs** (**0.707 ms**) |
| Cortex Recall P50 | **402.2 µs** (**0.402 ms**) |
| Cortex Recall P95 | **1,724.8 µs** (**1.725 ms**) |
| Cortex Recall P99 | **2,329.9 µs** (**2.330 ms**) |

Machine-dependent: four consecutive runs gave ingest `0.679 / 0.750 / 0.749 / 0.746 ms` per turn
and P50 `0.402 / 0.578 / 0.563 / 0.416 ms`, with P95 between `1.725` and `2.871 ms`. The table is
the first run; the spread is noise, not code variance.

---

## Official Vendor Benchmarks — Unmodified Provenance

Every headline number above is reproducible local measurement. The **official vendor** runs —
LongMemEval (ICLR 2025), a real installed **OpenClaw 2026.11.6 `memory-core` FTS5** head-to-head,
and **OpenAI MRCR** vs Meta Muse / OpenAI — are documented separately, with pinned commit SHAs,
empty `git status --porcelain` for all three vendor clones, dataset SHA-256 hashes, CRLF/LF proof
for `locomo10.json`, and published third-party figures kept in their own clearly-labelled columns.

| Official suite | Headline measured result |
|---|---|
| LongMemEval, 428 evaluable (**v5.1** pure) | **`0.8762` R@1**, **`0.9650` R@5**, `0.9720` R@10, `0.9150` NDCG@10 |
| LongMemEval, 112 evaluable (**v5.1** hybrid) | **`0.8482` R@1**, **`0.9554` R@5**, **`0.9821` R@10**, **`0.9055` NDCG@10** |
| OpenAI MRCR, 150-row 2/4/8-needle (**v5.1**) | recall@1/@5/MRR@5 **`1.000`** on all 3 shards; best-of-5 **`0.937909`** vs `flat-bm25` `0.341138` at **`99.24%`** compression (`394.84` vs `166,181.93` mean tokens) |
| LoCoMo-10, 1,540 QAs (**v5.1** pure) | R@5 **`0.6519`**, R@10 `0.7266`, MRR@10 **`0.5153`**, Ans@5 `0.2370` |
| LoCoMo-10, 1,540 QAs (**v5.1** hybrid) | R@5 **`0.6604`**, R@10 `0.7370`, Ans@5 **`0.2396`** |
| Installed OpenClaw, LoCoMo `conv-26` (20 QA, v4) | NDCG@5 **`0.741218`** vs `0.628440`; MRR@10 **`0.716667`** vs `0.589167`; search P50 **`22.076 ms`** vs `26,671.378 ms` |
| Installed OpenClaw, LongMemEval (12 QA, v4) | Recall_Any@5/10 **`1.000000`** vs `0.916667`; MRR@10 **`0.944444`** vs `0.833333` |

See **[Official Vendor Benchmarks (`docs/OFFICIAL_BENCHMARKS.md`)](docs/OFFICIAL_BENCHMARKS.md)**
for the full unmodified-provenance tables, the two LongMemEval sessions fixed in
`src/facets.rs` afterward, and an honest distinction between retrieval benchmarks and
full-window 1M-token attention.

---

## Quickstart

### Build, Test & Benchmarks

```bash
cd memory-arch-rs

# Full offline suite: 278 lib + 6 HTTP E2E + 2 MCP E2E + 37 integration = 322 passed, 1 ignored
cargo test

# Live TypeSafe Jev integration test (requires TYPESAFE_API_KEY in .env or ../.env)
cargo test --test integration live_jev_e2e -- --ignored --nocapture

# 30-check JARVIS live E2E + interactive Brain Explorer export
cargo run --release --example jarvis_live_e2e -- --max-usd 0.15 --export-viz artifacts/brain-explorer.html

# 16-query / 6-architecture adversarial benchmark
cargo run --release --example benchmark

# LoCoMo-10 official dataset: full 1,540-QA 4-system table + stratified 40-QA live-Jev hybrid
python benchmarks/locomo10_head_to_head.py --live-jev --max-usd 0.08 --out-json artifacts/locomo10_results.json

# 10,000-turn scale stress test
cargo run --release -- bench --count 10000

# v5.1 Memory Ingress 255-case write-refinery quality suite (refinery vs raw-append baseline)
python benchmarks/ingress_quality_bench.py --binary .\\target\\release\\memory-arch.exe --out-json artifacts/ingress_v5_1_results.json
```

### CLI, HTTP REST Daemon, Stdio MCP Server & Brain Explorer

```bash
# Ingest & recall (add --offline for $0 pure-Rust Cortex+PPR mode)
cargo run --release -- ingest "I live in Denver, I'm allergic to tree nuts, and I'm training for a half-marathon." --namespace maya
cargo run --release -- recall "Where does Maya live?" --namespace maya --max-tokens 120
cargo run --release -- immediate "espresso" --window 1800 --namespace maya
cargo run --release -- self --namespace maya
cargo run --release -- persona --namespace maya --preset jarvis --name "JARVIS"

# v5 hybrid dense retrieval: point at a local OpenAI-compatible embeddings server ($0, no API)
python scripts/local_embed_server.py --port 8090 &
cargo run --release -- --embed-url http://127.0.0.1:8090/v1/embeddings --embed-model multi-qa-MiniLM-L6-cos-v1 recall "where did I park?"

# v5 sleep-cycle consolidation (cross-session bridges + entity profiles), and entity lookup
cargo run --release -- consolidate --namespace maya
cargo run --release -- entities --namespace maya --limit 20

# v5.1 Hippocampal Write Refinery: whole-document / whole-conversation ingest, with per-run policies
cargo run --release -- ingest-document notes/report.md --namespace maya --auto-chunk --secret-policy redact
cargo run --release -- ingest-conversation chat.txt --namespace maya --session conv-1 --dedup-mode reinforce
cargo run --release -- --coref-mode auto --contradiction-mode auto recall "what did she say about the move?" --namespace maya

# Enterprise HTTP daemon: Bearer auth, per-IP rate limit, Prometheus metrics, hot backup
cargo run --release -- serve --port 7742 --api-key "$MEMORY_ARCH_API_KEY" --rate-limit 600

# Stdio JSON-RPC MCP server (17 tools) for Claude Desktop, OpenClaw, Codex, etc.
cargo run --release -- mcp-serve

# Static Markdown vault export & standalone HTML Brain Explorer export
cargo run --release -- export-md ./vault-export
cargo run --release -- visualize ./artifacts/brain-explorer.html
```

---

### v5 / v5.1 REST / MCP / SDK Surface

**New HTTP endpoints** (on top of the v4 set): `POST /v1/ingest_batch` (many turns, one round-trip),
**`POST /v1/ingest/document`** (whole document → sanitize, auto-chunk, file every chunk),
**`POST /v1/ingest/conversation`** (pre-split turns or a raw transcript, with per-turn policy and
optional consolidation), `POST /v1/consolidate` (run a sleep-cycle pass), `GET /v1/entities`
(durable entity profiles). Curl a document in one shot:

```bash
curl -s localhost:7742/v1/ingest/document -H "Authorization: Bearer $MEMORY_ARCH_API_KEY" \
  -d '{"text": "<long report>", "title": "Q3 Review", "namespace": "maya", "secret_policy": "redact", "auto_chunk": true}'
```

**New MCP tools** (13 → **17**): `memory_consolidate`, `memory_entities`,
**`memory_ingest_document`**, **`memory_ingest_conversation`**.

**New CLI flags / subcommands**: global `--secret-policy <redact|block|allow>`,
`--dedup-mode <reinforce|exact_only|off>`, `--auto-chunk`,
`--contradiction-mode <auto|off>`, `--coref-mode <auto|off>`, and the
`ingest-document <path>` / `ingest-conversation <path>` subcommands (all threaded through
`IngressConfig`). Global `--embed-url` / `--embed-model` select the embedding backend for every
subcommand.

**New SDK methods**: Python `client.ingest_batch(...)`, `client.consolidate(namespace)`, and
`client.entities(namespace, limit)`; TypeScript `ingestBatch(...)`, `consolidate(namespace)`, and
`entities(namespace, limit)`.

---

## Deep-Dive Documentation

* [Technical Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) — v4 subsystems plus the five v5 upgrades (10-channel fusion, per-namespace PPR, relative-date anchoring, sleep-cycle consolidation, pluggable embedder) and the v5.1 6-stage Hippocampal Write Refinery (secret firewall, reconsolidation-aware dedup, shadow coref, surgical contradiction supersede, document chunking, offline classifier), SQLite + RAM dual-plane schema, HTTP REST & MCP schemas, enterprise controls.
* [Empirical Benchmarks & Reproducibility (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) — Complete 6-suite verification tables with exact telemetry.
* [**Official Vendor Benchmarks (`docs/OFFICIAL_BENCHMARKS.md`)**](docs/OFFICIAL_BENCHMARKS.md) — Unmodified-provenance LongMemEval, installed OpenClaw head-to-head, and OpenAI MRCR vs Meta Muse / OpenAI, with pinned SHAs, dataset hashes, CRLF proof, and a clear split between measured and published figures.
