# Memory Arch v0.6.0 Architecture

Memory Arch v0.6.0 is a **local-first, hierarchical AI agent memory and sleep-time compute engine** in Rust that unifies a
**dual-plane SQLite + pure-RAM `CortexIndex`**, a **10-channel cortex fusion stack**, a
**Living Personality Engine**, **JARVIS prospective memory**, a **Baddeley Immediate Memory
Surface**, an **Emergent Autobiographical Self**, an **offline sleep-cycle consolidator**, a
**6-stage Hippocampal Write Refinery**, a **Circadian Counterfactual Sleep-Time Compute Engine**, and **TypeSafe Jev (System One)** / optional OpenAI-compatible reflection LLM, fronted by a loopback-first HTTP daemon, an MCP server, and Python/TypeScript SDKs.

v5 keeps every v4 subsystem intact and adds five upgrades: **Channels 9 & 10** in the cortex
fusion, **per-namespace multi-tenant PPR slicing**, **relative-date anchoring**, **offline
sleep-cycle consolidation**, and a **pluggable `Embedder` trait**. Each is documented in
[`## v5 Subsystems`](#v5-subsystems) below.

**v5.1 adds the Hippocampal Write Refinery** — a 6-stage ingest pipeline (sanitize → dedup →
coreference → contradiction → chunk → salience) that turns raw documents and multi-speaker
transcripts into clean, deduplicated, contradiction-aware, needle-retrievable memories. It is
documented in [`## v5.1 Subsystem — Hippocampal Write Refinery`](#v51-subsystem--hippocampal-write-refinery-memory-ingress)
below.

---

## Core Design Principle: Code Owns Structure, Jev Owns Semantics

| Layer | Responsibility | Measured Latency & Cost |
|---|---|---|
| **Rust Engine** (`cortex.rs`, `ppr.rs`, `ordinal.rs`, `temporal.rs`, `consolidation.rs`, `embed.rs`, `immediate.rs`, `facets.rs`, `persona.rs`, `prospective.rs`, `store.rs`) | Persona state & bounded plasticity, prospective-intention extraction & evaluation, working-memory open-frame tracking, atomic clause splitting, O(1) immediate buffer, pure-RAM 10-channel retrieval + per-namespace tripartite PPR, ordinal/chronological occurrence selection, relative-date anchoring, offline sleep-cycle consolidation, pluggable embeddings, bi-temporal validity filtering, Hebbian synapses, ACT-R reconsolidation, `jev_cache`, HTTP/1.1 daemon, stdio MCP server, HTML/Markdown export | **< 0.1 – 0.8 ms** (local), **$0** |
| **TypeSafe Jev** (`jev.rs`, `librarian.rs`) | Contextual worthiness & shelf filing, proposal resolution (`ok` / `no` / `make it 8:15am`), cross-shelf facet contradiction checks, 1-call speculative catalog + within-shelf candidate verification | **~195 – 205 ms / call** |

---

## v4 Subsystems

### 1. Living Personality Engine — No Static `SOUL.md` (`src/persona.rs`)

Identity is configuration + lived adaptation, never a frozen prompt file.

* **Five calibrated presets** (`PersonalityTraits::preset`, canonicalised by `canonical_archetype`):
  `jarvis` (default), `warm_companion`, `sharp_engineer`, `executive_chief`, `socratic_mentor` — aliases such as `mentor`, `chief_of_staff`, and `companion` resolve to their canonical form.
* **Seven traits**, all strictly clamped into `0.0..=1.0` by `PersonalityTraits::clamped()`: `warmth`, `wit`, `directness`, `proactivity`, `formality`, `curiosity`, `plasticity`.
* **Custom overrides per namespace** (`PersonalityConfig`): `core_values`, `boundaries`, `voice_notes`, plus any trait value. `PersonalityConfig::from_preset(namespace, name, archetype)` seeds a config that callers then patch.
* **Bounded plasticity**: `adapt_traits` moves effective traits within `±0.25 * plasticity` of the configured baseline, so 100 extreme turns can shift tone without destroying the persona's anchors. `plasticity = 0.0` freezes the persona exactly.
* `render_system_block()` weaves config + adapted state + emergent-self cards + anticipatory cues into the agent's system prompt.

### 2. JARVIS Prospective Memory & Anticipatory Alerts (`src/prospective.rs`)

* **Zero-cost deterministic extraction** at ingest (`extract_auto_intentions`, `< 15 µs`, **no LLM call**) recognises three classes:
  * **`Safety`** — allergy/diet constraints (`allergic to`, `severe allergy`, `can't eat`, `strictly avoid`), plus coding rules (`the message "never use ORM"`).
  * **`High`** — explicit future reminders and renewals (`renew my passport before the trip`), with passport/travel trigger expansion.
  * **`Normal`** — conditional prospective triggers (`whenever I mention deployment, remind me to …`), parsed by `extract_condition_clause`.
* `ProspectiveIndex` is a pure-RAM inverted trigger index + time-due evaluator; `evaluate()` scores candidates by cue-term overlap and deadline proximity.
* **Proactivity gating** (`IntentionUrgency::passes_proactivity_gate`) is driven by the persona's `proactivity` trait: `Safety` always surfaces, `High`/`Normal`/`Low` gate progressively — the same index can be quiet at `proactivity = 0.15` and chatty at `0.90`.
* **Safety alerts quote only the durable constraint clause.** `safety_constraint_title` narrows `"I'm strictly vegetarian and severely allergic to shellfish"` down to `"severely allergic to shellfish"`, so a later diet change can never be re-asserted as stale text by an enduring allergy constraint.
* Alerts render as `[JARVIS ANTICIPATORY ALERTS]` and survive `render_for_agent()` and `max_tokens` budget packing.

### 3. `< 1 ms` Write-Behind Ingest (`AsyncMemoryArch`, `src/librarian.rs`)

`AsyncMemoryArch` wraps `MemoryArch` and keeps the semantic pass off the caller's thread:

* `ingest_async()` runs `ingest_fast_local()` under the `Mutex`, returns, and hands the Jev enrichment job to a dedicated background worker via an `mpsc` channel.
* HTTP/Jev calls happen **outside** the lock, so foreground latency stays flat as enrichment deepens.
* `flush()` drains the queue (`pending == 0`); `pending_async_jobs` / `completed_async_jobs` are surfaced through `/v1/stats` and `/metrics`.
* Measured in `jarvis_live_e2e`: foreground mean **`0.765 ms`**, P95 **`1.077 ms`** over `55` turns.

### 4. Emergent Autobiographical Self — No `SOUL.md` (`model.rs`, `store.rs`, `causal_links`)

Inspired by **Conway's Self-Memory System**, identity emerges from lived memory across five `MemoryPerspective` variants stored in the same `encounters` + `causal_links` graph:

* `User` — user statements, preferences, constraints, events.
* `Agent` — conversational assistant replies.
* `AgentThought` — internal reasoning traces on `self/thoughts`.
* `AgentOpinion` — formed stances on `self/opinions` (plus secondary topic shelves).
* `SharedBond` — recurring user-agent rituals on `self/bond`.

`causal_parent_id` links `from_id -> to_id` in `causal_links` **and** adds a bidirectional `0.90`-weight edge in `PprGraph`. Self-perspective memories are never dropped as `Noise`; when the agent changes its own mind, `supersede_facet` closes the prior `AgentOpinion` while preserving historical lineage (`include_historical = true` reveals it as `[superseded]`).

### 5. Immediate Memory Surface, Working-Memory Gating & Atomic Facets

* **`ImmediateBuffer`** (`src/immediate.rs`): a 64-entry O(1) `VecDeque<ImmediateEntry>` ring buffer, hydrated from SQLite on open. Queries score recency + optional cue overlap + tier prior inside `immediate_window_secs` (default `1800s`), so `"Wait, what did I just spill?"` finds `"espresso"` with **zero lexical overlap**. Turns outside the window never render under `[IMMEDIATE MEMORY]` yet stay fully searchable in long-term vaults.
* **Working-memory gating** (`src/facets.rs`, `session_frames`): `has_open_proposal` detects assistant offers without past-tense false positives; the next short reply is classified `Confirmed` / `Declined` / `Modified` / `Unrelated`, binding `bound_context` and `parent_encounter_id`. Unbound filler (`"ok"`, `"thanks!"`) skips Jev entirely at **$0**.
* **Atomic facets** (`src/facets.rs`, `src/librarian.rs`): `split_atomic_facets` decomposes compound turns on sentence boundaries and independent clauses while preserving noun phrases. Each clause lives in `encounter_facets` (`facet_id`, `clause_index`, `text`, `shelf_path`, `valid_from`, `valid_until`, `superseded_by`) while `encounter_bodies` keeps the verbatim turn. `supersede_facet` closes **only** the contradicted facet, re-indexes surviving clauses across `CortexIndex`, `PprGraph`, and `ImmediateBuffer`, and projects only survivors when `include_historical = false` — giving **0 stale leaks** while keeping `"allergic to peanuts"` alive when the diet changes.

### 6. Dual-Plane SQLite + `CortexIndex` & HippoRAG 2 Tripartite PPR (`src/cortex.rs`, `src/ppr.rs`)

SQLite runs in `WAL` (`synchronous = NORMAL`, `temp_store = MEMORY`, `256 MiB` mmap, `16 MiB` cache) with narrow hot metadata (`encounters`) and cold verbatim bodies (`encounter_bodies`). The RAM `CortexIndex` fuses its independently-populated indexes in `< 1 ms`:

1. **Bitmask Okapi BM25 + Stemming** (`k1 = 1.2`, `B = 0.50`) over `postings` / `doc_lengths` / `total_doc_len`: `u16` multi-term coverage, `light_stem`, and temporal tokens (`YYYY`, `YYYY-MM`, month).
2. **O(1) IDF Entity & Identifier Index** (`entity_index`): ticket/order IDs (`INC-9942`, `TRK-77301`) and proper nouns; hub entities above 5% doc frequency are capped.
3. **1-Hop + Damped 2-Hop (`0.45` decay) Hebbian Synapses** (`synapses`).
4. **Trigram Fuzzy Recovery** (`trigram_index`): `"Moonlnder keybord"` -> `"Moonlander"`.
5. **Quadgram Morphology & Temporal Day-Month Cues** (`quadgram_index`, `doc_quadgrams`, `extract_query_temporal_terms`): `"March 14"`, `"Bluefin-9"`.
6. **64-bit POPCNT SimHash**: single-instruction bitwise similarity.
7. **ACT-R Base-Level Activation** over flat `epoch_secs`: `0.35 * salience + 0.30 * recency + 0.15 * ln(1 + access_count) + tier_prior`.
8. **HippoRAG 2-Inspired Tripartite PPR** (`ppr: PprGraph`): zero-allocation `thread_local!` power iteration (`8` iterations, `alpha = 0.22`) over `Passage <-> Concept` edges (`1.0` term, `1.5` entity), `0.65` intra-session dialogue links, `0.90` causal links, plus O(1) question-to-reply continuity.

During recall, unambiguous exact IDs or strong local hits resolve on `FastLocal` at **$0**; ambiguous cues run **1-Call Speculative Catalog + Local Verification** (`JevSpeculativeOnePass`), escalating to within-shelf Cortex+PPR + adjacent-session enrichment (`JevHierarchical`) when uninspected shelves score `>= 0.55`.

---

## v5 Subsystems

### 7. 10-Channel Cortex Fusion (`src/cortex.rs`, `src/ordinal.rs`)

v4 fused eight channels. v5 adds two, and makes the fusion **confidence-aware**:

9. **Per-Namespace Dense Vector Index + Adaptive Confidence-Aware RRF.** `dense_vecs`
   (`HashMap<i64, Vec<f32>>`) holds one L2-normalised vector per encounter; Channel 9 is only
   entered when a query embedding is supplied. The two candidate lists — lexical (Channels 1-8) and
   dense — are fused with **Reciprocal Rank Fusion** (`RRF_K = 12.0`) where the dense weight is
   *not* a constant but is derived per query from three signals:
   * `base_dense_w` — `0.20` when an exact ID already matched (the literal is authoritative), `1.25`
     when the lexical side returned **nothing** (dense is the only signal), `0.40` when top BM25
     coverage `>= 0.65` or `>= 0.45` with an entity match, `0.62` when `>= 0.30`, else `1.05`.
   * `dense_peak_conf` — `((max_cos - 0.25) / 0.45).clamp(0, 1)`, i.e. whether the best cosine is
     genuinely high or merely the best of a weak field.
   * `dense_spread_conf` — `(cos_spread / 0.14).clamp(floor, 1.0)` where the floor is `0.55` when
     lexical coverage is weak and no entity matched (a flat cosine field must not outvote a
     precise term match), `0.25` otherwise.

   Final weight: `dense_w = base_dense_w * (0.45 + 0.55 * dense_peak_conf) * dense_spread_conf`.
   Each dense contribution is additionally scaled by `0.35 + 0.35 * rel_cos + 0.30 * abs_cos`, so a
   moderately similar hit cannot receive the same RRF vote as a near-exact one. Dense-only hits are
   synthesised into `CortexHit`s carrying their cosine so downstream rendering is uniform.

10. **General Ordinal / Chronological Occurrence Selector** (`src/ordinal.rs`,
    `parse_ordinal_query`). Resolves *"the second restaurant we tried"*, *"the last deployment
    error"*, *"the 3rd migration"*, *"the note before the outage"* and *"the one after the Feb
    migration"* by **selecting an occurrence**, not by ranking similarity. `OrdinalTarget`
    distinguishes numeric (`2nd`), word (`second`), relative (`last`, `latest`, `second-to-last`)
    and anchored (`before the outage`, `after the migration`) forms; a `focus_terms` payload
    narrows the candidate set to the topic. Crucially it **rejects false positives aggressively** —
    `"Caroline's 18th birthday"`, `"last name"`, `"last week"`, `"in the last two months"`,
    `"first place"`, and bare `"zero"` all return `None` rather than hijacking the query. Channel
    10 then ranks the survivors chronologically (`seq` ascending / descending as appropriate).

Both channels are additive: if the query carries no embedding and no ordinal form, recall behaves
exactly as v4.

### 8. Per-Namespace Multi-Tenant PPR & O(log N) Slice (`src/cortex.rs`)

v4 had one process-wide `PprGraph`. That leaks signal across tenants and forces every query to
walk every passage. v5 replaces it with:

* **`ppr_by_ns: HashMap<String, PprGraph>`** — one graph per namespace. PPR power iteration runs
  only over the query's namespace; a single-namespace process still takes the fast path
  (`ppr_by_ns.len() == 1` → `values().next()`), so nothing regresses.
* **`ns_seq_range: HashMap<String, (i64, i64)>`** — each namespace tracks its own `[min_seq,
  max_seq]` interval. Dense and chronological scans bound themselves to that range instead of the
  full `dense_vecs`/`docs` maps, so slice cost is proportional to the tenant's own history rather
  than the whole store: **O(log N) range selection** via the seq-keyed maps instead of an O(N)
  filter. Ranges are repaired on `forget` (both `ns_seq_range` and `dense_vecs` entries are
  removed) so a deleted encounter cannot leave a stale boundary.
* **Global IDF separation** — document frequency stays global for BM25 correctness (a term's rarity
  is a corpus property), but postings and PPR edges are namespaced. The regression test
  `multi_tenant_idf_and_bm25_unaffected_by_200_other_namespaces` pins exactly this: adding 200
  unrelated namespaces must not move a tenant's BM25 scores.

### 9. Ingest & Query Relative Date Anchoring (`src/temporal.rs`)

Ingest text is full of deictic dates — *"yesterday I moved"*, *"last Thursday's outage"*,
*"next month's review"*. Resolving them at **query** time is impossible because the reference point
is the ingest turn, not the query. `src/temporal.rs` resolves at **both** ends against an explicit
anchor:

* `parse_reference_date` accepts several reference formats, then `scan` tokenises the phrase and
  `TokenSink` accumulates day / month / year tokens.
* `apply_unit` shifts by `Unit` (`Day`/`Week`/`Month`/`Year`), with `last_weekday`, `next_weekday`,
  `last_weekend` and `next_weekend` helpers; `number_at` parses both digits and number words, so
  `"two weeks ago"` and `"a couple of weeks ago"` both resolve.
* `extract_anchored_dates` / `extract_anchored_temporal_tokens` return the resolved absolute dates
  for indexing alongside the verbatim text.
* Edge cases are pinned by tests: year-boundary crossing, leap-day `yesterday`, `day before
  yesterday`, `ten years ago`, and **multi-byte safety** (`multibyte_text_is_safe`) so non-ASCII
  input cannot panic the tokeniser. An unresolvable anchor returns empty rather than guessing.

### 10. Offline Sleep-Cycle Consolidation (`src/consolidation.rs`)

Human memory consolidates between experiences. `run_consolidation` does the same, entirely offline
and at `$0`:

* **`consolidated_links`** — scans `ScannedEncounter`s for cross-session co-occurring entities and
  writes durable PPR bridges between passages that never shared a session, so a later multi-hop
  query can traverse what no single conversation contained.
* **`entity_profiles`** — durable per-entity summaries built by `fact_snippet`, so *"what do I know
  about the Bluefin-9?"* reads a profile instead of re-ranking every mention.
* **Encounter count is invariant** — consolidation never duplicates or rewrites memories;
  `consolidation_creates_cross_session_bridge_and_keeps_encounter_count` pins that.
* **`forget` cleans up after itself** — `forget_cleans_up_embeddings_and_bridges` verifies that
  deleting an encounter removes its embeddings and its bridges, so consolidation cannot resurrect
  a forgotten fact.
* **Background auto-consolidation** — `AsyncMemoryArch` runs a consolidation pass every **24 turns**
  on the same background worker that does Jev enrichment, so the index keeps improving without the
  caller paying for it. `v5_async_background_embedder_and_auto_consolidation_keeps_ingest_fast`
  pins that ingest stays fast while this happens.

### 11. Pluggable `Embedder` / `HttpEmbedder` (`src/embed.rs`, `scripts/local_embed_server.py`)

Channel 9 needs vectors, but Memory Arch must not bundle a model. `src/embed.rs` defines a narrow
trait and one HTTP implementation:

* **`trait Embedder: Send + Sync`** — `model_id()`, `embed(&[String])`, and a provided
  `embed_one()` that L2-normalises. That is the entire contract.
* **`HttpEmbedder`** — POSTs to any **OpenAI-compatible `/v1/embeddings`** endpoint, sends
  `Authorization: Bearer <MEMORY_ARCH_EMBED_API_KEY>` when set, decodes little-endian `f32`
  payloads (`decode_f32_le`), and normalises. Deliberate behaviour is pinned by tests: empty input
  skips the network entirely, out-of-order response indices are sorted back into request order, a
  count mismatch is a hard error (never a silent truncation), and non-2xx is an error.
* **`l2_normalize`** rejects non-finite input and handles the zero vector without producing `NaN`.
* **`scripts/local_embed_server.py`** is the bundled local server, so `--embed-url` can point at
  `127.0.0.1` and the whole stack still runs with **no external API and `$0` cost** — which is how
the `memory_arch_v5_hybrid_dense` benchmark rows were produced.
* CLI flags are global: `--embed-url` and `--embed-model` (default `multi-qa-MiniLM-L6-cos-v1`),
  falling back to `HttpEmbedder::from_env()`.

---

### 12. HTTP Daemon, MCP Server & SDKs

`ServerConfig` (defaults in parentheses) configures the loopback-first HTTP/1.1 daemon (place behind a TLS reverse proxy such as Caddy or Nginx before binding to non-loopback interfaces with `--api-key`):

| Control | Behaviour |
|---|---|
| `api_key` (`None`) | Optional Bearer token; when set, **every** endpoint except `GET /health` requires `Authorization: Bearer <key>` (constant-time compare). CLI warns when bound non-loopback over plain HTTP. |
| `rate_limit_per_min` (`600`) | Rolling per-peer-IP minute budget; excess returns `429`. `0` disables limiting (used by the loopback benchmark harness). |
| `max_body_bytes` (`16 MiB`) | Oversized request bodies are rejected with `413`. |
| `sleep_auto` / `sleep_poll_secs` | Optional background circadian auto-sleep watcher (`--sleep-auto`, `--sleep-idle-minutes`, `--sleep-poll-secs`). |
| `GET /metrics` | Prometheus text exposition across 19 gauges (encounters, Jev calls, cache hits, ingress counters, `memory_arch_sleep_cycles_total`, `memory_arch_sleep_lessons_active`, `memory_arch_sleep_insights_total`). |
| `POST /v1/backup` | `VACUUM INTO` hot backup to a temp sibling then atomic rename — consistent while writes continue. |
| `FallbackJevBackend` (`src/jev.rs`) | Wraps a primary + secondary `JevBackend` and fails over automatically on primary error. |

**HTTP routes** (`src/server.rs`, 28 endpoints): `GET /health`, `GET /metrics`,
`POST /v1/ingest`, `POST /v1/ingest_batch`, `POST /v1/ingest/document`,
`POST /v1/ingest/conversation`, `POST /v1/flush`, `POST /v1/recall`,
`GET /v1/immediate`, `GET /v1/self`, `GET /v1/catalog`, `GET /v1/brain`, `GET /v1/stats`,
`GET /v1/persona`, `PUT /v1/persona`, `GET /v1/proactive`, `POST /v1/intentions`,
`POST /v1/intentions/resolve`, `POST /v1/consolidate`, `GET /v1/entities`,
`POST /v1/backup`, plus **8 Sleep v0.6 routes**: `POST /v1/sleep`, `GET /v1/sleep/history`,
`GET /v1/sleep/lessons`, `POST /v1/sleep/rollback`, `GET /v1/sleep/schedule`,
`PUT /v1/sleep/schedule`, `GET /v1/sleep/briefing`, and `GET /v1/sleep/insights`.

**MCP tools** (`memory-arch mcp-serve`, `src/tools.rs`, **25 tools**): `memory_ingest`,
`memory_recall`, `memory_immediate`, `memory_self`, `memory_catalog`, `memory_forget`,
`memory_timeline`, `memory_lineage`, `memory_stats`, `memory_persona_get`, `memory_persona_set`,
`memory_proactive`, `memory_add_intention`, `memory_consolidate`, `memory_entities`,
`memory_ingest_document`, `memory_ingest_conversation`, plus **8 sleep tools**:
`memory_sleep_run`, `memory_sleep_history`, `memory_sleep_lessons`, `memory_sleep_rollback`,
`memory_sleep_schedule_get`, `memory_sleep_schedule_set`, `memory_sleep_briefing`,
and `memory_sleep_insights`.

**CLI v0.6 additions**: `sleep {run, history, lessons, rollback, schedule, briefing, insights}` subcommands, `--sleep-auto` / `--sleep-idle-minutes` / `--sleep-poll-secs` on `serve`, and external scheduler helper `scripts/sleep_cron.py`.

**SDKs**: `sdk/python/memory_arch_client.py` (`MemoryArchClient`) and
`sdk/typescript/memory-arch.ts` mirror the complete 28-route REST surface, including `sleep_run` / `sleepRun`, `sleep_history`, `sleep_lessons`, `sleep_rollback`, `sleep_schedule_get` / `sleep_schedule_set`, `sleep_briefing`, and `sleep_insights`.

---

## v5.1 Subsystem — Hippocampal Write Refinery (Memory Ingress)

The write side is where human memory is actually built: raw text is screened for secrets, replayed
or duplicated, cross-referenced, checked for contradictions, and filed so that a needle survives.
v5.1 makes that a first-class, configurable **6-stage neuro-symbolic refinery** that runs on every
`ingest`, enforced by `IngressConfig` (namespace defaults, overridable per turn via `TurnInput`)
with all stages at **$0** on the pure-Rust path:

| # | Stage | Source | Behaviour |
|---|---|---|---|
| 1 | **Normalize policies** | `IngressConfig`, `TurnInput` | Per-turn `secret_policy` / `dedup_mode` / `auto_chunk` override the namespace `IngressConfig`; contradiction & coref modes come from the namespace. |
| 2 | **Idempotency replay** | `dedup::compute_content_hash` + `idempotency_key` | A repeated write key returns the original encounter untouched (`IngestAction::IdempotentReplay`) — replay-safe at $0. |
| 3 | **Secret & PII firewall** | `src/sanitize.rs` | Zero-regex, single-pass byte scanner over `15` secret families (OpenAI/Anthropic/AWS/GitHub/Google/HuggingFace/Slack/Stripe/JWT/bearer/PEM/SSN/card/connection-URI…). `redact` swaps each match for a stable label, `block` persists **zero rows**, `allow` bypasses. Attachments and URI credentials are scrubbed too. |
| 4 | **Persona plasticity + noise gate** | `src/persona.rs`, `src/immediate.rs` | Every attempt trains the persona before dedup, so 100 identical turns still count; phatic filler is gated (`NoiseSkipped`) while `session_frames` bind `"ok"` / `"no"` / `"actually 8:15am"` to the open proposal. |
| 5 | **Auto-chunk** | `src/chunker.rs` | Texts past `ChunkConfig.min_chunk_threshold` split into a **parent summary + linked child chunks** (`parent_encounter_id`), each independently filed, so a fact 95% deep in a 3,000-word report ranks #1. |
| 6 | **Shadow coreference** | `src/coref.rs` | Pronouns (`"she"`, `"it"`, `"there"`) resolve against recorded antecedents; the verbatim text is **never** rewritten — only an indexed `resolved_context` hint is attached and `corefs_resolved` incremented. |
| 7 | **Reconsolidation-aware dedup** | `src/dedup.rs` | Exact content hash first, then **guarded near-duplicate detection** (negation-aware lexical + optional dense cosine). A replayed paraphrase **reinforces** the existing row (salience boost, mention count, optional tier promotion) instead of storing a second copy. |
| 8 | **Contradiction / bi-temporal supersede** | `src/contradiction.rs` | One fused probe tokenises the turn once, then only **state-flip facets** in the recent 12 active facets of the same namespace/speaker are superseded (`supersede_facet`), leaving surviving clauses in the same sentence intact — `"live in Seattle"` retires while `"allergic to tree nuts"` and `"training for a half-marathon"` persist. |
| 9 | **Classify, salience & file** | `src/chunker.rs` offline classifier, `finalize_tier_and_shelves` | An upgraded **offline semantic classifier** (`classify_offline_kind`, `compute_offline_salience`, `score_offline_shelves`) refines `kind`/`tier`/`salience` and picks a secondary shelf at `$0`; Jev refines it further when available. Contradictions set `updates_prior`, auto-intentions are extracted, and the embedding + causal links are written. |

**Document & conversation endpoints.** `ingest_document` (`POST /v1/ingest/document`,
MCP `memory_ingest_document`) wraps a whole document: sanitize → chunk → file every chunk under a
parent. `ingest_conversation` (`POST /v1/ingest/conversation`, MCP
`memory_ingest_conversation`) accepts either pre-split `turns` or a raw `transcript`, parses it with
`parse_raw_transcript` (`[role] Speaker: text`, `Speaker: text`, bare paragraphs), and — critically
— **stamps every parsed turn with the conversation's `namespace` / `session_id` / `at` /
`secret_policy` / `dedup_mode` / `auto_chunk`** before running the per-turn pipeline and an optional
sleep-consolidation pass. (v5.1 fixes a bug where parsed transcript turns silently defaulted to the
`"default"` namespace.)

**Observability.** Every lifetime event increments a counter in the **`ingress_metrics`** table
(`duplicates_reinforced`, `secrets_redacted`, `secrets_blocked`, `corefs_resolved`,
`offline_supersedes`, `chunks_created`), surfaced by `GET /v1/stats` and the MCP `memory_stats` tool
via `ingress_metrics_snapshot()`.

---

## v0.6.0 Subsystem — Sleep-Time Compute, Dream Replay, SWR & Bayesian Homeostasis

Memory Arch v0.6 adds an idle-aware nightly consolidation and behavioral self-evolution pipeline across six focused modules (`src/circadian.rs`, `src/sleep_eval.rs`, `src/sleep_llm.rs`, `src/dream_replay.rs`, `src/swr.rs`, `src/sleep.rs`):

| Module | Role | Key Mechanisms |
|---|---|---|
| `src/circadian.rs` | Sleep Readiness & Quiet Hours | Learns user quiet windows (`learn_quiet_window`), enforces idle thresholds + daily/weekly cadence (`SleepTrigger::Cron` vs `Manual` override `force=true`). |
| `src/sleep_eval.rs` | Exchange Diagnostics & Constitutional Governor | Pairs waking turns cleanly, quarantines prompt-injection attacks (`16` adversarial patterns) before learning, diagnoses friction (`verbosity_mismatch`, `standing_rule_breach`, tone drift), locks `core_values`/`boundaries`/`plasticity`, dampens oscillation, and enforces `±0.25*plasticity` + `±0.08` step limits. |
| `src/sleep_llm.rs` | Optional REM Reflection Backend | OpenAI-compatible `HttpReflectionClient` (`MEMORY_ARCH_LLM_*`) with hard pre-call USD ceiling, retry backoff, fence JSON extraction, and full `$0` offline deterministic synthesis fallback. |
| `src/dream_replay.rs` | Counterfactual Dream Replay Gate | Re-simulates up to 4 failed + 2 golden waking turns under candidate lessons/traits, scores with objective rubric + position-swapped (`fnv1a_hash & 1`) blind A/B judging, and rejects promotion unless `dream_win_rate >= 0.65` and `golden_regressions == 0`. |
| `src/swr.rs` | SWR Cross-Vault Discovery & Bayesian Policy Ledger | Detects cross-shelf exact calendar collisions (`High` urgency `ProspectiveIntention` alerts), recurring cross-domain invariants, rare-entity temporal bridges, and pre-computes `MorningBriefing` (`< 1 ms` recall). Updates lesson `Beta(alpha, beta)` posteriors across `Hypothesis -> Active -> CoreHabit -> Retired` and executes Synaptic Homeostasis (SHY) over `>14d` edges (`0.90x`, prune `<0.25`) and unaccessed `Passing` salience. |
| `src/sleep.rs` | Orchestrator & Atomic Rollback | Sequences NREM consolidation, SHY homeostasis, SWR insights, diagnostics/REM completion, counterfactual Dream Gate, persistence, and `rollback_sleep_cycle` restoring pre-sleep traits/lessons/insights/briefings cleanly. |

---

## SQLite Schema & Storage Layout

`vaults`, `shelves`, `encounters` (`namespace`, `perspective`, `parent_encounter_id`,
`bound_context`), `encounter_bodies`, `encounters_fts` (FTS5 `porter unicode61`),
`encounter_shelves`, `encounter_facets`, `session_frames`, `encounter_entities`,
`encounter_trigrams`, `synaptic_edges`, `jev_cache`, `causal_links`, `agent_personas`,
`personality_state`, `prospective_intentions`, `encounter_attachments`,
`consolidated_links`, `entity_profiles`, `ingress_metrics`, plus the five **v0.6 sleep tables**
(`sleep_cycles`, `sleep_lessons`, `sleep_schedules`, `sleep_insights`, `sleep_briefings`) and
`self/lessons` + `self/reflections` shelves. Existing stores are forward-migrated automatically on open.

Workspace attachments are first-class: `TurnInput.attachments` and `RecallCard.attachments` carry `AttachmentRef { uri, kind, summary }` (deserialised from `url`/`name`, `mime_type`, and `content` aliases and persisted in `encounter_attachments`), so a recalled card can point at the file, screenshot, or document that produced it without inlining bytes into SQLite.
