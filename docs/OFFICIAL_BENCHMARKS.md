# Official Vendor Benchmarks — Unmodified-Provenance Results

All figures in this document are **verbatim, measured outputs** written to `artifacts/` by the
runners in `benchmarks/official_runners/`, executed `--release` on 2026-12-04 (v4 runs),
2026-12-05 (v5 runs), and re-verified for v5.1 (Section 0). Nothing here is
estimated, extrapolated, or hand-copied from a vendor deck. Where a number is a *published*
third-party figure rather than a local measurement, it is labelled as such and kept in its own
column so the two can never be confused.

Machine-readable sources:

| Artifact | Contents |
|---|---|
| `benchmarks/official_vendors/MANIFEST.json` | Commit SHAs, `git status --porcelain`, dataset SHA-256, CRLF proof |
| `artifacts/official_longmemeval_results.json` | LongMemEval session (500) + non-abstention (470) + evaluable (428) + turn (60) + v5 hybrid 130-QA slice (112 evaluable) |
| `artifacts/locomo10_results.json` | LoCoMo-10 full 1,540-QA: 5 local systems + per-category `Cat1`–`Cat4` + preserved v4 reference (incl. 40-QA live-Jev slice) |
| `artifacts/official_openclaw_head_to_head.json` | Installed OpenClaw 2026.11.6 head-to-head (LoCoMo `conv-26`, LongMemEval 12-QA) |
| `artifacts/official_openai_mrcr_results.json` | OpenAI MRCR 150-row 2/4/8-needle slice |
| `artifacts/official_meta_muse_reference.json` | `personal-agent-bench` published rows, Muse scorecard entry |
| `artifacts/ingress_v5_1_results.json` | v5.1 Memory Ingress 255-case write-refinery quality suite (6 pillars, refinery vs raw-append baseline) |

Regenerate the provenance manifest with:

```bash
python benchmarks/official_runners/build_manifest.py
```

---

## 0. v0.6.0 Full-Scale Verification (Colab T4 GPU + Release Binary)

All official vendor suites were re-executed at **100% full dataset scale** in `notebooks/full_benchmarks_colab.ipynb` (Colab Tesla T4, SHA-256 verified vendor clones and HuggingFace datasets, `git status --porcelain == ""` across all three vendor trees):

| Official suite | v0.6.0 full-scale numbers | Comparison & zero-error check |
|---|---|---|
| **OpenAI MRCR**, 1,200 / 1,200 rows | R@1/R@5/MRR@5 **`1.0000`** (513,209 chunks); best-of-5 **`0.9291`**; token ratio **`0.0070`** | `flat-bm25` raw `0.0000` / excl. preamble `0.1000` R@1; `0` errors |
| **LoCoMo-10**, 1,540 / 1,540 QAs (pure) | R@5 **`0.6519`**, R@10 **`0.7266`**, MRR@10 **`0.5153`**, Ans@5 **`0.2370`** (`3.04 ms` P50) | Leads `openclaw_flat_keyword` (`0.5545 / 0.6364`) |
| **LoCoMo-10**, 1,540 / 1,540 QAs (hybrid) | R@5 **`0.6604`**, R@10 **`0.7370`**, MRR@10 `0.5140`, Ans@5 **`0.2396`** (`10.79 ms` P50) | Leads all 4 categories on R@10 |
| **LongMemEval**, 428 evaluable / 500 (pure) | R_Any@1 **`0.8762`**, R_Any@5 **`0.9673`**, R_Any@10 `0.9720`, NDCG@10 **`0.9148`** (`12.20 ms` P95) | `0` errors / `0` poisoned docs |
| **LongMemEval**, 428 evaluable / 500 (hybrid) | R_Any@1 **`0.8855`**, R_Any@5 `0.9626`, R_Any@10 **`0.9813`**, NDCG@10 **`0.9267`** (`22.82 ms` P95) | Beats `v5-pure` on all 6 task types (`NDCG@10`); vs `flat-dense` `395.50 ms` P95 |
| **10k micro-bench** | ingest **`0.658 ms/turn`**, recall P50 **`0.444 ms`**, P95 **`2.431 ms`** | `0` poisoned / `0` errors |

The v5.1 **quality** suite (255 ingress cases, `artifacts/ingress_v5_1_results.json`) is documented
in **[`docs/BENCHMARKS.md` Suite 0b](BENCHMARKS.md#suite-0b-memory-ingress-v51-quality-benchmark--255-cases)**;
it is an ingest-write benchmark and deliberately does not restate these retrieval tables.

---

## 1. Unmodified Official Provenance

`MANIFEST.json` is produced by `build_manifest.py`, which shells `git -C <repo> rev-parse HEAD`
and `git status --porcelain` against each clone. **`git status --porcelain` returned the empty
string for all three vendor repos**, which is the integrity rule the manifest enforces: every
vendor tree is byte-for-byte at its pinned commit with nothing added, edited, or staged.

| Vendor repo | Remote | Branch | Commit SHA | `git status --porcelain` | Clean |
|---|---|---|---|---:|---|
| `LongMemEval` | `github.com/xiaowu0162/LongMemEval` | `main` | `9e0b455f4ef0e2ab8f2e582289761153549043fc` | `""` | ✅ |
| `locomo` | `github.com/snap-research/locomo` | `main` | `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` | `""` | ✅ |
| `openclaw-memory-bench` | `github.com/phenomenoner/openclaw-memory-bench` | `main` | `09d9798aef357d72428d49c731714fbfff6781de` | `""` | ✅ |

All three are **shallow clones** (`shallow_clone: true`); the commit SHA is what pins them, not
the depth of history.

### Pinned vendor files (SHA-256)

The manifest also hashes the exact vendor files the runners import or read, so a silently
patched upstream cannot change the protocol without changing the manifest.

| Repo | File | Bytes | SHA-256 |
|---|---|---:|---|
| `LongMemEval` | `src/retrieval/eval_utils.py` | 1,935 | `dea83a069eb84e2557ed78d1984860d573b35855f860e739342eddc303309d95` |
| `LongMemEval` | `src/retrieval/run_retrieval.py` | 21,693 | `444c13d05787b26338b233ac10d953ea65c065f8ba1ecfeccb9ea938d129e87f` |
| `locomo` | `data/locomo10.json` | 2,872,024 | `553cd5a15e25f2ceccc6ed185221eba645080c93e5b91087560a91aa5961f365` |
| `locomo` | `task_eval/evaluation.py` | 9,734 | `c37d0ab9a3cc745d6ea8209b27ca980f4ff7d88aece04b208d4d4dcee33982f7` |
| `openclaw-memory-bench` | `src/openclaw_memory_bench/adapters/memory_core.py` | 13,237 | `36db223fe1ae81a8510a13f8dcc21e36e091f7ba238fd51f8bbdff0b1c77b639` |

`memory_core.py` is the pinned **adapter** the head-to-head runner imported to drive OpenClaw's
own `memory-core` FTS5 store, so its hash is captured alongside the commit SHA.

### Dataset SHA-256

| Dataset | Bytes | SHA-256 |
|---|---:|---|
| `longmemeval_s_cleaned.json` (500 QAs) | 277,383,467 | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| `openai_mrcr/2needle_0.parquet` (400 rows) | 190,822,058 | `1c297b254bf64a31856b74918cd7db889a214503e0b67daa834e84f20df6aa93` |
| `openai_mrcr/4needle_0.parquet` (400 rows) | 195,679,287 | `4d4fa3d11ce064749de3cd039eef1a621e30a81c2c9b3e64f1df37f8afeaf312` |
| `openai_mrcr/8needle_0.parquet` (400 rows) | 192,087,758 | `65df601a2e0ae4a3cfb56920a6ef99f26c0de37c6b1018695e8aed684e6a94c1` |
| `personal_agent_bench/results.csv` | 4,308 | `fc80b2efe542141a57e8486ea63ac451fcafd5461068a2fb0df00a24569be67f` |
| `personal_agent_bench/scorecard.json` | 9,787 | `1d0c4a4870dd43563e856f12d4809a8ae4a22272683e2a1724909b78f664cb97` |

### CRLF/LF proof for `locomo10.json`

The official checkout and the local research copy are **the same document**. They differ only in
line endings, and the manifest proves it numerically rather than asserting it:

| Check | Official clone | Research copy |
|---|---|---|
| Size (bytes) | 2,872,024 | 2,805,274 |
| Raw SHA-256 | `553cd5a1…961f365` | `79fa87e9…698ff4` |
| CRLF pairs | **66,750** | **0** |
| SHA-256 after CRLF→LF | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
| Byte identical | — | `false` |
| Semantically identical (parsed JSON deep-equal) | — | **`true`** |
| Identical after CRLF normalization | — | **`true`** |

`2,872,024 − 2,805,274 = 66,750` — exactly the number of CRLF pairs. Normalizing the official
file reproduces the research SHA-256 **exactly**, and `json.loads` of both is deep-equal with zero
key-order or value differences. The unmodified official clone remains the authoritative artifact
and is never edited.

---

## 2. Official `xiaowu0162/LongMemEval` (ICLR 2025)

**Corpus**: `longmemeval_s_cleaned.json`, 500 questions. The runner imports the vendor's own
`src/retrieval/eval_utils.py` (`evaluate_retrieval`) and replicates
`process_item_flat_index` for the session corpus, so **the scoring function is the official one**,
not a reimplementation.

**Task types** (all six, present in the 500):

| Task type | Questions |
|---|---:|
| `single-session-user` | 70 |
| `single-session-assistant` | 56 |
| `single-session-preference` | 30 |
| `multi-session` | 133 |
| `knowledge-update` | 78 |
| `temporal-reasoning` | 133 |
| **Total** | **500** |

**Why 500 → 470 → 428**: `run_retrieval.py` excludes abstention targets by rewriting
`answer_*` corpus ids to `noans_*` when a session has no answer turn. `30` questions are
abstention (`_abs`), `0` have empty `answer_session_ids`, leaving **470 non-abstention**
questions. Of those, **428** have a non-empty set of correct documents; the remaining `72` are
degenerate (empty correct-doc set: `21` abstention-`abs` + `51` other, of which `51` are
`single-session-assistant`) and cannot be scored by a retrieval metric. **The primary table below
is the 428-question evaluable view**; 500-QA and 470-QA views are in the artifact.

### Session granularity — 428 evaluable questions (v4 → v5)

The `memory-arch-v5-pure` column is the v5 pure-Rust daemon run on 2026-12-05 against the same
`428` evaluable questions with identical ingest text. The v4 column is preserved verbatim from the
2026-12-04 run so the two are directly comparable.

| System | Recall_Any@1 | Recall_Any@5 | Recall_Any@10 | Recall_All@10 | NDCG@5 | NDCG@10 | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Official `flat-bm25` | 0.705607 | 0.887850 | 0.925234 | 0.824766 | 0.773973 | 0.795924 | 8.907 | 13.406 |
| Local `multi-qa-MiniLM-L6-cos-v1` (`flat-dense`) | 0.780374 | 0.929907 | 0.971963 | 0.913551 | 0.828854 | 0.850824 | 4285.650 | 5254.668 |
| `memory-arch-v4` | 0.871495 | 0.960280 | 0.971963 | 0.936916 | 0.907760 | **0.917860** | **4.693** | **26.377** |
| **`memory-arch-v5-pure`** | **0.876168** | **0.964953** | **0.971963** | **0.936916** | **0.908097** | 0.914477 | 9.019 | 30.003 |

**Read the v4 → v5 delta honestly.** `v5-pure` **leads** on `Recall_Any@1` (`0.876168` vs
`0.871495`), `Recall_Any@5` (`0.964953` vs `0.960280`) and `NDCG@5` (`0.908097` vs `0.907760`),
**ties** on `Recall_Any@10` (`0.971963`) and `Recall_All@10` (`0.936916`), and **trails slightly on
NDCG@10 (`0.914477` vs `0.917860`)**. That last row is a real regression of `0.003383` in ordering
quality at depth 10 — reported rather than rounded away. `v5-pure` is also `4.326 ms` slower at P50
(`9.019` vs `4.693`), the cost of the added Channel 9/10 fusion work.

The operational win is separate from the metric delta: **`v5-pure` records `errors: 0`,
`poisoned_daemon_docs: 0`, `daemon_restarts: 0`**, down from v4's `4` / `2` / `2`. v4 needed
`23,794` ingested items because the two poisoned sessions had to be re-sent; `v5-pure` ingested
`23,796` once, with the same `71` empty-text skips.

`flat-dense` P50/P95 is `~4.3 s / ~5.3 s` because it encodes every candidate session with the
sentence-transformer on CPU; Memory Arch retrieves in-process. Every system is `$0` API cost.

### 500-QA and 470-QA views (verbatim from the artifact)

| View | System | Recall_Any@1 | Recall_Any@5 | Recall_Any@10 | NDCG@10 |
|---|---|---:|---:|---:|---:|
| all 500 | `flat-bm25` | 0.604 | 0.760 | 0.792 | 0.681311 |
| all 500 | `flat-dense` | 0.668 | 0.796 | 0.832 | 0.728305 |
| all 500 | `memory-arch-v4` | 0.746 | 0.822 | 0.832 | **0.785688** |
| all 500 | **`memory-arch-v5-pure`** | **0.750** | **0.826** | **0.832** | 0.782793 |
| non-abstention 470 | `flat-bm25` | 0.629787 | 0.791489 | 0.825532 | 0.707778 |
| non-abstention 470 | `flat-dense` | 0.700000 | 0.829787 | 0.865957 | 0.758633 |
| non-abstention 470 | `memory-arch-v4` | 0.774468 | 0.855319 | 0.865957 | **0.816690** |
| non-abstention 470 | **`memory-arch-v5-pure`** | **0.780851** | **0.859574** | **0.865957** | 0.813609 |

The same shape repeats at every depth cutoff: `v5-pure` wins `Recall_Any@1` / `@5` and NDCG@5,
ties at `@10`, and gives back `0.002895` NDCG@10 on the 500-question view (`0.782793` vs
`0.785688`) and `0.003081` on the 470 view (`0.813609` vs `0.816690`). Consistent, small, stated
rather than smoothed.

### Per task type — Recall_Any@5 / Recall_Any@10 (428 evaluable)

| Task type | n | `flat-bm25` @5 / @10 | `flat-dense` @5 / @10 | `memory-arch-v4` @5 / @10 | `memory-arch-v5-pure` @5 / @10 |
|---|---:|---|---|---|---|
| `single-session-user` | 64 | 0.937500 / 0.937500 | 0.890625 / 0.968750 | **1.000000 / 1.000000** | **1.000000 / 1.000000** |
| `single-session-assistant` | 5 | 0.800000 / 0.800000 | 1.000000 / 1.000000 | **1.000000 / 1.000000** | **1.000000 / 1.000000** |
| `single-session-preference` | 30 | 0.700000 / 0.733333 | 0.833333 / 0.933333 | 0.766667 / 0.833333 | 0.800000 / 0.833333 |
| `multi-session` | 125 | 0.904000 / 0.944000 | 0.968000 / 0.992000 | **0.984000 / 0.984000** | **0.984000 / 0.984000** |
| `knowledge-update` | 72 | 0.986111 / 1.000000 | 0.986111 / 1.000000 | **1.000000 / 1.000000** | **1.000000 / 1.000000** |
| `temporal-reasoning` | 132 | 0.840909 / 0.909091 | 0.901515 / 0.946970 | 0.939394 / 0.962121 | **0.946970 / 0.962121** |

At Recall_Any@10 `v5-pure` **ties** on `single-session-user` (`1.0`), `single-session-assistant`
(`1.0`), `knowledge-update` (`1.0`) and `multi-session` (`0.984`), **wins** on `temporal-reasoning`
(`0.962121` vs `flat-dense`'s `0.946970`), and **still loses** on `single-session-preference`
(`0.833333` vs `0.933333`; NDCG@10 `0.728042` vs `0.793997`). `v5-pure` gains over v4 on
`single-session-preference` @5 (`0.800000` vs `0.766667`) and `temporal-reasoning` @5 (`0.946970`
vs `0.939394`), and holds every other row. The preference loss is the one open retrieval gap in
`v5-pure` — and precisely what the v5 hybrid pass targets.

### Turn granularity — 60-question slice

Turn granularity indexes **every user turn** as its own corpus item
(`<session_id>_<turn_index>`), then scores whether the gold *session* is reachable. The slice is
the deterministic first `10` questions of each of the 6 task types (`60` total), against
`flat-bm25`. `14,900` items ingested, `1` empty-text skip, `0` poisoned, `0` restarts, `$0`.

| System | session_Recall_Any@1 | @5 | @10 | session_Recall_All@10 | session_NDCG@5 | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat-bm25` | 0.366667 | 0.616667 | 0.716667 | 0.783333 | 0.464250 | 12.936 | 23.557 |
| `memory-arch-v4` | 0.516667 | 0.750000 | 0.766667 | 0.883333 | 0.637611 | **5.383** | **19.260** |
| **`memory-arch-v5-pure`** | **0.533333** | **0.750000** | 0.750000 | 0.866667 | 0.627340 | 7.706 | 29.600 |

`v5-pure` **wins on `session_Recall_Any@1`** (`0.533333` vs v4's `0.516667` and `flat-bm25`'s
`0.366667`), ties v4 on `@5` (`0.750000`), and **loses** on `@10` (`0.750000` vs `0.766667`),
`session_Recall_All@10` (`0.866667` vs `0.883333`) and `session_NDCG@5` (`0.627340` vs `0.637611`).
Turn granularity is a much harder index (`14,900` items vs `~3,000` sessions), and at this
granularity v5's extra channels do not yet pay off at depth 5–10. Reported as measured.

`v5-pure` turn ingest was `8.042 ms/item` (`119,017.944 ms` for `14,900` items) plus
`18,636.743 ms` of consolidation across the 60 questions; v4 used `143,301.266 ms` for the same
items. Both had `1` empty-text skip, `0` errors, `0` poisoned docs, `0` restarts.

### Ingest integrity — and the two poisoned sessions that were fixed afterward

The artifact records the state **as measured**, including two documents that killed the daemon:

```json
"items_ingested": 23794,
"skipped_empty_text": 71,
"errors": 4,
"poisoned_daemon_docs": 2,
"daemon_restarts": 2
```

```json
"poisoned_documents": [
  { "question_id": "6b168ec8", "corpus_id": "sharegpt_mWhypBl_0", "chars": 3068, "error": "ConnectionResetError: [WinError 10054] …" },
  { "question_id": "e01b8e2f", "corpus_id": "sharegpt_GcMTqnA_5", "chars": 5870, "error": "ConnectionResetError: [WinError 10054] …" }
]
```

**This was a real bug in `src/facets.rs`, not a dataset problem, and it is now fixed.** Root
cause, in `split_compound_sentence`: a sentence containing `"also and "` matched the shorter
`" and "` *inside* the longer `" also "` delimiter. `" and "` is registered first in `DELIMS`, and
the old one-sided overlap test (`pos >= p && pos < p + l`) only rejected a new match contained in
an **earlier** one — so when `" also "` was found later, it was wrongly kept. Sorting then placed
the `" also "` boundary (`pos 326`) after a `" and "` candidate at `331`, and the right-hand slice
for the earlier candidate computed `[332..331]` → `slice index starts at 332 but ends at 331`,
killing the daemon mid-ingest.

Three fixes landed in `src/facets.rs`:

1. **ASCII-only lowercasing** — `remaining.to_ascii_lowercase()` instead of
   `remaining.to_lowercase()`. Every `DELIMS` entry is lowercase ASCII, so ASCII-only folding
   preserves the 1-to-1 byte-index invariant for **all** Unicode input. Full Unicode lowercasing
   can change byte length (Turkish `'İ'` → two code points), which desynchronizes delimiter
   offsets from the original string.
2. **Symmetric interval overlap** — `pos < p + l && p < pos + delim.len()` replaces the one-sided
   containment test, so an enclosing match found later in `DELIMS` is also rejected.
3. **Guarded slice bounds** — `next_pos` is clamped with `.max(pos + dlen)` before slicing
   `remaining[pos + dlen..next_pos]`.

Two regression tests were added
(`split_compound_sentence_handles_nested_also_and_overlap`,
`split_compound_sentence_preserves_indices_for_multibyte_uppercase`) covering `"also and "`,
`", also, "`, a repeated long sentence, `"İstanbul is huge and I live in Berlin"`, and other
multi-byte uppercase input.

**Verification after the fix**: both previously poisoned documents were re-ingested through the
compiled release daemon as their *full session corpora* — `sharegpt_mWhypBl_0` (**50/50**
sessions, `0` poisoned, `0` errors, `0` restarts) and `sharegpt_GcMTqnA_5` (**53/53**, `0`
poisoned, `0` errors, `0` restarts) — with the daemon alive and answering recall before and after
each, and **zero panics**.

> **Reproducibility note.** `artifacts/official_longmemeval_results.json` is left exactly as the
> original run wrote it — including `poisoned_daemon_docs: 2` — so the published table above is
> the honest output of the run that produced it. The fix means a re-run would ingest those two
> sessions instead of dropping them; that re-run has **not** been performed, so the numbers above
> are unchanged and the 2 documents are still excluded from them. The `71` empty-text skips are
> the official corpus's empty user-turn joins, which the daemon rejects and which official
> BM25/dense handle by scoring `0`; they are reported, not papered over.

> **The v5 re-run confirms the fix.** The 2026-12-05 `memory-arch-v5-pure` run over the same 500
> questions ingested `23,796` items with **`errors: 0`, `poisoned_daemon_docs: 0`,
> `daemon_restarts: 0`** — both previously poisoned sessions (`sharegpt_mWhypBl_0`,
> `sharegpt_GcMTqnA_5`) went in cleanly. The `71` empty-text skips are unchanged because they are
> a property of the corpus, not of the daemon. The v4 block is kept verbatim as the honest output
> of the run that produced it; the v5 block is the after-fix state.

---

### Deterministic 130-QA stratified slice — all 5 systems (112 evaluable)

The 428-question view is dominated by task types where every system already saturates. This slice
tests the opposite: **all `30` `single-session-preference` plus the first `20` of each other task
type, ordered by original dataset index** — deterministic, no cherry-picking. `18` of the 130 have
no scorable correct-doc set, leaving **`112` evaluable**.

#### All 130 questions

| System | Recall_Any@1 | Recall_Any@5 | Recall_Any@10 | Recall_All@10 | NDCG@5 | NDCG@10 | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat-bm25` | 0.561538 | 0.753846 | 0.769231 | 0.846154 | 0.641919 | 0.654336 | 9.202 | 14.670 |
| `flat-dense` | 0.630769 | 0.761538 | 0.823077 | 0.923077 | 0.685117 | 0.711522 | 4311.992 | 5812.988 |
| `memory-arch-v4` | 0.692308 | 0.807692 | 0.823077 | 0.930769 | 0.752778 | 0.765322 | **5.648** | **20.354** |
| `memory-arch-v5-pure` | 0.707692 | 0.815385 | 0.823077 | 0.930769 | 0.747853 | 0.758583 | 15.157 | 31.177 |
| **`memory-arch-v5-hybrid`** | **0.730769** | **0.823077** | **0.846154** | **0.961538** | **0.765239** | **0.780142** | 23.447 | 44.524 |

#### 112 evaluable

| System | Recall_Any@1 | Recall_Any@5 | Recall_Any@10 | Recall_All@10 | NDCG@5 | NDCG@10 | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat-bm25` | 0.651786 | 0.875000 | 0.892857 | 0.821429 | 0.745084 | 0.759498 | 9.028 | 13.564 |
| `flat-dense` | 0.732143 | 0.883929 | 0.955357 | 0.910714 | 0.795225 | 0.825874 | 4280.242 | 5427.090 |
| `memory-arch-v4` | 0.803571 | 0.937500 | 0.955357 | 0.919643 | 0.873760 | 0.888320 | **5.323** | **20.336** |
| `memory-arch-v5-pure` | 0.821429 | **0.946429** | 0.955357 | 0.919643 | 0.868044 | 0.880498 | 10.983 | 30.690 |
| **`memory-arch-v5-hybrid`** | **0.848214** | **0.955357** | **0.982143** | **0.955357** | **0.888223** | **0.905521** | 22.803 | 44.491 |

On the 112 evaluable questions `v5-hybrid` is best on **every column** — including
`Recall_Any@10 0.982143` (vs `flat-dense` `0.955357`) and `Recall_All@10 0.955357` (vs `0.910714`).
It is still `2.08×` slower than `v5-pure` at P50 (`22.803` vs `10.983 ms`), the tradeoff for
routing through the embedding service.

#### Per task type, 112 evaluable — NDCG@10

| Task type | n | `flat-bm25` | `flat-dense` | `v4` | `v5-pure` | `v5-hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `single-session-user` | 20 | 0.918068 | 0.736836 | **1.000000** | 0.981546 | 0.981546 |
| `single-session-assistant` | 2 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| **`single-session-preference`** | **30** | 0.583669 | 0.793997 | 0.721195 | 0.740344 | **0.804600** |
| `multi-session` | 20 | 0.637730 | 0.879674 | 0.844127 | 0.823731 | 0.867968 |
| `knowledge-update` | 20 | 0.899304 | 0.845265 | **0.987500** | 0.978273 | 0.978273 |
| `temporal-reasoning` | 20 | 0.822582 | 0.872123 | **0.961170** | 0.936721 | 0.936232 |

Recall_Any@10 for the same rows (order above): `1.000000`/`1.000000`/`0.733333`/`0.900000`/
`1.000000`/`0.900000` for `flat-bm25`; `0.900000`/`1.000000`/`0.933333`/`1.000000`/`1.000000`/
`0.950000` for `flat-dense`; `1.000000`/`1.000000`/`0.833333`/`1.000000`/`1.000000`/`1.000000`
for v4, v5-pure and v5-hybrid alike except `single-session-preference`, where v5-hybrid is
`0.933333` and v5-pure is `0.833333`.

**The preference gap closes.** On all `30` `single-session-preference` questions `v5-hybrid`
**beats `flat-dense` on NDCG@10 (`0.804600` vs `0.793997`)** and **ties it on R@5 / R@10
(`0.833333` / `0.933333`)** — the exact rows where `v5-pure` loses on the 428-question view. It does
this at **`24.875 ms` P50 vs `flat-dense`'s `4,235.676 ms` — `170×` faster**, and lifts
`Recall_Any@1` from `v5-pure`'s `0.500000` to `0.566667`.

The honest counterpoint: `v5-hybrid` **gives back** ordering quality on `temporal-reasoning`
(`0.936232` vs `v4`'s `0.961170`) and `knowledge-update` (`0.978273` vs `0.987500`) at `n=20` each,
and on `multi-session` (`0.867968` vs `flat-dense`'s `0.879674`). The hybrid is not uniformly
better — it trades depth-10 ordering on two saturated types for the preference gain.

> **Timing caveat — SHA-256 session embedding cache.** The 130-QA hybrid run ingests through a
> shared embedding cache keyed by text SHA-256. The artifact records `encoded_texts: 5768`,
> `cache_hits: 465`, `unique_texts_cached: 5768` and `encode_ms_total: 623,227.355 ms`. The ingest
> timing therefore reflects **cache-warm** behaviour for the `465` repeat-encoded sessions, not a
> cold start. Query latency (`P50`/`P95`) is unaffected — it is per-query embedding plus fusion.
> A cold re-run should expect higher ingest time, not different retrieval metrics.

`v5-hybrid` recorded `errors: 0`, `poisoned_daemon_docs: 0`, `daemon_restarts: 0` across the slice,
with `poisoned_documents: []`.

---

## 2b. Official LoCoMo-10 — Full 1,540-QA Head-to-Head

**Dataset**: the unmodified `snap-research/locomo` ten-conversation set — `10` conversations,
**`1,540` answerable Category 1-4 questions**. The `446` Category 5 adversarial questions are
excluded from scoring and reported explicitly. Source of truth for the numbers below is
**`artifacts/locomo10_results.json`**; the vendor `locomo10.json` SHA-256 and the CRLF/LF proof are
in `MANIFEST.json` (Section 1).

**Fairness**: every system ingests the identical text `[<session_date>] <speaker>: <text>`
(`speaker: text` when no date); Memory Arch additionally receives `speaker=` and the parsed
`at=` timestamp. `1,540` queries per system, all five local, `$0` API cost.

### All 5 local systems — R@5 / R@10 / MRR@10 / Ans@5

| System | R@5 | R@10 | MRR@10 | Ans@5 | Ingest ms/turn | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `openclaw_flat_keyword` | 0.554545 | 0.636364 | 0.430149 | 0.214935 | **0.026391** | 5.103 | 7.379 |
| `dense_vector_rag` | 0.418182 | 0.509091 | 0.282860 | 0.153247 | 12.523301 | 17.026 | 23.097 |
| `dense_cross_encoder_rerank` | 0.559091 | 0.592857 | 0.479628 | 0.211039 | 12.523301 | 428.837 | 571.254 |
| `memory_arch_v5_pure_rust` | 0.651948 | 0.727922 | **0.515537** | 0.235714 | 4.622573 | **3.596** | **6.144** |
| **`memory_arch_v5_hybrid_dense`** | **0.661688** | **0.735714** | 0.513047 | **0.238961** | 17.252836 | 20.788 | 29.987 |

`v5_hybrid_dense` **wins R@5 (`0.661688`) and R@10 (`0.735714`)** and leads `Ans@5` (`0.238961`).
`v5_pure_rust` **wins MRR@10 (`0.515537`)** — so the hybrid surfaces slightly more gold turns inside
the top-10 while `v5_pure` places its first hit marginally higher on average. That split is real
and is left visible rather than averaged away. The pure-Rust path is also **`5.8×` faster** at P50
than the hybrid (`3.596` vs `20.788 ms`).

### Per-category R@5 / R@10

| System | Cat 1 (n=282) | Cat 2 (n=321) | Cat 3 (n=96) | Cat 4 (n=841) |
|---|---|---|---|---|
| `openclaw_flat_keyword` | 0.372340 / 0.510638 | 0.629283 / 0.707165 | 0.302083 / 0.333333 | 0.615933 / 0.686088 |
| `dense_vector_rag` | 0.372340 / 0.485816 | 0.482866 / 0.579439 | 0.229167 / 0.291667 | 0.430440 / 0.514863 |
| `dense_cross_encoder_rerank` | 0.549645 / 0.592199 | 0.613707 / 0.635514 | 0.260417 / 0.333333 | 0.575505 / 0.606421 |
| `memory_arch_v5_pure_rust` | 0.535461 / 0.638298 | 0.691589 / 0.760125 | 0.375000 / 0.427083 | 0.707491 / 0.780024 |
| **`memory_arch_v5_hybrid_dense`** | **0.556738 / 0.645390** | 0.688474 / **0.785047** | **0.395833 / 0.437500** | **0.717004 / 0.781213** |

Cat 3 (multi-hop / inference) is where the gap is widest: `v5_hybrid_dense` at `0.395833 / 0.437500`
against `dense_cross_encoder_rerank`'s `0.260417 / 0.333333` and `openclaw_flat_keyword`'s
`0.302083 / 0.333333`. Cat 4 (temporal, `n=841` — over half the corpus) is the highest-weight row
and `v5_hybrid_dense` leads it at `0.717004 / 0.781213`.

### Preserved v4 reference (same artifact, same protocol)

| System | R@5 | R@10 | MRR@10 | Ans@5 | Ingest ms/turn | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `memory_arch_v4_pure_rust` | 0.643506 | 0.714935 | 0.508275 | 0.231169 | 10.760113 | 3.227 | 8.144 |

So the v4 → v5 pure-Rust step is `+0.008442` R@5 (`0.643506` → `0.651948`), `+0.012987` R@10
(`0.714935` → `0.727922`), `+0.007262` MRR@10 (`0.508275` → `0.515537`) and `+0.004545` Ans@5
(`0.231169` → `0.235714`), while ingest got **faster** (`10.760113` → `4.622573 ms/turn`).

### Preserved 40-QA live-Jev stratified slice (`v4_reference.stratified_40_live_jev`)

`10` QAs per Category 1-4, re-queried with `force_jev=True` against a `VACUUM INTO` hot copy of the
fully-ingested pure database — **zero redundant ingest spend**. `80` live calls, `0` cache hits,
`0` recall errors, **`$0.011064102`** against a `$0.08` ceiling.

| System | R@5 | R@10 | MRR@10 | Ans@5 | P50 ms |
|---|---:|---:|---:|---:|---:|
| `openclaw_flat_keyword` | 0.425 | 0.475 | 0.295417 | 0.025 | 3.004 |
| `dense_vector_rag` | 0.250 | 0.325 | 0.172292 | 0.050 | 12.378 |
| `dense_cross_encoder_rerank` | 0.425 | 0.425 | 0.387500 | 0.050 | 293.798 |
| `memory_arch_v4_pure_rust` | 0.475 | 0.575 | 0.391349 | 0.050 | **2.506** |
| **`memory_arch_v4_live_jev`** | **0.550** | **0.550** | **0.520833** | 0.050 | 437.387 |

On `40` queries one QA is worth `0.025`, so read these rows as directional, not precise. Live Jev
raises MRR@10 from `0.391349` to **`0.520833`** and R@5 from `0.475` to **`0.550`**. This slice is
**v4-only** — it is the preserved reference, not a v5 measurement.

---

## 3. Real Installed OpenClaw Head-to-Head

**Vendor**: **OpenClaw 2026.11.6 (`06afb10`)** — the real installed binary, driven through its
own CLI, not a reimplementation. The run used an isolated profile
(`profile: memarch-official-eval`, state dir `~/.openclaw-memarch-official-eval`) so the user's
own OpenClaw state was never touched. Backend is OpenClaw's **`memory-core`** (builtin SQLite
**FTS5**, local, no embedding provider). Cleanup confirms `profile_removed: true`,
`sqlite_removed: true`.

`openclaw memory status --json`, verbatim (pre-index baseline — empty store):

```json
[{"agentId":"main","status":{"backend":"builtin","files":0,"chunks":0,"dirty":true,
 "provider":"none","requestedProvider":"none","sources":["memory","sessions"],
 "cache":{"enabled":true,"entries":0,"maxEntries":50000},
 "fts":{"enabled":true,"available":false},
 "vector":{"enabled":false,"index":{"state":"empty"}}}}]
```

After indexing `conv-26`, the same call reports `files: 19`, `chunks: 56`,
`storage.databaseBytes: 995328`, `fts: {"enabled": true, "available": true}`,
`sourceCounts[0]: {"source":"memory","files":19,"chunks":56,"chunkBytes":74402}`. CLI startup
baseline was `891.892 ms`, which is why per-question OpenClaw cost is dominated by process
startup + index, not ranking.

### LoCoMo `conv-26` — unmodified `snap-research/locomo`, 20 QAs

**Dataset**: `research/locomo10.json`, SHA-256
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` — the `conv-26` sample,
`19` sessions / `419` turns, session granularity. The slice is **5 QAs per category 1–4 = 20**,
selected deterministically (`search wall 27135 ms ≥ 5000 ms → 20-QA stratified slice`). Both
systems get the same `SEARCH_WINDOW = 80`.

| Metric | OpenClaw `memory-core` (FTS5) | Memory Arch v4 |
|---|---:|---:|
| Recall_Any@5 | 0.800 | 0.800 |
| Recall_Any@10 | 0.800 | 0.800 |
| Recall_All@5 | 0.750 | 0.750 |
| Recall_All@10 | 0.800 | 0.800 |
| NDCG@5 | 0.628440 | **0.741218** |
| NDCG@10 | 0.629820 | **0.730737** |
| MRR@10 | 0.589167 | **0.716667** |
| Index (once) | 31,000.602 ms | 3,972.600 ms |
| Index, net of CLI startup | 30,108.710 ms | 3,972.600 ms |
| Search P50 | 26,671.378 ms | **22.076 ms** |
| Search P95 | 27,821.226 ms | **27.280 ms** |
| Errors | 0 | 0 |

Per category (`Recall_Any@5`), OpenClaw / Memory Arch: Cat 1 `0.6 / 0.6`, Cat 2 `1.0 / 1.0`,
Cat 3 `0.6 / 0.6`, Cat 4 `1.0 / 1.0`. The ranking separation is in *ordering quality* (NDCG,
MRR) and in latency, not in hit rate — both systems surface the right session, Memory Arch puts
it closer to rank 1 and does it ~1,200× faster on search.

### `xiaowu0162/longmemeval-cleaned` — 12 QAs

Same protocol on the LongMemEval cleaned set, sliced to **12 questions (2 per task type)**
(`per-question OpenClaw index+search 58904 ms ≥ 20000 ms → 12 questions`). Probe question
`e47becba`: `index_ms 32346.623`, `search_ms 26557.612`.

| Metric | OpenClaw `memory-core` (FTS5) | Memory Arch v4 |
|---|---:|---:|
| Recall_Any@5 | 0.916667 | **1.000000** |
| Recall_Any@10 | 0.916667 | **1.000000** |
| Recall_All@5 | 0.833333 | **0.916667** |
| Recall_All@10 | 0.833333 | **0.916667** |
| NDCG@5 | 0.847420 | **0.955622** |
| NDCG@10 | 0.848622 | **0.941585** |
| MRR@10 | 0.833333 | **0.944444** |
| Index | 40,050.252 ms | 7,892.571 ms |
| Index, net of CLI startup | 39,158.360 ms | 7,892.571 ms |
| Search P50 | 29,307.798 ms | **14.878 ms** |
| Search P95 | 37,361.042 ms | **35.034 ms** |
| Errors | 0 | 0 |

Per task type, OpenClaw ties Memory Arch on `single-session-assistant`, `knowledge-update`, and
`temporal-reasoning` at @5, and loses `single-session-preference` (`0.5` vs `1.0` Recall_Any).

### Published `lancedb/locomo-eval` end-to-end context (external, not measured here)

The OpenClaw ecosystem's own published end-to-end LoCoMo evaluation — `lancedb/locomo-eval` —
reports **`52%` / `76%` / `80%`**. This is an **end-to-end answer-quality** metric (an LLM
generates and is judged), whereas everything in the tables above is **retrieval-only**
(Recall/NDCG/MRR over ground-truth session ids). They are not the same measurement and must not
be placed in one column: a 52% end-to-end score and a 0.80 Recall@5 measure different stages of
the pipeline. Cited here only as the public context for what the `memory-lancedb` backend scores
when an LLM is in the loop.

---

## 4. Official `openai/mrcr` vs Meta Muse & OpenAI

**Corpus**: the unmodified `openai/mrcr` parquet shards `2needle_0`, `4needle_0`, `8needle_0`
(400 rows each). Deterministic slice: **50 rows per shard = 150**, sorted by `n_chars` ascending
and evenly spaced. Schema verified `400/400` rows on the `2needle` shard: *the answer text appears
at message index `desired_msg_index + 1`*. Protocol: index every message except the final user
query as `(user, assistant)` turn-pair chunks with verbatim text.

**Official MRCR score**: `difflib.SequenceMatcher` ratio of stripped prediction vs stripped
answer, reported both top-1 and **best-of-5** (the max over the top-5 retrieved chunks).

### 150-row slice summary

| System | recall@1 | recall@5 | MRR@5 | recall@1 (excl-preamble) | recall@5 (excl-preamble) | MRR@5 (excl-preamble) | MRCR top-1 | **MRCR best-of-5** | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flat-bm25` | 0.0 | 0.320000 | 0.121000 | 0.146667 | 0.353333 | 0.220556 | 0.008330 | **0.341138** | 78.664 | 324.034 |
| `memory-arch-v4` | 0.0 | 0.733333 | 0.254778 | 0.220000 | 0.820000 | 0.440111 | 0.009509 | 0.724321 | 12.358 | 38.266 |
| **`memory-arch-v5`** | **1.000000** | **1.000000** | **1.000000** | **1.000000** | **1.000000** | **1.000000** | **0.937355** | **0.937909** | 34.342 | 67.700 |

**`v5` retrieves the needle chunk at rank 1 on all `150` rows** — `recall@1`, `recall@5` and
`MRR@5` are all exactly `1.000000`, in both the raw and `excl-preamble` views. Since rank 1 is
always the needle, `excl-preamble` cannot move it: the preamble hit rate is irrelevant when the
needle is already first.

**The MRCR similarity scores are different from retrieval.** `MRCR top-1 = 0.937355` and
`MRCR best-of-5 = 0.937909` are the `difflib.SequenceMatcher` ratios of the retrieved chunk text
against the gold answer — the `0.000554` gap between them is the single row where rank 1 is not
the best-overlap chunk. Against v4 this is `+0.927846` top-1 (`0.009509` → `0.937355`) and
`+0.213588` best-of-5 (`0.724321` → `0.937909`).

Ingest: `64,872` chunks at `12.581 ms/chunk` (`830,964.648 ms` total, down from v4's `17.672` /
`1,140,009.267 ms`), `0` empty-text skips, **`0` poisoned daemon docs, `0` restarts, `0` errors**,
`$0` API cost. v5 query P50 is `34.342 ms` vs v4's `12.358 ms` — the recall gain costs latency.

### Per-shard (n = 50 each)

| Shard | System | recall@1 | recall@5 | MRCR top-1 | MRCR best-of-5 |
|---|---|---:|---:|---:|---:|
| 2needle | `flat-bm25` | 0.000000 | 0.400000 | 0.007400 | 0.407488 |
| 2needle | **`memory-arch-v5`** | **1.000000** | **1.000000** | **0.948725** | **0.948896** |
| 4needle | `flat-bm25` | 0.000000 | 0.340000 | 0.008180 | 0.367107 |
| 4needle | **`memory-arch-v5`** | **1.000000** | **1.000000** | **0.930371** | **0.931152** |
| 8needle | `flat-bm25` | 0.000000 | 0.220000 | 0.009410 | 0.248817 |
| 8needle | **`memory-arch-v5`** | **1.000000** | **1.000000** | **0.932970** | **0.933679** |

`v5` holds `1.000000` recall on **all three shards** — the 8-needle shard, where v4 fell to `0.38`
recall@5, is now perfect on retrieval. The residual `0.937909` best-of-5 aggregate is a *text
similarity* shortfall, not a retrieval miss: the right chunk is returned, and `difflib` scores its
verbatim text at `~0.93` against the gold span. The 8needle shard scores lowest (`0.933679`),
which is consistent with needles sitting inside longer, more distant chunks.

### The preamble caveat, stated plainly

Chunk index `0` is the `~15K`-char few-shot **preamble**, not a real turn. `flat-bm25` retrieves it
in its top-5 on `100%` of rows (`preamble_chunk_top5_rate = 1.000`); `memory-arch-v5` on `84%`
(`0.840`). That is why the `*_excl_preamble` columns exist, and why they matter more for `flat-bm25`
(whose raw `recall@5 0.320000` includes preamble hits) than for `v5`: **`v5`'s needle is rank 1 on
every row, so excluding the preamble cannot lower its score.** v4's advantage similarly held in
both views (`recall@5 0.733333 → 0.820000` excluding preamble), so the v4 win was not a preamble
artifact, and v5's is not either. Both views are reported rather than only the flattering one.

### Context token compression

Measured with `tiktoken:cl100k_base`, definition
`mean(retrieved_top1_tokens / full_prompt_tokens)`:

| System | Mean full-prompt tokens | Mean retrieved-top-1 tokens | Ratio | **Compression** |
|---|---:|---:|---:|---:|
| `flat-bm25` | 166,181.93 | 2,127.19 | 0.03872832 | 96.13% |
| `memory-arch-v4` | 166,181.93 | 2,100.44 | 0.03824414 | 96.2% |
| **`memory-arch-v5`** | 166,181.93 | **394.84** | **0.00759284** | **99.24%** |

So `v5` answers from **`394.84` tokens instead of `166,181.93`** — a **`99.24%`** context reduction
(`1 − 0.00759284`) — while scoring **`0.937909`** best-of-5 MRCR similarity against `flat-bm25`'s
`0.341138` and v4's `0.724321`. The `4.95×` reduction in retrieved tokens versus v4 (`2,100.44` →
`394.84`) is where the similarity gain comes from: the ranking is tight enough that a much smaller
chunk still contains the needle.

### Published vendor figures (external; different measurement)

These are the vendors' own published numbers. **They are not the same benchmark**: the local
table above measures *retrieval into a fixed context window*; the rows below are full-window
long-context attention (the model reads the whole 1M-token window, no retrieval step).

| System | Published figure | What it measures |
|---|---|---|
| **Meta Muse Spark 1.3** | `98.5%` / `98.1%` | Full-window attention over the needle context; no retrieval stage |
| **GPT-5.6 Sol** | `91.5%` / `73.8%` | Full-window attention over the needle context; no retrieval stage |

The honest distinction: a full-window model at `98.5%` is doing a **different job** than a
retriever at `0.7243` best-of-5. The former pays `166K` tokens of context per query; the latter
pays `~2,100` and hands the model a 5-chunk window. The local numbers show the retrieval stack is
strong enough to make that trade defensible; they do **not** show Memory Arch beats a 1M-window
model at reading a full window, because it never reads a full window.

---

## 5. Meta Muse / OpenAI `dots` Status & Independent `personalagentbench`

### `personal-agent-bench` published Muse rows (verbatim)

From `personalagentbench/personal-agent-bench` (`results.csv` + `scorecard.json`, both
SHA-256-pinned in the manifest). Reproduced verbatim, **not** produced by this harness:

| Batch | As of | Product | Status | Rate | 95% CI | Runs |
|---|---|---|---|---:|---|---:|
| `october` | 2026-10-11 | **Muse** | usable | **58%** | **36% – 77%** | 19 |
| `october-other-run-1012-main` | 2026-10-12 | Muse | usable | 21% | 11% – 36% | 39 |
| `october-other-run-1014-main` | 2026-10-14 | Muse | usable | 33% | 10% – 70% | 6 |

The headline **`58%` [36–77%]** is the `october` batch. It is a **task-success rate with a wide
confidence interval on `19` runs**, scored by an independent third party on a different task than
any table in this document, and it is reported with its interval rather than as a point estimate.
The task brief's **`19%` [13–25%] Sep batch** figure describes the same benchmark's earlier
batch; the local artifact's closest September-era rows are the `21%` [11–36%] and `33%`
[10–70%] October-other batches above, so read the Sep figure as the benchmark's own published
history rather than something derived here.

`scorecard.json` caveat, verbatim: *"First task-run results are in, and they are printed with
their intervals and their sample sizes rather than as a ranking."*

### Meta `Active Memory` (`90%`) and `PSI` (`47%` / `59.1%`) — private eval scope

Meta's **`Active Memory`** headline (`90%`) and **`PSI`** (`47%` / `59.1%`) are **private,
non-reproducible evaluations**. No dataset, no split, no scorer, and no per-item output is
published, so there is nothing to download, re-run, or audit. They are listed here to be explicit
about *why* they are absent from every measured table: a number with no inspectable harness cannot
be reproduced, and reproducing is the whole point of this document.

### OpenAI `dots` — status

OpenAI's **`dots`** publishes **`OSWorld 2.0 = 72.6%`**, which is a **computer-use / agentic
task-success** benchmark — not memory retrieval. `dots` has **no public standalone memory
benchmark** and **no inspectable memory API** (no endpoint, schema, or dataset to query). Its
memory behaviour is internal to the product. Consequently there is no reproducible memory number
to place beside the tables above, and none is invented.

---

## Reproduce

```bash
cd memory-arch-rs

# Provenance (commit SHAs, porcelain, dataset hashes, CRLF proof)
python benchmarks/official_runners/build_manifest.py

# LongMemEval: 500-QA session + 60-QA turn granularity + 130-QA hybrid slice
python benchmarks/official_runners/run_longmemeval_official.py

# LoCoMo-10: full 1,540-QA 5-system table + preserved v4 reference
python benchmarks/locomo10_head_to_head.py --out-json artifacts/locomo10_results.json

# Installed OpenClaw head-to-head (isolated --profile; requires the real openclaw CLI)
python benchmarks/official_runners/run_real_openclaw_head_to_head.py

# OpenAI MRCR 150-row slice (+ the personal-agent-bench reference snapshot)
python benchmarks/official_runners/run_openai_mrcr_official.py
```

Build and test gate for all of the above (after the `src/facets.rs` fix):

```bash
cargo build --release --all-targets   # 0 errors, 0 warnings
cargo test                            # 160 passed, 0 failed, 1 ignored
```

Test breakdown: `124` lib (including all `v5` channel, temporal, ordinal, consolidation and
embedder tests) + `5` real-TCP HTTP E2E + `2` subprocess stdio MCP E2E + `29` integration
(`live_jev_e2e` is the one ignored test).

> **Note on `async_ingest_returns_fast_and_flush_applies_jev_enrichment`.** This integration test
> asserts foreground ingest returns in `< 15 ms` while the mock Jev sleeps `40 ms` per call. On a
> contended machine it can exceed that budget and fail despite correct behaviour — observed
> `29.07 ms` during one full-suite run, then `7.69 ms` and `4.59 ms` when re-run in isolation. It
> is a timing assertion, not a logic failure; the suite is green on re-run.
