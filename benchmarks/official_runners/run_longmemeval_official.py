#!/usr/bin/env python3
"""LongMemEval official head-to-head benchmark.

Compares three systems on the FULL 500-question `longmemeval_s_cleaned` set using the
UNMODIFIED official LongMemEval retrieval/evaluation code from
`benchmarks/official_vendors/LongMemEval` (cloned verbatim; never edited on disk):

  1. ``flat-bm25``          - official ``BM25Okapi`` over whitespace-split user-turn text.
  2. ``flat-dense``         - local ``sentence-transformers/multi-qa-MiniLM-L6-cos-v1`` cosine.
  3. ``memory-arch-v4``     - Memory Arch v4 pure-Rust daemon over the SDK client.
  4. ``memory-arch-v5-pure``- v5 daemon, identical verbatim text, batched transport.
  5. ``memory-arch-v5-hybrid``- v5 daemon fed the dense model's embeddings (130-QA slice).

``--reuse-baselines`` loads a prior results JSON so already-measured rows
(flat-bm25/flat-dense/memory-arch-v4) are carried over verbatim instead of recomputed.

Session metrics come from ``eval_utils.evaluate_retrieval`` and turn-level metrics from
``eval_utils.evaluate_retrieval_turn2session``. Corpus construction follows official
``run_retrieval.process_item_flat_index`` exactly: at session granularity each session's
user turns are joined with a single space, and ``answer_*`` ids whose user turns all have
``has_answer == False`` are rewritten to ``noans_*`` (this is how the official harness
excludes abstention targets from ``correct_docs``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'benchmarks' / 'official_vendors'
LME_DIR = VENDOR / 'LongMemEval'
DATASET = VENDOR / 'datasets' / 'longmemeval' / 'longmemeval_s_cleaned.json'

DENSE_MODEL = 'sentence-transformers/multi-qa-MiniLM-L6-cos-v1'
WEIGHT_FILES = ('model.safetensors', 'pytorch_model.bin', 'model.ot', 'pytorch_model.bin.index.json')

TASK_TYPES = [
    'single-session-user',
    'single-session-assistant',
    'single-session-preference',
    'multi-session',
    'knowledge-update',
    'temporal-reasoning',
]
METRIC_KS = (1, 5, 10)

# Forced offline so a missing cache fails fast instead of waiting on network timeouts.
# Only a caller that did NOT set these flags itself may fall back to a live Hub download.
_HF_OFFLINE_PRESET = any(
    os.environ.get(key) for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

sys.path.insert(0, str(ROOT / 'sdk' / 'python'))
try:
    from memory_arch_client import MemoryArchClient
except Exception as exc:  # pragma: no cover
    MemoryArchClient = None
    _CLIENT_ERR = exc
else:
    _CLIENT_ERR = None


def load_official_eval_utils():
    """Import the UNMODIFIED official eval_utils via an in-memory NumPy 2.x shim.

    ``numpy.asfarray`` was removed in NumPy 2.0; the official ``dcg`` helper still calls it.
    We alias it in memory only - ``eval_utils.py`` is never touched on disk.
    """
    import numpy as np

    if not hasattr(np, 'asfarray'):
        np.asfarray = lambda a, *args, **kwargs: np.asarray(a, dtype=float)  # noqa: E731
    sys.path.insert(0, str(LME_DIR))
    from src.retrieval.eval_utils import (  # noqa: F401
        evaluate_retrieval,
        evaluate_retrieval_turn2session,
    )

    return evaluate_retrieval, evaluate_retrieval_turn2session


def eprint(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


_TORCH_DEVICE: str | None = None


def resolve_torch_device() -> str:
    """Pick the encoder device: env override, else CUDA when torch can see a GPU."""
    global _TORCH_DEVICE
    if _TORCH_DEVICE is not None:
        return _TORCH_DEVICE
    override = os.environ.get('MEMORY_ARCH_BENCH_DEVICE', '').strip()
    if override:
        _TORCH_DEVICE = override
        return _TORCH_DEVICE
    try:
        import torch
    except Exception:  # pragma: no cover - torch absent means CPU-only install
        _TORCH_DEVICE = 'cpu'
        return _TORCH_DEVICE
    try:
        _TORCH_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:  # pragma: no cover - broken driver/CUDA runtime
        _TORCH_DEVICE = 'cpu'
    return _TORCH_DEVICE


def device_batch_size(cpu_default):
    """Wide batches saturate an L4/T4 GPU; CPU keeps its exact existing batch size."""
    return 128 if resolve_torch_device() == 'cuda' else cpu_default


def gpu_batch_kwargs():
    """Only on CUDA, widen the batch; on CPU the caller keeps SentenceTransformer's default."""
    return {'batch_size': 128} if resolve_torch_device() == 'cuda' else {}


def allow_hub_network() -> None:
    """Lift the offline flags this module set, so a cold cache can download."""
    if _HF_OFFLINE_PRESET:
        return
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ.pop(key, None)
    try:
        import huggingface_hub.constants as hub_constants

        hub_constants.HF_HUB_OFFLINE = False
    except Exception:  # pragma: no cover - optional deps
        pass
    try:
        import transformers.utils.hub as transformer_hub

        transformer_hub.TRANSFORMERS_OFFLINE = False
    except Exception:  # pragma: no cover - optional deps
        pass


# --------------------------------------------------------------------------------------------
# Official corpus construction
# --------------------------------------------------------------------------------------------


def official_session_corpus(item):
    """Replicate official ``process_item_flat_index`` at session granularity."""
    corpus, ids, timestamps = [], [], []
    for sess_id, sess_entry, ts in zip(
        item['haystack_session_ids'], item['haystack_sessions'], item['haystack_dates']
    ):
        text = ' '.join(interact['content'] for interact in sess_entry if interact['role'] == 'user')
        cur_id = sess_id
        user_turns = [x for x in sess_entry if x['role'] == 'user']
        if 'answer' in sess_id and all(not t['has_answer'] for t in user_turns):
            cur_id = sess_id.replace('answer', 'noans')
        corpus.append(text)
        ids.append(cur_id)
        timestamps.append(ts)
    return corpus, ids, timestamps


def official_turn_corpus(item):
    """Replicate official ``process_item_flat_index`` at turn granularity (user turns only)."""
    corpus, ids, timestamps = [], [], []
    for sess_id, sess_entry, ts in zip(
        item['haystack_session_ids'], item['haystack_sessions'], item['haystack_dates']
    ):
        for i_turn, turn in enumerate(sess_entry):
            if turn['role'] != 'user':
                continue
            corpus.append(turn['content'])
            turn_id = f'{sess_id}_{i_turn + 1}'
            if 'answer' in sess_id:
                assert 'has_answer' in turn
                if not turn['has_answer']:
                    turn_id = turn_id.replace('answer', 'noans')
            ids.append(turn_id)
            timestamps.append(ts)
    return corpus, ids, timestamps


def correct_docs_from_ids(corpus_ids):
    return list(set(doc_id for doc_id in corpus_ids if 'answer' in doc_id))


# --------------------------------------------------------------------------------------------
# Retrievers
# --------------------------------------------------------------------------------------------


def bm25_rankings(corpus, query):
    """Official ``flat-bm25``: BM25Okapi over ``doc.split(" ")`` and ``query.split(" ")``."""
    from rank_bm25 import BM25Okapi

    tokenized = [doc.split(' ') for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.split(' '))
    import numpy as np

    return list(np.argsort(scores)[::-1])


def hf_snapshot_dir(repo_id: str):
    hub = Path.home() / '.cache' / 'huggingface' / 'hub'
    snaps = hub / f'models--{repo_id.replace("/", "--")}' / 'snapshots'
    if not snaps.is_dir():
        return None, []
    matches = []
    for cand in snaps.iterdir():
        if not cand.is_dir() or not (cand / 'config.json').is_file():
            continue
        if not any((cand / n).is_file() for n in WEIGHT_FILES):
            continue
        matches.append(cand)
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return (matches[0] if matches else None), matches


def load_dense_model():
    from sentence_transformers import SentenceTransformer

    device = resolve_torch_device()
    eprint(f'dense model: device={device}')
    snap, all_snaps = hf_snapshot_dir(DENSE_MODEL)
    if snap is not None:
        return SentenceTransformer(str(snap), device=device), f'snapshot:{snap}'
    try:
        return (
            SentenceTransformer(DENSE_MODEL, device=device, local_files_only=True),
            f'hub:{DENSE_MODEL}',
        )
    except Exception as exc:
        # Cold Colab/fresh box: no local cache at all. Download from the Hub instead of crashing.
        eprint(f'dense model: no local cache ({exc}); resolving from HuggingFace Hub')
        allow_hub_network()
        return SentenceTransformer(DENSE_MODEL, device=device), f'hub-online:{DENSE_MODEL}'


class DenseRanker:
    def __init__(self, model):
        self.model = model
        self._cache = {}

    def encode(self, docs):
        # Corpus is identical across questions within a dataset item but differs per item;
        # cache by content hash to avoid recomputation on the turn slice.
        key = hashlib.sha256('\x00'.join(docs).encode('utf-8', 'surrogatepass')).hexdigest()
        if key not in self._cache:
            self._cache[key] = self.model.encode(
                docs,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                **gpu_batch_kwargs(),
            )
        return self._cache[key]

    def rank(self, corpus, query):
        import numpy as np

        doc_emb = self.encode(corpus)
        q_emb = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )[0]
        scores = doc_emb @ q_emb
        return list(np.argsort(scores)[::-1])


class DenseEmbedCache:
    """Content-addressed embedding cache so shared session text is encoded only once."""

    def __init__(self, model):
        self.model = model
        self._cache = {}
        self.encode_ms = 0.0
        self.n_encoded = 0
        self.n_cache_hits = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest()

    def embed_many(self, texts):
        """Return embeddings aligned 1:1 with ``texts``; only unseen texts are encoded."""
        keys = [self._key(t) for t in texts]
        out = [None] * len(texts)
        miss_keys, miss_texts, miss_pos = [], [], []
        for pos, (text, key) in enumerate(zip(texts, keys)):
            if key in self._cache:
                out[pos] = self._cache[key]
                self.n_cache_hits += 1
            else:
                miss_keys.append(key)
                miss_texts.append(text)
                miss_pos.append(pos)
        if miss_texts:
            started = time.perf_counter()
            vectors = self.model.encode(
                miss_texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
                batch_size=device_batch_size(64),
            )
            self.encode_ms += (time.perf_counter() - started) * 1000.0
            self.n_encoded += len(miss_texts)
            for key, pos, vec in zip(miss_keys, miss_pos, vectors):
                value = vec.tolist()
                self._cache[key] = value
                out[pos] = value
        return out

    def stats(self):
        return {
            'encode_ms_total': round(self.encode_ms, 3),
            'encoded_texts': self.n_encoded,
            'cache_hits': self.n_cache_hits,
            'unique_texts_cached': len(self._cache),
        }


# --------------------------------------------------------------------------------------------
# Memory Arch v4
# --------------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def wait_health(base_url: str, timeout: float = 60.0) -> None:
    import urllib.request

    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base_url + '/health', timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last = exc
        time.sleep(0.15)
    raise RuntimeError(f'server never became healthy at {base_url}: {last}')


class ArchServer:
    def __init__(self, binary: Path, db_path: Path):
        self.binary = binary
        self.db_path = db_path
        self.proc = None
        self.base_url = ''

    def __enter__(self):
        port = free_port()
        self.base_url = f'http://127.0.0.1:{port}'
        cmd = [
            str(self.binary), '--db', str(self.db_path), '--offline', 'serve',
            '--host', '127.0.0.1', '--port', str(port), '--rate-limit', '0',
        ]
        self.proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        wait_health(self.base_url)
        return self

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def restart(self) -> None:
        """Restart a daemon that panicked. Committed SQLite/WAL data survives the restart."""
        self.__exit__(None, None, None)
        self.__enter__()

    def __exit__(self, *a):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.proc = None
        return False


class ArchRanker:
    """Ingest official corpus items verbatim and map recalled encounter ids back to corpus ids.

    Memory Arch v4 can PANIC on specific inputs (observed: ``src/facets.rs:580`` slicing a
    sentence to 22 bytes instead of 23). The daemon dies and drops the socket, so every call
    is wrapped to restart the daemon and retry once. A document that deterministically kills
    the daemon is recorded as ``poisoned`` and left unmapped - it genuinely cannot be stored,
    so it can never be retrieved, and inflating the result any other way would be dishonest.
    """

    def __init__(self, base_url: str, namespace: str, limit: int = 32, server=None):
        self.client = MemoryArchClient(base_url=base_url, namespace=namespace, timeout=60.0)
        self.namespace = namespace
        self.limit = limit
        self.server = server
        self.mapping = {}
        self.skipped_empty = 0
        self.ingest_ms = []
        self.errors = 0
        self.poisoned = []
        self.daemon_restarts = 0
        self.consolidate_ms = 0.0

    def _rebind(self):
        if self.server is not None and not self.server.alive():
            self.server.restart()
            self.daemon_restarts += 1
            self.client = MemoryArchClient(
                base_url=self.server.base_url, namespace=self.namespace, timeout=60.0
            )

    def ingest_items(self, items):
        """``items`` is a list of ``(corpus_id, text)`` pairs; text is stored verbatim."""
        self.ingest_items_batch([(corpus_id, text, None) for corpus_id, text in items])

    def ingest_items_batch(self, items, batch_size=50):
        """``items`` = ``(corpus_id, text, embedding|None)`` triples, stored verbatim.

        Batching changes transport only: each document is still written as its own encounter
        with its ``session_id`` preserved, so scoring stays apples-to-apples with the
        per-document path. Embeddings are forwarded 1:1 (``None`` for empty texts).
        """
        pending = []
        for corpus_id, text, emb in items:
            if not text.strip():
                # The daemon rejects empty text; official BM25/dense handle '' by scoring 0.
                # Record the skip and leave the corpus id unmapped (it can never be retrieved).
                self.skipped_empty += 1
                continue
            pending.append((corpus_id, text, emb))
        for start in range(0, len(pending), batch_size):
            self._ingest_chunk(pending[start:start + batch_size])
        if pending:
            t_c = time.perf_counter()
            try:
                self.client.consolidate(self.namespace)
            except Exception as exc:
                self.errors += 1
                eprint(f'  [warn] consolidate failed for {self.namespace}: {exc}')
            self.consolidate_ms += (time.perf_counter() - t_c) * 1000.0

    def _ingest_chunk(self, chunk):
        turns = []
        for corpus_id, text, emb in chunk:
            turn = {
                'text': text,
                'role': 'user',
                'speaker': 'user',
                'session_id': corpus_id,
                'namespace': self.namespace,
            }
            if emb is not None:
                turn['embedding'] = emb
            turns.append(turn)
        resp = None
        started = time.perf_counter()
        for attempt in (0, 1):
            self._rebind()
            try:
                resp = self.client.ingest_batch(turns, async_write=False)
                break
            except Exception as exc:
                if attempt == 1:
                    eprint(f'  [warn] batch ingest of {len(chunk)} docs failed: {exc}')
                    self.errors += 1
                    resp = None
                    break
                self.errors += 1
                self._rebind()
        if resp is None:
            self._ingest_chunk_singly(chunk)
            return
        elapsed = (time.perf_counter() - started) * 1000.0
        reports = resp.get('reports') or []
        assert len(reports) == len(chunk), (
            f'ingest_batch returned {len(reports)} reports for {len(chunk)} turns'
        )
        per = elapsed / float(len(reports)) if reports else 0.0
        for (corpus_id, _text, _emb), rep in zip(chunk, reports):
            self.ingest_ms.append(per)
            eid = str(rep.get('encounter_id', '')) if isinstance(rep, dict) else ''
            if eid:
                self.mapping[eid] = corpus_id
            else:
                self.errors += 1

    def _ingest_chunk_singly(self, chunk):
        """Per-item fallback: a doc that kills the daemon is recorded poisoned, not lost."""
        for corpus_id, text, emb in chunk:
            resp = None
            started = time.perf_counter()
            for attempt in (0, 1):
                self._rebind()
                try:
                    resp = self.client.ingest(
                        text,
                        role='user',
                        speaker='user',
                        session_id=corpus_id,
                        namespace=self.namespace,
                        async_write=False,
                        embedding=emb,
                    )
                    break
                except Exception as exc:
                    if attempt == 1:
                        # Deterministic daemon panic on this document. Keep it unmapped.
                        self.poisoned.append({
                            'corpus_id': corpus_id,
                            'chars': len(text),
                            'error': f'{type(exc).__name__}: {exc}',
                        })
                        eprint(f'  [poison] {corpus_id} ({len(text)} chars) killed the daemon')
                        resp = None
                        break
                    self.errors += 1
                    self._rebind()
            if resp is None:
                continue
            self.ingest_ms.append((time.perf_counter() - started) * 1000.0)
            eid = str(resp.get('encounter_id', ''))
            if eid:
                self.mapping[eid] = corpus_id

    def rank(self, query, n_corpus, query_embedding=None):
        started = time.perf_counter()
        resp = None
        for attempt in (0, 1):
            self._rebind()
            try:
                resp = self.client.recall(
                    query,
                    limit=self.limit,
                    namespace=self.namespace,
                    include_historical=True,
                    include_passing=True,
                    include_self=True,
                    immediate_window_secs=0,
                    query_embedding=query_embedding,
                )
                break
            except Exception as exc:  # pragma: no cover
                if attempt == 1:
                    self.errors += 1
                    eprint(f'  [warn] recall failed for {self.namespace}: {exc}')
                    return [], (time.perf_counter() - started) * 1000.0, []
                self._rebind()
        elapsed = (time.perf_counter() - started) * 1000.0
        cards = resp.get('cards') or []
        ranked, kept = [], []
        for card in cards:
            cid = self.mapping.get(str(card.get('id', '')))
            if cid is None:
                continue
            kept.append(cid)
            if cid not in ranked:
                ranked.append(cid)
        # Complete the ranking deterministically: Memory Arch emits only the candidates the
        # Cortex/rerank path scored, so any corpus item it never surfaced is appended behind
        # the returned order. This keeps every corpus id addressable by evaluate_retrieval
        # without inflating the system's own top-k ordering.
        seen = set(ranked)
        return ranked, elapsed, kept


# --------------------------------------------------------------------------------------------
# Scoring helpers
# --------------------------------------------------------------------------------------------


def complete_rankings(ranked, corpus_ids):
    """Append every corpus index not already ranked, preserving the system's own order."""
    position = {cid: i for i, cid in enumerate(corpus_ids)}
    used = set()
    ordered = []
    for cid in ranked:
        idx = position.get(cid)
        if idx is not None and idx not in used:
            ordered.append(idx)
            used.add(idx)
    for idx in range(len(corpus_ids)):
        if idx not in used:
            ordered.append(idx)
    return ordered


def pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    rank = (len(s) - 1) * p
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return float(s[lo] * (1 - frac) + s[hi] * frac)


def aggregate(rows, ks=METRIC_KS):
    out = {}
    for k in ks:
        out[f'Recall_Any@{k}'] = round(statistics.mean(r[k]['recall_any'] for r in rows), 6)
        out[f'Recall_All@{k}'] = round(statistics.mean(r[k]['recall_all'] for r in rows), 6)
        out[f'NDCG@{k}'] = round(statistics.mean(r[k]['ndcg'] for r in rows), 6)
    return out


def evaluate_one(rankings, corpus_ids, correct_docs, evaluate_retrieval, ks=METRIC_KS):
    metrics = {}
    for k in ks:
        recall_any, recall_all, ndcg = evaluate_retrieval(rankings, correct_docs, corpus_ids, k=k)
        metrics[k] = {
            'recall_any': float(recall_any),
            'recall_all': float(recall_all),
            'ndcg': float(ndcg),
        }
    return metrics


def evaluate_turn2session_one(rankings, corpus_ids, correct_docs, fn, ks=METRIC_KS):
    metrics = {}
    for k in ks:
        recall_any, recall_all, ndcg = fn(rankings, correct_docs, corpus_ids, k=k)
        metrics[f'session_Recall_Any@{k}'] = float(recall_any)
        metrics[f'session_Recall_All@{k}'] = float(recall_all)
        metrics[f'session_NDCG@{k}'] = float(ndcg)
    return metrics


SESSION_SYSTEMS = ['flat-bm25', 'flat-dense', 'memory-arch-v4', 'memory-arch-v5-pure']
TURN_SYSTEMS = ['flat-bm25', 'memory-arch-v4', 'memory-arch-v5-pure']
HYBRID_SYSTEMS = ['flat-bm25', 'flat-dense', 'memory-arch-v4', 'memory-arch-v5-pure',
                  'memory-arch-v5-hybrid']


def is_arch(name):
    return name.startswith('memory-arch')


def index_prior_rows(prior_json, level):
    rows = ((prior_json or {}).get(level) or {}).get('rows') or []
    by_qid = {}
    for row in rows:
        # JSON round-trips int metric keys as strings; restore ints so scoring reuses verbatim.
        for entry in (row.get('systems') or {}).values():
            metrics = entry.get('metrics')
            if isinstance(metrics, dict):
                entry['metrics'] = {int(k): v for k, v in metrics.items()}
        by_qid[row['question_id']] = row
    return by_qid


def arch_ingest(arch, name, corpus, corpus_ids, embed_cache, batch_size=50):
    """Ingest one question's corpus; v5-hybrid ships content-cached embeddings 1:1."""
    if name == 'memory-arch-v5-hybrid':
        embs = embed_cache.embed_many(list(corpus))
        items = [(cid, text, emb) for cid, text, emb in zip(corpus_ids, corpus, embs)]
    else:
        items = [(cid, text, None) for cid, text in zip(corpus_ids, corpus)]
    arch.ingest_items_batch(items, batch_size=batch_size)


def arch_query(arch, name, question, n_corpus, embed_cache):
    if name != 'memory-arch-v5-hybrid':
        return arch.rank(question, n_corpus)
    started = time.perf_counter()
    q_emb = embed_cache.model.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )[0]
    ranked_ids, _internal, kept = arch.rank(question, n_corpus, query_embedding=q_emb.tolist())
    return ranked_ids, (time.perf_counter() - started) * 1000.0, kept


def arch_entry(arch, ranked_ids, q_ms, corpus_ids, rankings):
    n_items = len(arch.ingest_ms)
    per_item = statistics.mean(arch.ingest_ms) if n_items else 0.0
    if n_items:
        per_item += arch.consolidate_ms / float(n_items)
    return {
        'query_ms': q_ms,
        'ingest_ms_total': sum(arch.ingest_ms) + arch.consolidate_ms,
        'ingest_ms_per_item': per_item,
        'consolidate_ms_total': arch.consolidate_ms,
        'items_ingested': n_items,
        'skipped_empty_text': arch.skipped_empty,
        'poisoned_daemon_docs': arch.poisoned,
        'daemon_restarts': arch.daemon_restarts,
        'errors': arch.errors,
        'cards_returned': len(ranked_ids),
        'top10_corpus_ids': [corpus_ids[r] for r in rankings[:10]],
    }


def run_session_granularity(data, dense_ranker, server, limit, run_systems, out_rows,
                            embed_cache=None, prior_by_qid=None):
    evaluate_retrieval, _ = load_official_eval_utils()
    prior_by_qid = prior_by_qid or {}
    total = len(data)
    for i, item in enumerate(data):
        corpus, corpus_ids, _ts = official_session_corpus(item)
        correct_docs = correct_docs_from_ids(corpus_ids)
        question = item['question']
        row = {
            'question_id': item['question_id'],
            'question_type': item['question_type'],
            'n_corpus': len(corpus_ids),
            'n_correct': len(correct_docs),
            'correct_docs_after_official_rewrite': sorted(correct_docs),
            'is_abstention_question': '_abs' in str(item['question_id']),
            'systems': {},
        }
        for name in run_systems:
            if is_arch(name):
                arch = ArchRanker(server.base_url, f'lme-s-{i}-{name}', limit=limit, server=server)
                arch_ingest(arch, name, corpus, corpus_ids, embed_cache)
                ranked_ids, q_ms, _ = arch_query(arch, name, question, len(corpus_ids), embed_cache)
                rankings = complete_rankings(ranked_ids, corpus_ids)
                entry = arch_entry(arch, ranked_ids, q_ms, corpus_ids, rankings)
                entry['metrics'] = evaluate_one(rankings, corpus_ids, correct_docs, evaluate_retrieval)
                row['systems'][name] = entry
            else:
                started = time.perf_counter()
                rankings = (dense_ranker(corpus, question) if name == 'flat-dense'
                            else bm25_rankings(corpus, question))
                q_ms = (time.perf_counter() - started) * 1000.0
                row['systems'][name] = {
                    'query_ms': q_ms,
                    'top10_corpus_ids': [corpus_ids[r] for r in rankings[:10]],
                    'metrics': evaluate_one(rankings, corpus_ids, correct_docs, evaluate_retrieval),
                }
        prior = prior_by_qid.get(item['question_id'], {})
        for name, entry in (prior.get('systems') or {}).items():
            row['systems'].setdefault(name, entry)
        out_rows.append(row)
        if (i + 1) % 25 == 0 or (i + 1) == total:
            eprint(f'  [session] {i + 1}/{total} questions')


def stratified_slice(data, per_type=10):
    buckets = defaultdict(list)
    for idx, item in enumerate(data):
        buckets[item['question_type']].append(idx)
    chosen = []
    for task in TASK_TYPES:
        chosen.extend(buckets[task][:per_type])
    return sorted(chosen)


def run_turn_granularity(data, indices, server, limit, out_rows, run_systems=None,
                        prior_by_qid=None, batch_size=100):
    _, evaluate_turn2session = load_official_eval_utils()
    prior_by_qid = prior_by_qid or {}
    run_systems = run_systems or TURN_SYSTEMS
    for n, i in enumerate(indices, 1):
        item = data[i]
        corpus, corpus_ids, _ts = official_turn_corpus(item)
        correct_docs = correct_docs_from_ids(corpus_ids)
        question = item['question']
        row = {
            'question_id': item['question_id'],
            'question_type': item['question_type'],
            'n_corpus_turns': len(corpus_ids),
            'n_correct_turns': len(correct_docs),
            'systems': {},
        }
        if 'flat-bm25' in run_systems:
            started = time.perf_counter()
            bm25_rank = bm25_rankings(corpus, question)
            bm25_ms = (time.perf_counter() - started) * 1000.0
            row['systems']['flat-bm25'] = {
                'query_ms': bm25_ms,
                'top10_corpus_ids': [corpus_ids[r] for r in bm25_rank[:10]],
                'turn_metrics': evaluate_one(bm25_rank, corpus_ids, correct_docs, lambda *a, **kw: (0.0, 0.0, 0.0)),
                'session_metrics': evaluate_turn2session_one(bm25_rank, corpus_ids, correct_docs, evaluate_turn2session),
            }
        for name in run_systems:
            if not is_arch(name):
                continue
            arch = ArchRanker(server.base_url, f'lme-t-{i}-{name}', limit=limit, server=server)
            arch.ingest_items_batch(
                [(cid, text, None) for cid, text in zip(corpus_ids, corpus)], batch_size=batch_size
            )
            ranked_ids, q_ms, _ = arch.rank(question, len(corpus_ids))
            rankings = complete_rankings(ranked_ids, corpus_ids)
            entry = arch_entry(arch, ranked_ids, q_ms, corpus_ids, rankings)
            entry['session_metrics'] = evaluate_turn2session_one(
                rankings, corpus_ids, correct_docs, evaluate_turn2session
            )
            row['systems'][name] = entry
        prior = prior_by_qid.get(item['question_id'], {})
        for name, entry in (prior.get('systems') or {}).items():
            row['systems'].setdefault(name, entry)
        out_rows.append(row)
        if n % 10 == 0 or n == len(indices):
            eprint(f'  [turn] {n}/{len(indices)} questions')


def deterministic_hybrid_slice(data, per_type=20, all_types=('single-session-preference',)):
    """Deterministic slice: ALL of ``all_types`` + first ``per_type`` of the rest.

    Ordered by original dataset index; nothing is hand-picked, so the slice is fully
    reproducible from the dataset file alone.
    """
    buckets = defaultdict(list)
    for idx, item in enumerate(data):
        buckets[item['question_type']].append(idx)
    chosen = []
    for task in TASK_TYPES:
        take = len(buckets[task]) if task in all_types else per_type
        chosen.extend(buckets[task][:take])
    return sorted(chosen)


def run_hybrid_slice(data, indices, dense_ranker, server, limit, out_rows, embed_cache):
    """Score all five systems over the deterministic hybrid slice, one arch run per system."""
    evaluate_retrieval, _ = load_official_eval_utils()
    by_qid = {r['question_id']: r for r in out_rows}
    total = len(indices)
    for n, i in enumerate(indices, 1):
        item = data[i]
        corpus, corpus_ids, _ts = official_session_corpus(item)
        correct_docs = correct_docs_from_ids(corpus_ids)
        question = item['question']
        row = by_qid.get(item['question_id'])
        if row is None:
            row = {
                'question_id': item['question_id'],
                'question_type': item['question_type'],
                'n_corpus': len(corpus_ids),
                'n_correct': len(correct_docs),
                'correct_docs_after_official_rewrite': sorted(correct_docs),
                'is_abstention_question': '_abs' in str(item['question_id']),
                'systems': {},
            }
            out_rows.append(row)
            by_qid[row['question_id']] = row
        for name in ('flat-bm25', 'flat-dense'):
            if name in row['systems']:
                continue
            started = time.perf_counter()
            rankings = (dense_ranker(corpus, question) if name == 'flat-dense'
                        else bm25_rankings(corpus, question))
            q_ms = (time.perf_counter() - started) * 1000.0
            row['systems'][name] = {
                'query_ms': q_ms,
                'top10_corpus_ids': [corpus_ids[r] for r in rankings[:10]],
                'metrics': evaluate_one(rankings, corpus_ids, correct_docs, evaluate_retrieval),
            }
        for name in ('memory-arch-v5-pure', 'memory-arch-v5-hybrid'):
            arch = ArchRanker(server.base_url, f'lme-h-{i}-{name}', limit=limit, server=server)
            arch_ingest(arch, name, corpus, corpus_ids, embed_cache, batch_size=50)
            ranked_ids, q_ms, _ = arch_query(arch, name, question, len(corpus_ids), embed_cache)
            rankings = complete_rankings(ranked_ids, corpus_ids)
            entry = arch_entry(arch, ranked_ids, q_ms, corpus_ids, rankings)
            entry['metrics'] = evaluate_one(rankings, corpus_ids, correct_docs, evaluate_retrieval)
            row['systems'][name] = entry
        if n % 10 == 0 or n == total:
            eprint(f'  [hybrid] {n}/{total} questions')


def build_hybrid_section(rows, indices, data, embed_cache, ks=METRIC_KS):
    """Aggregate the five systems over all/evaluable/per-task-type for the 130-QA slice."""
    slice_rows = [r for r in rows if r['question_id'] in {data[i]['question_id'] for i in indices}]
    evaluable = [r for r in slice_rows if r['n_correct'] > 0]
    systems = HYBRID_SYSTEMS

    def summarize(sub):
        out = {}
        for name in systems:
            sub_sys = [r['systems'][name] for r in sub]
            if not sub_sys:
                continue
            agg = {}
            for k in ks:
                agg[f'Recall_Any@{k}'] = round(statistics.mean(s['metrics'][k]['recall_any'] for s in sub_sys), 6)
                agg[f'Recall_All@{k}'] = round(statistics.mean(s['metrics'][k]['recall_all'] for s in sub_sys), 6)
                agg[f'NDCG@{k}'] = round(statistics.mean(s['metrics'][k]['ndcg'] for s in sub_sys), 6)
            qt = [s['query_ms'] for s in sub_sys]
            agg['query_p50_ms'] = round(pct(qt, 0.50), 3)
            agg['query_p95_ms'] = round(pct(qt, 0.95), 3)
            agg['query_mean_ms'] = round(statistics.mean(qt), 3)
            if any('ingest_ms_total' in s for s in sub_sys):
                per = [s.get('ingest_ms_per_item', 0.0) for s in sub_sys if 'ingest_ms_per_item' in s]
                agg['ingest_ms_per_item'] = round(statistics.mean(per), 3) if per else None
                agg['ingest_ms_total_all'] = round(sum(s.get('ingest_ms_total', 0.0) for s in sub_sys), 3)
                agg['consolidate_ms_total_all'] = round(sum(s.get('consolidate_ms_total', 0.0) for s in sub_sys), 3)
                agg['items_ingested'] = int(sum(s.get('items_ingested', 0) for s in sub_sys))
                agg['skipped_empty_text'] = int(sum(s.get('skipped_empty_text', 0) for s in sub_sys))
                agg['errors'] = int(sum(s.get('errors', 0) for s in sub_sys))
                agg['poisoned_daemon_docs'] = int(sum(len(s.get('poisoned_daemon_docs', [])) for s in sub_sys))
                agg['daemon_restarts'] = int(sum(s.get('daemon_restarts', 0) for s in sub_sys))
            agg['n_questions'] = len(sub_sys)
            out[name] = agg
        return out

    per_type = {}
    for task in TASK_TYPES:
        sub = [r for r in evaluable if r['question_type'] == task]
        if not sub:
            continue
        per_type[task] = {'n': len(sub), **summarize(sub)}

    return {
        'question_ids': [data[i]['question_id'] for i in indices],
        'n_all': len(slice_rows),
        'n_evaluable': len(evaluable),
        'slice_protocol': (
            'All 30 single-session-preference + first 20 of each other task type, ordered by '
            'original dataset index (deterministic, no cherry-picking).'
        ),
        'k_values': list(ks),
        'systems': systems,
        'summary_all': summarize(slice_rows),
        'summary_evaluable': summarize(evaluable),
        'per_task_type_evaluable': per_type,
        'embedding_cache': embed_cache.stats() if embed_cache is not None else None,
        'poisoned_documents': [
            {'question_id': r['question_id'], **doc}
            for r in slice_rows
            for name in systems
            if is_arch(name)
            for doc in (r['systems'].get(name, {}).get('poisoned_daemon_docs') or [])
        ],
        'rows': slice_rows,
    }


def build_summary(rows, systems, ks=METRIC_KS, turn=False):
    summary = {}
    for name in systems:
        sub = [r['systems'][name] for r in rows if name in r['systems']]
        if not sub:
            continue
        if turn:
            agg = {}
            for k in ks:
                agg[f'session_Recall_Any@{k}'] = round(statistics.mean(s['session_metrics'][f'session_Recall_Any@{k}'] for s in sub), 6)
                agg[f'session_Recall_All@{k}'] = round(statistics.mean(s['session_metrics'][f'session_Recall_All@{k}'] for s in sub), 6)
                agg[f'session_NDCG@{k}'] = round(statistics.mean(s['session_metrics'][f'session_NDCG@{k}'] for s in sub), 6)
        else:
            agg = {}
            for k in ks:
                agg[f'Recall_Any@{k}'] = round(statistics.mean(s['metrics'][k]['recall_any'] for s in sub), 6)
                agg[f'Recall_All@{k}'] = round(statistics.mean(s['metrics'][k]['recall_all'] for s in sub), 6)
                agg[f'NDCG@{k}'] = round(statistics.mean(s['metrics'][k]['ndcg'] for s in sub), 6)
        qt = [s['query_ms'] for s in sub]
        agg['query_p50_ms'] = round(pct(qt, 0.50), 3)
        agg['query_p95_ms'] = round(pct(qt, 0.95), 3)
        agg['query_mean_ms'] = round(statistics.mean(qt), 3)
        if 'ingest_ms_per_item' in sub[0] or 'ingest_ms_total' in sub[0]:
            per = [s.get('ingest_ms_per_item', 0.0) for s in sub if 'ingest_ms_per_item' in s]
            tot = [s.get('ingest_ms_total', 0.0) for s in sub]
            agg['ingest_ms_per_item'] = round(statistics.mean(per), 3) if per else None
            agg['ingest_ms_total_all'] = round(sum(tot), 3)
            agg['items_ingested'] = int(sum(s.get('items_ingested', 0) for s in sub))
            agg['skipped_empty_text'] = int(sum(s.get('skipped_empty_text', 0) for s in sub))
            agg['errors'] = int(sum(s.get('errors', 0) for s in sub))
            agg['poisoned_daemon_docs'] = int(sum(len(s.get('poisoned_daemon_docs', [])) for s in sub))
            agg['daemon_restarts'] = int(sum(s.get('daemon_restarts', 0) for s in sub))
            agg['consolidate_ms_total_all'] = round(sum(s.get('consolidate_ms_total', 0.0) for s in sub), 3)
        agg['n_questions'] = len(sub)
        summary[name] = agg
    return summary


def per_type_summary(rows, systems, ks=METRIC_KS, turn=False):
    out = {}
    for task in TASK_TYPES:
        sub = [r for r in rows if r['question_type'] == task]
        if not sub:
            continue
        out[task] = {'n': len(sub)}
        for name in systems:
            if not any(name in r['systems'] for r in sub):
                continue
            if turn:
                sys_rows = [r for r in sub if name in r['systems']]
                out[task][name] = {
                    f'session_Recall_Any@{k}': round(statistics.mean(r['systems'][name]['session_metrics'][f'session_Recall_Any@{k}'] for r in sys_rows), 6)
                    for k in ks
                }
            else:
                sys_rows = [r for r in sub if name in r['systems']]
                out[task][name] = {
                    **{f'Recall_Any@{k}': round(statistics.mean(r['systems'][name]['metrics'][k]['recall_any'] for r in sys_rows), 6) for k in ks},
                    **{f'NDCG@{k}': round(statistics.mean(r['systems'][name]['metrics'][k]['ndcg'] for r in sys_rows), 6) for k in ks},
                }
    return out


def resolve_binary(arg):
    if arg:
        return Path(arg).resolve()
    for prof in ('release', 'debug'):
        for name in ('memory-arch.exe', 'memory-arch'):
            cand = ROOT / 'target' / prof / name
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError('memory-arch binary not found; run cargo build --release')


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description='LongMemEval official head-to-head')
    ap.add_argument('--dataset', default=str(DATASET))
    ap.add_argument('--binary', default=None)
    ap.add_argument('--out-json', default=str(ROOT / 'artifacts' / 'official_longmemeval_results.json'))
    ap.add_argument('--limit', type=int, default=32, help='Memory Arch recall limit (daemon clamps to 32)')
    ap.add_argument('--max-questions', type=int, default=None)
    ap.add_argument('--turn-per-type', type=int, default=10)
    ap.add_argument('--work-dir', default=str(ROOT / 'artifacts' / 'lme_work'))
    ap.add_argument('--skip-turn', action='store_true')
    ap.add_argument(
        '--reuse-baselines', default=None,
        help='Prior results JSON: reuse verbatim flat-bm25/flat-dense/memory-arch-v4 rows '
             'so only new systems are (re)computed.',
    )
    ap.add_argument(
        '--v5-hybrid-slice', action='store_true',
        help='Also run memory-arch-v5-hybrid over the deterministic 130-QA stratified slice.',
    )
    ap.add_argument('--hybrid-per-type', type=int, default=20)
    args = ap.parse_args(argv)

    if MemoryArchClient is None:
        raise RuntimeError(f'could not import MemoryArchClient: {_CLIENT_ERR}')

    dataset = Path(args.dataset)
    data = json.loads(dataset.read_text(encoding='utf-8'))
    if args.max_questions:
        data = data[: args.max_questions]
    total_loaded = len(data)
    eprint(f'loaded {total_loaded} questions from {dataset}')

    prior_json = None
    if args.reuse_baselines:
        prior_path = Path(args.reuse_baselines)
        if prior_path.is_file():
            prior_json = json.loads(prior_path.read_text(encoding='utf-8'))
            eprint(f'reusing baselines from {prior_path}')
        else:
            eprint(f'--reuse-baselines {prior_path} missing; computing every system')
    prior_session = index_prior_rows(prior_json, 'session_granularity')
    prior_turn = index_prior_rows(prior_json, 'turn_granularity')
    reuse_ok = bool(prior_json)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    binary = resolve_binary(args.binary)
    eprint(f'binary: {binary}')

    eprint('loading dense model...')
    model, dense_src = load_dense_model()
    eprint(f'dense model source: {dense_src}')
    dense = DenseRanker(model)
    embed_cache = DenseEmbedCache(model)

    abstention = [d for d in data if '_abs' in str(d['question_id'])]
    empty_asid = [d for d in data if len(d.get('answer_session_ids') or []) == 0]
    eprint(f'abstention (_abs) questions: {len(abstention)}; empty answer_session_ids: {len(empty_asid)}')

    # When the prior JSON already holds the baselines, only the new pure system is computed.
    session_systems = SESSION_SYSTEMS
    session_new = (['memory-arch-v5-pure'] if reuse_ok
                   else ['flat-bm25', 'flat-dense', 'memory-arch-v4', 'memory-arch-v5-pure'])
    turn_systems = TURN_SYSTEMS
    turn_new = (['memory-arch-v5-pure'] if reuse_ok else TURN_SYSTEMS)

    session_rows = []
    turn_rows = []

    db_path = work / 'longmemeval_v5.sqlite'
    for p in work.glob('*.sqlite'):
        p.unlink()
    started = time.time()
    try:
        with ArchServer(binary, db_path) as server:
            run_session_granularity(
                data, dense.rank, server, args.limit, session_new, session_rows,
                embed_cache=embed_cache, prior_by_qid=prior_session,
            )
            if not args.skip_turn:
                idx = stratified_slice(data, args.turn_per_type)
                eprint(f'turn-granularity slice: {len(idx)} questions (first {args.turn_per_type} per task type)')
                run_turn_granularity(
                    data, idx, server, args.limit, turn_rows, run_systems=turn_new,
                    prior_by_qid=prior_turn,
                )
            hybrid_section = None
            if args.v5_hybrid_slice:
                hidx = deterministic_hybrid_slice(data, per_type=args.hybrid_per_type)
                eprint(f'hybrid slice: {len(hidx)} questions (all preference + first '
                       f'{args.hybrid_per_type} of others)')
                # Shallow-copy each row AND its systems dict so the 130-slice reruns of
                # v5-pure/v5-hybrid cannot overwrite the full-500 session numbers.
                reuse_rows = [{**r, 'systems': dict(r['systems'])} for r in session_rows]
                run_hybrid_slice(data, hidx, dense.rank, server, args.limit, reuse_rows, embed_cache)
                hybrid_section = build_hybrid_section(reuse_rows, hidx, data, embed_cache)
                eprint('hybrid slice scored')
    finally:
        for name in ('longmemeval_v5.sqlite', 'longmemeval_v5.sqlite-wal', 'longmemeval_v5.sqlite-shm'):
            cand = work / name
            if cand.exists():
                try:
                    cand.unlink()
                except OSError:
                    pass
        try:
            work.rmdir()
        except OSError:
            pass
    elapsed = time.time() - started
    eprint(f'benchmark wall time: {elapsed:.1f}s')

    # Honest accounting at three levels:
    #   all_500        - exactly what official run_retrieval.py produces over the full set.
    #   non_abstention - the 470 items whose question_id lacks the '_abs' marker.
    #   evaluable      - only items whose official correct_docs is NON-empty. The official
    #                    answer->noans rewrite empties correct_docs for abstention items AND
    #                    for single-session-assistant items whose answer lives in an assistant
    #                    turn (every user turn then has has_answer == False). For those,
    #                    evaluate_retrieval yields recall_any=0, recall_all=1 (vacuous
    #                    all([])) and ndcg=0 by construction - averaging them in would depress
    #                    Recall_Any and inflate Recall_All artificially.
    non_abs_rows = [r for r in session_rows if not r['is_abstention_question']]
    evaluable_rows = [r for r in session_rows if r['n_correct'] > 0]
    degenerate_rows = [r for r in session_rows if r['n_correct'] == 0]
    summary_all = build_summary(session_rows, session_systems)
    summary_non_abs = build_summary(non_abs_rows, session_systems)
    summary_evaluable = build_summary(evaluable_rows, session_systems)

    def scripted_checks(rows, names):
        out = {}
        for name in names:
            sys_rows = [r['systems'][name] for r in rows if name in r['systems']]
            if not sys_rows:
                continue
            out[name] = {
                'questions': len(sys_rows),
                'errors': int(sum(s.get('errors', 0) for s in sys_rows)),
                'poisoned_daemon_docs': int(sum(len(s.get('poisoned_daemon_docs', [])) for s in sys_rows)),
                'daemon_restarts': int(sum(s.get('daemon_restarts', 0) for s in sys_rows)),
                'items_ingested': int(sum(s.get('items_ingested', 0) for s in sys_rows)),
                'skipped_empty_text': int(sum(s.get('skipped_empty_text', 0) for s in sys_rows)),
            }
        return out

    payload = {
        'benchmark': 'LongMemEval (official retrieval harness)',
        'dataset': {
            'name': 'xiaowu0162/longmemeval-cleaned:longmemeval_s_cleaned.json',
            'path': str(dataset),
            'size_bytes': dataset.stat().st_size,
            'sha256': sha256_of(dataset),
            'total_questions_loaded': total_loaded,
            'total_questions_evaluated': len(session_rows),
            'question_type_counts': {t: sum(1 for r in session_rows if r['question_type'] == t) for t in TASK_TYPES},
            'abstention_questions_abs': len(abstention),
            'empty_answer_session_ids': len(empty_asid),
            'non_abstention_questions': len(non_abs_rows),
            'evaluable_questions_nonempty_correct_docs': len(evaluable_rows),
            'degenerate_questions_empty_correct_docs': len(degenerate_rows),
            'degenerate_breakdown': {
                'abstention_abs': sum(1 for r in degenerate_rows if r['is_abstention_question']),
                'other': sum(1 for r in degenerate_rows if not r['is_abstention_question']),
                'by_type': {t: sum(1 for r in degenerate_rows if r['question_type'] == t) for t in TASK_TYPES},
            },
            'abstention_note': (
                'Official run_retrieval.py excludes abstention targets by rewriting answer_* corpus '
                'ids to noans_* when all of a session\'s user turns have has_answer == False. '
                'That leaves correct_docs empty for those questions, so evaluate_retrieval returns '
                'recall 0 for every k - the official harness behaves identically. Numbers are '
                'therefore reported both over the exact 500-question total and over the '
                'non-abstention subset.'
            ),
        },
        'official_code': {
            'repo': 'https://github.com/xiaowu0162/LongMemEval',
            'eval_utils': str(LME_DIR / 'src' / 'retrieval' / 'eval_utils.py'),
            'run_retrieval': str(LME_DIR / 'src' / 'retrieval' / 'run_retrieval.py'),
            'numpy_2x_shim': 'in-memory only: np.asfarray = lambda a: np.asarray(a, dtype=float)',
            'eval_utils_sha256': sha256_of(LME_DIR / 'src' / 'retrieval' / 'eval_utils.py'),
            'run_retrieval_sha256': sha256_of(LME_DIR / 'src' / 'retrieval' / 'run_retrieval.py'),
        },
        'session_granularity': {
            'protocol': (
                'OfficialBM25Okapi(flat-bm25) over session corpus built by '
                'process_item_flat_index (user turns joined with single space, answer->noans '
                'rewrite). Dense = multi-qa-MiniLM-L6-cos-v1 cosine. Memory Arch = v5 pure-Rust '
                'daemon (offline, rate-limit 0) ingesting the identical session text verbatim; '
                'v5-pure batches transport only (one encounter per session, session_id kept) and '
                'runs one consolidate per question.'
            ),
            'k_values': list(METRIC_KS),
            'summary_all_500': summary_all,
            'summary_non_abstention': summary_non_abs,
            'summary_evaluable': summary_evaluable,
            'system_checks_all_500': scripted_checks(session_rows, session_systems),
            'poisoned_documents': [
                {'question_id': r['question_id'], **doc}
                for r in session_rows
                for name in session_systems
                if is_arch(name)
                for doc in (r['systems'].get(name, {}).get('poisoned_daemon_docs') or [])
            ],
            'per_task_type_all': per_type_summary(session_rows, session_systems),
            'per_task_type_evaluable': per_type_summary(evaluable_rows, session_systems),
            'api_cost_usd': 0.0,
            'rows': session_rows,
        },
        'turn_granularity': {
            'protocol': (
                'Official evaluate_retrieval_turn2session on a deterministic stratified slice '
                '(first N per task type, file order). Corpus = every USER turn, ids '
                'sessid_turnidx with official answer->noans rewrite.'
            ),
            'slice_size': len(turn_rows),
            'slice_question_ids': [r['question_id'] for r in turn_rows],
            'summary': build_summary(turn_rows, turn_systems, turn=True),
            'per_task_type': per_type_summary(turn_rows, turn_systems, turn=True),
            'system_checks': scripted_checks(turn_rows, turn_systems),
            'api_cost_usd': 0.0,
            'rows': turn_rows,
        },
        'environment': {
            'dense_model': DENSE_MODEL,
            'dense_model_source': dense_src,
            'numpy': __import__('numpy').__version__,
            'python': sys.version.split()[0],
            'binary': str(binary),
            'recall_limit': args.limit,
            'reused_baselines_from': str(args.reuse_baselines) if reuse_ok else None,
            'wall_seconds': round(elapsed, 2),
        },
    }
    if hybrid_section is not None:
        payload['session_v5_hybrid_slice_130'] = hybrid_section

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    eprint(f'wrote {out}')

    print('\n=== LongMemEval session granularity (all 500) ===')
    hdr = '{:<22} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9}'.format(
        'system', 'R_Any@1', 'R_Any@5', 'R_Any@10', 'NDCG@10', 'P50ms', 'P95ms')
    print(hdr)
    for name in session_systems:
        s = summary_all.get(name)
        if not s:
            continue
        print('{:<22} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f} {:>9.2f} {:>9.2f}'.format(
            name, s['Recall_Any@1'], s['Recall_Any@5'], s['Recall_Any@10'], s['NDCG@10'],
            s['query_p50_ms'], s['query_p95_ms']))
    if hybrid_section is not None:
        print('\n=== LongMemEval 130-QA hybrid slice (evaluable) ===')
        print(hdr)
        for name in HYBRID_SYSTEMS:
            s = hybrid_section['summary_evaluable'].get(name)
            if not s:
                continue
            print('{:<22} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f} {:>9.2f} {:>9.2f}'.format(
                name, s['Recall_Any@1'], s['Recall_Any@5'], s['Recall_Any@10'], s['NDCG@10'],
                s['query_p50_ms'], s['query_p95_ms']))
    return 0


if __name__ == '__main__':
    sys.exit(main())


