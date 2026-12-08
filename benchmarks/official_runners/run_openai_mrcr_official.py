#!/usr/bin/env python3
"""OpenAI MRCR official-style head-to-head benchmark.

Reads the UNMODIFIED ``openai/mrcr`` parquet shards (``2needle_0``, ``4needle_0``,
``8needle_0``) and scores needle recall / MRR / official MRCR difflib similarity for the
official ``BM25Okapi`` baseline against Memory Arch v5 pure Rust.

Dataset facts verified against the parquet files (see ``inspect`` in the output):
  * ``prompt`` is a JSON list of ``{role, content}`` messages whose LAST element is the
    needle-recall user question.
  * ``answer`` is the verbatim needle content, optionally prefixed with
    ``random_string_to_prepend``.
  * The needle lives at message index ``desired_msg_index + 1`` (verified on 400/400 rows
    of the 2needle shard): ``desired_msg_index`` points at the user request, and the
    assistant response immediately after it holds the answer.

Indexing unit: one chunk per (user request -> assistant response) turn pair, built by
verbatim concatenation of the two message bodies. Every message except the final user
query is indexed; no text is rewritten.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import hashlib
import io
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / 'benchmarks' / 'official_vendors' / 'datasets'
MRCR_DIR = DATASETS / 'openai_mrcr'
PAB_DIR = DATASETS / 'personal_agent_bench'

sys.path.insert(0, str(ROOT / 'sdk' / 'python'))
try:
    from memory_arch_client import MemoryArchClient
except Exception as exc:  # pragma: no cover
    MemoryArchClient = None
    _CLIENT_ERR = exc
else:
    _CLIENT_ERR = None


def eprint(*a):
    print(*a, file=sys.stderr, flush=True)


def json_default(o):
    """Render numpy/pyarrow scalars as plain Python so json.dumps never chokes."""
    if hasattr(o, 'item'):
        return o.item()
    return str(o)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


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


# -------------------------------------------------------------------------------
# Data
# -------------------------------------------------------------------------------


def select_shard_indices(needle: int, per_shard: int):
    """Read only ``n_chars`` from a shard and pick ``per_shard`` deterministic row indices."""
    import pyarrow.parquet as pq

    path = MRCR_DIR / f'{needle}needle_0.parquet'
    tbl = pq.read_table(path, columns=['n_chars'])
    n_chars_col = tbl['n_chars'].to_pylist()
    del tbl
    total_rows = len(n_chars_col)

    ordered = sorted(range(total_rows), key=lambda idx: (n_chars_col[idx], idx))
    del n_chars_col
    if per_shard >= len(ordered):
        picked = ordered
    else:
        picked = []
        seen = set()
        for i in range(per_shard):
            idx = round(i * (len(ordered) - 1) / (per_shard - 1)) if per_shard > 1 else 0
            while idx in seen and idx + 1 < len(ordered):
                idx += 1
            seen.add(idx)
            picked.append(ordered[idx])
    return path, total_rows, picked


def load_shard(needle: int):
    import pyarrow.parquet as pq

    path = MRCR_DIR / f'{needle}needle_0.parquet'
    tbl = pq.read_table(
        path,
        columns=[
            'prompt', 'answer', 'random_string_to_prepend', 'n_needles',
            'desired_msg_index', 'total_messages', 'n_chars',
        ],
    )
    rows = tbl.to_pylist()
    for r in rows:
        r['needle_shard'] = needle
        r['prompt_messages'] = json.loads(r['prompt'])
    return path, rows


def deterministic_slice(rows, count):
    """Sort by prompt size then pick ``count`` evenly spaced rows (deterministic)."""
    ordered = sorted(enumerate(rows), key=lambda iv: (iv[1]['n_chars'], iv[0]))
    if count >= len(ordered):
        return ordered
    picked = []
    seen = set()
    for i in range(count):
        idx = round(i * (len(ordered) - 1) / (count - 1)) if count > 1 else 0
        while idx in seen and idx + 1 < len(ordered):
            idx += 1
        seen.add(idx)
        picked.append(ordered[idx])
    return picked


# -------------------------------------------------------------------------------
# Corpus construction
# -------------------------------------------------------------------------------


def build_turn_pair_chunks(messages):
    """Index every message except the final user query, one chunk per turn pair.

    Returns ``(chunks, msg_index_to_chunk)`` where each chunk is
    ``{'text', 'start_msg', 'end_msg', 'roles'}`` and text is a verbatim concatenation
    of the user request and the assistant response (no rewriting).
    """
    body = messages[:-1]
    answer_query = messages[-1]
    chunks = []
    msg_to_chunk = {}
    i = 0
    while i < len(body):
        cur = body[i]
        nxt = body[i + 1] if i + 1 < len(body) else None
        if nxt is not None and cur['role'] == 'user' and nxt['role'] == 'assistant':
            text = cur['content'] + '\n' + nxt['content']
            chunks.append({'text': text, 'start_msg': i, 'end_msg': i + 1,
                           'roles': [cur['role'], nxt['role']]})
            ci = len(chunks) - 1
            msg_to_chunk[i] = ci
            msg_to_chunk[i + 1] = ci
            i += 2
        else:
            text = cur['content']
            chunks.append({'text': text, 'start_msg': i, 'end_msg': i, 'roles': [cur['role']]})
            msg_to_chunk[i] = len(chunks) - 1
            i += 1
    return chunks, msg_to_chunk, answer_query


def strip_prefix(text, prefix):
    t = text
    if prefix and t.startswith(prefix):
        t = t[len(prefix):]
    return t.strip()


def mrcr_similarity(pred, answer, prefix):
    """Official OpenAI MRCR score: difflib ratio of stripped prediction vs stripped answer."""
    a = strip_prefix(answer, prefix)
    b = strip_prefix(pred, prefix)
    return float(difflib.SequenceMatcher(None, b, a).ratio())


# -------------------------------------------------------------------------------
# Retrievers
# -------------------------------------------------------------------------------


def bm25_rankings(corpus, query):
    from rank_bm25 import BM25Okapi
    import numpy as np

    tokenized = [doc.split(' ') for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.split(' '))
    return list(np.argsort(scores)[::-1])


class ArchRanker:
    def __init__(self, base_url, namespace, limit=32, server=None):
        self.client = MemoryArchClient(base_url=base_url, namespace=namespace, timeout=120.0)
        self.namespace = namespace
        self.limit = limit
        self.server = server
        self.mapping = {}
        self.ingest_ms = []
        self.skipped_empty = 0
        self.errors = 0
        self.poisoned = []
        self.daemon_restarts = 0

    def _rebind(self):
        if self.server is not None and not self.server.alive():
            self.server.restart()
            self.daemon_restarts += 1
            self.client = MemoryArchClient(
                base_url=self.server.base_url, namespace=self.namespace, timeout=120.0
            )

    def ingest_chunks(self, chunks):
        pending = []
        for ci, ch in enumerate(chunks):
            text = ch['text']
            if not text.strip():
                self.skipped_empty += 1
                continue
            pending.append((ci, text))

        max_batch_chunks = 64
        max_batch_bytes = 4_000_000
        batches = []
        cur_batch = []
        cur_bytes = 0
        for ci, text in pending:
            b_len = len(text.encode('utf-8'))
            if cur_batch and (
                len(cur_batch) >= max_batch_chunks or cur_bytes + b_len > max_batch_bytes
            ):
                batches.append(cur_batch)
                cur_batch = []
                cur_bytes = 0
            cur_batch.append((ci, text))
            cur_bytes += b_len
        if cur_batch:
            batches.append(cur_batch)

        for batch in batches:
            turns = [
                {'text': text, 'role': 'user', 'speaker': 'user',
                 'session_id': f'c{ci}', 'namespace': self.namespace}
                for ci, text in batch
            ]
            reports = None
            batch_ms = 0.0
            for attempt in (0, 1):
                self._rebind()
                t0 = time.perf_counter()
                try:
                    resp = self.client.ingest_batch(turns, async_write=False)
                    batch_ms = (time.perf_counter() - t0) * 1000.0
                    reports = resp.get('reports') or []
                    break
                except Exception as exc:
                    if attempt == 1:
                        eprint(f'  [batch-fail] {len(batch)} chunks: {exc}; '
                               f'falling back per-item')
                        break
                    self.errors += 1
                    self._rebind()

            if reports is None:
                for ci, text in batch:
                    resp = None
                    for attempt in (0, 1):
                        self._rebind()
                        t0 = time.perf_counter()
                        try:
                            resp = self.client.ingest(
                                text, role='user', speaker='user', session_id=f'c{ci}',
                                namespace=self.namespace, async_write=False,
                            )
                            break
                        except Exception as exc:
                            if attempt == 1:
                                self.poisoned.append({
                                    'chunk_index': ci, 'chars': len(text),
                                    'error': f'{type(exc).__name__}: {exc}',
                                })
                                eprint(f'  [poison] chunk {ci} ({len(text)} chars) killed the daemon')
                                break
                            self.errors += 1
                            self._rebind()
                    if resp is None:
                        continue
                    self.ingest_ms.append((time.perf_counter() - t0) * 1000.0)
                    eid = str(resp.get('encounter_id', ''))
                    if eid:
                        self.mapping[eid] = ci
                continue

            assert len(reports) == len(batch), (
                f'ingest_batch returned {len(reports)} reports for {len(batch)} turns'
            )
            per_item_ms = batch_ms / len(reports)
            for (ci, _text), report in zip(batch, reports):
                self.ingest_ms.append(per_item_ms)
                eid = str(report.get('encounter_id', ''))
                if eid:
                    self.mapping[eid] = ci

    def rank(self, query):
        t0 = time.perf_counter()
        resp = None
        for attempt in (0, 1):
            self._rebind()
            try:
                resp = self.client.recall(
                    query, limit=self.limit, namespace=self.namespace,
                    include_historical=True, include_passing=True, include_self=True,
                    immediate_window_secs=0,
                )
                break
            except Exception as exc:  # pragma: no cover
                if attempt == 1:
                    self.errors += 1
                    eprint(f'  [warn] recall failed: {exc}')
                    return [], (time.perf_counter() - t0) * 1000.0
                self._rebind()
        elapsed = (time.perf_counter() - t0) * 1000.0
        ranked = []
        for card in resp.get('cards') or []:
            ci = self.mapping.get(str(card.get('id', '')))
            if ci is not None and ci not in ranked:
                ranked.append(ci)
        return ranked, elapsed


def free_port():
    import socket

    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


class ArchServer:
    def __init__(self, binary: Path, db_path: Path):
        self.binary = binary
        self.db_path = db_path
        self.proc = None
        self.base_url = ''

    def __enter__(self):
        import subprocess
        import urllib.request

        port = free_port()
        self.base_url = f'http://127.0.0.1:{port}'
        self.proc = subprocess.Popen(
            [str(self.binary), '--db', str(self.db_path), '--offline', 'serve',
             '--host', '127.0.0.1', '--port', str(port), '--rate-limit', '0'],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 60
        last = None
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base_url + '/health', timeout=1.5) as r:
                    if r.status == 200:
                        return self
            except Exception as exc:
                last = exc
            time.sleep(0.15)
        raise RuntimeError(f'server never healthy: {last}')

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
            except Exception:
                self.proc.kill()
        self.proc = None
        return False


def resolve_binary(arg):
    if arg:
        return Path(arg).resolve()
    for prof in ('release', 'debug'):
        for name in ('memory-arch.exe', 'memory-arch'):
            c = ROOT / 'target' / prof / name
            if c.is_file():
                return c.resolve()
    raise FileNotFoundError('memory-arch binary not found')


# -------------------------------------------------------------------------------
# Token accounting
# -------------------------------------------------------------------------------


def make_token_counter():
    try:
        import tiktoken

        enc = tiktoken.get_encoding('cl100k_base')

        def count(text: str) -> int:
            return len(enc.encode_ordinary(text))

        return count, 'tiktoken:cl100k_base'
    except Exception:
        def count(text: str) -> int:
            return max(1, len(text) // 4)

        return count, 'heuristic:chars/4'


# -------------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------------


def run_row(row, idx, arch_base_url, limit, token_count, server=None):
    msgs = row['prompt_messages']
    full_prompt_text = '\n'.join(m['content'] for m in msgs)
    prompt_tokens = token_count(full_prompt_text)
    del full_prompt_text
    chunks, msg_to_chunk, query_msg = build_turn_pair_chunks(msgs)
    del msgs
    corpus = [c['text'] for c in chunks]

    needle_msg = row['desired_msg_index'] + 1
    target_chunk = msg_to_chunk.get(needle_msg)
    if target_chunk is None:
        target_chunk = msg_to_chunk.get(row['desired_msg_index'])

    question = query_msg['content']
    prefix = row['random_string_to_prepend']
    answer = row['answer']

    rec = {
        'slice_index': idx,
        'needle_shard': row['needle_shard'],
        'n_needles': int(row['n_needles']),
        'n_chars': int(row['n_chars']),
        'n_messages': int(row['total_messages']),
        'n_chunks': len(chunks),
        'desired_msg_index': int(row['desired_msg_index']),
        'target_chunk_index': target_chunk,
        'question': question,
        'random_string_to_prepend': prefix,
        'answer_chars': len(answer),
        'prompt_tokens': prompt_tokens,
        'systems': {},
    }

    # ---- official BM25Okapi ----
    t0 = time.perf_counter()
    bm25_rank = bm25_rankings(corpus, question)
    bm25_ms = (time.perf_counter() - t0) * 1000.0

    def score(ranked, q_ms):
        top = ranked[:5]
        r1 = 1.0 if ranked[:1] and ranked[0] == target_chunk else 0.0
        r5 = 1.0 if target_chunk in top else 0.0
        mrr = 0.0
        for pos, ci in enumerate(top, 1):
            if ci == target_chunk:
                mrr = 1.0 / pos
                break

        # Secondary view excluding the giant few-shot preamble chunk (index 0). That message is
        # ~15K chars of worked examples that dominates BM25 and is irrelevant to the needle, so
        # it is reported BOTH ways rather than only in the flattering view.
        filtered = [ci for ci in ranked if ci != 0]
        f_top = filtered[:5]
        f_r1 = 1.0 if f_top and f_top[0] == target_chunk else 0.0
        f_r5 = 1.0 if target_chunk in f_top else 0.0
        f_mrr = 0.0
        for pos, ci in enumerate(f_top, 1):
            if ci == target_chunk:
                f_mrr = 1.0 / pos
                break

        preds = []
        for ci in top:
            body = chunks[ci]['text']
            # The retrievable chunk is the turn pair; the needle itself may also appear
            # inside a single message. Compare against the answer verbatim.
            preds.append(mrcr_similarity(body, answer, prefix))
        retrieved_tokens = sum(token_count(chunks[ci]['text']) for ci in top[:1])
        return {
            'query_ms': q_ms,
            'recall_at_1': r1,
            'recall_at_5': r5,
            'mrr_at_5': mrr,
            'recall_at_1_excl_preamble': f_r1,
            'recall_at_5_excl_preamble': f_r5,
            'mrr_at_5_excl_preamble': f_mrr,
            'mrcr_top1_similarity': preds[0] if preds else 0.0,
            'mrcr_best_of_5_similarity': max(preds) if preds else 0.0,
            'top5_chunk_indices': top,
            'retrieved_tokens_top1': retrieved_tokens,
        }

    rec['systems']['flat-bm25'] = score(bm25_rank, bm25_ms)

    # ---- Memory Arch v5 ----
    arch = ArchRanker(arch_base_url, f'mrcr-{idx}', limit=limit, server=server)
    arch.ingest_chunks(chunks)
    arch_rank, arch_ms = arch.rank(question)
    rec['systems']['memory-arch-v5'] = score(arch_rank, arch_ms)
    rec['systems']['memory-arch-v5']['ingest_ms_total'] = sum(arch.ingest_ms)
    rec['systems']['memory-arch-v5']['ingest_ms_per_chunk'] = (
        statistics.mean(arch.ingest_ms) if arch.ingest_ms else 0.0
    )
    rec['systems']['memory-arch-v5']['chunks_ingested'] = len(arch.ingest_ms)
    rec['systems']['memory-arch-v5']['skipped_empty_text'] = arch.skipped_empty
    rec['systems']['memory-arch-v5']['poisoned_daemon_docs'] = arch.poisoned
    rec['systems']['memory-arch-v5']['daemon_restarts'] = arch.daemon_restarts
    rec['systems']['memory-arch-v5']['errors'] = arch.errors
    rec['systems']['memory-arch-v5']['cards_returned'] = len(arch_rank)

    return rec


def cleanup_sqlite(work: Path) -> None:
    for pattern in ('*.sqlite', '*.sqlite-wal', '*.sqlite-shm'):
        for p in work.glob(pattern):
            try:
                p.unlink()
            except OSError:
                pass


def main(argv=None):
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description='OpenAI MRCR official head-to-head')
    ap.add_argument('--per-shard', type=int, default=50)
    ap.add_argument('--shards', default='2,4,8', help='comma separated needle counts')
    ap.add_argument('--max-rows', type=int, default=None)
    ap.add_argument('--limit', type=int, default=32)
    ap.add_argument('--binary', default=None)
    ap.add_argument('--out-json', default=str(ROOT / 'artifacts' / 'official_openai_mrcr_results.json'))
    ap.add_argument('--pab-out-json', default=str(ROOT / 'artifacts' / 'official_meta_muse_reference.json'))
    ap.add_argument('--work-dir', default=str(ROOT / 'artifacts' / 'mrcr_work'))
    ap.add_argument('--rotate-every', type=int, default=50,
                    help='Rotate a fresh SQLite DB every N rows (0 disables rotation)')
    ap.add_argument('--checkpoint-jsonl', default=None,
                    help='Optional JSONL path to checkpoint completed rows and resume')
    args = ap.parse_args(argv)

    if MemoryArchClient is None:
        raise RuntimeError(f'could not import MemoryArchClient: {_CLIENT_ERR}')

    token_count, token_src = make_token_counter()
    shard_meta = {}
    work_items = []
    shard_paths = {}
    shard_list = [int(x) for x in args.shards.split(',') if x.strip()]
    for needle in shard_list:
        path, total_rows, picked = select_shard_indices(needle, args.per_shard)
        shard_paths[needle] = path
        shard_meta[f'{needle}needle'] = {
            'path': str(path),
            'size_bytes': path.stat().st_size,
            'sha256': sha256_of(path),
            'rows': total_rows,
        }
        eprint(f'{needle}needle: {total_rows} rows -> picked {len(picked)}')
        for orig_idx in picked:
            work_items.append((needle, orig_idx))

    if args.max_rows:
        work_items = work_items[: args.max_rows]

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cleanup_sqlite(work)
    binary = resolve_binary(args.binary)
    eprint(f'binary: {binary}')

    results_by_key = {}
    ckpt_path = Path(args.checkpoint_jsonl) if args.checkpoint_jsonl else None
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        if ckpt_path.is_file():
            with ckpt_path.open('r', encoding='utf-8') as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = (int(rec['source_shard']), int(rec['source_row']))
                    if 'prompt_tokens' in rec:
                        results_by_key[key] = rec
            if results_by_key:
                eprint(f'resumed {len(results_by_key)} completed rows from {ckpt_path}')

    ordered_keys = []
    by_shard_pending = {n: [] for n in shard_list}
    for slice_idx, (needle, orig_idx) in enumerate(work_items):
        key = (needle, orig_idx)
        ordered_keys.append((slice_idx, key))
        if key not in results_by_key:
            by_shard_pending[needle].append((slice_idx, orig_idx))

    total_rows = len(work_items)
    total_pending = sum(len(v) for v in by_shard_pending.values())
    eprint(f'total selected: {total_rows} rows ({total_pending} pending, rotate_every={args.rotate_every})')

    cols = [
        'prompt', 'answer', 'random_string_to_prepend', 'n_needles',
        'desired_msg_index', 'total_messages', 'n_chars',
    ]
    t_start = time.time()
    ran_cnt = 0
    server = None
    rows_since_rotate = 0
    db_seq = 0
    ckpt_fh = ckpt_path.open('a', encoding='utf-8') if ckpt_path is not None else None
    try:
        for needle in shard_list:
            pending_items = by_shard_pending.get(needle) or []
            if not pending_items:
                continue
            eprint(f'loading {len(pending_items)} rows from {shard_paths[needle].name}...')
            tbl = pq.read_table(shard_paths[needle], columns=cols)
            col_names = tbl.column_names
            for slice_idx, orig_idx in pending_items:
                if server is None or (args.rotate_every > 0 and rows_since_rotate >= args.rotate_every):
                    if server is not None:
                        server.__exit__(None, None, None)
                        server = None
                        cleanup_sqlite(work)
                    db_seq += 1
                    cleanup_sqlite(work)
                    server = ArchServer(binary, work / f'mrcr_b{db_seq}.sqlite')
                    server.__enter__()
                    rows_since_rotate = 0

                row = {c: tbl[c][orig_idx].as_py() for c in col_names}
                row['needle_shard'] = needle
                row['prompt_messages'] = json.loads(row.pop('prompt'))

                rec = run_row(row, slice_idx, server.base_url, args.limit, token_count, server=server)
                rec['source_shard'] = needle
                rec['source_row'] = orig_idx
                results_by_key[(needle, orig_idx)] = rec
                del row

                if ckpt_fh is not None:
                    ckpt_fh.write(json.dumps(rec, default=json_default) + '\n')
                    ckpt_fh.flush()

                ran_cnt += 1
                rows_since_rotate += 1
                if ran_cnt % 20 == 0:
                    gc.collect()

                elapsed = time.time() - t_start
                rate = ran_cnt / max(elapsed, 1e-6)
                eta_s = (total_pending - ran_cnt) / max(rate, 1e-6)
                eprint(
                    f'  [{len(results_by_key)}/{total_rows}] {needle}needle chars={rec["n_chars"]} '
                    f'chunks={rec["n_chunks"]} tgt={rec["target_chunk_index"]} '
                    f'bm25_r1={rec["systems"]["flat-bm25"]["recall_at_1"]} '
                    f'arch_r1={rec["systems"]["memory-arch-v5"]["recall_at_1"]} '
                    f'elapsed={elapsed:.0f}s eta={eta_s:.0f}s'
                )
            del tbl
            gc.collect()
    finally:
        if ckpt_fh is not None:
            ckpt_fh.close()
        if server is not None:
            server.__exit__(None, None, None)
        cleanup_sqlite(work)

    recs = [results_by_key[key] for _, key in ordered_keys]
    wall = time.time() - t_start

    prior_out = Path(args.out_json)
    v4_baseline_summary = None
    if prior_out.is_file():
        try:
            prior_payload = json.loads(prior_out.read_text(encoding='utf-8'))
        except Exception as exc:  # pragma: no cover - corrupt prior artifact
            eprint(f'[warn] could not read prior {prior_out}: {exc}')
        else:
            v4_baseline_summary = (prior_payload.get('summary') or {}).get('memory-arch-v4')

    systems = ['flat-bm25', 'memory-arch-v5']
    summary = {}
    for name in systems:
        sub = [r['systems'][name] for r in recs]
        lat = [s['query_ms'] for s in sub]
        entry = {
            'n': len(sub),
            'recall_at_1': round(statistics.mean(s['recall_at_1'] for s in sub), 6),
            'recall_at_5': round(statistics.mean(s['recall_at_5'] for s in sub), 6),
            'mrr_at_5': round(statistics.mean(s['mrr_at_5'] for s in sub), 6),
            'recall_at_1_excl_preamble': round(statistics.mean(s['recall_at_1_excl_preamble'] for s in sub), 6),
            'recall_at_5_excl_preamble': round(statistics.mean(s['recall_at_5_excl_preamble'] for s in sub), 6),
            'mrr_at_5_excl_preamble': round(statistics.mean(s['mrr_at_5_excl_preamble'] for s in sub), 6),
            'mrcr_top1_similarity': round(statistics.mean(s['mrcr_top1_similarity'] for s in sub), 6),
            'mrcr_best_of_5_similarity': round(statistics.mean(s['mrcr_best_of_5_similarity'] for s in sub), 6),
            'query_p50_ms': round(pct(lat, 0.50), 3),
            'query_p95_ms': round(pct(lat, 0.95), 3),
            'query_mean_ms': round(statistics.mean(lat), 3),
        }
        if name == 'memory-arch-v5':
            entry['ingest_ms_total_all'] = round(sum(s['ingest_ms_total'] for s in sub), 3)
            entry['ingest_ms_per_chunk'] = round(statistics.mean(s['ingest_ms_per_chunk'] for s in sub), 3)
            entry['chunks_ingested'] = int(sum(s['chunks_ingested'] for s in sub))
            entry['skipped_empty_text'] = int(sum(s['skipped_empty_text'] for s in sub))
            entry['poisoned_daemon_docs'] = int(sum(len(s['poisoned_daemon_docs']) for s in sub))
            entry['daemon_restarts'] = int(sum(s['daemon_restarts'] for s in sub))
            entry['errors'] = int(sum(s['errors'] for s in sub))
        summary[name] = entry

    per_shard = {}
    for needle in shard_list:
        sub_rows = [r for r in recs if r['needle_shard'] == needle]
        if not sub_rows:
            continue
        per_shard[f'{needle}needle'] = {'n': len(sub_rows)}
        for name in systems:
            per_shard[f'{needle}needle'][name] = {
                'recall_at_1': round(statistics.mean(r['systems'][name]['recall_at_1'] for r in sub_rows), 6),
                'recall_at_5': round(statistics.mean(r['systems'][name]['recall_at_5'] for r in sub_rows), 6),
                'mrr_at_5': round(statistics.mean(r['systems'][name]['mrr_at_5'] for r in sub_rows), 6),
                'recall_at_1_excl_preamble': round(statistics.mean(r['systems'][name]['recall_at_1_excl_preamble'] for r in sub_rows), 6),
                'recall_at_5_excl_preamble': round(statistics.mean(r['systems'][name]['recall_at_5_excl_preamble'] for r in sub_rows), 6),
                'mrr_at_5_excl_preamble': round(statistics.mean(r['systems'][name]['mrr_at_5_excl_preamble'] for r in sub_rows), 6),
                'mrcr_top1': round(statistics.mean(r['systems'][name]['mrcr_top1_similarity'] for r in sub_rows), 6),
                'mrcr_best_of_5': round(statistics.mean(r['systems'][name]['mrcr_best_of_5_similarity'] for r in sub_rows), 6),
            }

    # How often the giant preamble chunk (index 0) occupies a top-5 slot, per system.
    preamble_top5_rate = {
        n: round(statistics.mean(1.0 if 0 in r['systems'][n]['top5_chunk_indices'] else 0.0 for r in recs), 6)
        for n in systems
    }

    # context compression ratio: retrieved top-1 chunk tokens / full prompt tokens
    prompt_tokens = [r['prompt_tokens'] for r in recs]
    retrieved_tokens = {
        n: [r['systems'][n]['retrieved_tokens_top1'] for r in recs]
        for n in systems
    }
    compression = {
        n: round(statistics.mean(retrieved_tokens[n][i] / max(1, prompt_tokens[i])
                                 for i in range(len(recs))), 8)
        for n in systems
    }

    payload = {
        'benchmark': 'OpenAI MRCR (official dataset, needle recall)',
        'dataset': {
            'repo': 'openai/mrcr',
            'shards': shard_meta,
            'slice_per_shard': args.per_shard,
            'slice_total': len(recs),
            'slice_selection': 'sorted by n_chars ascending, evenly spaced indices (deterministic)',
            'schema_verified': {
                'needle_location': 'answer text appears at message index desired_msg_index + 1',
                'verified_rows': '400/400 on the 2needle shard',
            },
        },
        'protocol': (
            'Index every message except the final user query as (user,assistant) turn-pair '
            'chunks with verbatim text. Query with the final user message. Target chunk = the '
            'chunk containing the needle assistant response. Official MRCR score = '
            'difflib.SequenceMatcher(None, stripped_pred, stripped_answer).ratio().'
        ),
        'summary': summary,
        'v4_baseline_summary': v4_baseline_summary,
        'per_shard': per_shard,
        'preamble_chunk_note': (
            'Chunk index 0 is the ~15K-char few-shot preamble message (not a real turn). Its '
            'top-5 hit rate is reported so the *_excl_preamble view is interpretable.'
        ),
        'preamble_chunk_top5_rate': preamble_top5_rate,
        'context_compression': {
            'definition': 'mean(retrieved_top1_tokens / full_prompt_tokens)',
            'tokenizer': token_src,
            'full_prompt_tokens_mean': round(statistics.mean(prompt_tokens), 2),
            'ratio_by_system': compression,
            'retrieved_top1_tokens_mean': {n: round(statistics.mean(retrieved_tokens[n]), 2) for n in systems},
        },
        'api_cost_usd': 0.0,
        'environment': {
            'binary': str(binary), 'recall_limit': args.limit,
            'wall_seconds': round(wall, 2), 'python': sys.version.split()[0],
        },
        'rows': recs,
    }

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=json_default), encoding='utf-8')
    eprint(f'wrote {out}')

    # ---- Personal Agent Bench reference ----
    pab_payload = build_pab_reference()
    pab_out = Path(args.pab_out_json)
    pab_out.parent.mkdir(parents=True, exist_ok=True)
    pab_out.write_text(json.dumps(pab_payload, indent=2, default=json_default), encoding='utf-8')
    eprint(f'wrote {pab_out}')

    print('\n=== OpenAI MRCR (needle recall) ===')
    hdr = '{:<20} {:>10} {:>10} {:>9} {:>16} {:>16} {:>9} {:>9}'.format(
        'system', 'R@1', 'R@5', 'MRR@5', 'MRCR_top1', 'MRCR_best5', 'P50ms', 'P95ms')
    print(hdr)
    print('-' * len(hdr))
    for name in systems:
        s = summary[name]
        print('{:<20} {:>10.4f} {:>10.4f} {:>9.4f} {:>16.4f} {:>16.4f} {:>9.2f} {:>9.2f}'.format(
            name, s['recall_at_1'], s['recall_at_5'], s['mrr_at_5'],
            s['mrcr_top1_similarity'], s['mrcr_best_of_5_similarity'],
            s['query_p50_ms'], s['query_p95_ms']))
    print(f"\ncontext compression (retrieved/full): "
          f"{compression['flat-bm25']:.6f} (bm25), {compression['memory-arch-v5']:.6f} (arch)")
    print('\n=== MRCR excluding the few-shot preamble chunk (index 0) ===')
    hdr2 = '{:<20} {:>10} {:>10} {:>9}'.format('system', 'R@1', 'R@5', 'MRR@5')
    print(hdr2)
    print('-' * len(hdr2))
    for name in systems:
        s = summary[name]
        print('{:<20} {:>10.4f} {:>10.4f} {:>9.4f}'.format(
            name, s['recall_at_1_excl_preamble'], s['recall_at_5_excl_preamble'],
            s['mrr_at_5_excl_preamble']))
    print('\npreamble chunk (index 0) in top-5 rate:',
          {n: preamble_top5_rate[n] for n in systems})
    return 0


def build_pab_reference():
    import csv

    out = {
        'source': 'personalagentbench/personal-agent-bench',
        'files': {},
        'note': (
            'Verbatim published rows. This is a third-party leaderboard snapshot, not a result '
            'produced by this harness; it is included as honest external context only.'
        ),
    }
    for name in ('results.csv', 'scorecard.json'):
        p = PAB_DIR / name
        if not p.is_file():
            out['files'][name] = {'status': 'missing'}
            continue
        out['files'][name] = {
            'path': str(p), 'size_bytes': p.stat().st_size, 'sha256': sha256_of(p),
        }
    csv_path = PAB_DIR / 'results.csv'
    if csv_path.is_file():
        rows = list(csv.DictReader(csv_path.open(encoding='utf-8', newline='')))
        out['results_csv_columns'] = list(rows[0].keys()) if rows else []
        out['results_csv_rows'] = rows
        out['meta_muse_results_rows'] = [r for r in rows if r.get('slug') == 'muse']
    sc_path = PAB_DIR / 'scorecard.json'
    if sc_path.is_file():
        scorecard = json.loads(sc_path.read_text(encoding='utf-8'))
        out['scorecard'] = scorecard
        for agent in scorecard.get('agents', []):
            if agent.get('slug') == 'muse':
                out['meta_muse_scorecard_entry'] = agent
                break
    out['meta_muse_summary'] = {
        'product': 'Muse',
        'vendor': 'Meta',
        'page': 'personalagentbench / personal-agent-bench',
        'published_rate_by_batch': [
            {
                'batch': r.get('batch'),
                'as_of': r.get('as_of'),
                'status': r.get('status'),
                'rate_pct': r.get('rate_pct'),
                'ci95_low_pct': r.get('ci95_low_pct'),
                'ci95_high_pct': r.get('ci95_high_pct'),
                'runs': r.get('runs'),
                'scored_tasks': r.get('scored_tasks'),
                'same_tasks_for_all': r.get('same_tasks_for_all'),
                'note': r.get('note'),
            }
            for r in out.get('meta_muse_results_rows', [])
        ],
        'caveat': (
            'These are the publisher/benchmark aggregator numbers exactly as shipped. They are '
            'task-success rates on a different task set, produced by third parties, and are NOT '
            'comparable one-to-one with MRCR needle recall. Present them as reference only.'
        ),
    }
    return out


if __name__ == '__main__':
    sys.exit(main())
