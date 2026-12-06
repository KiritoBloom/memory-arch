#!/usr/bin/env python3
'''Fair, reproducible head-to-head benchmark on the official LoCoMo 10-conversation set.

Compares six systems on identical data and metrics:
  1. OpenClaw Flat Keyword (TF-IDF term overlap + recency)
  2. Dense Vector RAG (local multi-qa-MiniLM-L6-cos-v1, resolved from the on-disk HF snapshot)
  3. Dense + Cross-Encoder Rerank (local ms-marco-MiniLM-L6-v2, resolved from on-disk snapshot)
  4. Memory Arch v5 Pure Rust (Cortex + PPR, Jev disabled via --offline)
  5. Memory Arch v5 + Dense Hybrid (local query embedding into Memory Arch recall)
  6. Memory Arch + Live Jev Hybrid (only with --live-jev, capped by --max-usd)

All 1,540 answerable Category 1-4 QAs are always evaluated for the five local systems.
Category 5 (446 adversarial QAs) is excluded and reported transparently.

Every system receives identical speaker and temporal context: the raw session date and
speaker are prefixed onto every turn, so no system is handicapped by missing context.

With --live-jev the fully-ingested pure SQLite database is hot-copied (VACUUM INTO) to a
second database served with live Jev enabled, and only the deterministic stratified 40-QA
slice (10 each Cat 1-4) is re-run against the SAME already-ingested namespaces with
force_jev=True -- zero redundant ingest LLM spend. The identical 40 QAs are extracted from
each local system, giving a strict apples-to-apples 5-system table next to the full
1,540-QA 4-system table.

Usage:
  python benchmarks/locomo10_head_to_head.py
  python benchmarks/locomo10_head_to_head.py --live-jev --max-usd 0.08
  python benchmarks/locomo10_head_to_head.py --max-conversations 2 --out-json artifacts/smoke.json
'''

from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import request

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
CAT1_4 = (1, 2, 3, 4)
TOKEN_RE = re.compile(r'[a-z0-9]+')
EVIDENCE_RE = re.compile(r'D[0-9]+:[0-9]+')
SESSION_RE = re.compile(r'session_([0-9]+)')
DATE_FORMAT = '%I:%M %p on %d %B, %Y'
LOCAL_MODEL = 'sentence-transformers/multi-qa-MiniLM-L6-cos-v1'
CROSS_MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
WEIGHT_FILES = ('model.safetensors', 'pytorch_model.bin', 'tf_model.h5')

# Offline by default so a missing cache fails fast instead of waiting on network
# timeouts. A cache-less box (fresh Colab) may instead download from the Hub once.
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
    _CLIENT_IMPORT_ERROR = exc
else:
    _CLIENT_IMPORT_ERROR = None

STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'but', 'by', 'did', 'do',
    'does', 'for', 'from', 'had', 'has', 'have', 'he', 'her', 'him', 'his', 'how',
    'i', 'if', 'in', 'is', 'it', 'its', 'me', 'my', 'of', 'on', 'or', 'our', 'she',
    'so', 'that', 'the', 'their', 'them', 'then', 'there', 'they', 'this', 'to',
    'was', 'we', 'were', 'what', 'when', 'where', 'which', 'who', 'why', 'will',
    'with', 'you', 'your',
}


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


_TORCH_DEVICE: str | None = None


def resolve_torch_device() -> str:
    '''Pick the encoder device: env override, else CUDA when torch can see a GPU.'''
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


def device_batch_size(cpu_default: int) -> int:
    '''Wide batches saturate an L4/T4 GPU; CPU keeps its exact existing batch size.'''
    return 128 if resolve_torch_device() == 'cuda' else cpu_default


def allow_hub_network() -> None:
    '''Lift the offline flags this module set, so a cold cache can download.'''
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='LoCoMo-10 head-to-head benchmark')
    parser.add_argument('--dataset', default=None, help='path to locomo10.json')
    parser.add_argument('--binary', default=None, help='path to memory-arch binary')
    parser.add_argument('--live-jev', action='store_true', help='enable live Jev hybrid')
    parser.add_argument('--max-usd', type=float, default=0.05, help='live Jev USD ceiling')
    parser.add_argument('--max-conversations', type=int, default=None)
    parser.add_argument('--out-json', default='artifacts/locomo10_results.json')
    parser.add_argument('--stratified-live-n', type=int, default=40)
    parser.add_argument(
        '--work-dir',
        default='artifacts/locomo10_work',
        help='directory where pure.sqlite and the live hot copy are persisted',
    )
    return parser.parse_args(argv)


def load_env_files(paths: list[Path]) -> None:
    for path in paths:
        if not path.exists():
            continue
        for raw in path.read_text(encoding='utf-8', errors='ignore').splitlines():
            line = raw.strip().lstrip(chr(0xFEFF))
            if not line or line.startswith('#'):
                continue
            if line.startswith('export '):
                line = line[7:]
            if '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in (chr(34), chr(39)):
                value = value[1:-1]
            elif ' #' in value:
                value = value.split(' #', 1)[0].rstrip()
            if key:
                os.environ.setdefault(key, value)


def resolve_dataset(arg: str | None) -> Path:
    candidates: list[Path] = []
    if arg:
        candidates.append(Path(arg))
    candidates.extend([
        Path('../research/locomo10.json'),
        Path('research/locomo10.json'),
        ROOT.parent / 'research' / 'locomo10.json',
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError('could not locate locomo10.json; pass --dataset')


def resolve_binary(arg: str | None) -> Path:
    candidates: list[Path] = []
    if arg:
        candidates.append(Path(arg))
    for profile in ('release', 'debug'):
        for name in ('memory-arch.exe', 'memory-arch'):
            candidates.append(ROOT / 'target' / profile / name)
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError('memory-arch binary not found; run cargo build --release')


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return int(sock.getsockname()[1])


def wait_health(base_url: str, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with request.urlopen(base_url + '/health', timeout=1.5) as response:
                if response.status == 200:
                    return
        except Exception as exc:
            last_error = exc
        time.sleep(0.1)
    raise RuntimeError(f'server did not become healthy at {base_url}: {last_error}')


class ArchServer:
    def __init__(self, binary: Path, db_path: Path, offline: bool, max_usd: float):
        self.binary = binary
        self.db_path = db_path
        self.offline = offline
        self.max_usd = max_usd
        self.proc = None
        self.base_url = ''

    def __enter__(self) -> 'ArchServer':
        port = free_port()
        self.base_url = f'http://127.0.0.1:{port}'
        command = [str(self.binary), '--db', str(self.db_path)]
        if self.offline:
            command.append('--offline')
        else:
            command.extend(['--max-usd', f'{self.max_usd:.6f}'])
        command.extend([
            'serve',
            '--host',
            '127.0.0.1',
            '--port',
            str(port),
            # The benchmark drives the daemon over loopback as fast as it can; the
            # production default (600 req/min/IP) would throttle measurement instead of
            # protecting a network-exposed deployment.
            '--rate-limit',
            '0',
        ])
        self.proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=os.environ.copy(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wait_health(self.base_url)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=8)
        return False


@dataclass(frozen=True)
class Turn:
    dia_id: str
    speaker: str
    text: str
    session: int
    at: str | None
    raw_date: str | None = None

    @property
    def speaker_text(self) -> str:
        return f'{self.speaker}: {self.text}' if self.speaker else self.text

    @property
    def context_text(self) -> str:
        return f'[{self.raw_date}] {self.speaker_text}' if self.raw_date else self.speaker_text


@dataclass(frozen=True)
class QA:
    key: tuple[str, int]
    question: str
    answer: str
    evidence: tuple[str, ...]
    category: int


def parse_datetime(raw: Any) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    try:
        parsed = datetime.strptime(text, DATE_FORMAT)
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc).isoformat().replace('+00:00', 'Z')


def build_turns(sample: dict[str, Any]) -> list[Turn]:
    conversation = sample.get('conversation') or {}
    sessions: list[int] = []
    for key in conversation:
        match = SESSION_RE.fullmatch(key)
        if match:
            sessions.append(int(match.group(1)))
    turns: list[Turn] = []
    for number in sorted(sessions):
        raw_date_value = conversation.get(f'session_{number}_date_time')
        raw_date = str(raw_date_value).strip() if raw_date_value else None
        at = parse_datetime(raw_date)
        for item in conversation.get(f'session_{number}', []) or []:
            text = str(item.get('text', ''))
            if not text.strip():
                continue
            turns.append(
                Turn(
                    dia_id=str(item.get('dia_id', '')),
                    speaker=str(item.get('speaker', '')),
                    text=text,
                    session=number,
                    at=at,
                    raw_date=raw_date or None,
                )
            )
    return turns


def parse_evidence(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    chunks = [raw] if isinstance(raw, str) else list(raw)
    found: list[str] = []
    for chunk in chunks:
        for part in re.split(r'[;,]', str(chunk)):
            part = part.strip()
            if EVIDENCE_RE.fullmatch(part) and part not in found:
                found.append(part)
    return tuple(found)


def sample_qas(sample: dict[str, Any]) -> list[QA]:
    sample_id = str(sample.get('sample_id', ''))
    result: list[QA] = []
    for index, item in enumerate(sample.get('qa', []) or []):
        category = item.get('category')
        answer = item.get('answer')
        if category not in CAT1_4 or answer is None:
            continue
        result.append(
            QA(
                key=(sample_id, index),
                question=str(item.get('question', '')),
                answer=str(answer),
                evidence=parse_evidence(item.get('evidence')),
                category=int(category),
            )
        )
    return result


def stratified_keys(samples: list[dict[str, Any]], total: int) -> set[tuple[str, int]]:
    per_category = max(1, total // len(CAT1_4))
    remainder = max(0, total - per_category * len(CAT1_4))
    quotas = {
        category: per_category + (1 if position < remainder else 0)
        for position, category in enumerate(CAT1_4)
    }
    counts: Counter = Counter()
    keys: set[tuple[str, int]] = set()
    for sample in samples:
        for qa in sample_qas(sample):
            if counts[qa.category] >= quotas[qa.category]:
                continue
            counts[qa.category] += 1
            keys.add(qa.key)
    return keys


def normalize(text: Any) -> str:
    return ' '.join(str(text).lower().split())


def percentile(sorted_values: list[float], pct: int) -> float:
    if not sorted_values:
        return 0.0
    index = int(round((len(sorted_values) - 1) * pct / 100))
    return sorted_values[min(len(sorted_values) - 1, max(0, index))]


@dataclass
class CategoryAcc:
    n: int = 0
    hit5: int = 0
    hit10: int = 0
    mrr10: float = 0.0
    ans5: int = 0


@dataclass
class Acc:
    n: int = 0
    hit5: int = 0
    hit10: int = 0
    mrr10: float = 0.0
    ans5: int = 0
    ingest_ms: float = 0.0
    ingest_n: int = 0
    latencies: list[float] = field(default_factory=list)
    per_category: dict[int, CategoryAcc] = field(
        default_factory=lambda: {category: CategoryAcc() for category in CAT1_4}
    )
    # Per-QA outcome, so any deterministic subset can be re-scored exactly.
    records: dict[tuple[str, int], tuple[int, float, float, bool, bool, bool]] = field(
        default_factory=dict
    )

    def _accumulate(
        self,
        category: int,
        latency_ms: float,
        reciprocal: float,
        hit5: bool,
        hit10: bool,
        answer_hit: bool,
    ) -> None:
        self.n += 1
        self.latencies.append(latency_ms)
        self.hit5 += int(hit5)
        self.hit10 += int(hit10)
        self.mrr10 += reciprocal
        self.ans5 += int(answer_hit)
        bucket = self.per_category[category]
        bucket.n += 1
        bucket.hit5 += int(hit5)
        bucket.hit10 += int(hit10)
        bucket.mrr10 += reciprocal
        bucket.ans5 += int(answer_hit)

    def record(self, qa: QA, ranked: list[str], texts: list[str], latency_ms: float) -> None:
        gold = set(qa.evidence)
        top5 = set(ranked[:5])
        top10 = set(ranked[:10])
        hit5 = bool(gold & top5)
        hit10 = bool(gold & top10)
        reciprocal = 0.0
        for rank, dia_id in enumerate(ranked[:10], start=1):
            if dia_id in gold:
                reciprocal = 1.0 / rank
                break
        answer = normalize(qa.answer)
        answer_hit = bool(answer) and any(answer in normalize(text) for text in texts[:5])
        self._accumulate(qa.category, latency_ms, reciprocal, hit5, hit10, answer_hit)
        self.records[qa.key] = (
            qa.category,
            latency_ms,
            reciprocal,
            hit5,
            hit10,
            answer_hit,
        )

    def subset(self, keys: set[tuple[str, int]]) -> 'Acc':
        sub = Acc()
        sub.ingest_ms = self.ingest_ms
        sub.ingest_n = self.ingest_n
        for key in keys:
            record = self.records.get(key)
            if record is None:
                continue
            category, latency_ms, reciprocal, hit5, hit10, answer_hit = record
            sub._accumulate(category, latency_ms, reciprocal, hit5, hit10, answer_hit)
        return sub

    def summary(self, cost_usd: float) -> dict[str, Any]:
        n = max(1, self.n)
        latencies = sorted(self.latencies)
        return {
            'queries': self.n,
            'recall_at_5': self.hit5 / n,
            'recall_at_10': self.hit10 / n,
            'mrr_at_10': self.mrr10 / n,
            'answer_at_5': self.ans5 / n,
            'per_category': {
                str(category): {
                    'n': bucket.n,
                    'recall_at_5': bucket.hit5 / max(1, bucket.n),
                    'recall_at_10': bucket.hit10 / max(1, bucket.n),
                    'mrr_at_10': bucket.mrr10 / max(1, bucket.n),
                    'answer_at_5': bucket.ans5 / max(1, bucket.n),
                }
                for category, bucket in sorted(self.per_category.items())
            },
            'ingest_ms_per_turn': self.ingest_ms / max(1, self.ingest_n),
            'query_p50_ms': percentile(latencies, 50),
            'query_p95_ms': percentile(latencies, 95),
            'api_cost_usd': cost_usd,
        }


class FlatKeywordIndex:
    def __init__(self, texts: list[str], turns: list[Turn]):
        self.turns = list(turns)
        self.tokens: list[list[str]] = []
        document_frequency: Counter = Counter()
        for text in texts:
            tokens = [word for word in TOKEN_RE.findall(text.lower()) if word not in STOPWORDS]
            self.tokens.append(tokens)
            document_frequency.update(set(tokens))
        count = max(1, len(self.turns))
        self.idf = {
            word: math.log((count + 1) / (freq + 1)) + 1.0
            for word, freq in document_frequency.items()
        }
        self.norms = [math.sqrt(max(1, len(tokens))) for tokens in self.tokens]
        self.last_index = max(1, len(self.turns) - 1)

    def search(self, query: str, k: int = 10) -> list[str]:
        query_terms = [word for word in TOKEN_RE.findall(query.lower()) if word not in STOPWORDS]
        scores: list[float] = []
        for position, tokens in enumerate(self.tokens):
            if not tokens or not query_terms:
                scores.append(0.0)
                continue
            term_frequency = Counter(tokens)
            score = sum(
                term_frequency.get(term, 0) * self.idf.get(term, 0.0)
                for term in query_terms
            )
            score /= self.norms[position]
            score += 0.05 * (position / self.last_index)
            scores.append(score)
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)[:k]
        return [self.turns[index].dia_id for index in order if scores[index] > 0.0]


class DenseRetriever:
    def __init__(self, model: Any, texts: list[str], turns: list[Turn]):
        self.model = model
        self.turns = list(turns)
        self.embeddings = model.encode(
            list(texts),
            batch_size=device_batch_size(64),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def top_indices(self, query: str, k: int) -> list[int]:
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        similarities = self.embeddings @ query_embedding
        order = similarities.argsort()[::-1][:k]
        return [int(index) for index in order]

    def search(self, query: str, k: int = 10) -> list[str]:
        return [self.turns[index].dia_id for index in self.top_indices(query, k)]


class RerankRetriever:
    def __init__(self, dense: DenseRetriever, cross_encoder: Any, texts: list[str]):
        self.dense = dense
        self.cross_encoder = cross_encoder
        self.texts = list(texts)

    def search(self, query: str, k: int = 10, pool: int = 20) -> list[str]:
        candidates = self.dense.top_indices(query, pool)
        if not candidates:
            return []
        pairs = [(query, self.texts[index]) for index in candidates]
        scores = self.cross_encoder.predict(
            pairs, batch_size=device_batch_size(64), show_progress_bar=False
        )
        ranked = sorted(zip(candidates, scores), key=lambda item: float(item[1]), reverse=True)
        return [self.dense.turns[index].dia_id for index, _ in ranked[:k]]


class MemoryArchRunner:
    def __init__(
        self,
        client: Any,
        namespace: str,
        encounter_to_dia: dict[str, str] | None = None,
        force_jev: bool = False,
    ):
        self.client = client
        self.namespace = namespace
        self.encounter_to_dia: dict[str, str] = (
            encounter_to_dia if encounter_to_dia is not None else {}
        )
        self.force_jev = force_jev
        self.errors = 0

    def ingest(self, turn: Turn) -> float:
        started = time.perf_counter()
        response = self.client.ingest(
            turn.speaker_text,
            role='user',
            speaker=turn.speaker or 'user',
            session_id=f's{turn.session}',
            namespace=self.namespace,
            at=turn.at,
            async_write=False,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        encounter_id = str(response.get('encounter_id', ''))
        if encounter_id:
            self.encounter_to_dia[encounter_id] = turn.dia_id
        return elapsed_ms

    def ingest_batch_turns(
        self,
        turns: list[Turn],
        embeddings: Any | None = None,
        batch_size: int = 64,
    ) -> float:
        if not turns:
            return 0.0
        total_ms = 0.0
        for start in range(0, len(turns), batch_size):
            chunk = turns[start:start + batch_size]
            batch_turns: list[dict[str, Any]] = []
            for offset, turn in enumerate(chunk):
                item: dict[str, Any] = {
                    'text': turn.speaker_text,
                    'role': 'user',
                    'speaker': turn.speaker or 'user',
                    'session_id': f's{turn.session}',
                    'namespace': self.namespace,
                }
                if turn.at is not None:
                    item['at'] = turn.at
                if embeddings is not None:
                    item['embedding'] = embeddings[start + offset].tolist()
                batch_turns.append(item)
            started = time.perf_counter()
            response = self.client.ingest_batch(batch_turns, async_write=False)
            total_ms += (time.perf_counter() - started) * 1000.0
            reports = response.get('reports') or []
            if len(reports) != len(batch_turns):
                raise RuntimeError(
                    f'ingest_batch returned {len(reports)} reports for '
                    f'{len(batch_turns)} turns in {self.namespace}'
                )
            for report, turn in zip(reports, chunk):
                encounter_id = str(report.get('encounter_id', ''))
                if encounter_id:
                    self.encounter_to_dia[encounter_id] = turn.dia_id
        started = time.perf_counter()
        self.client.consolidate(self.namespace)
        total_ms += (time.perf_counter() - started) * 1000.0
        return total_ms

    def retrieve(
        self,
        query: str,
        k: int = 10,
        query_embedding: list[float] | None = None,
    ) -> tuple[list[str], list[str]]:
        try:
            response = self.client.recall(
                query,
                limit=k,
                namespace=self.namespace,
                include_historical=False,
                include_passing=True,
                include_self=True,
                immediate_window_secs=0,
                force_jev=self.force_jev,
                query_embedding=query_embedding,
            )
        except Exception as exc:  # pragma: no cover - live backend fault
            self.errors += 1
            eprint(f'  [warn] recall failed in {self.namespace}: {exc}')
            return [], []
        cards = response.get('cards') or []
        ranked: list[str] = []
        for card in cards:
            dia_id = self.encounter_to_dia.get(str(card.get('id', '')))
            if dia_id and dia_id not in ranked:
                ranked.append(dia_id)
        texts = [str(card.get('text', '')) for card in cards[:5]]
        return ranked, texts


def hf_snapshot_dir(repo_id: str) -> Path | None:
    '''Resolve an already-downloaded HuggingFace snapshot without any network access.

    Snapshots live at ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<hash>/.
    A cache populated outside the `huggingface_hub` client can lack `refs/main`, which
    breaks `local_files_only=True` resolution even though every file is present. Pointing
    the loader straight at the snapshot directory sidesteps ref resolution entirely.
    '''
    hub = Path.home() / '.cache' / 'huggingface' / 'hub'
    snapshots = hub / f"models--{repo_id.replace('/', '--')}" / 'snapshots'
    if not snapshots.is_dir():
        return None
    matches: list[Path] = []
    for candidate in snapshots.iterdir():
        if not candidate.is_dir() or not (candidate / 'config.json').is_file():
            continue
        if not any((candidate / name).is_file() for name in WEIGHT_FILES):
            continue
        matches.append(candidate)
    if not matches:
        return None
    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0]


def load_dense_model() -> tuple[Any, str | None]:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover
        return None, f'sentence_transformers import failed: {exc}'
    errors: list[str] = []
    device = resolve_torch_device()
    eprint(f'dense model: device {device}')
    snapshot = hf_snapshot_dir(LOCAL_MODEL)
    if snapshot is not None:
        try:
            model = SentenceTransformer(str(snapshot), device=device)
            eprint(f'dense model: local snapshot {snapshot}')
            return model, None
        except Exception as exc:
            errors.append(f'snapshot {snapshot}: {exc}')
    try:
        model = SentenceTransformer(LOCAL_MODEL, device=device, local_files_only=True)
        eprint(f'dense model: hub cache {LOCAL_MODEL}')
        return model, None
    except Exception as exc:
        errors.append(f'hub {LOCAL_MODEL}: {exc}')
    try:
        # Cold Colab/fresh box: no local cache at all. Download instead of giving up.
        allow_hub_network()
        model = SentenceTransformer(LOCAL_MODEL, device=device)
        eprint(f'dense model: huggingface hub download {LOCAL_MODEL}')
        return model, None
    except Exception as exc:
        errors.append(f'hub download {LOCAL_MODEL}: {exc}')
    return None, ' | '.join(errors)


def load_cross_encoder() -> tuple[Any, str | None]:
    try:
        from sentence_transformers import CrossEncoder
    except Exception as exc:  # pragma: no cover
        return None, f'sentence_transformers import failed: {exc}'
    errors: list[str] = []
    device = resolve_torch_device()
    eprint(f'cross-encoder: device {device}')
    snapshot = hf_snapshot_dir(CROSS_MODEL)
    if snapshot is not None:
        try:
            model = CrossEncoder(str(snapshot), device=device)
            eprint(f'cross-encoder: local snapshot {snapshot}')
            return model, None
        except Exception as exc:
            errors.append(f'snapshot {snapshot}: {exc}')
    try:
        model = CrossEncoder(CROSS_MODEL, device=device, local_files_only=True)
        eprint(f'cross-encoder: hub cache {CROSS_MODEL}')
        return model, None
    except Exception as exc:
        errors.append(f'hub {CROSS_MODEL}: {exc}')
    try:
        allow_hub_network()
        model = CrossEncoder(CROSS_MODEL, device=device)
        eprint(f'cross-encoder: huggingface hub download {CROSS_MODEL}')
        return model, None
    except Exception as exc:
        errors.append(f'hub download {CROSS_MODEL}: {exc}')
    return None, ' | '.join(errors)


def print_table(label: str, systems: dict[str, Any]) -> None:
    print(f'\n=== {label} ===')
    header = '{:<38} {:>6} {:>6} {:>7} {:>6} {:>9} {:>7} {:>7} {:>8}'.format(
        'system', 'R@5', 'R@10', 'MRR@10', 'Ans@5', 'ing/turn', 'P50ms', 'P95ms', 'USD'
    )
    print(header)
    print('-' * len(header))
    for name, data in systems.items():
        if data.get('status') != 'ok':
            print('{:<38} unavailable: {}'.format(name, data.get('error', 'unknown')))
            continue
        print(
            '{:<38} {:>6.3f} {:>6.3f} {:>7.3f} {:>6.3f} {:>9.3f} {:>7.2f} {:>7.2f} {:>8.4f}'.format(
                name,
                data['recall_at_5'],
                data['recall_at_10'],
                data['mrr_at_10'],
                data['answer_at_5'],
                data['ingest_ms_per_turn'],
                data['query_p50_ms'],
                data['query_p95_ms'],
                data['api_cost_usd'],
            )
        )
    print(f'\nPer-category R@5 ({label}):')
    for name, data in systems.items():
        if data.get('status') != 'ok':
            continue
        parts: list[str] = []
        for category, bucket in data['per_category'].items():
            parts.append(f'Cat{category}={bucket["recall_at_5"]:.3f}(n={bucket["n"]})')
        print('  {:<38} {}'.format(name, '  '.join(parts)))


def print_report(results: dict[str, Any]) -> None:
    counts = results['counts']
    print('\n' + '=' * 112)
    print('LoCoMo-10 head-to-head - Memory Arch v5 (JARVIS & Enterprise Edition)')
    print('=' * 112)
    print(
        'conversations={conversations}  answerable Cat1-4={answerable_categories_1_to_4}  '
        'Cat5 adversarial excluded={category_5_adversarial_excluded}'.format(**counts)
    )
    print(f'dataset: {results["dataset"]}')
    print(f'binary : {results["binary"]}')
    for table in results['tables'].values():
        print_table(table['label'], table['systems'])
    print('\nwrote ' + str(results['out_path']))


def hot_copy_database(client: Any, destination: Path) -> None:
    '''Consistent snapshot of a live SQLite database via VACUUM INTO (`/v1/backup`).'''
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('', '-wal', '-shm'):
        stale = Path(str(destination) + suffix)
        if stale.exists():
            stale.unlink()
    client.backup(str(destination))
    if not destination.is_file():
        raise RuntimeError(f'hot copy did not produce {destination}')


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_env_files([ROOT / '.env', ROOT.parent / '.env'])
    dataset_path = resolve_dataset(args.dataset)
    binary = resolve_binary(args.binary)
    if MemoryArchClient is None:
        raise RuntimeError(f'could not import MemoryArchClient: {_CLIENT_IMPORT_ERROR}')

    with dataset_path.open('r', encoding='utf-8') as handle:
        samples = json.load(handle)
    if args.max_conversations:
        samples = samples[: max(0, args.max_conversations)]

    all_categories: Counter = Counter()
    answerable = 0
    for sample in samples:
        for item in sample.get('qa', []) or []:
            category = item.get('category')
            all_categories[category] += 1
            if category in CAT1_4 and item.get('answer') is not None:
                answerable += 1
    category5 = all_categories.get(5, 0)
    eprint(f'dataset: {dataset_path}')
    eprint(
        f'conversations: {len(samples)} | answerable Cat 1-4: {answerable} '
        f'| Category 5 adversarial excluded: {category5}'
    )
    eprint(f'binary: {binary}')

    live = bool(args.live_jev)
    if live and not os.environ.get('TYPESAFE_API_KEY'):
        eprint('[warn] --live-jev requested but TYPESAFE_API_KEY is missing; skipping live hybrid')
        live = False

    stratified: set[tuple[str, int]] | None = None
    if live:
        stratified = stratified_keys(samples, args.stratified_live_n)
        eprint(f'live-Jev deterministic stratified slice: {len(stratified)} QAs')

    flat_acc = Acc()
    dense_acc = Acc()
    rerank_acc = Acc()
    pure_acc = Acc()
    hybrid_acc = Acc()
    live_acc = Acc()

    dense_model, dense_error = load_dense_model()
    cross_model, cross_error = load_cross_encoder()
    if dense_error:
        eprint(f'[warn] Dense Vector RAG unavailable: {dense_error}')
    if cross_error:
        eprint(f'[warn] Cross-Encoder rerank unavailable: {cross_error}')

    pure_stats: dict[str, Any] = {}
    live_stats: dict[str, Any] = {}
    pure_cost = 0.0
    live_cost = 0.0
    pure_calls = 0
    live_calls = 0
    live_errors = 0

    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    v4_reference: dict[str, Any] = {}
    if out_path.is_file():
        try:
            prior_results = json.loads(out_path.read_text(encoding='utf-8'))
        except Exception as exc:  # pragma: no cover - corrupt prior artifact
            eprint(f'[warn] could not read prior {out_path}: {exc}')
        else:
            prior_v4 = prior_results.get('v4_reference')
            if isinstance(prior_v4, dict):
                v4_reference.update(prior_v4)
            prior_tables = prior_results.get('tables') or {}
            prior_full = (prior_tables.get('full_1540') or {}).get('systems') or {}
            prior_pure = prior_full.get('memory_arch_v4_pure_rust')
            if prior_pure is not None:
                v4_reference.setdefault('full_1540_memory_arch_v4_pure_rust', prior_pure)
            prior_stratified = prior_tables.get('stratified_40_live_jev')
            if prior_stratified is not None:
                v4_reference.setdefault('stratified_40_live_jev', prior_stratified)

    work_dir = Path(args.work_dir)
    if not work_dir.is_absolute():
        work_dir = ROOT / work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    pure_sqlite = work_dir / 'pure.sqlite'
    live_sqlite = work_dir / 'live.sqlite'
    for path in (pure_sqlite, live_sqlite):
        for suffix in ('', '-wal', '-shm'):
            stale = Path(str(path) + suffix)
            if stale.exists():
                stale.unlink()

    # Shared per-sample state so the live-Jev pass reuses the already-ingested namespaces
    # and the exact encounter -> dia_id mapping.
    per_sample: dict[str, dict[str, Any]] = {}

    with ExitStack() as stack:
        pure_server = stack.enter_context(
            ArchServer(binary, pure_sqlite, offline=True, max_usd=0.0)
        )
        pure_client = MemoryArchClient(
            base_url=pure_server.base_url, namespace='default', timeout=60.0
        )

        for sample in samples:
            sample_id = str(sample.get('sample_id', ''))
            turns = build_turns(sample)
            if not turns:
                continue
            texts = [turn.context_text for turn in turns]
            dia_to_text = {turn.dia_id: text for turn, text in zip(turns, texts)}
            qas = sample_qas(sample)
            if not qas:
                continue

            started = time.perf_counter()
            flat = FlatKeywordIndex(texts, turns)
            flat_ingest_ms = (time.perf_counter() - started) * 1000.0
            flat_acc.ingest_ms += flat_ingest_ms
            flat_acc.ingest_n += len(turns)

            dense = None
            rerank = None
            if dense_model is not None:
                started = time.perf_counter()
                dense = DenseRetriever(dense_model, texts, turns)
                dense_ingest_ms = (time.perf_counter() - started) * 1000.0
                dense_acc.ingest_ms += dense_ingest_ms
                dense_acc.ingest_n += len(turns)
                rerank_acc.ingest_ms += dense_ingest_ms
                rerank_acc.ingest_n += len(turns)
                if cross_model is not None:
                    rerank = RerankRetriever(dense, cross_model, texts)

            encounter_to_dia: dict[str, str] = {}
            pure_runner = MemoryArchRunner(
                pure_client, f'pure-{sample_id}', encounter_to_dia=encounter_to_dia
            )
            pure_acc.ingest_ms += pure_runner.ingest_batch_turns(turns)
            pure_acc.ingest_n += len(turns)

            hybrid_runner = None
            hybrid_encounter_to_dia: dict[str, str] = {}
            if dense is not None:
                hybrid_runner = MemoryArchRunner(
                    pure_client,
                    f'hybrid-{sample_id}',
                    encounter_to_dia=hybrid_encounter_to_dia,
                )
                hybrid_batch_ms = hybrid_runner.ingest_batch_turns(
                    turns, embeddings=dense.embeddings
                )
                # Honest total: dense embedding compute + Memory Arch batch ingest/consolidate.
                hybrid_acc.ingest_ms += dense_ingest_ms + hybrid_batch_ms
                hybrid_acc.ingest_n += len(turns)

            per_sample[sample_id] = {
                'encounter_to_dia': encounter_to_dia,
                'hybrid_encounter_to_dia': hybrid_encounter_to_dia,
                'dia_to_text': dia_to_text,
            }

            for qa in qas:
                started = time.perf_counter()
                ranked = flat.search(qa.question, 10)
                latency = (time.perf_counter() - started) * 1000.0
                flat_acc.record(
                    qa, ranked, [dia_to_text.get(d, '') for d in ranked[:5]], latency
                )

                if dense is not None:
                    started = time.perf_counter()
                    ranked = dense.search(qa.question, 10)
                    latency = (time.perf_counter() - started) * 1000.0
                    dense_acc.record(
                        qa, ranked, [dia_to_text.get(d, '') for d in ranked[:5]], latency
                    )

                if rerank is not None:
                    started = time.perf_counter()
                    ranked = rerank.search(qa.question, 10)
                    latency = (time.perf_counter() - started) * 1000.0
                    rerank_acc.record(
                        qa, ranked, [dia_to_text.get(d, '') for d in ranked[:5]], latency
                    )

                started = time.perf_counter()
                ranked, card_texts = pure_runner.retrieve(qa.question, 10)
                latency = (time.perf_counter() - started) * 1000.0
                pure_acc.record(qa, ranked, card_texts, latency)

                if hybrid_runner is not None:
                    started = time.perf_counter()
                    q_emb = dense_model.encode(
                        [qa.question],
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )[0]
                    ranked, card_texts = hybrid_runner.retrieve(
                        qa.question, 10, query_embedding=q_emb.tolist()
                    )
                    latency = (time.perf_counter() - started) * 1000.0
                    hybrid_acc.record(qa, ranked, card_texts, latency)

            eprint(f'  [{sample_id}] turns={len(turns)} qas={len(qas)}')

        pure_client.flush()
        pure_stats = pure_client.stats()
        pure_cost = float(pure_stats.get('jev_estimated_cost_usd', 0.0) or 0.0)
        pure_calls = int(pure_stats.get('jev_live_calls', 0) or 0)

        if live:
            # Zero redundant ingest spend: clone the already-ingested database and only
            # re-run the deterministic 40-QA slice with force_jev=True.
            hot_copy_database(pure_client, live_sqlite)
            eprint(f'hot-copied ingest state -> {live_sqlite}')

            live_server = stack.enter_context(
                ArchServer(binary, live_sqlite, offline=False, max_usd=args.max_usd)
            )
            live_client = MemoryArchClient(
                base_url=live_server.base_url, namespace='default', timeout=180.0
            )
            for sample in samples:
                sample_id = str(sample.get('sample_id', ''))
                state = per_sample.get(sample_id)
                if state is None:
                    continue
                qas = [qa for qa in sample_qas(sample) if qa.key in stratified]
                if not qas:
                    continue
                live_runner = MemoryArchRunner(
                    live_client,
                    f'pure-{sample_id}',
                    encounter_to_dia=state['encounter_to_dia'],
                    force_jev=True,
                )
                for qa in qas:
                    started = time.perf_counter()
                    ranked, card_texts = live_runner.retrieve(qa.question, 10)
                    latency = (time.perf_counter() - started) * 1000.0
                    live_acc.record(qa, ranked, card_texts, latency)
                live_errors += live_runner.errors
                eprint(f'  [live {sample_id}] qas={len(qas)} errors={live_runner.errors}')
            live_client.flush()
            live_stats = live_client.stats()
            live_cost = float(live_stats.get('jev_estimated_cost_usd', 0.0) or 0.0)
            live_calls = int(live_stats.get('jev_live_calls', 0) or 0)

    full_systems: dict[str, Any] = {
        'openclaw_flat_keyword': {'status': 'ok', **flat_acc.summary(0.0)},
        'dense_vector_rag': (
            {'status': 'ok', **dense_acc.summary(0.0)}
            if dense_model is not None
            else {'status': 'unavailable', 'error': dense_error}
        ),
        'dense_cross_encoder_rerank': (
            {'status': 'ok', **rerank_acc.summary(0.0)}
            if dense_model is not None and cross_model is not None
            else {'status': 'unavailable', 'error': cross_error or dense_error}
        ),
        'memory_arch_v5_pure_rust': {
            'status': 'ok',
            **pure_acc.summary(pure_cost),
            'jev_live_calls': pure_calls,
            'jev_cost_usd': pure_cost,
            'data_scope': 'all conversations, all answerable Category 1-4 QAs',
        },
        'memory_arch_v5_hybrid_dense': (
            {
                'status': 'ok',
                **hybrid_acc.summary(0.0),
                'jev_live_calls': 0,
                'jev_cost_usd': 0.0,
                'data_scope': 'all conversations, all answerable Category 1-4 QAs',
                'query_embedding': 'multi-qa-MiniLM-L6-cos-v1 (local CPU, inside latency)',
            }
            if dense_model is not None
            else {'status': 'unavailable', 'error': dense_error}
        ),
    }

    results: dict[str, Any] = {
        'dataset': str(dataset_path),
        'binary': str(binary),
        'mode': 'full_1540_plus_stratified_40_live_jev' if live else 'full_offline_pure_rust',
        'counts': {
            'conversations': len(samples),
            'answerable_categories_1_to_4': answerable,
            'category_5_adversarial_excluded': category5,
            'evaluated_queries_per_system': flat_acc.n,
            'stratified_live_n': len(stratified) if stratified is not None else None,
        },
        'context_policy': (
            'every system ingests f"[<raw session date>] <speaker>: <text>" '
            '(speaker only when no date); Memory Arch sends text="<speaker>: <text>" '
            'with speaker=<speaker> and at=<parsed timestamp>'
        ),
        'tables': {
            'full_1540': {
                'label': (
                    f'FULL {flat_acc.n}-QA / {len(samples)} conversations '
                    '- 5 local systems'
                ),
                'queries_per_system': flat_acc.n,
                'systems': full_systems,
            }
        },
        'artifacts': {
            'pure_sqlite': str(pure_sqlite),
            'live_sqlite': str(live_sqlite) if live else None,
        },
        'out_path': '',
    }

    if live and stratified is not None:
        subset_flat = flat_acc.subset(stratified)
        subset_dense = dense_acc.subset(stratified)
        subset_rerank = rerank_acc.subset(stratified)
        subset_pure = pure_acc.subset(stratified)
        stratified_systems: dict[str, Any] = {
            'openclaw_flat_keyword': {'status': 'ok', **subset_flat.summary(0.0)},
            'dense_vector_rag': (
                {'status': 'ok', **subset_dense.summary(0.0)}
                if dense_model is not None
                else {'status': 'unavailable', 'error': dense_error}
            ),
            'dense_cross_encoder_rerank': (
                {'status': 'ok', **subset_rerank.summary(0.0)}
                if dense_model is not None and cross_model is not None
                else {'status': 'unavailable', 'error': cross_error or dense_error}
            ),
            'memory_arch_v5_pure_rust': {
                'status': 'ok',
                **subset_pure.summary(pure_cost),
                'jev_live_calls': pure_calls,
                'jev_cost_usd': pure_cost,
            },
            'memory_arch_v4_live_jev': {
                'status': 'ok' if live_acc.n else 'unavailable',
                **(
                    live_acc.summary(live_cost)
                    if live_acc.n
                    else {'queries': 0, 'error': 'no live recall produced'}
                ),
                'jev_live_calls': live_calls,
                'jev_cost_usd': live_cost,
                'max_usd': args.max_usd,
                'force_jev': True,
                'recall_errors': live_errors,
                'cache_hits': int(live_stats.get('jev_cache_hits', 0) or 0),
            },
        }
        results['tables']['stratified_40_live_jev'] = {
            'label': (
                f'STRATIFIED {live_acc.n}-QA live-Jev slice '
                '- 5 systems, identical QAs'
            ),
            'queries_per_system': live_acc.n,
            'seeded_from': 'hot copy of the fully-ingested pure.sqlite (0 extra ingest cost)',
            'systems': stratified_systems,
        }
        results['systems'] = stratified_systems
    else:
        results['systems'] = full_systems

    results['v4_reference'] = v4_reference
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results['out_path'] = str(out_path)
    print_report(results)
    out_path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
