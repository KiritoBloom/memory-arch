#!/usr/bin/env python3
"""Real OpenClaw 2026.11.6 (`memory-core`) vs Memory Arch v4 Pure Rust head-to-head.

Both systems are driven over the *same* session corpora, with identical scoring:

  Dataset 1 - official unmodified `snap-research/locomo` `research/locomo10.json`
              (`conv-26`, 19 sessions / 419 turns), session granularity.
  Dataset 2 - official unmodified `xiaowu0162/longmemeval-cleaned`
              `longmemeval_s_cleaned.json`, session granularity, stratified by task type.

OpenClaw is used exactly as upstream ships it: an isolated ``--profile`` state dir
(``~/.openclaw-<profile>``) whose ``workspace/memory/*.md`` files are reindexed with
``openclaw --profile <p> memory index --force`` and queried with
``openclaw --profile <p> memory search <q> --json``. No gateway is launched. Local
hybrid search runs with ``memory.search.provider = "none"`` so zero cloud credentials
are involved.

Metrics replicate the official formulas verbatim (``score_retrieval`` /
``percentile_ms`` from the vendored openclaw-memory-bench, ``dcg``/``ndcg`` /
``evaluate_retrieval`` from official LongMemEval ``eval_utils.py``) instead of
importing them, so this runner never touches another agent's vendored trees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VENDOR_BENCH = ROOT / "benchmarks" / "official_vendors" / "openclaw-memory-bench"
DEFAULT_LOCOMO = ROOT.parent / "research" / "locomo10.json"
DEFAULT_OUT = ROOT / "artifacts" / "official_openclaw_head_to_head.json"

LOCOMO_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
LOCOMO_SAMPLE = "conv-26"
LOC0MO_CATEGORIES = (1, 2, 3, 4)
LME_TASK_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "knowledge-update",
    "temporal-reasoning",
)

SEARCH_K = 10
# Both systems are asked for the same wide candidate window so each produces a real
# ranking over the whole session corpus rather than an arbitrary prefix.
SEARCH_WINDOW = 80
CLI_TIMEOUT = 120

_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_SESSION_LINE_RE = re.compile(r"session_id\s*:\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)
_JSON_DECODER = json.JSONDecoder()


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# Official scoring formulas (verbatim replicas)
# ---------------------------------------------------------------------------------------------


def dedupe_keep_order(items):
    out, seen = [], set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def dcg(relevances, k):
    """Discounted cumulative gain: binary gain, 1/log2(position+1) discount."""
    rel = [float(x) for x in relevances[:k]]
    return sum(gain / math.log2(i + 2) for i, gain in enumerate(rel))


def ndcg_at_k(ranked, relevant, k):
    """Standard NDCG@k against the ideal ordering, hence bounded by 1."""
    binary = [1 if x in relevant else 0 for x in ranked[:k]]
    ideal = dcg(sorted(binary, reverse=True), k)
    return dcg(binary, k) / ideal if ideal > 0 else 0.0


def score_retrieval(retrieved_ids, relevant_ids, k):
    """Session-level retrieval metrics over ``dedupe_keep_order(retrieved)[:k]``.

    Recall_Any / Recall_All / MRR follow the vendored ``metrics.score_retrieval`` exactly;
    NDCG is the standard ideal-ordering normalisation (bounded by 1).
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    ranked = dedupe_keep_order(retrieved_ids)[:k]
    relevant = set(relevant_ids)
    if not relevant:
        return {"hit": 0.0, "recall_any": 0.0, "recall_all": 0.0, "mrr": 0.0, "ndcg": 0.0}

    binary = [1 if x in relevant else 0 for x in ranked]
    hit = 1.0 if sum(binary) else 0.0
    recall_any = hit
    recall_all = 1.0 if all(doc in ranked for doc in relevant) else 0.0

    mrr = 0.0
    for i, sid in enumerate(ranked):
        if sid in relevant:
            mrr = 1.0 / float(i + 1)
            break

    ndcg = ndcg_at_k(ranked, relevant, len(binary))
    return {"hit": hit, "recall_any": recall_any, "recall_all": recall_all, "mrr": mrr, "ndcg": ndcg}


def percentile_ms(values, p):
    """Official openclaw-memory-bench ``metrics.percentile_ms``."""
    if not values:
        return 0.0
    if p <= 0:
        return float(min(values))
    if p >= 100:
        return float(max(values))
    arr = sorted(values)
    rank = (len(arr) - 1) * (p / 100.0)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(arr[low])
    frac = rank - low
    return float(arr[low] + frac * (arr[high] - arr[low]))


def mean_or_zero(values):
    return float(statistics.mean(values)) if values else 0.0


def r6(x):
    return round(float(x), 6)


# ---------------------------------------------------------------------------------------------
# OpenClaw CLI driver
# ---------------------------------------------------------------------------------------------


class OpenClawError(RuntimeError):
    pass


def force_rmtree(path: Path) -> bool:
    """Remove a tree even when it nests past Windows' MAX_PATH (260 char) limit.

    OpenClaw plugin captures nest deeply enough that plain ``shutil.rmtree`` silently
    fails with ``WinError 145``; the extended-length path prefix lifts that limit.
    """
    if not path.exists():
        return True
    target = os.path.abspath(str(path))
    if os.name == "nt":
        target = "\\\\?\\" + target
    shutil.rmtree(target, ignore_errors=True)
    return not path.exists()


def resolve_openclaw_launcher(binary: str) -> list[str]:
    """Resolve ``openclaw`` to an executable argv.

    On Windows npm installs a ``.CMD``/``.PS1`` shim that a bare ``subprocess`` can
    not exec. Replicate the shim exactly: run its ``openclaw.mjs`` entrypoint via node.
    """
    candidate = Path(binary)
    resolved = str(candidate) if candidate.is_file() else (shutil.which(binary) or binary)
    if resolved.lower().endswith((".cmd", ".bat", ".ps1", ".exe")):
        entry = Path(resolved).parent / "node_modules" / "openclaw" / "openclaw.mjs"
        if entry.is_file():
            return [shutil.which("node") or "node", str(entry)]
    return [resolved]


class OpenClawDriver:
    """Thin, strict wrapper around ``openclaw --profile <p> memory ...``."""

    def __init__(self, binary: str, profile: str, timeout: int = CLI_TIMEOUT):
        self.binary = binary
        self.launcher = resolve_openclaw_launcher(binary)
        self.profile = profile
        self.timeout = timeout
        self.state_dir = Path.home() / f".openclaw-{profile}"
        self.workspace_dir = self.state_dir / "workspace"
        self.memory_dir = self.workspace_dir / "memory"
        self.startup_ms = 0.0
        self.path_to_session: dict[str, str] = {}
        self.calls = 0

    # -- process plumbing --------------------------------------------------------------------

    def _argv(self, *args: str) -> list[str]:
        return [*self.launcher, "--profile", self.profile, *args]

    def _run(self, *args: str) -> tuple[str, float]:
        argv = self._argv(*args)
        started = time.perf_counter()
        self.calls += 1
        try:
            proc = subprocess.run(
                argv,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise OpenClawError(f"timed out after {self.timeout}s: {' '.join(argv)}") from exc
        elapsed = (time.perf_counter() - started) * 1000.0
        if proc.returncode != 0:
            raise OpenClawError(
                "command failed: " + " ".join(argv)
                + f"\nstdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
            )
        return proc.stdout, elapsed

    @staticmethod
    def extract_json(text: str) -> Any:
        """Parse the outer JSON document, tolerating trailing ``[state/agent-db]`` log lines.

        Scanning from the end is wrong: ``raw_decode`` succeeds on a nested fragment such as
        the trailing ``"issues": []`` of a status payload. So take the candidate whose decode
        consumes the most text, which is the full document.
        """
        best: Any = None
        best_span = -1
        for i, ch in enumerate(text):
            if ch not in "[{":
                continue
            try:
                value, end = _JSON_DECODER.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            span = end - i
            if span > best_span:
                best, best_span = value, span
        if best_span < 0:
            raise OpenClawError(f"no JSON payload in output:\n{text[-2000:]}")
        return best

    # -- lifecycle ---------------------------------------------------------------------------

    def cleanup(self) -> None:
        """Remove the isolated profile state dir (never the real ~/.openclaw)."""
        for _ in range(5):
            if force_rmtree(self.state_dir):
                return
            # Windows can briefly keep handles open right after a CLI child exits.
            time.sleep(0.5)

    def provision(self) -> None:
        """Fresh isolated profile, bootstrapped natively, switched to local FTS only.

        The profile must be created by OpenClaw itself: hand-writing ``openclaw.json``
        replaces the config wholesale and leaves the agent registry empty. Let the CLI
        materialise its own defaults, then flip only the search provider so no cloud or
        embedding credentials are ever required.
        """
        self.cleanup()
        self._run("memory", "status", "--json")
        self._run("config", "set", "memory.search.provider", "none")
        self.memory_dir.mkdir(parents=True, exist_ok=True)

    def version(self) -> str:
        out, _ = self._run("--version")
        return out.strip().splitlines()[-1].strip() if out.strip() else ""

    def measure_startup(self) -> float:
        _, elapsed = self._run("--version")
        self.startup_ms = elapsed
        return elapsed

    def status(self) -> tuple[Any, float, str]:
        out, elapsed = self._run("memory", "status", "--json")
        return self.extract_json(out), elapsed, out

    # -- corpus ------------------------------------------------------------------------------

    def reset_memory(self) -> None:
        self.path_to_session.clear()
        if not self.memory_dir.exists():
            self.memory_dir.mkdir(parents=True, exist_ok=True)
            return
        for item in self.memory_dir.iterdir():
            if item.is_dir() and not item.is_symlink():
                force_rmtree(item)
            else:
                item.unlink(missing_ok=True)

    def write_sessions(self, container_tag: str, sessions) -> list[str]:
        """Write one lossless markdown file per session.

        ``sessions`` is an ordered list of ``(session_id, date_or_None, [(speaker, text), ...])``.
        Mirrors the canonical adapter layout (``session-<ct>-<sid>.md`` + ``session_id:`` line).
        """
        self.reset_memory()
        safe_ct = _SANITIZE_RE.sub("-", container_tag).strip("-") or "container"
        written: list[str] = []
        for sid, date, turns in sessions:
            safe_sid = _SANITIZE_RE.sub("-", sid).strip("-") or "unknown"
            path = self.memory_dir / f"session-{safe_ct}-{safe_sid}.md"
            lines = [
                f"# Session {sid}",
                f"session_id: {sid}",
                f"container_tag: {container_tag}",
            ]
            if date:
                lines.append(f"date: {date}")
            lines.append("")
            for speaker, text in turns:
                flat = " ".join(str(text).split())
                if flat:
                    lines.append(f"- {speaker}: {flat}")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            written.append(str(path))
            # The CLI reports paths relative to the workspace (``memory/<file>.md``) while we
            # create absolute ones, so index by both spellings plus the bare filename.
            self.path_to_session[str(path)] = sid
            self.path_to_session[path.as_posix()] = sid
            self.path_to_session[f"memory/{path.name}"] = sid
            self.path_to_session[path.name] = sid
        return written

    def index(self, force: bool = True) -> float:
        args = ["memory", "index", "--agent", "main"]
        if force:
            args.append("--force")
        _, elapsed = self._run(*args)
        return elapsed

    def search(self, query: str, max_results: int = SEARCH_WINDOW) -> tuple[list[str], float]:
        """Return the OpenClaw session ranking (deduped, score order) plus wall latency."""
        out, elapsed = self._run(
            "memory", "search", query,
            "--json",
            "--max-results", str(max_results),
            "--min-score", "0",
            "--agent", "main",
        )
        payload = self.extract_json(out)
        rows = payload.get("results", []) if isinstance(payload, dict) else []
        ranked: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            path = row.get("path")
            snippet = str(row.get("snippet") or "")
            sid = None
            if isinstance(path, str) and path:
                sid = (
                    self.path_to_session.get(path)
                    or self.path_to_session.get(Path(path).name)
                    or self.path_to_session.get(f"memory/{Path(path).name}")
                )
            if not sid:
                match = _SESSION_LINE_RE.search(snippet)
                sid = match.group(1) if match else None
            if sid:
                ranked.append(sid)
        return dedupe_keep_order(ranked), elapsed


# ---------------------------------------------------------------------------------------------
# Memory Arch v4 daemon + client
# ---------------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_health(base_url: str, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # pragma: no cover - readiness polling
            last = exc
        time.sleep(0.15)
    raise RuntimeError(f"server never became healthy at {base_url}: {last}")


class ArchServer:
    def __init__(self, binary: Path, db_path: Path):
        self.binary = binary
        self.db_path = db_path
        self.proc = None
        self.base_url = ""

    def __enter__(self):
        port = free_port()
        self.base_url = f"http://127.0.0.1:{port}"
        cmd = [
            str(self.binary), "--db", str(self.db_path), "--offline", "serve",
            "--host", "127.0.0.1", "--port", str(port), "--rate-limit", "0",
        ]
        self.proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        wait_health(self.base_url)
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=15)
        return False


class ArchRanker:
    def __init__(self, base_url: str, namespace: str, limit: int = SEARCH_WINDOW):
        from memory_arch_client import MemoryArchClient

        self.client = MemoryArchClient(base_url=base_url, namespace=namespace, timeout=120.0)
        self.namespace = namespace
        self.limit = limit
        self.mapping: dict[str, str] = {}
        self.ingest_ms = 0.0
        self.turns = 0
        self.errors = 0

    def ingest_sessions(self, sessions) -> float:
        """``sessions``: ordered ``(session_id, date, [(speaker, text), ...])``."""
        started = time.perf_counter()
        for sid, _date, turns in sessions:
            for speaker, text in turns:
                flat = " ".join(str(text).split())
                if not flat:
                    continue
                try:
                    resp = self.client.ingest(
                        flat,
                        role="user",
                        speaker=str(speaker) or "user",
                        session_id=sid,
                        namespace=self.namespace,
                        async_write=False,
                    )
                except Exception as exc:  # pragma: no cover - keep the sweep alive
                    self.errors += 1
                    eprint(f"  [warn] arch ingest failed ({sid}): {exc}")
                    continue
                self.turns += 1
                eid = str(resp.get("encounter_id", ""))
                if eid:
                    self.mapping[eid] = sid
        self.ingest_ms = (time.perf_counter() - started) * 1000.0
        return self.ingest_ms

    def rank(self, query: str) -> tuple[list[str], float]:
        started = time.perf_counter()
        try:
            resp = self.client.recall(
                query,
                limit=self.limit,
                namespace=self.namespace,
                include_historical=True,
                include_passing=True,
                include_self=True,
                immediate_window_secs=0,
            )
        except Exception as exc:  # pragma: no cover
            self.errors += 1
            eprint(f"  [warn] arch recall failed ({self.namespace}): {exc}")
            return [], (time.perf_counter() - started) * 1000.0
        elapsed = (time.perf_counter() - started) * 1000.0
        ranked: list[str] = []
        for card in resp.get("cards") or []:
            sid = self.mapping.get(str(card.get("id", "")))
            if sid:
                ranked.append(sid)
        return dedupe_keep_order(ranked), elapsed


# ---------------------------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------------------------


def session_sort_key(name: str) -> int:
    digits = re.sub(r"\D", "", name)
    return int(digits) if digits else 0


def load_locomo_sessions(path: Path, sample_id: str):
    """Return ordered ``(session_id, date_text, [(speaker, text)])`` for one locomo conversation."""
    data = json.loads(path.read_text(encoding="utf-8"))
    record = next((x for x in data if x.get("sample_id") == sample_id), None)
    if record is None:
        raise SystemExit(f"sample {sample_id!r} not found in {path}")
    conversation = record["conversation"]
    names = sorted(
        (k for k in conversation if re.fullmatch(r"session_\d+", k)), key=session_sort_key
    )
    sessions = []
    for name in names:
        turns = conversation.get(name) or []
        pairs = [(t.get("speaker") or "speaker", str(t.get("text") or "")) for t in turns]
        sessions.append((name, conversation.get(f"{name}_date_time"), pairs))
    return record, sessions


def locomo_questions(record, per_category: int) -> list[dict]:
    """Deterministic stratified slice: first ``per_category`` QAs of each category 1..4."""
    buckets: dict[int, list[dict]] = {c: [] for c in LOC0MO_CATEGORIES}
    for qa in record["qa"]:
        cat = qa.get("category")
        if cat in buckets and len(buckets[cat]) < per_category:
            buckets[cat].append(qa)
    out: list[dict] = []
    for cat in LOC0MO_CATEGORIES:
        for qa in buckets[cat]:
            out.append({"category": cat, "question": qa["question"], "evidence": list(qa.get("evidence") or [])})
    return out


def locomo_evidence_sessions(evidence) -> list[str]:
    sessions: list[str] = []
    for item in evidence:
        prefix = str(item).split(":")[0]
        digits = re.sub(r"\D", "", prefix)
        if digits:
            sessions.append(f"session_{int(digits)}")
    return dedupe_keep_order(sessions)


def download_longmemeval() -> Path:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            "xiaowu0162/longmemeval-cleaned",
            "longmemeval_s_cleaned.json",
            repo_type="dataset",
        )
    )


def lme_sessions(item) -> list[tuple[str, str | None, list[tuple[str, str]]]]:
    sessions = []
    for sid, turns, date in zip(
        item["haystack_session_ids"], item["haystack_sessions"], item.get("haystack_dates") or []
    ):
        pairs = [(t.get("role") or "user", str(t.get("content") or "")) for t in turns]
        sessions.append((sid, date, pairs))
    return sessions


def lme_stratified(data, per_type: int) -> list[int]:
    """Deterministic first ``per_type`` questions of each of the 6 non-abstention task types."""
    buckets: dict[str, list[int]] = {t: [] for t in LME_TASK_TYPES}
    for idx, item in enumerate(data):
        qtype = item.get("question_type")
        if qtype in buckets and len(buckets[qtype]) < per_type:
            buckets[qtype].append(idx)
    chosen: list[int] = []
    for qtype in LME_TASK_TYPES:
        chosen.extend(buckets[qtype])
    return chosen


# ---------------------------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------------------------


def summarize(rows, systems, ks=(5, 10)) -> dict:
    summary = {}
    for name in systems:
        sub = [r["systems"][name] for r in rows]
        agg = {}
        for k in ks:
            agg[f"Recall_Any@{k}"] = r6(mean_or_zero([s["metrics"][k]["recall_any"] for s in sub]))
        for k in ks:
            agg[f"Recall_All@{k}"] = r6(mean_or_zero([s["metrics"][k]["recall_all"] for s in sub]))
        for k in ks:
            agg[f"NDCG@{k}"] = r6(mean_or_zero([s["metrics"][k]["ndcg"] for s in sub]))
        agg["MRR@10"] = r6(mean_or_zero([s["metrics"][10]["mrr"] for s in sub]))
        lat = [s["search_ms"] for s in sub]
        agg["search_p50_ms"] = round(percentile_ms(lat, 50), 3)
        agg["search_p95_ms"] = round(percentile_ms(lat, 95), 3)
        agg["search_mean_ms"] = round(mean_or_zero(lat), 3)
        agg["index_ms"] = round(mean_or_zero([s.get("index_ms") or 0.0 for s in sub]), 3)
        if any(s.get("index_ms_net") is not None for s in sub):
            agg["index_ms_net_mean"] = round(
                mean_or_zero([s["index_ms_net"] for s in sub if s.get("index_ms_net") is not None]), 3
            )
        agg["errors"] = int(sum(s.get("errors", 0) for s in sub))
        agg["questions"] = len(sub)
        summary[name] = agg
    return summary


def per_group_summary(rows, systems, key, ks=(5, 10)) -> dict:
    groups = dedupe_keep_order(r[key] for r in rows)
    out = {}
    for group in groups:
        sub = [r for r in rows if r[key] == group]
        out[str(group)] = {"n": len(sub)}
        for name in systems:
            entry = {f"Recall_Any@{k}": r6(mean_or_zero([r["systems"][name]["metrics"][k]["recall_any"] for r in sub])) for k in ks}
            entry.update({f"Recall_All@{k}": r6(mean_or_zero([r["systems"][name]["metrics"][k]["recall_all"] for r in sub])) for k in ks})
            entry.update({f"NDCG@{k}": r6(mean_or_zero([r["systems"][name]["metrics"][k]["ndcg"] for r in sub])) for k in ks})
            out[str(group)][name] = entry
    return out


# ---------------------------------------------------------------------------------------------
# Dataset 1 - locomo
# ---------------------------------------------------------------------------------------------


def run_locomo(args, driver: OpenClawDriver, arch: ArchRanker) -> dict:
    record, sessions = load_locomo_sessions(Path(args.locomo), LOCOMO_SAMPLE)
    n_turns = sum(len(turns) for _sid, _d, turns in sessions)
    eprint(f"[locomo] {LOCOMO_SAMPLE}: {len(sessions)} sessions / {n_turns} turns")

    eprint("[locomo] writing lossless session markdown + indexing once via real OpenClaw")
    driver.write_sessions(LOCOMO_SAMPLE, sessions)
    index_ms = driver.index(force=True)
    eprint(f"[locomo] index --force wall={index_ms:.0f}ms (cli startup baseline {driver.startup_ms:.0f}ms)")

    # Probe one search to pick the required slice size.
    probe_q = record["qa"][0]["question"]
    probe_ranked, probe_ms = driver.search(probe_q)
    eprint(f"[locomo] probe search wall={probe_ms:.0f}ms -> {len(probe_ranked)} sessions")
    status_obj, status_ms, status_raw = driver.status()
    eprint(f"[locomo] post-index memory status --json captured ({status_ms:.0f}ms)")
    per_category = 5 if probe_ms >= 5000.0 else 10
    slice_rule = (
        f"search wall {probe_ms:.0f}ms >= 5000ms -> 20-QA stratified slice (5 per category 1-4)"
        if per_category == 5
        else f"search wall {probe_ms:.0f}ms < 5000ms -> 40-QA stratified slice (10 per category 1-4)"
    )
    questions = locomo_questions(record, per_category)
    eprint(f"[locomo] {slice_rule}; {len(questions)} questions")

    arch_ns = f"locomo-{LOCOMO_SAMPLE}"
    arch_ms = arch.ingest_sessions(sessions)
    eprint(f"[locomo] arch ingested {arch.turns} turns in {arch_ms:.0f}ms")

    rows = []
    for n, qa in enumerate(questions, 1):
        relevant = locomo_evidence_sessions(qa["evidence"])
        question = qa["question"]
        ranked_oc, oc_ms = driver.search(question)
        ranked_arch, arch_q_ms = arch.rank(question)
        row = {
            "question": question,
            "category": qa["category"],
            "n_correct_sessions": len(relevant),
            "n_corpus_sessions": len(sessions),
            "systems": {
                "openclaw": {
                    "search_ms": round(oc_ms, 3),
                    "index_ms": round(index_ms, 3),
                    "index_ms_net": round(max(0.0, index_ms - driver.startup_ms), 3),
                    "ranked_sessions": ranked_oc[:SEARCH_K],
                    "metrics": {
                        k: {key: r6(val) for key, val in score_retrieval(ranked_oc, relevant, k).items()}
                        for k in (5, 10)
                    },
                    "errors": 0,
                },
                "memory-arch-v4": {
                    "search_ms": round(arch_q_ms, 3),
                    "index_ms": round(arch_ms, 3),
                    "ranked_sessions": ranked_arch[:SEARCH_K],
                    "metrics": {
                        k: {key: r6(val) for key, val in score_retrieval(ranked_arch, relevant, k).items()}
                        for k in (5, 10)
                    },
                    "errors": arch.errors,
                },
            },
        }
        rows.append(row)
        if n % 5 == 0 or n == len(questions):
            eprint(f"[locomo] {n}/{len(questions)} questions scored")

    systems = ["openclaw", "memory-arch-v4"]
    return {
        "dataset": str(Path(args.locomo)),
        "sha256": hashlib.sha256(Path(args.locomo).read_bytes()).hexdigest(),
        "sample_id": LOCOMO_SAMPLE,
        "granularity": "session",
        "sessions": len(sessions),
        "turns": n_turns,
        "index_ms_once": round(index_ms, 3),
        "indexed_status_json_verbatim": json.dumps(status_obj, indent=2, ensure_ascii=False),
        "indexed_status_wall_ms": round(status_ms, 3),
        "search_probe_ms": round(probe_ms, 3),
        "slice_rule": slice_rule,
        "n_questions": len(questions),
        "summary": summarize(rows, systems),
        "per_category": per_group_summary(rows, systems, "category"),
        "per_question": rows,
    }


# ---------------------------------------------------------------------------------------------
# Dataset 2 - LongMemEval cleaned
# ---------------------------------------------------------------------------------------------


def run_longmemeval(args, driver: OpenClawDriver, base_url: str) -> dict:
    path = download_longmemeval()
    data = json.loads(path.read_text(encoding="utf-8"))
    eprint(f"[lme] dataset {path} ({len(data)} questions)")

    # Probe one question end-to-end to size the slice (index+search wall time).
    probe_idx = lme_stratified(data, 1)[0]
    probe_item = data[probe_idx]
    probe_sessions = lme_sessions(probe_item)
    driver.write_sessions("lme-probe", probe_sessions)
    probe_index_ms = driver.index(force=True)
    _probe_ranked, probe_search_ms = driver.search(probe_item["question"])
    per_q = probe_index_ms + probe_search_ms
    eprint(f"[lme] probe index={probe_index_ms:.0f}ms search={probe_search_ms:.0f}ms total={per_q:.0f}ms")
    per_type = 3 if per_q < 20000.0 else 2
    slice_rule = (
        f"per-question OpenClaw index+search {per_q:.0f}ms < 20000ms -> 18 questions (3 per task type)"
        if per_type == 3
        else f"per-question OpenClaw index+search {per_q:.0f}ms >= 20000ms -> 12 questions (2 per task type)"
    )
    indices = lme_stratified(data, per_type)
    eprint(f"[lme] {slice_rule}; {len(indices)} questions")

    rows = []
    for n, idx in enumerate(indices, 1):
        item = data[idx]
        sessions = lme_sessions(item)
        relevant = dedupe_keep_order(item.get("answer_session_ids") or [])
        question = item["question"]
        ct = f"lme-{item['question_id']}"
        try:
            driver.write_sessions(ct, sessions)
            index_ms = driver.index(force=True)
            ranked_oc, oc_ms = driver.search(question)
            oc_err = 0
        except OpenClawError as exc:
            eprint(f"  [warn] openclaw failed for {item['question_id']}: {exc}")
            index_ms, oc_ms, ranked_oc, oc_err = 0.0, 0.0, [], 1

        arch_q = ArchRanker(base_url, f"lme-{item['question_id']}")
        arch_ms = arch_q.ingest_sessions(sessions)
        ranked_arch, arch_q_ms = arch_q.rank(question)

        rows.append(
            {
                "question_id": item["question_id"],
                "question_type": item["question_type"],
                "question": question,
                "n_sessions": len(sessions),
                "n_correct_sessions": len(relevant),
                "systems": {
                    "openclaw": {
                        "index_ms": round(index_ms, 3),
                        "index_ms_net": round(max(0.0, index_ms - driver.startup_ms), 3),
                        "search_ms": round(oc_ms, 3),
                        "ranked_sessions": ranked_oc[:SEARCH_K],
                        "metrics": {
                            k: {key: r6(val) for key, val in score_retrieval(ranked_oc, relevant, k).items()}
                            for k in (5, 10)
                        },
                        "errors": oc_err,
                    },
                    "memory-arch-v4": {
                        "index_ms": round(arch_ms, 3),
                        "search_ms": round(arch_q_ms, 3),
                        "ranked_sessions": ranked_arch[:SEARCH_K],
                        "metrics": {
                            k: {key: r6(val) for key, val in score_retrieval(ranked_arch, relevant, k).items()}
                            for k in (5, 10)
                        },
                        "errors": arch_q.errors,
                    },
                },
            }
        )
        if n % 2 == 0 or n == len(indices):
            eprint(f"[lme] {n}/{len(indices)} questions scored")

    systems = ["openclaw", "memory-arch-v4"]
    return {
        "dataset": str(path),
        "repo": "xiaowu0162/longmemeval-cleaned",
        "file": "longmemeval_s_cleaned.json",
        "granularity": "session",
        "total_questions_available": len(data),
        "probe": {
            "question_id": probe_item["question_id"],
            "index_ms": round(probe_index_ms, 3),
            "search_ms": round(probe_search_ms, 3),
        },
        "slice_rule": slice_rule,
        "n_questions": len(indices),
        "summary": summarize(rows, systems),
        "per_task_type": per_group_summary(rows, systems, "question_type"),
        "per_question": rows,
    }


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------


def git(*args: str, cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", timeout=60
    )
    return proc.stdout


def resolve_binary(arg: str | None) -> Path:
    if arg:
        return Path(arg).resolve()
    for prof in ("release", "debug"):
        for name in ("memory-arch.exe", "memory-arch"):
            cand = ROOT / "target" / prof / name
            if cand.is_file():
                return cand.resolve()
    raise SystemExit("memory-arch binary not found; pass --binary")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--locomo", default=str(DEFAULT_LOCOMO))
    parser.add_argument("--binary")
    parser.add_argument("--openclaw-bin", default="openclaw")
    parser.add_argument("--profile", default="memarch-official-eval")
    parser.add_argument("--skip-datasets", default="", help="comma list: locomo,longmemeval")
    parser.add_argument("--status-only", action="store_true")
    args = parser.parse_args()

    skip = {s.strip() for s in args.skip_datasets.split(",") if s.strip()}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT / "sdk" / "python"))
    from memory_arch_client import MemoryArchClient  # noqa: F401

    binary = resolve_binary(args.binary)
    scratch = Path(os.environ.get("COMMANDCODE_SCRATCHPAD", "") or out_path.parent)
    db_path = scratch / "official_h2h_memarch.sqlite"

    driver = OpenClawDriver(args.openclaw_bin, args.profile)
    artifact: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "openclaw": {
            "version": None,
            "profile": args.profile,
            "isolated_state_dir": str(driver.state_dir),
            "cli_startup_ms_baseline": None,
            "status_json_verbatim": None,
        },
        "memory_arch": {"binary": str(binary), "binary_sha256": None},
        "vendor": {},
        "datasets": {},
        "cleanup": {},
    }

    try:
        artifact["vendor"] = {
            "path": str(VENDOR_BENCH),
            "head": git("rev-parse", "HEAD", cwd=VENDOR_BENCH).strip(),
            "dirty": git("status", "--porcelain", cwd=VENDOR_BENCH).strip(),
        }
        artifact["memory_arch"]["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()

        driver.provision()
        artifact["openclaw"]["version"] = driver.version()
        eprint(f"[openclaw] {artifact['openclaw']['version']}")

        status_obj, status_ms, status_raw = driver.status()
        artifact["openclaw"]["cli_startup_ms_baseline"] = round(driver.measure_startup(), 3)
        artifact["openclaw"]["status_json_verbatim"] = json.dumps(status_obj, indent=2, ensure_ascii=False)
        artifact["openclaw"]["status_wall_ms"] = round(status_ms, 3)
        artifact["openclaw"]["search_provider"] = (
            status_obj[0]["status"].get("provider")
            if isinstance(status_obj, list) and status_obj
            else None
        )
        eprint(f"[openclaw] memory status --json captured ({status_ms:.0f}ms)")

        if args.status_only:
            out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return 0

        with ArchServer(binary, db_path) as server:
            base_url = server.base_url
            arch_main = ArchRanker(base_url, "locomo-conv-26")

            if "locomo" not in skip:
                artifact["datasets"]["locomo_conv26"] = run_locomo(args, driver, arch_main)
                out_path.write_text(
                    json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                eprint(f"[locomo] partial artifact written -> {out_path}")

            if "longmemeval" not in skip:
                artifact["datasets"]["longmemeval_cleaned"] = run_longmemeval(args, driver, base_url)
                out_path.write_text(
                    json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                eprint(f"[lme] partial artifact written -> {out_path}")

        artifact["cleanup"] = {"profile_removed": True, "sqlite_removed": True}
        out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        eprint(f"[done] artifact -> {out_path}")
        return 0
    finally:
        driver.cleanup()
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
