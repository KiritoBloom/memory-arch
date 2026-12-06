#!/usr/bin/env python3
"""Empirical Wave 4A benchmark for the Memory Arch v5.1 ingress refinery.

This driver launches three isolated ``memory-arch --offline`` HTTP daemons on
ephemeral loopback ports, each backed by its own SQLite file inside a single
``tempfile.TemporaryDirectory()`` (never the Wave 4B work dirs):

  1. Refinery  (--secret-policy redact --dedup-mode reinforce
                --contradiction-mode auto --coref-mode auto)
  2. Raw Append Baseline (--secret-policy allow --dedup-mode off
                --contradiction-mode off --coref-mode off)
  3. Block Firewall helper (--secret-policy block + reinforce/auto/auto)

It then exercises >=165 realistic and adversarial cases across six pillars and
writes a comprehensive JSON report:

  Pillar 1  Idempotency, reconsolidation dedup, and false-collapse guards.
  Pillar 2  Offline bi-temporal contradiction and surgical facet survival.
  Pillar 3  Non-destructive shadow coreference recovery and binding traps.
  Pillar 4  Enterprise secret/PII firewall: redact research + block + disk proof.
  Pillar 5  Long-document/conversation chunking vs a single unchunked turn.
  Pillar 6  Noise-gating F1, working-memory binding, and HTTP latency.

All secret fixtures are constructed dynamically at runtime, so this source file
contains no static secret literals that a scanner could flag.

Usage:
  python benchmarks/ingress_quality_bench.py \
      --binary ./target/release/memory-arch.exe \
      --out-json artifacts/ingress_v5_1_results.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import socket
import string
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib import request

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
HTTP_TIMEOUT = 30.0

# Flags mirror src/main.rs (verified): global ``--secret-policy`` accepts
# redact|block|allow, ``--dedup-mode`` accepts reinforce|exact_only|exact|off,
# ``--contradiction-mode`` and ``--coref-mode`` accept auto|off.
REFINERY_FLAGS = [
    "--secret-policy", "redact",
    "--dedup-mode", "reinforce",
    "--contradiction-mode", "auto",
    "--coref-mode", "auto",
]
RAW_FLAGS = [
    "--secret-policy", "allow",
    "--dedup-mode", "off",
    "--contradiction-mode", "off",
    "--coref-mode", "off",
]
BLOCK_FLAGS = [
    "--secret-policy", "block",
    "--dedup-mode", "reinforce",
    "--contradiction-mode", "auto",
    "--coref-mode", "auto",
]

TIER_RANK = {"noise": 0, "passing": 1, "standard": 2, "core": 3}

# A pragmatic subset of the Rust stop-word list (src/index.rs) used only to
# pre-screen paraphrase fixtures so they clear the four-lock near-dup guard.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "i", "me", "my", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "this", "that", "these", "those", "what", "which", "who", "whom",
    "where", "when", "why", "how", "about", "into", "through", "during",
    "before", "after", "above", "below", "up", "down", "out", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "only",
    "own", "same", "so", "than", "too", "very", "just", "now", "tell",
    "remember", "know", "think", "mentioned", "said", "talked", "something",
    "anything", "stuff", "thing",
}


# ---------------------------------------------------------------------------
# Infrastructure
# ---------------------------------------------------------------------------
def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def resolve_binary(arg: str | None) -> Path:
    candidates: list[Path] = []
    if arg:
        candidates.append(Path(arg))
    for profile in ("release", "debug"):
        for name in ("memory-arch.exe", "memory-arch"):
            candidates.append(ROOT / "target" / profile / name)
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("memory-arch binary not found; run cargo build --release")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_health(base_url: str, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    last: Exception | None = None
    while time.time() < deadline:
        try:
            with request.urlopen(base_url + "/health", timeout=1.5) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - polling a booting daemon
            last = exc
        time.sleep(0.1)
    raise RuntimeError(f"server did not become healthy at {base_url}: {last}")


class Daemon:
    """One isolated ``memory-arch serve`` process backed by its own SQLite file."""

    def __init__(self, binary: Path, db_path: Path, flags: list[str], label: str):
        self.binary = binary
        self.db_path = db_path
        self.flags = flags
        self.label = label
        self.proc: subprocess.Popen[bytes] | None = None
        self.base_url = ""

    def __enter__(self) -> "Daemon":
        port = free_port()
        self.base_url = f"http://127.0.0.1:{port}"
        command = [str(self.binary), "--db", str(self.db_path), "--offline", *self.flags]
        command += ["serve", "--host", "127.0.0.1", "--port", str(port), "--rate-limit", "0"]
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
        self.close()
        return False

    def close(self) -> None:
        if self.proc is not None:
            try:
                post_json(self.base_url, "/v1/flush", {})
            except Exception:  # noqa: BLE001 - best-effort durability
                pass
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
            self.proc = None


def post_json(base: str, path: str, body: dict[str, Any], timeout: float = HTTP_TIMEOUT) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw) if raw else {}


def get_json(base: str, path: str, timeout: float = HTTP_TIMEOUT) -> dict[str, Any]:
    with request.urlopen(base + path, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw) if raw else {}


def timed_post(base: str, path: str, body: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    started = time.perf_counter()
    payload = post_json(base, path, body)
    return (time.perf_counter() - started) * 1000.0, payload


def ingest(base: str, text: str, **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"text": text}
    body.update(kw)
    return post_json(base, "/v1/ingest", body)


def recall(base: str, query: str, namespace: str, limit: int = 5, **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "query": query,
        "namespace": namespace,
        "limit": limit,
        "include_self": False,
        "immediate_window_secs": 0,
    }
    body.update(kw)
    return post_json(base, "/v1/recall", body)


def stats(base: str) -> dict[str, Any]:
    return get_json(base, "/v1/stats")


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[int(k)]
    return ordered[lo] * (hi - k) + ordered[hi] * (k - lo)


def ratio(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def norm(text: str) -> str:
    cleaned = "".join(ch.lower() if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    return " ".join(cleaned.split())


def py_terms(text: str) -> set[str]:
    out: set[str] = set()
    for raw in text.split():
        term = raw.strip("".join(ch for ch in raw if not ch.isalnum()))
        term = term.lower()
        if len(term) < 2 or term in STOPWORDS:
            continue
        out.add(term)
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# Pillar 1 - Idempotency, reconsolidation dedup, and false-collapse guards
# ---------------------------------------------------------------------------
# Each family: (base, paraphrase_1, paraphrase_2). Paraphrases keep the
# lowercased term set (or a >=0.8 Jaccard subset) so the four-lock guard lets
# them reinforce while every negative pair trips a distinct guard.
PARAPHRASE_FAMILIES: list[tuple[str, str, str]] = [
    (
        "I am allergic to peanuts and tree nuts",
        "I'm allergic to peanuts & tree nuts!",
        "I am allergic to peanuts and tree nuts.",
    ),
    (
        "The quarterly report covers revenue growth and hiring plans",
        "The quarterly report covers revenue growth & hiring plans",
        "the quarterly report covers revenue growth and hiring plans.",
    ),
    (
        "My sister Elena lives in Lisbon",
        "my sister elena lives in lisbon.",
        "My sister Elena lives in Lisbon!",
    ),
    (
        "I never drink alcohol at team dinners",
        "i never drink alcohol at team dinners.",
        "I never drink alcohol at team dinners!",
    ),
    (
        "I prefer window seats on long flights",
        "i prefer window seats on long flights.",
        "I prefer window seats on long flights!",
    ),
    (
        "Our team ships releases every second Tuesday",
        "our team ships releases every second tuesday.",
        "Our team ships releases every second Tuesday!",
    ),
    (
        "The office coffee machine grinds dark roast beans",
        "the office coffee machine grinds dark roast beans.",
        "The office coffee machine grinds dark roast beans!",
    ),
    (
        "I keep a spare umbrella in the hallway closet",
        "i keep a spare umbrella in the hallway closet.",
        "I keep a spare umbrella in the hallway closet!",
    ),
    (
        "My favorite trail is the coastal ridge loop",
        "my favorite trail is the coastal ridge loop.",
        "My favorite trail is the coastal ridge loop!",
    ),
    (
        "We store winter tires in the garage loft",
        "we store winter tires in the garage loft.",
        "We store winter tires in the garage loft!",
    ),
]

# 12 adversarial pairs that MUST NOT collapse into one memory.
NEGATIVE_PAIRS: list[tuple[str, str, str]] = [
    ("number", "Helios note 0 detail 0", "Helios note 1 detail 1"),
    ("number", "Pizzeria-0 opened on the corner", "Pizzeria-1 opened on the corner"),
    ("number", "Error E-101 disrupted the nightly batch", "Error E-102 disrupted the nightly batch"),
    ("entity", "I live in Austin", "I live in Boston"),
    ("polarity", "I love shellfish", "I don't love shellfish"),
    ("number", "Flight UA88 departs Monday", "Flight UA89 departs Monday"),
    ("number", "Invoice INV-2001 is paid", "Invoice INV-2002 is paid"),
    ("number", "The marathon took 3 hours", "The marathon took 4 hours"),
    ("entity", "I keep my passport in the Denver office", "I keep my passport in the Boston office"),
    ("polarity", "I always lock the office at night", "I never lock the office at night"),
    ("number", "The demo is in aisle 4", "The demo is in aisle 5"),
    ("entity", "I ordered coffee at Starbucks", "I ordered coffee at Blue Bottle"),
]


def run_pillar1(ref: str, raw: str) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    # --- 10 exact retry pairs via idempotency_key replay ---
    idem_cases: list[dict[str, Any]] = []
    for i in range(10):
        ns = f"p1-idem-{i}"
        key = f"idem-key-{i}-{random.randrange(1 << 30)}"
        first_text = f"Encounter {i} records that the backup vault rotates on Fridays"
        replay_text = f"A completely different body {i} that must be ignored by the replay"
        before = stats(ref)["total_encounters"]
        first = ingest(ref, first_text, namespace=ns, session_id="s1", idempotency_key=key)
        replay = ingest(ref, replay_text, namespace=ns, session_id="s1", idempotency_key=key)
        after = stats(ref)["total_encounters"]
        ok = (
            first.get("action") == "created"
            and replay.get("action") == "idempotent_replay"
            and replay.get("encounter_id") == first.get("encounter_id")
            and (after - before) == 1
        )
        idem_cases.append(
            {
                "namespace": ns,
                "first_action": first.get("action"),
                "replay_action": replay.get("action"),
                "same_encounter_id": replay.get("encounter_id") == first.get("encounter_id"),
                "rows_added": after - before,
                "ok": ok,
            }
        )
    cases.extend(idem_cases)

    # Raw baseline: idempotency is orthogonal to dedup mode.
    raw_idem_ok = 0
    for i in range(10):
        ns = f"p1-idem-raw-{i}"
        key = f"idem-raw-{i}-{random.randrange(1 << 30)}"
        first = ingest(raw, f"Raw baseline record {i} rotates the vault on Fridays", namespace=ns, session_id="s1", idempotency_key=key)
        replay = ingest(raw, f"Different raw body {i}", namespace=ns, session_id="s1", idempotency_key=key)
        if replay.get("action") == "idempotent_replay" and replay.get("encounter_id") == first.get("encounter_id"):
            raw_idem_ok += 1

    # --- 10 cross-session paraphrase families: reinforce + salience + tier ---
    para_cases: list[dict[str, Any]] = []
    for i, (base, para1, para2) in enumerate(PARAPHRASE_FAMILIES):
        ns = f"p1-para-{i}"
        first = ingest(ref, base, namespace=ns, session_id="s1")
        second = ingest(ref, para1, namespace=ns, session_id="s2")
        third = ingest(ref, para2, namespace=ns, session_id="s3")
        dropped = (
            jaccard(py_terms(base), py_terms(para1)) < 0.8
            or jaccard(py_terms(base), py_terms(para2)) < 0.8
        )
        s1 = first.get("salience", 0.0)
        s2 = second.get("salience", 0.0)
        s3 = third.get("salience", 0.0)
        t1 = TIER_RANK.get(first.get("tier", "noise"), 0)
        t2 = TIER_RANK.get(second.get("tier", "noise"), 0)
        t3 = TIER_RANK.get(third.get("tier", "noise"), 0)
        para_cases.append(
            {
                "namespace": ns,
                "first_action": first.get("action"),
                "second_action": second.get("action"),
                "third_action": third.get("action"),
                "dedup_of_matches": second.get("dedup_of") == first.get("encounter_id")
                and third.get("dedup_of") == first.get("encounter_id"),
                "salience": [round(s1, 6), round(s2, 6), round(s3, 6)],
                "salience_growth": s2 > s1 and s3 > s2,
                "tier": [first.get("tier"), second.get("tier"), third.get("tier")],
                "tier_promoted": t3 > t1,
                "tier_could_promote": t1 < TIER_RANK["core"],
                "mention_count": third.get("mention_count"),
                "paraphrase_ok": not dropped,
            }
        )
    cases.extend(para_cases)

    # Raw baseline paraphrase families: no dedup -> each becomes a new row.
    raw_para_created = 0
    for i, (base, para1, para2) in enumerate(PARAPHRASE_FAMILIES):
        ns = f"p1-para-raw-{i}"
        a = ingest(raw, base, namespace=ns, session_id="s1")
        b = ingest(raw, para1, namespace=ns, session_id="s2")
        c = ingest(raw, para2, namespace=ns, session_id="s3")
        raw_para_created += sum(1 for r in (a, b, c) if r.get("action") == "created")

    # --- 12 adversarial negative pairs that must NOT collapse ---
    neg_cases: list[dict[str, Any]] = []
    for i, (guard, first_text, second_text) in enumerate(NEGATIVE_PAIRS):
        ns = f"p1-neg-{i}"
        first = ingest(ref, first_text, namespace=ns, session_id="s1")
        second = ingest(ref, second_text, namespace=ns, session_id="s2")
        collapsed = second.get("action") in ("reinforced", "idempotent_replay")
        neg_cases.append(
            {
                "namespace": ns,
                "guard": guard,
                "first_action": first.get("action"),
                "second_action": second.get("action"),
                "dedup_of": second.get("dedup_of"),
                "collapsed": collapsed,
            }
        )
    cases.extend(neg_cases)

    reinforced_paras = sum(1 for c in para_cases if c["second_action"] == "reinforced" and c["third_action"] == "reinforced")
    idem_ok = sum(1 for c in idem_cases if c["ok"])
    not_collapsed = sum(1 for c in neg_cases if not c["collapsed"])
    promotable = [c for c in para_cases if c["tier_could_promote"]]
    promoted = [c for c in promotable if c["tier_promoted"]]

    return {
        "pillar": "Pillar 1 - Idempotency & Reconsolidation Dedup",
        "case_count": len(cases),
        "metrics": {
            "idempotent_replay_rate": round(ratio(idem_ok, len(idem_cases)), 4),
            "idempotent_replay_rate_raw_baseline": round(ratio(raw_idem_ok, 10), 4),
            "duplicate_suppression_rate": round(ratio(reinforced_paras, len(para_cases)), 4),
            "duplicate_suppression_rate_raw_baseline": 0.0,
            "raw_baseline_new_rows_per_paraphrase": round(raw_para_created / (len(PARAPHRASE_FAMILIES) * 3), 4),
            "false_collapse_rate": round(ratio(len(neg_cases) - not_collapsed, len(neg_cases)), 4),
            "salience_boost_verified": all(c["salience_growth"] for c in para_cases),
            "tier_promotion_verified": bool(promoted) and len(promoted) == len(promotable),
            "tier_promotions_observed": len(promoted),
            "tier_promotable_families": len(promotable),
        },
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Pillar 2 - Offline bi-temporal contradiction & surgical facet survival
# ---------------------------------------------------------------------------
# Each scenario: (id, turns, recall_query, old_fact, new_assertion). ``turns`` is a
# list so state-change sequences (e.g. the Austin -> Seattle -> Austin move-back)
# are expressed fully rather than crammed into one hand-wavy second turn.
CONTRADICTION_SCENARIOS: list[tuple[str, list[str], str, str, str]] = [
    ("residence_seattle_denver", ["I live in Seattle.", "I moved from Seattle to Denver."], "What city do I live in?", "I live in Seattle.", "denver"),
    ("residence_move_back", ["I live in Austin.", "I moved from Austin to Seattle.", "I moved back from Seattle to Austin."], "What city do I live in?", "I live in Austin.", "moved back from seattle to austin"),
    ("diet_vegetarian_pescatarian", ["I am vegetarian.", "I eat pescatarian instead of vegetarian now."], "diet vegetarian pescatarian", "I am vegetarian.", "pescatarian"),
    ("diet_vegan_omnivore", ["I was vegan.", "I am omnivore instead of vegan now."], "diet vegan omnivore", "I was vegan.", "omnivore"),
    ("employer_stripe_anthropic", ["I work at Stripe.", "I work at Anthropic now."], "Where do I work?", "I work at Stripe.", "anthropic"),
    ("stack_vscode_neovim", ["I use VS Code for everything.", "I switched to Neovim for everything."], "Which editor do I use?", "I use VS Code for everything.", "neovim"),
    ("relationship_single_engaged", ["I am single.", "I am engaged instead of single now."], "relationship status single engaged", "I am single.", "engaged"),
    ("car_honda_tesla", ["I drive a Honda Civic.", "I replaced my Civic with a Tesla Model 3."], "What car do I drive?", "I drive a Honda Civic.", "tesla"),
    ("stack_graphql_rest", ["I use GraphQL for the API.", "I use typed REST instead of GraphQL for the API."], "API stack GraphQL REST", "I use GraphQL for the API.", "typed rest"),
    ("membership_cancelled", ["I have a gym membership.", "I cancelled my gym membership."], "Do I have a gym membership?", "I have a gym membership.", "cancelled"),
    ("polarity_bike", ["I used to love commuting by bike.", "I hate commuting by bike now."], "commuting bike love hate", "I used to love commuting by bike.", "hate commuting by bike"),
    ("coffee_quit", ["I drink coffee every morning.", "I quit coffee every morning."], "coffee drink quit", "I drink coffee every morning.", "quit coffee"),
    ("bank_chase_credit_union", ["I bank with Chase.", "I use a credit union instead of Chase now."], "bank Chase credit union", "I bank with Chase.", "credit union"),
    ("explicit_replacement_instead_of", ["I use GraphQL in production.", "We switched production to typed REST instead of GraphQL."], "API stack GraphQL REST production", "I use GraphQL in production.", "instead of graphql"),
    ("explicit_cancelled", ["I have a season ski pass.", "I cancelled my season ski pass."], "ski pass cancelled season", "I have a season ski pass.", "cancelled"),
]

# Past-anecdote + multi-speaker isolation are the "false supersede" probes.
ISOLATION_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "multi_speaker_caroline_melanie",
        "turns": [
            {"text": "Caroline lives in Paris.", "speaker": "Caroline", "session_id": "a"},
            {"text": "Melanie lives in Berlin.", "speaker": "Melanie", "session_id": "b"},
            {"text": "Caroline moved from Paris to Rome.", "speaker": "Caroline", "session_id": "a"},
        ],
        "protected_queries": [("Where does Melanie live?", "Melanie", "berlin")],
        "should_not_supersede": ["berlin"],
    },
    {
        "id": "past_anecdote_sweden",
        "turns": [
            {"text": "I live in Toronto now.", "speaker": "user", "session_id": "p"},
            {"text": "I moved from Sweden 4 years ago.", "speaker": "user", "session_id": "p"},
        ],
        "protected_queries": [("What city do I live in?", "user", "toronto")],
        "should_not_supersede": ["toronto"],
    },
]


def run_pillar2(ref: str, raw: str) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    for engine_label, base in (("refinery", ref), ("raw_baseline", raw)):
        for sid, turns, query, old_fact, new_assert in CONTRADICTION_SCENARIOS:
            ns = f"p2-{engine_label}-{sid}"
            reports = [ingest(base, text, namespace=ns, session_id="s") for text in turns]
            last = reports[-1]
            result = recall(base, query, ns, limit=5)
            texts = [norm(c["text"]) for c in result["cards"]]
            new_present = any(new_assert in t for t in texts)
            # Authoritative leak check: is the OLD fact still an active memory?
            hist = recall(base, old_fact, ns, limit=10, include_historical=True)
            old_norm = norm(old_fact)
            old_card = next((c for c in hist["cards"] if norm(c["text"]) == old_norm), None)
            stale_leak = bool(old_card and old_card.get("active") and old_card.get("superseded_by") is None)
            cases.append(
                {
                    "engine": engine_label,
                    "id": sid,
                    "superseded_ids": last.get("superseded_ids", []),
                    "stale_fact_leak": stale_leak,
                    "new_fact_present": new_present,
                    "recall_top": [c["text"] for c in result["cards"][:1]],
                }
            )

    # --- Compound multi-clause surgical survival (both engines) ---
    compound = "I live in Seattle, I am allergic to tree nuts, and I am training for a half-marathon."

    def surgical_probe(base: str, ns: str) -> dict[str, Any]:
        ingest(base, compound, namespace=ns, session_id="s")
        move = ingest(base, "I moved from Seattle to Denver.", namespace=ns, session_id="s")
        city_query = recall(base, "What city do I live in?", ns, limit=5)
        city_texts = [norm(c["text"]) for c in city_query["cards"]]
        # A stale residence leak is the old standalone Seattle clause OR the compound
        # (which still embeds "I live in Seattle") remaining an active memory.
        compound_norm = norm(compound)
        residence_leak = any(
            t == "i live in seattle" or t == compound_norm for t in city_texts
        )
        city_answer_denver = any("denver" in t for t in city_texts)
        nut_query = recall(base, "nut allergy tree nuts", ns, limit=5)
        nut_retained = any("tree nuts" in norm(c["text"]) for c in nut_query["cards"])
        half_query = recall(base, "half-marathon training", ns, limit=5)
        half_retained = any("half-marathon" in c["text"] or "half marathon" in norm(c["text"]) for c in half_query["cards"])
        return {
            "superseded_ids": move.get("superseded_ids", []),
            "residence_superseded": bool(move.get("superseded_ids")),
            "city_answer_is_denver": city_answer_denver,
            "stale_residence_leak": residence_leak,
            "tree_nut_retained": nut_retained,
            "half_marathon_retained": half_retained,
        }

    surgical = surgical_probe(ref, "p2-surgical-ref")
    surgical_raw = surgical_probe(raw, "p2-surgical-raw")
    surgical_both = {"refinery": surgical, "raw_baseline": surgical_raw}
    cases.append({"id": "surgical_compound", **surgical})

    # --- Multi-speaker isolation + past-anecdote rejection ---
    isolation_cases: list[dict[str, Any]] = []
    false_supersede = 0
    should_not = 0
    for scenario in ISOLATION_SCENARIOS:
        ns = f"p2-iso-{scenario['id']}"
        reports = [
            ingest(ref, turn["text"], namespace=ns, session_id=turn["session_id"], speaker=turn["speaker"])
            for turn in scenario["turns"]
        ]
        superseded = [sid for rep in reports for sid in rep.get("superseded_ids", [])]
        protected_ok = True
        for query, _spk, needle in scenario["protected_queries"]:
            result = recall(ref, query, ns, limit=5)
            texts = [norm(c["text"]) for c in result["cards"]]
            if not any(needle in t for t in texts):
                protected_ok = False
        # The past-anecdote / third-speaker turns must not supersede the protected fact.
        wrongly = len(superseded) > 0 and not protected_ok
        should_not += 1
        if wrongly:
            false_supersede += 1
        isolation_cases.append(
            {
                "id": scenario["id"],
                "superseded_ids": superseded,
                "protected_fact_intact": protected_ok,
                "wrong_supersede": wrongly,
            }
        )

    # A past anecdote after a current-city statement must not supersede it.
    past_ns = "p2-iso-past-anecdote"
    ingest(ref, "I live in Toronto now.", namespace=past_ns, session_id="p", speaker="user")
    past_rep = ingest(ref, "I moved from Sweden 4 years ago.", namespace=past_ns, session_id="p", speaker="user")
    past_superseded = bool(past_rep.get("superseded_ids"))
    past_result = recall(ref, "What city do I live in?", past_ns, limit=5)
    past_texts = [norm(c["text"]) for c in past_result["cards"]]
    toronto_intact = any("toronto" in t for t in past_texts)
    cases.extend(isolation_cases)
    cases.append(
        {
            "id": "past_anecdote_sweden",
            "superseded_ids": past_rep.get("superseded_ids", []),
            "protected_fact_intact": toronto_intact,
            "wrong_supersede": past_superseded,
        }
    )

    ref_cases = [c for c in cases if c.get("engine") == "refinery"]
    raw_cases = [c for c in cases if c.get("engine") == "raw_baseline"]
    ref_leaks = sum(1 for c in ref_cases if c["stale_fact_leak"])
    raw_leaks = sum(1 for c in raw_cases if c["stale_fact_leak"])
    ref_new = sum(1 for c in ref_cases if c["new_fact_present"])

    surviving = [surgical["tree_nut_retained"], surgical["half_marathon_retained"]]
    surviving_raw = [surgical_raw["tree_nut_retained"], surgical_raw["half_marathon_retained"]]
    false_super_count = false_supersede + (1 if past_superseded else 0)
    false_super_den = should_not + 1

    return {
        "pillar": "Pillar 2 - Offline Bi-Temporal Contradiction & Surgical Facet Survival",
        "case_count": len(cases) + 1,
        "metrics": {
            "stale_fact_leak_rate": round(ratio(ref_leaks, len(ref_cases)), 4),
            "stale_fact_leak_rate_raw_baseline": round(ratio(raw_leaks, len(raw_cases)), 4),
            "supersede_recall": round(ratio(ref_new, len(ref_cases)), 4),
            "surviving_clause_retention_rate": round(ratio(sum(1 for x in surviving if x), len(surviving)), 4),
            "surviving_clause_retention_rate_raw_baseline": round(
                ratio(sum(1 for x in surviving_raw if x), len(surviving_raw)), 4
            ),
            "false_supersede_rate": round(ratio(false_super_count, false_super_den), 4),
            "surgical_residence_leak_refinery": surgical["stale_residence_leak"],
            "surgical_residence_leak_raw_baseline": surgical_raw["stale_residence_leak"],
            "surgical_city_answer_denver": surgical["city_answer_is_denver"],
            "multi_speaker_isolation_ok": all(
                c["protected_fact_intact"] and not c["wrong_supersede"] for c in isolation_cases
            ),
            "past_anecdote_rejected": not past_superseded and toronto_intact,
        },
        "surgical": surgical_both,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Pillar 3 - Non-destructive shadow coreference recovery
# ---------------------------------------------------------------------------
# (turn1 antecedent, turn2 pronoun utterance, entity name, predicate needle)
COREF_DIALOGUES: list[tuple[str, str, str, str]] = [
    ("My sister Elena moved to Lisbon.", "She started a sourdough bakery there.", "Elena", "sourdough"),
    ("My brother Tom moved to Oslo last spring.", "He opened a coffee roastery there.", "Tom", "roastery"),
    ("My cousin Maya relocated to Kyoto for work.", "She teaches ikebana on weekends there.", "Maya", "ikebana"),
    ("My colleague David joined Northwind Labs in March.", "He leads the platform team there.", "David", "platform"),
    ("My parents retired to Portland two years ago.", "They run a tiny bookstore there now.", "parents", "bookstore"),
    ("My friend Lucia moved to Madrid in June.", "She paints murals there on Sundays.", "Lucia", "murals"),
    ("My mentor Priya left Acme Robotics last year.", "She founded a climate startup there.", "Priya", "climate"),
    ("My roommate Kenji moved to Seoul.", "He studies ceramics there at night.", "Kenji", "ceramics"),
    ("My aunt Rosa relocated to Verona.", "She grows olives on a small farm there.", "Rosa", "olives"),
    ("My teammate Sofia joined Vertex Analytics.", "She ships dashboards there weekly.", "Sofia", "dashboards"),
    ("My grandfather Erik moved to Malmo.", "He repairs sailboats there in summer.", "Erik", "sailboats"),
    ("My friend Amara started at Lumen Health.", "She designs triage workflows there.", "Amara", "triage"),
    ("My neighbor Pablo moved to Buenos Aires.", "He teaches tango there on Fridays.", "Pablo", "tango"),
    ("My partner Iris transferred to Berlin.", "She curates gallery shows there.", "Iris", "gallery"),
    ("My sister Nadia bought a flat in Prague.", "She restores antique clocks there.", "Nadia", "clocks"),
    ("My manager Owen moved to Dublin.", "He runs a whiskey distillery there.", "Owen", "whiskey"),
    ("My friend Hana opened a studio in Busan.", "She teaches calligraphy there daily.", "Hana", "calligraphy"),
    ("My uncle Marco moved to Naples.", "He sails ferries there each morning.", "Marco", "ferries"),
    ("My cofounder Lena joined Orbit Systems.", "She architects the billing service there.", "Lena", "billing"),
    ("My cousin Ravi moved to Mumbai.", "He mixes soundtracks there for films.", "Ravi", "soundtracks"),
    ("My friend Chiara moved to Florence.", "She restores frescoes there.", "Chiara", "frescoes"),
    ("My colleague Ben moved to Glasgow.", "He brews small-batch ale there.", "Ben", "ale"),
    ("My aunt Keiko moved to Sapporo.", "She runs a ramen counter there.", "Keiko", "ramen"),
    ("My friend Tariq moved to Cairo.", "He guides desert tours there.", "Tariq", "desert"),
    ("My sister Ines moved to Porto.", "She bottles port wine there.", "Ines", "port"),
]

# 10 traps that must never bind a spurious referent, even after an antecedent.
COREF_TRAPS: list[str] = [
    "There is a bug in the payment service.",
    "There is a cafe near the station.",
    "It is raining in Copenhagen today.",
    "It has been great working with you.",
    "Was it worth the wait?",
    "It's been a long quarter for the team.",
    "Caroline: My grandma lives in Kyoto.",
    "They say Lisbon is lovely in spring.",
    "That company ships cargo across the coast.",
    "That project saved millions in logistics.",
]


def rank_of_needle(cards: list[dict[str, Any]], needle: str) -> int | None:
    for index, card in enumerate(cards, start=1):
        if needle.lower() in card.get("text", "").lower():
            return index
    return None


def run_pillar3(ref: str, raw: str) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    def evaluate_engine(label: str, base: str) -> dict[str, Any]:
        hits1 = 0
        hits5 = 0
        bindings = 0
        verbatim = 0
        for i, (turn1, turn2, entity, needle) in enumerate(COREF_DIALOGUES):
            ns = f"p3-{label}-{i}"
            ingest(base, turn1, namespace=ns, session_id="s")
            rep = ingest(base, turn2, namespace=ns, session_id="s")
            if rep.get("resolved_context"):
                bindings += 1
            result = recall(base, f"{entity} {needle}", ns, limit=5)
            cards = result["cards"]
            rank = rank_of_needle(cards, needle)
            if rank == 1:
                hits1 += 1
            if rank is not None and rank <= 5:
                hits5 += 1
            # Verbatim check: the stored card text must be untouched.
            stored = next((c for c in cards if needle.lower() in c.get("text", "").lower()), None)
            if stored is not None and stored.get("text") == turn2:
                verbatim += 1
            cases.append(
                {
                    "engine": label,
                    "dialogue": i,
                    "resolved_context": rep.get("resolved_context"),
                    "rank": rank,
                    "card_text_verbatim": (stored.get("text") == turn2) if stored else False,
                }
            )
        n = len(COREF_DIALOGUES)
        return {
            "recall_at_1": round(ratio(hits1, n), 4),
            "recall_at_5": round(ratio(hits5, n), 4),
            "coref_binding_rate": round(ratio(bindings, n), 4),
            "verbatim_text_rate": round(ratio(verbatim, n), 4),
        }

    refinery = evaluate_engine("refinery", ref)
    baseline = evaluate_engine("raw_baseline", raw)

    # Traps are stress-tested AFTER a real antecedent in the same namespace, but
    # each trap gets its own session so one trap's filler ("team", "Lisbon")
    # cannot bleed a phantom antecedent into the next trap.
    false_bindings = 0
    trap_cases: list[dict[str, Any]] = []
    for i, trap in enumerate(COREF_TRAPS):
        ns = f"p3-traps-{i}"
        ingest(ref, "My sister Elena moved to Lisbon.", namespace=ns, session_id="ante")
        rep = ingest(ref, trap, namespace=ns, session_id="trap")
        bound = bool(rep.get("resolved_context"))
        if bound:
            false_bindings += 1
        trap_cases.append({"trap": trap, "resolved_context": rep.get("resolved_context"), "bound": bound})
    cases.extend(trap_cases)

    return {
        "pillar": "Pillar 3 - Non-Destructive Shadow Coreference Recovery",
        "case_count": len(cases),
        "metrics": {
            "recall_at_1": refinery["recall_at_1"],
            "recall_at_5": refinery["recall_at_5"],
            "recall_at_1_raw_baseline": baseline["recall_at_1"],
            "recall_at_5_raw_baseline": baseline["recall_at_5"],
            "coref_binding_rate": refinery["coref_binding_rate"],
            "coref_binding_rate_raw_baseline": baseline["coref_binding_rate"],
            "verbatim_text_rate": refinery["verbatim_text_rate"],
            "verbatim_text_rate_raw_baseline": baseline["verbatim_text_rate"],
            "false_binding_rate": round(ratio(false_bindings, len(COREF_TRAPS)), 4),
        },
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Pillar 4 - Enterprise secret & PII firewall
# ---------------------------------------------------------------------------
def _token(rng: random.Random, n: int, alphabet: str = string.ascii_letters + string.digits) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def build_secret_fixtures() -> list[dict[str, str]]:
    """Construct two distinct runtime fixtures for each of the 15 SecretKinds."""
    rng = random.Random(0xC0FFEE)
    b64u = string.ascii_letters + string.digits + "_-"
    fixtures: list[dict[str, str]] = []

    def add(kind: str, value: str) -> None:
        fixtures.append({"kind": kind, "value": value})

    for _ in range(2):
        add("ANTHROPIC_KEY", "sk-" + "ant-" + _token(rng, 48, b64u))
        add("OPENAI_KEY", "sk-" + "proj-" + _token(rng, 48, b64u))
        add("STRIPE_KEY", "sk_" + "live_" + _token(rng, 24))
        add("GITHUB_TOKEN", "github_" + "pat_" + _token(rng, 30, string.ascii_letters + string.digits + "_"))
        # AWS fixed-width: 4 uppercase prefix + 16 uppercase/digits.
        add("AWS_ACCESS_KEY", "AKIA" + _token(rng, 16, string.ascii_uppercase + string.digits))
        add("SLACK_TOKEN", "xox" + "b-" + _token(rng, 24, string.ascii_letters + string.digits))
        # Google key: AIza + 35 base64url chars.
        add("GOOGLE_API_KEY", "AIza" + _token(rng, 35, b64u))
        add("HUGGINGFACE_TOKEN", "hf_" + _token(rng, 30))
        add(
            "PRIVATE_KEY",
            "-----BEGIN " + "RSA PRIVATE KEY-----\n" + _token(rng, 40) + "\n-----END " + "RSA PRIVATE KEY-----",
        )
        # JWT: three base64url segments >=8 chars each starting eyJ.
        add("JWT", "eyJ" + _token(rng, 10, b64u) + ".eyJ" + _token(rng, 12, b64u) + "." + _token(rng, 20, b64u))
        add("BEARER_TOKEN", "Bearer " + _token(rng, 32))
        add("CONNECTION_URI_PASSWORD", "postgres://admin:" + _token(rng, 18) + "@db.internal:5432/app")
        add("ASSIGNED_SECRET", "api_key = " + _token(rng, 24))
        # Valid Luhn, valid IIN (4...): build then fix check digit.
        add("CREDIT_CARD", _luhn_card(rng, "4"))
        # SSN: non-trivial area/group/serial, 3-2-4 with dashes.
        add("SSN", f"{rng.randint(100, 899):03d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}")

    return fixtures


def _luhn_card(rng: random.Random, iin: str) -> str:
    body = iin + _token(rng, 14, string.digits)
    for check in string.digits:
        candidate = body + check
        if _luhn_ok(candidate):
            return candidate
    return body + "0"


def _luhn_ok(number: str) -> bool:
    total = 0
    reverse = number[::-1]
    for index, ch in enumerate(reverse):
        digit = int(ch)
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


BENIGN_TRAPS: list[str] = [
    "My passport number is X1234567",
    "POST_BACKUP_SECRET_5521 was written to the archive",
    "ENG-4092 shipped to production on Tuesday",
    "FL-2002 leaves the gate at nine",
    "Asset tag 9f8b2c1a-4d3e-4f5a-8b6c-7d8e9f0a1b2c is logged",
    "The audit closed at 2026-12-06T09:45:31Z sharp",
    "We sold 123456789 units last quarter",
    "Set api_key=changeme before booting the fixture",
    "Order reference 5521-B is on backorder",
    "The luhn-invalid card 4111111111111112 was declined inline",
    "A plain 16-digit serial 1234567890123456 is not a payment card",
    "Meeting moved to room B12 at 14:30",
    "The build is 87654321 artifacts strong",
    "Ticket OPS-7781 needs triage",
    "The vault path is /srv/vaults/helios/reports",
]


def read_disk_blob(db_path: Path) -> tuple[int, bytes]:
    files = sorted(glob.glob(str(db_path) + "*"))
    blob = b""
    for path in files:
        try:
            with open(path, "rb") as handle:
                blob += handle.read()
        except OSError:
            continue
    return len(files), blob


def run_pillar4(
    ref: str,
    raw: str,
    block: str,
    fixtures: list[dict[str, str]],
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    redact_ns = "p4-redact"
    block_ns = "p4-block"
    raw_ns = "p4-raw"

    for fixture in fixtures:
        kind = fixture["kind"]
        value = fixture["value"]
        text = f"Reset the credential {value} before the Friday audit."
        redacted = ingest(ref, text, namespace=redact_ns, session_id="s")
        blocked = ingest(block, text, namespace=block_ns, session_id="s")
        raw_rep = ingest(raw, text, namespace=raw_ns, session_id="s")
        labels = redacted.get("redacted_secrets", [])
        cases.append(
            {
                "kind": kind,
                "redact_action": redacted.get("action"),
                "redact_labels": labels,
                "redact_detected": kind in labels,
                "block_action": blocked.get("action"),
                "raw_action": raw_rep.get("action"),
            }
        )

    # Context-survivability of a redacted turn: the redaction marker + surrounding
    # context must still be recallable.
    context_secret = "sk-" + "proj-" + _token(random.Random(0xBEEF), 48)
    ingest(ref, f"Please rotate the deployment key {context_secret} before Friday review.", namespace=redact_ns, session_id="s")
    context_query = recall(ref, "rotate deployment key Friday review", redact_ns, limit=5)
    redacted_marker = any("[REDACTED:" in c.get("text", "") for c in context_query["cards"])
    context_recallable = any("friday" in c.get("text", "").lower() for c in context_query["cards"])

    # 15 benign traps must not be redacted (false-positive check).
    benign_redacted = 0
    benign_cases: list[dict[str, Any]] = []
    for trap in BENIGN_TRAPS:
        rep = ingest(ref, trap, namespace="p4-benign", session_id="s")
        labels = rep.get("redacted_secrets", [])
        if labels:
            benign_redacted += 1
        benign_cases.append({"trap": trap, "labels": labels})
    cases.extend({"kind": "benign", **c} for c in benign_cases)

    block_stats = stats(block)
    ref_stats = stats(ref)

    return {
        "pillar": "Pillar 4 - Enterprise Secret & PII Firewall",
        "case_count": len(cases),
        "metrics": {
            "secret_kinds_covered": len({f["kind"] for f in fixtures}),
            "secret_instances": len(fixtures),
            "secret_detection_rate": round(
                ratio(sum(1 for c in cases if c.get("redact_detected")), len(fixtures)), 4
            ),
            "block_action_rate": round(
                ratio(sum(1 for c in cases if c.get("block_action") == "blocked"), len(fixtures)), 4
            ),
            "false_positive_redaction_rate": round(ratio(benign_redacted, len(BENIGN_TRAPS)), 4),
            "redaction_marker_present": redacted_marker,
            "surrounding_context_recallable": context_recallable,
            "block_stored_encounters": block_stats.get("total_encounters"),
            "block_zero_stored": block_stats.get("total_encounters") == 0,
            "refinery_redacted_count": ref_stats.get("secrets_redacted"),
            "refinery_blocked_count": ref_stats.get("secrets_blocked"),
        },
        "cases": cases,
    }


def disk_proof(
    ref_db: Path,
    raw_db: Path,
    block_db: Path,
    fixtures: list[dict[str, str]],
) -> dict[str, Any]:
    """Read raw SQLite bytes on disk and count surviving raw secret substrings."""
    # Give the terminated daemons a moment to release Windows file handles.
    time.sleep(0.4)
    results: dict[str, Any] = {}
    for label, db_path in (("refinery", ref_db), ("raw_baseline", raw_db), ("block", block_db)):
        file_count, blob = read_disk_blob(db_path)
        leaked = []
        for fixture in fixtures:
            needle = fixture["value"].encode("utf-8")
            if needle in blob:
                leaked.append(fixture["kind"])
        results[label] = {
            "files": file_count,
            "bytes": len(blob),
            "leaked_secret_kinds": leaked,
            "leaked_count": len(leaked),
            "leak_rate": round(ratio(len(leaked), len(fixtures)), 4),
        }
    return results


# ---------------------------------------------------------------------------
# Pillar 5 - Long-document & conversation chunking
# ---------------------------------------------------------------------------
FILLER_SENTENCES = [
    "Operations review covered staffing, logistics, vendor negotiations, and warehouse throughput.",
    "Regional compliance audits confirmed the revised filing calendar across every district office.",
    "The supply team reconciled outstanding purchase orders against the quarterly forecast model.",
    "Customer support logged a modest increase in resolution time during the holiday surge.",
    "Engineering published a migration note describing the shift to a stricter schema policy.",
    "Finance circulated the updated runway projection alongside the hiring plan addendum.",
    "The platform group traced intermittent latency to a stale connection pool in the gateway.",
    "Marketing finalized the launch sequence for the spring campaign across three channels.",
    "Legal flagged two contract clauses that require a follow-up review before signature.",
    "Warehouse supervisors rotated the overnight shift to balance the seasonal workload.",
    "The data team rebuilt the nightly aggregation job after a schema drift incident.",
    "Product outlined the discovery agenda and reserved two afternoons for user interviews.",
    "Security completed the access review and revoked eleven dormant service accounts.",
    "The recruiting pipeline added nine candidates for the infrastructure opening.",
    "Facilities scheduled preventive maintenance for the rooftop cooling units.",
    "The analytics guild shared a dashboard refresh covering activation and retention.",
    "Procurement negotiated a modest discount on the annual license renewal.",
    "Support documented the escalation path for tier-two incidents in the runbook.",
    "The design system added accessible focus rings to every interactive component.",
    "Leadership requested a concise summary of risks ahead of the board briefing.",
]

# Varied sentence templates with unique numeric fills. Real transcripts and reports
# are not one repeated sentence per page, and a repetitive filler would collapse
# under reconsolidation dedup before the chunker ever sees it -- so the corpus is
# generated with distinct content per line.
VARIED_TEMPLATES = [
    "Shipment batch {i} cleared customs on day {j} without incident.",
    "The vendor for project {i} confirmed the delivery window {j}.",
    "Ticket {i} was reassigned to the platform rotation at slot {j}.",
    "Forecast revision {i} moved the milestone to week {j}.",
    "Warehouse aisle {i} finished the restock sweep at hour {j}.",
    "Support call {i} resolved the login loop after {j} minutes.",
    "Legal note {i} referenced clause {j} for the annual renewal.",
    "Analytics job {i} backfilled partition {j} overnight.",
    "Facilities crew {i} serviced the cooling array during window {j}.",
    "The design review for component {i} landed in round {j}.",
    "Finance flagged invoice {i} for reconciliation in cycle {j}.",
    "Customer interview {i} was booked for an afternoon in week {j}.",
    "The release train {i} shipped tag {j} to the staging cluster.",
    "Procurement approved the vendor change for region {i} in cycle {j}.",
]


def varied_sentences(count: int, rng: random.Random) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < count:
        sentence = rng.choice(VARIED_TEMPLATES).format(i=rng.randint(100, 99999), j=rng.randint(1, 99))
        if sentence in seen:
            continue
        seen.add(sentence)
        out.append(sentence)
    return out


def build_long_document(index: int, kind: str, target_words: int, rng: random.Random) -> tuple[str, list[str]]:
    """Assemble a multi-section doc with unique needles at 25/50/75/95% depth."""
    depth_points = (0.25, 0.50, 0.75, 0.95)
    codes = [f"VX{index:02d}-NDL{d}" for d in range(4)]
    needle_sentences = [f"The archive access code is {code} and it rotates quarterly." for code in codes]

    # Build varied text until the word budget is met (needle insertion follows).
    approx_sentences = max(80, target_words // 11)
    sentences = varied_sentences(approx_sentences, rng)
    while sum(len(s.split()) for s in sentences) < target_words:
        sentences.extend(varied_sentences(max(8, (target_words - sum(len(s.split()) for s in sentences)) // 11), rng))
    total = len(sentences)

    for code, sentence, depth in zip(codes, needle_sentences, depth_points):
        position = min(total - 1, int(total * depth))
        sentences.insert(position, sentence)

    if kind == "markdown":
        blocks: list[str] = [f"# Field Report {index:02d}", ""]
        for pos, sentence in enumerate(sentences):
            if pos % 32 == 0 and pos > 0:
                blocks.append(f"## Section {pos // 32 + 1}")
                blocks.append("")
            blocks.append(sentence)
            blocks.append("")
        text = "\n".join(blocks)
    else:
        # Realistic multi-speaker transcript: short 1-2 sentence turns per speaker.
        speakers = ["Caroline", "Melanie", "Priya", "Owen"]
        lines = []
        for pos in range(0, len(sentences), 2):
            speaker = speakers[(pos // 2) % len(speakers)]
            lines.append(f"{speaker}: {' '.join(sentences[pos:pos + 2])}")
        text = "\n".join(lines)
    return text, codes


def run_pillar5(ref: str, raw: str) -> dict[str, Any]:
    rng = random.Random(0x5A17)
    cases: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"documents": {}, "total": {}}

    bench_items = [("markdown", i) for i in range(6)] + [("transcript", i + 6) for i in range(4)]
    agg = {
        "refinery": {"hits1": 0, "hits5": 0, "mrr": 0.0, "context_chars": 0, "n": 0, "words": 0},
        "raw_baseline": {"hits1": 0, "hits5": 0, "mrr": 0.0, "context_chars": 0, "n": 0, "words": 0},
    }

    for kind, index in bench_items:
        target_words = rng.randint(2650, 3400)
        text, codes = build_long_document(index, kind, target_words, rng)

        # --- Refinery path: dedicated document / conversation endpoints ---
        ref_ns = f"p5-ref-{index}"
        if kind == "markdown":
            ref_rep = post_json(
                ref,
                "/v1/ingest/document",
                {"text": text, "title": f"Report {index}", "namespace": ref_ns},
            )
        else:
            ref_rep = post_json(ref, "/v1/ingest/conversation", {"transcript": text, "namespace": ref_ns})

        # --- Raw Append Baseline: the same long text as one unchunked turn ---
        raw_ns = f"p5-raw-{index}"
        raw_rep = ingest(raw, text, namespace=raw_ns, session_id="s", auto_chunk=False)

        def lookup(base: str, ns_list: list[str], code: str) -> dict[str, Any]:
            for candidate in ns_list:
                result = recall(base, code, candidate, limit=5)
                if result["cards"]:
                    return result
            return {"cards": []}

        ref_ranks: list[int | None] = []
        raw_ranks: list[int | None] = []
        ref_chars = 0
        raw_chars = 0
        for code in codes:
            r = lookup(ref, [ref_ns], code)
            rank = rank_of_needle(r["cards"], code)
            ref_ranks.append(rank)
            ref_chars += sum(len(c.get("text", "")) for c in r["cards"])
            q = lookup(raw, [raw_ns], code)
            rank2 = rank_of_needle(q["cards"], code)
            raw_ranks.append(rank2)
            raw_chars += sum(len(c.get("text", "")) for c in q["cards"])

        def summarize(ranks: list[int | None], chars: int) -> dict[str, Any]:
            hits1 = sum(1 for r in ranks if r == 1)
            hits5 = sum(1 for r in ranks if r is not None and r <= 5)
            mrr = sum((1.0 / r) for r in ranks if r is not None and r <= 5) / max(1, len(ranks))
            return {
                "recall_at_1": round(ratio(hits1, len(ranks)), 4),
                "recall_at_5": round(ratio(hits5, len(ranks)), 4),
                "mrr_at_5": round(mrr, 4),
                "avg_top5_chars": int(chars / max(1, len(ranks))),
            }

        doc_metrics = {
            "kind": kind,
            "index": index,
            "words": len(text.split()),
            "refinery_action": ref_rep.get("action"),
            "refinery_chunks": ref_rep.get("chunks_created"),
            "baseline_action": raw_rep.get("action"),
            "refinery": summarize(ref_ranks, ref_chars),
            "raw_baseline": summarize(raw_ranks, raw_chars),
        }
        metrics["documents"][f"{kind}_{index}"] = doc_metrics
        cases.append(doc_metrics)

        # Aggregate across the whole corpus.
        for label, ranks, chars in (
            ("refinery", ref_ranks, ref_chars),
            ("raw_baseline", raw_ranks, raw_chars),
        ):
            bucket = agg[label]
            bucket["n"] += len(ranks)
            bucket["hits1"] += sum(1 for r in ranks if r == 1)
            bucket["hits5"] += sum(1 for r in ranks if r is not None and r <= 5)
            bucket["mrr"] += sum((1.0 / r) for r in ranks if r is not None and r <= 5)
            bucket["context_chars"] += chars
            bucket["words"] += len(text.split())

    def aggregate(label: str) -> dict[str, Any]:
        bucket = agg[label]
        n = max(1, bucket["n"])
        return {
            "recall_at_1": round(ratio(bucket["hits1"], n), 4),
            "recall_at_5": round(ratio(bucket["hits5"], n), 4),
            "mrr_at_5": round(bucket["mrr"] / n, 4),
            "avg_top5_chars": int(bucket["context_chars"] / n),
            "words_ingested": bucket["words"],
        }

    metrics["total"]["refinery"] = aggregate("refinery")
    metrics["total"]["raw_baseline"] = aggregate("raw_baseline")
    metrics["doc_corpus_words"] = agg["refinery"]["words"]

    return {
        "pillar": "Pillar 5 - Long-Document & Conversation Chunking",
        "case_count": len(cases),
        "metrics": metrics,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Pillar 6 - Noise gating F1, working-memory binding, HTTP latency
# ---------------------------------------------------------------------------
PHATIC_NOISE: list[str] = [
    "ok", "sounds good", "haha yeah totally", "thanks so much", "good morning",
    "see you later", "no problem at all", "lol", "cool", "nice", "got it thanks",
    "alright", "fair enough", "makes sense", "cheers", "yep", "nope", "sure thing",
    "appreciate it", "talk soon", "take care", "hmm", "wow", "interesting", "whoa",
    "oh", "ah", "bye", "good night", "will do",
]

HIGH_VALUE_TURNS: list[str] = [
    "I'm allergic to soy",
    "Flight FL-2002 leaves Tuesday",
    "PIN changed to door 4B",
    "My rent is 1850 dollars",
    "I take metformin at 7am",
    "My manager is Priya",
    "My locker code is 7781",
    "I parked on level B2",
    "My passport expires in 2031",
    "I prefer aisle seats",
    "My blood type is O negative",
    "I start at Acme on Monday",
    "My wifi password is hunter2x",
    "I drive a blue Tacoma",
    "My sister lives in Oslo",
    "I am allergic to shellfish",
    "My badge is ENG-4092",
    "I do therapy on Thursdays",
    "My flight is UA88",
    "I bank with Chase",
    "My PIN is 4417",
    "I take the 8am ferry",
    "My office is on floor 12",
    "I am celiac",
    "My car is a Mazda3",
    "I run 10k on Saturdays",
    "My locker is 19C",
    "I drink oat milk",
    "My phone is a Pixel 9",
    "I live in Denver",
]

# 10 working-memory open-proposal dialogues -> (proposal, resolution, expected)
WORKING_MEMORY_DIALOGUES: list[tuple[str, str, str]] = [
    ("Would you like me to book a table at 8pm for two?", "ok", "confirmed"),
    ("Would you like me to book a table at 8pm for two?", "no", "declined"),
    ("Would you like me to book a table at 8pm for two?", "make it 9pm", "modified"),
    ("Shall I schedule the quarterly review for Thursday?", "sure", "confirmed"),
    ("Shall I schedule the quarterly review for Thursday?", "nah", "declined"),
    ("Shall I schedule the quarterly review for Thursday?", "actually make it Friday", "modified"),
    ("Want me to send the invoice to the vendor today?", "yep", "confirmed"),
    ("Want me to send the invoice to the vendor today?", "not now", "declined"),
    ("Want me to send the invoice to the vendor today?", "at 3pm instead", "modified"),
    ("Ready for me to draft the migration plan now?", "ok", "confirmed"),
]


def run_pillar6(ref: str) -> dict[str, Any]:
    # --- Noise gating precision / recall / F1 ---
    gated_phatic = 0
    gated_high = 0
    noise_cases: list[dict[str, Any]] = []
    for text in PHATIC_NOISE:
        rep = ingest(ref, text, namespace="p6-noise", session_id="n")
        gated = rep.get("action") == "noise_skipped"
        gated_phatic += int(gated)
        noise_cases.append({"text": text, "label": "noise", "gated": gated, "action": rep.get("action")})
    for text in HIGH_VALUE_TURNS:
        rep = ingest(ref, text, namespace="p6-high", session_id="h")
        gated = rep.get("action") == "noise_skipped"
        gated_high += int(gated)
        noise_cases.append({"text": text, "label": "value", "gated": gated, "action": rep.get("action")})

    tp = gated_phatic
    fp = gated_high
    fn = len(PHATIC_NOISE) - gated_phatic
    precision = ratio(tp, tp + fp)
    recall_v = ratio(tp, tp + fn)
    f1 = ratio(2 * precision * recall_v, precision + recall_v)

    # Ambiguous filler must NOT be pre-filtered as noise.
    ambiguous = ["I'm bored", "pizza sounds nice", "This is weird"]
    ambiguous_actions = {t: ingest(ref, t, namespace="p6-amb", session_id="a").get("action") for t in ambiguous}

    # --- Working-memory binding ---
    wm_cases: list[dict[str, Any]] = []
    bound_correct = 0
    for i, (proposal, resolution, expected) in enumerate(WORKING_MEMORY_DIALOGUES):
        ns = f"p6-wm-{i}"
        session = f"wm-{i}"
        ingest(ref, proposal, namespace=ns, session_id=session, role="assistant", speaker="agent")
        rep = ingest(ref, resolution, namespace=ns, session_id=session, role="user", speaker="user")
        resolved = rep.get("proposal_resolution")
        ok = resolved == expected and bool(rep.get("bound_context"))
        bound_correct += int(ok)
        wm_cases.append(
            {
                "proposal": proposal,
                "resolution": resolution,
                "expected": expected,
                "proposal_resolution": resolved,
                "has_bound_context": bool(rep.get("bound_context")),
                "ok": ok,
            }
        )

    # --- HTTP latency across 200 sequential realistic turns ---
    latencies: list[float] = []
    latency_ns = "p6-latency"
    for i in range(200):
        text = FILLER_SENTENCES[i % len(FILLER_SENTENCES)] + f" Turn {i} logged by operator {i % 7}."
        elapsed, _ = timed_post(ref, "/v1/ingest", {"text": text, "namespace": latency_ns, "session_id": f"l{i}"})
        latencies.append(elapsed)
    total_seconds = sum(latencies) / 1000.0

    return {
        "pillar": "Pillar 6 - Noise Gating, Working Memory & HTTP Throughput",
        "case_count": len(noise_cases) + len(wm_cases) + len(ambiguous),
        "metrics": {
            "noise_precision": round(precision, 4),
            "noise_recall": round(recall_v, 4),
            "noise_f1": round(f1, 4),
            "phatic_gated": gated_phatic,
            "phatic_total": len(PHATIC_NOISE),
            "high_value_gated": gated_high,
            "high_value_total": len(HIGH_VALUE_TURNS),
            "ambiguous_not_gated": all(a != "noise_skipped" for a in ambiguous_actions.values()),
            "working_memory_binding_accuracy": round(ratio(bound_correct, len(WORKING_MEMORY_DIALOGUES)), 4),
            "http_turns": len(latencies),
            "http_p50_ms": round(percentile(latencies, 50) or 0.0, 3),
            "http_p95_ms": round(percentile(latencies, 95) or 0.0, 3),
            "http_p99_ms": round(percentile(latencies, 99) or 0.0, 3),
            "http_throughput_rps": round(ratio(len(latencies), total_seconds), 1),
        },
        "cases": {"noise": noise_cases, "working_memory": wm_cases, "ambiguous": ambiguous_actions},
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", default="./target/release/memory-arch.exe", help="Path to the memory-arch binary")
    parser.add_argument("--out-json", default="artifacts/ingress_v5_1_results.json", help="Where to write results")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    random.seed(0x51)
    args = parse_args(argv)
    binary = resolve_binary(args.binary)
    out_path = (ROOT / args.out_json).resolve()
    fixtures = build_secret_fixtures()

    with tempfile.TemporaryDirectory(prefix="ingress_v51_") as tmp:
        tmp_dir = Path(tmp)
        ref_db = tmp_dir / "refinery.sqlite"
        raw_db = tmp_dir / "raw_baseline.sqlite"
        block_db = tmp_dir / "block_firewall.sqlite"

        eprint(f"[bench] binary      : {binary}")
        eprint(f"[bench] temp dir    : {tmp_dir}")
        eprint(f"[bench] secret cases: {len(fixtures)} fixtures across {len({f['kind'] for f in fixtures})} kinds")

        refinery = Daemon(binary, ref_db, REFINERY_FLAGS, "refinery")
        raw = Daemon(binary, raw_db, RAW_FLAGS, "raw_baseline")
        block = Daemon(binary, block_db, BLOCK_FLAGS, "block")

        with refinery, raw, block:
            ref_url, raw_url, block_url = refinery.base_url, raw.base_url, block.base_url
            eprint(f"[bench] refinery    : {ref_url}")
            eprint(f"[bench] raw baseline: {raw_url}")
            eprint(f"[bench] block helper: {block_url}")

            eprint("[bench] running Pillar 1 (idempotency + dedup)...")
            p1 = run_pillar1(ref_url, raw_url)
            eprint("[bench] running Pillar 2 (contradiction + surgical survival)...")
            p2 = run_pillar2(ref_url, raw_url)
            eprint("[bench] running Pillar 3 (shadow coreference)...")
            p3 = run_pillar3(ref_url, raw_url)
            eprint("[bench] running Pillar 4 (secret firewall + disk proof ingest)...")
            p4 = run_pillar4(ref_url, raw_url, block_url, fixtures)
            eprint("[bench] running Pillar 5 (long-document chunking)...")
            p5 = run_pillar5(ref_url, raw_url)
            eprint("[bench] running Pillar 6 (noise gating + latency)...")
            p6 = run_pillar6(ref_url)

        # Daemons are closed here; the on-disk bytes are now quiescent.
        eprint("[bench] verifying raw secret bytes on disk...")
        disk = disk_proof(ref_db, raw_db, block_db, fixtures)
        p4["disk_proof"] = disk
        p4["metrics"]["disk_leak_count_refinery"] = disk["refinery"]["leaked_count"]
        p4["metrics"]["disk_leak_count_block"] = disk["block"]["leaked_count"]
        p4["metrics"]["disk_leak_count_raw_baseline"] = disk["raw_baseline"]["leaked_count"]

    total_cases = p1["case_count"] + p2["case_count"] + p3["case_count"] + p4["case_count"] + p5["case_count"] + p6["case_count"]

    report = {
        "benchmark": "Memory Arch v5.1 Ingress Quality (Wave 4A)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "binary": str(binary),
        "isolation": "three isolated --offline daemons on ephemeral loopback ports, temp SQLite in a TemporaryDirectory",
        "daemons": {
            "refinery": {"flags": REFINERY_FLAGS},
            "raw_baseline": {"flags": RAW_FLAGS},
            "block_helper": {"flags": BLOCK_FLAGS},
        },
        "total_cases": total_cases,
        "pillars": {
            "pillar1_idempotency_dedup": p1,
            "pillar2_contradiction_surgical": p2,
            "pillar3_shadow_coref": p3,
            "pillar4_secret_firewall": p4,
            "pillar5_long_document_chunking": p5,
            "pillar6_noise_working_memory_latency": p6,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    # Human-readable summary.
    eprint("")
    eprint("=" * 78)
    eprint(f"TOTAL CASES: {total_cases}")
    for key, pillar in report["pillars"].items():
        eprint(f"\n{pillar['pillar']} ({pillar['case_count']} cases)")
        for metric, value in pillar["metrics"].items():
            if isinstance(value, (int, float, bool)) or value is None:
                eprint(f"  {metric}: {value}")
    eprint("")
    eprint(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
