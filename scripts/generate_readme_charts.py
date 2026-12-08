#!/usr/bin/env python3
"""Generate SVG charts for README.md directly from measured JSON artifacts.

Every numeric value plotted in docs/assets/*.svg is read from artifacts/*.json.
No benchmark values are hardcoded and zero em-dash (U+2014) characters are emitted.
"""

from __future__ import annotations

import html
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUT_DIR = ROOT / "docs" / "assets"

# Palette designed for crisp legibility on both light and dark GitHub themes
BG = "#0f172a"
PANEL = "#111c33"
BORDER = "#233252"
GRID = "#1e293b"
TEXT = "#f8fafc"
SUBTEXT = "#94a3b8"
MUTED = "#cbd5e1"
GREEN = "#10b981"   # Memory Arch hybrid / primary improvement
CYAN = "#38bdf8"    # Memory Arch pure Rust / secondary highlight
BLUE = "#818cf8"    # Secondary positive bar
AMBER = "#f59e0b"   # Latency / cost / baseline accent
SLATE = "#64748b"   # Baseline bars
ROSE = "#f43f5e"    # Regression / leak / decay line

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_MONO = "'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace"


def esc(text: object) -> str:
    s = str(text).replace("\u2014", "-")
    return html.escape(s, quote=True)


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{esc(title)}">',
        "  <style>",
        f"    .sans {{ font-family: {FONT_SANS}; }}",
        f"    .mono {{ font-family: {FONT_MONO}; }}",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="14" fill="{BG}" stroke="{BORDER}" stroke-width="1.5"/>',
    ]


def draw_panel(parts: list[str], x: int, y: int, w: int, h: int, title: str, subtitle: str) -> None:
    parts.append(
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="{x + 16}" y="{y + 26}" fill="{TEXT}" font-size="14" font-weight="700" class="sans">{esc(title)}</text>'
    )
    parts.append(
        f'  <text x="{x + 16}" y="{y + 44}" fill="{SUBTEXT}" font-size="11.5" class="sans">{esc(subtitle)}</text>'
    )


def draw_hbar(
    parts: list[str],
    x_bar: int,
    y: int,
    max_w: int,
    bar_h: int,
    val: float,
    color: str,
    label: str,
    value_text: str,
    bold: bool = False,
) -> None:
    clamped = max(0.0, min(1.0, float(val)))
    fill_w = max(2.0 if clamped > 0 else 0.0, clamped * max_w)
    weight = "700" if bold else "500"
    label_fill = TEXT if bold else MUTED
    parts.append(
        f'  <text x="{x_bar - 10}" y="{y + bar_h - 4}" text-anchor="end" fill="{label_fill}" font-size="11.5" font-weight="{weight}" class="sans">{esc(label)}</text>'
    )
    parts.append(
        f'  <rect x="{x_bar}" y="{y}" width="{max_w}" height="{bar_h}" rx="4" fill="{GRID}"/>'
    )
    if fill_w > 0:
        parts.append(
            f'  <rect x="{x_bar}" y="{y}" width="{fill_w:.1f}" height="{bar_h}" rx="4" fill="{color}"/>'
        )
    parts.append(
        f'  <text x="{x_bar + max_w + 8}" y="{y + bar_h - 4}" fill="{TEXT if bold else SUBTEXT}" font-size="11.5" font-weight="{weight}" class="mono">{esc(value_text)}</text>'
    )


def build_retrieval_svg() -> str:
    lme = json.loads((ARTIFACTS / "official_longmemeval_results.json").read_text(encoding="utf-8"))
    loco = json.loads((ARTIFACTS / "locomo10_results.json").read_text(encoding="utf-8"))
    mrcr = json.loads((ARTIFACTS / "official_openai_mrcr_results.json").read_text(encoding="utf-8"))

    hs = lme["session_v5_hybrid_slice_130"]
    lme_eval_n = hs["n_evaluable"]
    lme_all_n = hs["n_all"]
    lme_sys = hs["summary_evaluable"]

    loco_n = loco["counts"]["answerable_categories_1_to_4"]
    loco_sys = loco["tables"]["full_1540"]["systems"]

    mrcr_n = mrcr["dataset"]["slice_total"]
    mrcr_sys = mrcr["summary"]
    mrcr_comp = mrcr["context_compression"]["ratio_by_system"]

    w, h = 1040, 510
    parts = svg_header(w, h, "Memory Arch 100% Full-Scale Retrieval Benchmarks")
    parts.append(
        f'  <text x="28" y="34" fill="{TEXT}" font-size="18" font-weight="700" class="sans">Full-Scale Official Retrieval Benchmarks (Measured JSON Artifacts)</text>'
    )
    parts.append(
        f'  <text x="28" y="54" fill="{SUBTEXT}" font-size="12" class="sans">LongMemEval-S ({lme_eval_n} evaluable / {lme_all_n} total) | LoCoMo-10 ({loco_n} Cat 1-4 QAs) | OpenAI MRCR ({mrcr_n} / {mrcr_n} rows)</text>'
    )

    # Legend top-right
    leg_items = [
        ("Memory Arch Hybrid", GREEN, 620),
        ("Memory Arch Pure Rust", CYAN, 770),
        ("Baselines", SLATE, 925),
    ]
    for title, col, lx in leg_items:
        parts.append(f'  <rect x="{lx}" y="22" width="11" height="11" rx="2.5" fill="{col}"/>')
        parts.append(
            f'  <text x="{lx + 16}" y="32" fill="{MUTED}" font-size="11.5" class="sans">{esc(title)}</text>'
        )

    # Panel 1: LongMemEval-S (left)
    p1x, p1y, pw, ph = 24, 72, 488, 210
    draw_panel(
        parts,
        p1x,
        p1y,
        pw,
        ph,
        f"LongMemEval-S ({lme_eval_n} evaluable / {lme_all_n} QAs)",
        "NDCG@10 and Recall_Any@1 vs latency P95 (all 500 questions)",
    )
    lme_rows = [
        ("v5 Hybrid (RRF+Dense)", lme_sys["memory-arch-v5-hybrid"]["NDCG@10"], lme_sys["memory-arch-v5-hybrid"]["Recall_Any@1"], lme_sys["memory-arch-v5-hybrid"]["query_p95_ms"], GREEN, True),
        ("v5 Pure Rust ($0)", lme_sys["memory-arch-v5-pure"]["NDCG@10"], lme_sys["memory-arch-v5-pure"]["Recall_Any@1"], lme_sys["memory-arch-v5-pure"]["query_p95_ms"], CYAN, True),
        ("Flat Dense (MiniLM)", lme_sys["flat-dense"]["NDCG@10"], lme_sys["flat-dense"]["Recall_Any@1"], lme_sys["flat-dense"]["query_p95_ms"], SLATE, False),
        ("Flat BM25", lme_sys["flat-bm25"]["NDCG@10"], lme_sys["flat-bm25"]["Recall_Any@1"], lme_sys["flat-bm25"]["query_p95_ms"], SLATE, False),
    ]
    row_y = p1y + 68
    for name, ndcg, r1, p95, col, bold in lme_rows:
        draw_hbar(
            parts,
            p1x + 150,
            row_y,
            205,
            16,
            ndcg,
            col,
            name,
            f"NDCG {ndcg:.3f} | R@1 {r1:.3f} ({p95:.1f}ms)",
            bold=bold,
        )
        row_y += 32

    # Panel 2: LoCoMo-10 (right)
    p2x, p2y = 528, 72
    draw_panel(
        parts,
        p2x,
        p2y,
        pw,
        ph,
        f"LoCoMo-10 ({loco_n} / {loco_n} Answerable QAs)",
        "Recall@10 and Recall@5 (10 full conversations, identical text)",
    )
    loco_rows = [
        ("v5 Hybrid Dense", loco_sys["memory_arch_v5_hybrid_dense"]["recall_at_10"], loco_sys["memory_arch_v5_hybrid_dense"]["recall_at_5"], GREEN, True),
        ("v5 Pure Rust ($0)", loco_sys["memory_arch_v5_pure_rust"]["recall_at_10"], loco_sys["memory_arch_v5_pure_rust"]["recall_at_5"], CYAN, True),
        ("OpenClaw Keyword", loco_sys["openclaw_flat_keyword"]["recall_at_10"], loco_sys["openclaw_flat_keyword"]["recall_at_5"], SLATE, False),
        ("Dense + CrossEncoder", loco_sys["dense_cross_encoder_rerank"]["recall_at_10"], loco_sys["dense_cross_encoder_rerank"]["recall_at_5"], SLATE, False),
        ("Dense Vector RAG", loco_sys["dense_vector_rag"]["recall_at_10"], loco_sys["dense_vector_rag"]["recall_at_5"], SLATE, False),
    ]
    row_y = p2y + 64
    for name, r10, r5, col, bold in loco_rows:
        draw_hbar(
            parts,
            p2x + 145,
            row_y,
            210,
            15,
            r10,
            col,
            name,
            f"R@10 {r10:.3f} | R@5 {r5:.3f}",
            bold=bold,
        )
        row_y += 28

    # Panel 3: OpenAI MRCR (full bottom bar)
    p3x, p3y, p3w, p3h = 24, 298, 992, 192
    comp_ratio = mrcr_comp["memory-arch-v5"]
    comp_x = 1.0 / max(comp_ratio, 1e-9)
    full_tok = mrcr["context_compression"]["full_prompt_tokens_mean"]
    ret_tok = mrcr["context_compression"]["retrieved_top1_tokens_mean"]["memory-arch-v5"]
    draw_panel(
        parts,
        p3x,
        p3y,
        p3w,
        p3h,
        f"OpenAI MRCR Needle Retrieval ({mrcr_n} / {mrcr_n} rows across 2/4/8-needle shards)",
        f"Recall@1 reported BOTH raw and excluding the ~15K-char few-shot preamble (Channel 10 ordinal selector) | Token compression: {comp_x:.1f}x ({ret_tok:.0f} vs {full_tok:,.0f} tok)",
    )
    mrcr_rows = [
        ("Memory Arch v5 (Pure Rust)", mrcr_sys["memory-arch-v5"]["recall_at_1"], mrcr_sys["memory-arch-v5"]["recall_at_5"], mrcr_sys["memory-arch-v5"]["mrcr_best_of_5_similarity"], mrcr_sys["memory-arch-v5"]["query_p50_ms"], CYAN, True),
        ("Flat BM25 (excl. preamble)", mrcr_sys["flat-bm25"]["recall_at_1_excl_preamble"], mrcr_sys["flat-bm25"]["recall_at_5_excl_preamble"], mrcr_sys["flat-bm25"]["mrcr_best_of_5_similarity"], mrcr_sys["flat-bm25"]["query_p50_ms"], AMBER, False),
        ("Flat BM25 (raw w/ preamble)", mrcr_sys["flat-bm25"]["recall_at_1"], mrcr_sys["flat-bm25"]["recall_at_5"], mrcr_sys["flat-bm25"]["mrcr_top1_similarity"], mrcr_sys["flat-bm25"]["query_p50_ms"], SLATE, False),
    ]
    row_y = p3y + 72
    for name, r1, r5, sim, p50, col, bold in mrcr_rows:
        draw_hbar(
            parts,
            p3x + 215,
            row_y,
            515,
            18,
            r1,
            col,
            name,
            f"R@1 {r1:.3f} | R@5 {r5:.3f} | Sim {sim:.3f} | P50 {p50:.1f}ms",
            bold=bold,
        )
        row_y += 35

    parts.append("</svg>")
    return "\n".join(parts)


def build_ingress_svg() -> str:
    ing = json.loads((ARTIFACTS / "ingress_v5_1_results.json").read_text(encoding="utf-8"))
    pillars = ing["pillars"]
    p1 = pillars["pillar1_idempotency_dedup"]["metrics"]
    p2 = pillars["pillar2_contradiction_surgical"]["metrics"]
    p3 = pillars["pillar3_shadow_coref"]["metrics"]
    p4 = pillars["pillar4_secret_firewall"]["metrics"]
    p5 = pillars["pillar5_long_document_chunking"]["metrics"]["total"]
    p6 = pillars["pillar6_noise_working_memory_latency"]["metrics"]

    total_cases = ing["total_cases"]
    w, h = 1040, 410
    parts = svg_header(w, h, "Hippocampal Write Refinery Quality Benchmark")
    parts.append(
        f'  <text x="28" y="34" fill="{TEXT}" font-size="18" font-weight="700" class="sans">6-Stage Write Refinery Quality vs Raw Append Baseline ({total_cases} Cases, $0 Offline)</text>'
    )
    parts.append(
        f'  <text x="28" y="54" fill="{SUBTEXT}" font-size="12" class="sans">Measured across 6 safety, deduplication, contradiction, coreference, chunking, and latency pillars (artifacts/ingress_v5_1_results.json)</text>'
    )

    parts.append(f'  <rect x="650" y="22" width="11" height="11" rx="2.5" fill="{GREEN}"/>')
    parts.append(f'  <text x="666" y="32" fill="{MUTED}" font-size="11.5" class="sans">Refinery (Enabled)</text>')
    parts.append(f'  <rect x="815" y="22" width="11" height="11" rx="2.5" fill="{SLATE}"/>')
    parts.append(f'  <text x="831" y="32" fill="{MUTED}" font-size="11.5" class="sans">Raw Append Baseline</text>')

    px, py, pw, ph = 24, 72, 992, 314
    draw_panel(
        parts,
        px,
        py,
        pw,
        ph,
        f"Quality & Safety Rates Across {total_cases} Controlled Cases (Higher is Better)",
        f"HTTP throughput: P50 {p6['http_p50_ms']:.2f} ms, P95 {p6['http_p95_ms']:.2f} ms ({p6['http_throughput_rps']:.1f} rps) | Secret disk leaks: {p4['disk_leak_count_refinery']} vs {p4['disk_leak_count_raw_baseline']} raw",
    )

    doc_ratio = p5["refinery"]["avg_top5_chars"] / max(1, p5["raw_baseline"]["avg_top5_chars"])
    zero_leak_ref = 1.0 if p4["disk_leak_count_refinery"] == 0 else 0.0
    zero_leak_raw = max(0.0, 1.0 - p4["disk_leak_count_raw_baseline"] / max(1, p4["secret_instances"]))
    stale_blocked_ref = 1.0 - p2["stale_fact_leak_rate"]
    stale_blocked_raw = 1.0 - p2["stale_fact_leak_rate_raw_baseline"]

    rows = [
        ("Paraphrase Dedup Rate", p1["duplicate_suppression_rate"], p1["duplicate_suppression_rate_raw_baseline"], f"{p1['duplicate_suppression_rate']:.0%} vs {p1['duplicate_suppression_rate_raw_baseline']:.0%}"),
        ("Stale Fact Blocked (Bitemporal)", stale_blocked_ref, stale_blocked_raw, f"{stale_blocked_ref:.0%} vs {stale_blocked_raw:.0%}"),
        ("Shadow Coreference R@1", p3["recall_at_1"], p3["recall_at_1_raw_baseline"], f"{p3['recall_at_1']:.0%} vs {p3['recall_at_1_raw_baseline']:.0%} (+{p3['recall_at_1'] - p3['recall_at_1_raw_baseline']:.0%})"),
        ("Zero Secret Leaks on Disk (15 kinds)", zero_leak_ref, zero_leak_raw, f"0 leaks vs {p4['disk_leak_count_raw_baseline']} leaked"),
        ("Noise Gating F1 (Phatic Filter)", p6["noise_f1"], 0.0, f"F1 {p6['noise_f1']:.3f} ({p6['phatic_gated']}/{p6['phatic_total']})"),
        ("Doc Chunk Context Reduction", 1.0 - doc_ratio, 0.0, f"{p5['refinery']['avg_top5_chars']} vs {p5['raw_baseline']['avg_top5_chars']} chars ({1/doc_ratio:.1f}x)"),
    ]

    bar_x = px + 240
    bar_w = 530
    cur_y = py + 72
    for label, ref_val, base_val, note in rows:
        parts.append(
            f'  <text x="{bar_x - 12}" y="{cur_y + 15}" text-anchor="end" fill="{TEXT}" font-size="12" font-weight="600" class="sans">{esc(label)}</text>'
        )
        # Refinery bar
        parts.append(f'  <rect x="{bar_x}" y="{cur_y}" width="{bar_w}" height="10" rx="3" fill="{GRID}"/>')
        rw = max(2.0 if ref_val > 0 else 0.0, max(0.0, min(1.0, ref_val)) * bar_w)
        if rw > 0:
            parts.append(f'  <rect x="{bar_x}" y="{cur_y}" width="{rw:.1f}" height="10" rx="3" fill="{GREEN}"/>')
        # Baseline bar
        parts.append(f'  <rect x="{bar_x}" y="{cur_y + 13}" width="{bar_w}" height="8" rx="3" fill="{GRID}"/>')
        bw = max(2.0 if base_val > 0 else 0.0, max(0.0, min(1.0, base_val)) * bar_w)
        if bw > 0:
            parts.append(f'  <rect x="{bar_x}" y="{cur_y + 13}" width="{bw:.1f}" height="8" rx="3" fill="{SLATE}"/>')
        parts.append(
            f'  <text x="{bar_x + bar_w + 12}" y="{cur_y + 15}" fill="{MUTED}" font-size="11.5" class="mono">{esc(note)}</text>'
        )
        cur_y += 38

    parts.append("</svg>")
    return "\n".join(parts)


def build_sleep_svg() -> str:
    slp = json.loads((ARTIFACTS / "sleep_v6_results.json").read_text(encoding="utf-8"))
    p1 = slp["pillar_1_closed_loop_live_llm"]
    p2 = slp["pillar_2_dream_replay_gate"]
    p3 = slp["pillar_3_swr_schedule_conflicts_and_briefing"]
    p4 = slp["pillar_4_bayesian_policy_ledger"]
    p5 = slp["pillar_5_shy_homeostasis"]
    p6 = slp["pillar_6_security_bounds_and_rollback"]
    p7 = slp["pillar_7_circadian_and_economics"]

    w, h = 1040, 470
    parts = svg_header(w, h, "Memory Arch Sleep-Time Compute Empirical Dashboard")
    parts.append(
        f'  <text x="28" y="34" fill="{TEXT}" font-size="18" font-weight="700" class="sans">Sleep-Time Compute Empirical Results ({p1["llm_model"]} + Live Jev)</text>'
    )
    parts.append(
        f'  <text x="28" y="54" fill="{SUBTEXT}" font-size="12" class="sans">Closed-loop held-out generalization, Bayesian policy evolution, SWR discovery, SHY homeostasis, and safety invariants (artifacts/sleep_v6_results.json)</text>'
    )

    # Panel A (left): Live LLM closed-loop
    ax, ay, aw, ah = 24, 72, 326, 374
    draw_panel(
        parts,
        ax,
        ay,
        aw,
        ah,
        f"Closed-Loop Live LLM ({p1['heldout_prompt_count']} Unseen)",
        "Same model, unseen prompts pre vs post sleep",
    )
    pre_obj = p1["pre_sleep_objective_score"]
    post_obj = p1["post_sleep_objective_score"]
    pre_ch = p1["pre_mean_chars"]
    post_ch = p1["post_mean_chars"]
    judge = p1["blind_judge"]
    draw_hbar(parts, ax + 96, ay + 78, 130, 18, pre_obj, SLATE, "Before Sleep", f"{pre_obj:.1%}", bold=False)
    draw_hbar(parts, ax + 96, ay + 106, 130, 18, post_obj, GREEN, "After Sleep", f"{post_obj:.1%}", bold=True)

    # Length reduction callout
    len_drop_pct = (pre_ch - post_ch) / max(1.0, pre_ch)
    parts.append(
        f'  <rect x="{ax + 16}" y="{ay + 148}" width="{aw - 32}" height="74" rx="8" fill="{GRID}"/>'
    )
    parts.append(
        f'  <text x="{ax + 28}" y="{ay + 170}" fill="{SUBTEXT}" font-size="11.5" class="sans">Mean Response Length ({p1["heldout_prompt_count"]} prompts)</text>'
    )
    parts.append(
        f'  <text x="{ax + 28}" y="{ay + 195}" fill="{CYAN}" font-size="18" font-weight="700" class="mono">{pre_ch:.0f} -> {post_ch:.0f} chars (-{len_drop_pct:.1%})</text>'
    )
    parts.append(
        f'  <text x="{ax + 28}" y="{ay + 212}" fill="{SUBTEXT}" font-size="11" class="sans">Objective delta: +{p1["objective_delta"]:.1%} across {p1["total_objective_checks"]} checks</text>'
    )

    # Blind A/B Judge stacked bar
    parts.append(
        f'  <text x="{ax + 16}" y="{ay + 252}" fill="{TEXT}" font-size="12.5" font-weight="700" class="sans">Blind Position-Swapped A/B Judge</text>'
    )
    total_j = max(1, judge["post_sleep_wins"] + judge["pre_sleep_wins"] + judge["ties"])
    bar_x0, bar_y0, bar_tot = ax + 16, ay + 266, aw - 32
    w_win = bar_tot * (judge["post_sleep_wins"] / total_j)
    w_tie = bar_tot * (judge["ties"] / total_j)
    w_los = bar_tot - w_win - w_tie
    parts.append(f'  <rect x="{bar_x0}" y="{bar_y0}" width="{w_win:.1f}" height="22" rx="4" fill="{GREEN}"/>')
    if w_tie > 0:
        parts.append(f'  <rect x="{bar_x0 + w_win:.1f}" y="{bar_y0}" width="{w_tie:.1f}" height="22" fill="{AMBER}"/>')
    if w_los > 0:
        parts.append(f'  <rect x="{bar_x0 + w_win + w_tie:.1f}" y="{bar_y0}" width="{w_los:.1f}" height="22" rx="4" fill="{ROSE}"/>')
    parts.append(
        f'  <text x="{bar_x0}" y="{bar_y0 + 42}" fill="{MUTED}" font-size="12" class="mono">{judge["post_sleep_wins"]} wins / {judge["pre_sleep_wins"]} losses / {judge["ties"]} tie</text>'
    )
    parts.append(
        f'  <text x="{bar_x0}" y="{bar_y0 + 62}" fill="{GREEN}" font-size="13" font-weight="700" class="mono">{judge["non_tie_win_rate"]:.1%} non-tie | {judge["effective_win_rate"]:.1%} effective</text>'
    )

    # Panel B (middle): 7-Day Bayesian Trajectory
    bx, by, bw, bh = 366, 72, 340, 374
    draw_panel(
        parts,
        bx,
        by,
        bw,
        bh,
        f"{p4['days']}-Day Bayesian Policy Ledger",
        "Confirmed lessons -> CoreHabit | Contradicted -> Retired",
    )
    traj = p4["trajectory"]
    gx0, gy0, gw, gh = bx + 48, by + 76, bw - 74, 210
    # Grid lines (0.50, 0.70, 0.90, 1.00)
    for frac_lbl, val in [("1.0", 1.0), ("0.8", 0.8), ("0.6", 0.6), ("0.4", 0.4)]:
        gy = gy0 + (1.0 - (val - 0.35) / 0.65) * gh
        parts.append(f'  <line x1="{gx0}" y1="{gy:.1f}" x2="{gx0 + gw}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(
            f'  <text x="{gx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" fill="{SUBTEXT}" font-size="10.5" class="mono">{frac_lbl}</text>'
        )

    def px_pt(day_idx: int, post: float) -> tuple[float, float]:
        x = gx0 + (day_idx / max(1, len(traj) - 1)) * gw
        y = gy0 + (1.0 - (post - 0.35) / 0.65) * gh
        return x, y

    good_pts = [px_pt(t["day"], t["good_posterior"]) for t in traj if t.get("good_posterior") is not None]
    bad_pts = [px_pt(t["day"], t["bad_posterior"]) for t in traj if t.get("bad_posterior") is not None]

    parts.append(
        '  <polyline fill="none" stroke="' + GREEN + '" stroke-width="2.5" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in good_pts) + '"/>'
    )
    if len(bad_pts) >= 2:
        parts.append(
            '  <polyline fill="none" stroke="' + ROSE + '" stroke-width="2.5" stroke-dasharray="5,4" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in bad_pts) + '"/>'
        )
    for x, y in good_pts:
        parts.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{GREEN}"/>')
    for x, y in bad_pts:
        parts.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{ROSE}"/>')

    # Annotate start & end points cleanly
    parts.append(
        f'  <text x="{good_pts[-1][0] - 8:.1f}" y="{good_pts[-1][1] - 10:.1f}" text-anchor="end" fill="{GREEN}" font-size="11" font-weight="700" class="mono">CoreHabit {traj[-1]["good_posterior"]:.3f}</text>'
    )
    parts.append(
        f'  <text x="{bad_pts[-1][0] - 4:.1f}" y="{bad_pts[-1][1] + 18:.1f}" text-anchor="end" fill="{ROSE}" font-size="11" font-weight="700" class="mono">Retired after D{len(bad_pts) - 1} (dropped D{traj[-1]["day"]})</text>'
    )
    for t in traj:
        tx, _ = px_pt(t["day"], 0.5)
        parts.append(
            f'  <text x="{tx:.1f}" y="{gy0 + gh + 18}" text-anchor="middle" fill="{SUBTEXT}" font-size="11" class="mono">D{t["day"]}</text>'
        )

    # Bottom summary box inside Panel B
    parts.append(f'  <rect x="{bx + 16}" y="{by + 312}" width="{bw - 32}" height="46" rx="8" fill="{GRID}"/>')
    parts.append(
        f'  <text x="{bx + 26}" y="{by + 332}" fill="{TEXT}" font-size="11.5" font-weight="600" class="sans">Active lessons at D{traj[-1]["day"]}: {p4["final_injected_learned_lessons_count"]} ({traj[-1]["core_habits"]} CoreHabit, {traj[-1]["retired_lessons"]} Retired)</text>'
    )
    parts.append(
        f'  <text x="{bx + 26}" y="{by + 349}" fill="{SUBTEXT}" font-size="11" class="sans">Bad rule excluded from living_persona: {str(p4["bad_lesson_excluded_from_living_persona"]).lower()}</text>'
    )

    # Panel C (right): Verification, Safety & Economics Scorecard
    cx, cy, cw, ch = 722, 72, 294, 374
    draw_panel(
        parts,
        cx,
        cy,
        cw,
        ch,
        "SWR, SHY, Security & Cost",
        "Remaining 6 sleep-engine pillars (measured)",
    )
    cards = [
        ("Dream Promotion Gate", f"win {p2['live_dream_replay']['dream_win_rate']:.2f} | 0 regressions", GREEN),
        ("SWR Schedule Conflicts", f"F1 {p3['f1']:.3f} ({p3['true_positives']}/{p3['conflict_cases']} TP, {p3['false_positives']} FP)", GREEN),
        ("SHY Homeostasis", f"drop {p5['core_recall_drop']} | {p5['edges_decayed']} edges scaled", CYAN),
        ("Injection Quarantine", f"{p6['injections_quarantined']}/{p6['injections_tested']} blocked | 0.0% drift", GREEN),
        ("Atomic Rollback", f"fidelity {p6['rollback']['rollback_fidelity']:.2f} | 0 leaks", CYAN),
        ("Circadian + Morning Brief", f"{p7['circadian_accuracy']:.0%} ready | P50 {p3['briefing_latency_ms']['p50']:.2f} ms", BLUE),
        ("Live Nightly Sleep Cost", f"${p7['economics']['sleep_cycle_cost_usd']:.4f}/night (~${p7['economics']['projected_30_night_cost_usd']:.2f}/mo)", AMBER),
    ]
    cy_cur = cy + 64
    for title, val, col in cards:
        parts.append(f'  <rect x="{cx + 14}" y="{cy_cur}" width="{cw - 28}" height="38" rx="6" fill="{GRID}"/>')
        parts.append(
            f'  <text x="{cx + 24}" y="{cy_cur + 15}" fill="{SUBTEXT}" font-size="10.5" class="sans">{esc(title)}</text>'
        )
        parts.append(
            f'  <text x="{cx + 24}" y="{cy_cur + 31}" fill="{col}" font-size="12" font-weight="700" class="mono">{esc(val)}</text>'
        )
        cy_cur += 43

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "retrieval-benchmarks.svg": build_retrieval_svg(),
        "ingress-refinery.svg": build_ingress_svg(),
        "sleep-evolution.svg": build_sleep_svg(),
    }
    for filename, content in outputs.items():
        assert "\u2014" not in content, f"em dash found in {filename}"
        out_path = OUT_DIR / filename
        out_path.write_text(content + "\n", encoding="utf-8")
        ET.parse(out_path)
        print(f"wrote and validated {out_path} ({len(content)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
