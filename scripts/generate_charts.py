#!/usr/bin/env python3
"""Generate publication-quality reproducible benchmark figures from JSON ledgers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEDGER_DIR = ROOT / "ledger"
FIG_DIR = ROOT / "docs" / "figures"

# Clean editorial scientific palette
PALETTE = {
    "lru": "#2563EB",
    "slru": "#D97706",
    "tlru": "#DC2626",
    "priority": "#7C3AED",
    "agentic_branch": "#059669",
    "agentic_lease": "#0D9488",
    "belady_oracle_noncausal": "#111827",
}

LABELS = {
    "lru": "LRU (SGLang native)",
    "slru": "SLRU (SGLang native)",
    "tlru": "TLRU (SGLang native)",
    "priority": "Priority (SGLang native)",
    "agentic_branch": "AB-LRU (agentic_branch, ours)",
    "agentic_lease": "AL-KV (agentic_lease, ours)",
    "belady_oracle_noncausal": "Belady Oracle (non-causal upper bound)",
}


def _fmt_cap(cap: int) -> str:
    if cap >= 1_048_576:
        return f"{cap // 1_048_576}M"
    return f"{cap // 1024}K"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFC",
        }
    )


def plot_oracle_alignment() -> Path:
    """Figure 1: Heldout-20 4-policy x 5-capacity alignment vs upstream SGLang + ablation ladder."""
    data = json.loads((LEDGER_DIR / "heldout_20_oracle_alignment.json").read_text(encoding="utf-8"))
    cells = data["cells"]
    summary = data["summary"]
    policies = data["policies"]
    caps = data["capacities_tokens"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.2, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True
    )

    # Left panel: Per-cell residual abs error (pp) vs Tier 2 50ms-tick continuous batching
    x = np.arange(len(caps))
    width = 0.20
    for i, pol in enumerate(policies):
        errs = [
            next(
                c["tier2_continuous_batching"]["abs_err_pp"]
                for c in cells
                if c["policy"] == pol and c["capacity_tokens"] == cap
            )
            for cap in caps
        ]
        bars = ax1.bar(
            x + (i - 1.5) * width,
            errs,
            width=width,
            label=pol.upper(),
            color=PALETTE[pol],
            alpha=0.9,
            edgecolor="white",
            linewidth=0.6,
        )
        for b, val in zip(bars, errs):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                val + 0.012,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
                color="#1F2937",
            )

    ax1.axhline(0.5, color="#059669", linestyle="--", linewidth=1.4, label="Award Target (0.50 pp)")
    ax1.axhline(1.0, color="#D97706", linestyle=":", linewidth=1.3, label="Official Excellent (1.00 pp)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_fmt_cap(c) for c in caps])
    ax1.set_xlabel("KV Cache Capacity (tokens)")
    ax1.set_ylabel("Absolute Error vs Upstream SGLang CB Oracle (pp)")
    ax1.set_ylim(0, 1.15)
    ax1.set_title(
        f"Heldout-20 Alignment (9,423 reqs / 2.03B tok)\n"
        f"Tier 1 Exact MAE = {summary['tier1_three_phase']['mae_pp']:.4f} pp | "
        f"Tier 2 (50ms Tick) MAE = {summary['tier2_continuous_batching']['mae_pp']:.4f} pp"
    )
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5)

    # Right panel: Ablation error progression (log-annotated horizontal bars)
    stages = [
        "Baseline v0\n(atomic, no chunk/decode)",
        "Baseline v0\n(vs 3-phase oracle)",
        "sglang-kvsim v0.2\n(vs Tier 2 50ms CB)",
        "sglang-kvsim v0.2\n(vs Tier 1 Exact Radix)",
    ]
    maes = [
        summary["baseline_v0_vs_tier2"]["mae_pp"],
        summary["baseline_v0_vs_tier1"]["mae_pp"],
        summary["tier2_continuous_batching"]["mae_pp"],
        summary["tier1_three_phase"]["mae_pp"],
    ]
    colors = ["#EF4444", "#F59E0B", "#0D9488", "#059669"]
    y_pos = np.arange(len(stages))
    hbars = ax2.barh(y_pos, maes, color=colors, height=0.55, alpha=0.92, edgecolor="white")
    ax2.axvline(2.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Pass Gate (2.0 pp)")
    ax2.axvline(1.0, color="#D97706", linestyle=":", linewidth=1.2, label="Excellent (1.0 pp)")
    ax2.axvline(0.5, color="#059669", linestyle="-.", linewidth=1.2, label="Award Target (0.5 pp)")

    for bar, val in zip(hbars, maes):
        ax2.text(
            val + 0.22,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} pp",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=9.2,
            color="#111827",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.6},
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(stages, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(maes) * 1.24)
    ax2.set_xlabel("Mean Absolute Error across 4 Policies × 5 Capacities (pp)")
    ax2.set_title("Fidelity Ablation: 168× Error Reduction\n(8.753 pp → 0.052 pp)")
    ax2.legend(loc="lower right", fontsize=8.3)

    out = FIG_DIR / "oracle_alignment_grid.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_weka_393_full() -> Path:
    """Figure 2: Full 393-session (98,827 reqs / 21.635B tok) policy comparison & token savings."""
    data = json.loads((LEDGER_DIR / "weka_393_full_benchmark.json").read_text(encoding="utf-8"))
    cells = data["cells"]
    caps = data["capacities_tokens"]
    policies = data["policies"]
    per_pol = data["per_policy_summary"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.2, 5.4), gridspec_kw={"width_ratios": [1.12, 1.08]}, constrained_layout=True
    )

    # Left panel: Hit rate vs capacity curve for all 6 policies
    x = np.arange(len(caps))
    markers = {"lru": "o", "slru": "s", "tlru": "^", "priority": "D", "agentic_branch": "P", "agentic_lease": "*"}
    lstyles = {"lru": "-", "slru": "--", "tlru": ":", "priority": "-.", "agentic_branch": "-", "agentic_lease": "-"}
    for pol in policies:
        hrs = [
            next(
                c["prefix_cache_hit_rate"] * 100.0
                for c in cells
                if c["policy"] == pol and c["capacity_tokens"] == cap
            )
            for cap in caps
        ]
        lw = 2.4 if pol.startswith("agentic_") else 1.8
        ms = 8.5 if pol == "agentic_lease" else 6.0
        ax1.plot(
            x,
            hrs,
            label=LABELS[pol],
            color=PALETTE[pol],
            marker=markers[pol],
            linestyle=lstyles[pol],
            linewidth=lw,
            markersize=ms,
            alpha=0.95,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([_fmt_cap(c) for c in caps])
    ax1.set_xlabel("KV Cache Capacity (tokens)")
    ax1.set_ylabel("Prefix Cache Hit Rate (%)")
    ax1.set_title("Full Weka AgentX Corpus (393 Sessions / 98,827 Reqs / 21.64B Tok)\nHit Rate Across KV Capacities (stride = 10s)")
    ax1.legend(loc="upper left", fontsize=8.3)

    # Right panel: 4-capacity aggregate recomputed prefill tokens saved vs LRU (Billions)
    comp_pols = ["tlru", "priority", "slru", "lru", "agentic_branch", "agentic_lease"]
    saved_b = [
        per_pol[p]["total_recompute_saved_vs_best_native_billions_across_4_caps"]
        for p in comp_pols
    ]
    bar_colors = [PALETTE[p] for p in comp_pols]
    y_pos = np.arange(len(comp_pols))
    bars = ax2.barh(y_pos, saved_b, color=bar_colors, height=0.58, alpha=0.92, edgecolor="white")
    ax2.axvline(0.0, color="#111827", linewidth=1.1)

    for bar, val, p in zip(bars, saved_b, comp_pols):
        if p == "lru":
            txt = "0.000B (best native baseline)"
            ha, offset = "left", 0.04
        elif val > 0:
            txt = f"+{val * 1000:.1f}M vs LRU (+{val - saved_b[0]:.2f}B vs TLRU)"
            ha, offset = "left", 0.04
        else:
            txt = f"{val:+.3f}B wasted"
            ha, offset = "right", -0.04
        ax2.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha=ha,
            fontsize=8.3,
            fontweight="bold" if p.startswith("agentic_") else "normal",
            color="#111827",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([p.upper() if not p.startswith("agentic_") else ("AB-LRU" if p == "agentic_branch" else "AL-KV") for p in comp_pols])
    ax2.set_xlim(-2.65, 1.85)
    ax2.set_xlabel("Aggregate Recompute Tokens Saved vs Best Native Policy (Billions, 86.54B Eval)")
    ax2.set_title("Native Stale-Pinning Loss vs Agentic-Aware Gain\n(4/4 Capacity Wins; +0.94B–1.74B Saved vs SLRU/Prio/TLRU)", fontsize=11)

    out = FIG_DIR / "weka_393_policy_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_scenario_slices() -> Path:
    """Figure 3: Scenario-sliced comparison (single_long_context, multi_subagent_fork, long_tool_gap)."""
    data = json.loads((LEDGER_DIR / "weka_scenario_slices_benchmark.json").read_text(encoding="utf-8"))
    slice_meta = [
        ("single_long_context", "Single-Session Long Context\n(25 sess, 0 subagents, 2.32B tok)"),
        ("multi_subagent_fork", "Multi-Subagent Fork\n(25 sess, 972 sub-groups, 7.01B tok)"),
        ("long_tool_gap", "Long Tool-Call Wait Gap\n(25 sess, max gap ≥300s, 0.70B tok)"),
    ]
    pols_order = ["tlru", "priority", "slru", "lru", "agentic_branch", "agentic_lease", "belady_oracle_noncausal"]
    short_names = ["TLRU", "Prio", "SLRU", "LRU", "AB-LRU", "AL-KV", "Belady*"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), sharey=False)
    cap_target = 2_097_152  # 2M working-set regime where eviction policy divergence is sharpest

    for ax, (sname, title) in zip(axes, slice_meta):
        cells = data["slices"][sname]["cells"]
        vals = [
            next(
                c["prefix_cache_hit_rate"] * 100.0
                for c in cells
                if c["policy"] == pol and c["capacity_tokens"] == cap_target
            )
            for pol in pols_order
        ]
        x = np.arange(len(pols_order))
        colors = [PALETTE[p] for p in pols_order]
        bars = ax.bar(x, vals, color=colors, width=0.64, alpha=0.92, edgecolor="white")
        # Hatch Belady non-causal upper bound clearly
        bars[-1].set_hatch("//")
        bars[-1].set_alpha(0.75)

        ymin = max(0.0, min(vals) - 2.0)
        ymax = min(100.0, max(vals) + 1.5)
        ax.set_ylim(ymin, ymax)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (ymax - ymin) * 0.02,
                f"{v:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=0,
                color="#111827",
                fontweight="bold" if b in (bars[4], bars[5]) else "normal",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.4, rotation=20, ha="right")
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel("Prefix Cache Hit Rate @ 2M Tokens (%)" if ax is axes[0] else "")

    fig.suptitle(
        "Scenario-Sliced Evaluation on Real Weka AgentX Traces (Cap = 2M Tokens, *Belady = Non-Causal Roofline)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = FIG_DIR / "scenario_slice_breakdown.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    p1 = plot_oracle_alignment()
    p2 = plot_weka_393_full()
    p3 = plot_scenario_slices()
    for p in (p1, p2, p3):
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
