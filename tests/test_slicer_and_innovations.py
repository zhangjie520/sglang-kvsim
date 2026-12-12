"""Regression and validation suite for Weka slicer, demo fixture, and Agentic KV policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pytest

from sglang_kvsim.agentic_policies import (
    compute_belady_roofline,
    register_agentic_policies,
)
from sglang_kvsim.radix_sim import (
    CUSTOM_POLICY_REGISTRY,
    SimConfig,
    simulate_dataset,
)
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn
from sglang_kvsim.slicer import generate_demo_fixture, select_scenario_slices

ROOT = Path(__file__).resolve().parents[1]
DEMO_TRACE = ROOT / "data" / "demo_agentic_trace.json"
HELDOUT_SPEC = ROOT / "specs" / "heldout_calibration_20.json"
CATALOG_JSON = ROOT / "ledger" / "weka_393_catalog.json"
ORACLE_ALIGNMENT_JSON = ROOT / "ledger" / "heldout_20_oracle_alignment.json"
SLICES_BENCH_JSON = ROOT / "ledger" / "weka_scenario_slices_benchmark.json"
FULL_393_BENCH_JSON = ROOT / "ledger" / "weka_393_full_benchmark.json"

ALL_SIX_POLICIES = ("lru", "slru", "tlru", "priority", "agentic_branch", "agentic_lease")


def _build_subagent_fork_stress_dataset() -> TraceDataset:
    """Deterministic multi-session subagent-fork contention workload.

    Main session M builds a 32K-token spine and pauses 130s while waiting on a
    build/test tool. Meanwhile, two exploratory subagent waves run rapidly and
    terminate (sitting idle for ~90-110s as finished scratchpad corpses), followed
    by a fresh burst session B that triggers eviction at t=140s before M returns
    at t=145s. LRU/SLRU/TLRU evict M's 32K spine (idle=120s) to keep the finished
    subagent corpses (idle=90s), whereas `agentic_branch` & `agentic_lease` reap
    the finished subagent corpses via Weibull completion mortality and save M!
    """
    bs = 64
    tid = 0
    turns_m: List[TraceTurn] = []
    # Main session M: 512 blocks = 32,768 tokens (turns at t=0, 10, 20 -> ewma ~ 9.5s)
    m_prefix = [100_000 + i for i in range(512)]
    for idx, t_arr in enumerate((0.0, 10.0, 20.0)):
        cur = m_prefix + [110_000 + idx * 8 + j for j in range(8)]
        turns_m.append(
            TraceTurn(
                turn_id=tid,
                session_id="main_spine",
                arrival_offset_s=t_arr,
                tool_call_delay_s=0.0 if idx == 0 else 9.0,
                api_time_s=1.0,
                ttft_s=0.2,
                input_tokens=len(cur) * bs,
                output_tokens=64,
                block_size=bs,
                hash_ids=cur,
                priority=1,
            )
        )
        tid += 1

    # Finished exploratory subagents (4 groups x 16K tokens = 64K total) running t=30..50 then DEAD!
    for sub_i in range(4):
        sub_id = f"main_spine_sub_{sub_i}"
        sub_base = 200_000 + sub_i * 1_000
        # Share first 64 blocks (4K) of main trunk, diverge into 256 blocks (16K) scratchpad
        sub_hashes = m_prefix[:64] + [sub_base + k for k in range(256)]
        for st in range(3):
            t_s = 30.0 + sub_i * 4.0 + st * 2.0
            cur = sub_hashes + [sub_base + 500 + st * 4 + k for k in range(4)]
            turns_m.append(
                TraceTurn(
                    turn_id=tid,
                    session_id="main_spine",
                    parent_session_id="main_spine",
                    subagent_id=sub_id,
                    arrival_offset_s=t_s,
                    tool_call_delay_s=0.0 if st == 0 else 1.5,
                    api_time_s=0.5,
                    ttft_s=0.1,
                    input_tokens=len(cur) * bs,
                    output_tokens=64,
                    block_size=bs,
                    hash_ids=cur,
                    priority=0,
                )
            )
            tid += 1

    # Main returns after tool wait at t=145s, 155s, 165s reusing its 32K spine!
    for idx, t_arr in enumerate((145.0, 155.0, 165.0), start=3):
        cur = m_prefix + [110_000 + idx * 8 + j for j in range(8)]
        turns_m.append(
            TraceTurn(
                turn_id=tid,
                session_id="main_spine",
                arrival_offset_s=t_arr,
                tool_call_delay_s=124.0 if idx == 3 else 9.0,
                api_time_s=1.0,
                ttft_s=0.2,
                input_tokens=len(cur) * bs,
                output_tokens=64,
                block_size=bs,
                hash_ids=cur,
                priority=1,
            )
        )
        tid += 1

    # Fresh burst session B arrives at t=135s requiring 48K tokens -> forces eviction of ~32K from 100K cache!
    turns_b: List[TraceTurn] = []
    b_hashes = [300_000 + k for k in range(768)]  # 49,152 tokens
    turns_b.append(
        TraceTurn(
            turn_id=tid,
            session_id="burst_client",
            arrival_offset_s=135.0,
            tool_call_delay_s=0.0,
            api_time_s=1.0,
            ttft_s=0.2,
            input_tokens=len(b_hashes) * bs,
            output_tokens=64,
            block_size=bs,
            hash_ids=b_hashes,
            priority=1,
        )
    )

    return TraceDataset(
        sessions=[
            TraceSession(session_id="main_spine", turns=turns_m, block_size=bs),
            TraceSession(session_id="burst_client", turns=turns_b, block_size=bs),
        ]
    )


def _build_tool_gap_lease_stress_dataset() -> TraceDataset:
    """Deterministic tool-wait lease & one-shot scan contention workload.

    Session FAST has tight EWMA (~6s) and a 32K spine, pausing for a 22s tool call
    (inside its adaptive lease window!). Session SLOW/ONESHOT arrives slightly later
    at t=25s as a cold Turn-1 query (32K tokens, ewma=0, never loops), followed by
    a burst session at t=40s triggering eviction before FAST returns at t=42s!
    LRU/SLRU/TLRU/Priority all evict FAST (older by 5s) and keep dead ONESHOT;
    `agentic_lease` shields FAST via its causal inverse-EWMA adaptive lease!
    """
    bs = 64
    tid = 0

    # FAST active main session: 32K spine, turns at t=0, 7, 14, 21 -> ewma ~ 6s!
    fast_prefix = [500_000 + i for i in range(512)]
    turns_fast: List[TraceTurn] = []
    for idx, t_arr in enumerate((0.0, 7.0, 14.0, 21.0)):
        cur = fast_prefix + [510_000 + idx * 4 + j for j in range(4)]
        turns_fast.append(
            TraceTurn(
                turn_id=tid,
                session_id="fast_active",
                arrival_offset_s=t_arr,
                tool_call_delay_s=0.0 if idx == 0 else 6.0,
                api_time_s=1.0,
                ttft_s=0.2,
                input_tokens=len(cur) * bs,
                output_tokens=64,
                block_size=bs,
                hash_ids=cur,
                priority=1,
            )
        )
        tid += 1

    # FAST returns after a 20s tool call (inside lease) at t=42s, 49s, 56s
    for idx, t_arr in enumerate((42.0, 49.0, 56.0), start=4):
        cur = fast_prefix + [510_000 + idx * 4 + j for j in range(4)]
        turns_fast.append(
            TraceTurn(
                turn_id=tid,
                session_id="fast_active",
                arrival_offset_s=t_arr,
                tool_call_delay_s=20.0 if idx == 4 else 6.0,
                api_time_s=1.0,
                ttft_s=0.2,
                input_tokens=len(cur) * bs,
                output_tokens=64,
                block_size=bs,
                hash_ids=cur,
                priority=1,
            )
        )
        tid += 1

    # SLOW session with huge observed EWMA (200s pause between turns 0 and 1 at t=-180 and t=23)
    # Wait: keep arrival >= 0 by shifting all arrivals +200s!
    for t in turns_fast:
        t.arrival_offset_s += 200.0

    slow_prefix = [600_000 + i for i in range(512)]
    turns_slow = [
        TraceTurn(
            turn_id=tid,
            session_id="slow_idle",
            arrival_offset_s=0.0,
            tool_call_delay_s=0.0,
            api_time_s=1.0,
            ttft_s=0.2,
            input_tokens=512 * bs,
            output_tokens=64,
            block_size=bs,
            hash_ids=list(slow_prefix),
            priority=1,
        ),
        TraceTurn(
            turn_id=tid + 1,
            session_id="slow_idle",
            arrival_offset_s=224.0,  # 223s gap -> huge EWMA! Slightly newer than FAST(221s)!
            tool_call_delay_s=223.0,
            api_time_s=1.0,
            ttft_s=0.2,
            input_tokens=516 * bs,
            output_tokens=64,
            block_size=bs,
            hash_ids=slow_prefix + [610_000, 610_001, 610_002, 610_003],
            priority=1,
        ),
    ]
    tid += 2

    # Burst arrival at t=240s forces eviction of 32K from 70K cache (must pick FAST vs SLOW!)
    burst_hashes = [700_000 + i for i in range(512)]
    turns_burst = [
        TraceTurn(
            turn_id=tid,
            session_id="burst_evictor",
            arrival_offset_s=240.0,
            tool_call_delay_s=0.0,
            api_time_s=1.0,
            ttft_s=0.2,
            input_tokens=512 * bs,
            output_tokens=64,
            block_size=bs,
            hash_ids=burst_hashes,
            priority=1,
        )
    ]

    return TraceDataset(
        sessions=[
            TraceSession(session_id="fast_active", turns=turns_fast, block_size=bs),
            TraceSession(session_id="slow_idle", turns=turns_slow, block_size=bs),
            TraceSession(session_id="burst_evictor", turns=turns_burst, block_size=bs),
        ]
    )


def test_agentic_policies_registered_and_strictly_causal() -> None:
    """Verify registration and mathematical 100% online causality (zero future lookahead)."""
    register_agentic_policies()
    assert "agentic_branch" in CUSTOM_POLICY_REGISTRY
    assert "agentic_lease" in CUSTOM_POLICY_REGISTRY

    base_ds = _build_subagent_fork_stress_dataset()
    # Build an extended dataset by appending future requests after t=170s
    extra_turn = TraceTurn(
        turn_id=9_999,
        session_id="future_session",
        arrival_offset_s=250.0,
        tool_call_delay_s=0.0,
        api_time_s=1.0,
        ttft_s=0.2,
        input_tokens=32_768,
        output_tokens=64,
        block_size=64,
        hash_ids=[900_000 + i for i in range(512)],
        priority=1,
    )
    ext_ds = TraceDataset(
        sessions=list(base_ds.sessions)
        + [TraceSession(session_id="future_session", turns=[extra_turn], block_size=64)]
    )

    for pol in ("agentic_branch", "agentic_lease"):
        cfg = SimConfig(capacity_tokens=98_304, eviction_policy=pol, page_size=64)
        r_base = simulate_dataset(base_ds, cfg, collect_per_request=True)
        r_ext = simulate_dataset(ext_ds, cfg, collect_per_request=True)
        base_hits = [(r.turn_id, r.matched_tokens) for r in r_base.per_request]
        ext_hits = [
            (r.turn_id, r.matched_tokens)
            for r in r_ext.per_request
            if r.turn_id != 9_999
        ]
        assert ext_hits == base_hits, f"{pol} violated online causality!"


def test_agentic_policies_beat_baselines_on_subagent_fork_stress() -> None:
    """Both `agentic_branch` and `agentic_lease` decisively beat LRU/SLRU/TLRU on subagent fork stress."""
    ds = _build_subagent_fork_stress_dataset()
    cap = 114_688  # ~112K tokens: holds main(32K) + burst(48K) + 1 subagent, NOT all 4 dead subagents!
    rates = {}
    for pol in ALL_SIX_POLICIES:
        cfg = SimConfig(
            capacity_tokens=cap,
            eviction_policy=pol,
            page_size=64,
            tlru_threshold_tokens=65_536,
            tlru_next_prompt_estimate_tokens=4_096,
        )
        rates[pol] = simulate_dataset(ds, cfg, collect_per_request=False).prefix_cache_hit_rate

    for base_pol in ("lru", "slru", "tlru"):
        assert rates["agentic_branch"] >= rates[base_pol] + 0.05, (
            f"Expected agentic_branch ({rates['agentic_branch']:.4f}) >> {base_pol} ({rates[base_pol]:.4f})"
        )
        assert rates["agentic_lease"] >= rates[base_pol] + 0.05, (
            f"Expected agentic_lease ({rates['agentic_lease']:.4f}) >> {base_pol} ({rates[base_pol]:.4f})"
        )

    # Belady Roofline upper bound must be explicitly non-causal and >= all causal policies
    roof = compute_belady_roofline(ds, cap, page_size=64)
    assert roof.causal is False
    assert roof.policy == "belady_oracle_noncausal"
    assert roof.prefix_cache_hit_rate >= rates["lru"]


def test_agentic_lease_beats_all_native_policies_on_tool_gap_stress() -> None:
    """`agentic_lease` shields fast active main spines over slow-EWMA paused sessions."""
    ds = _build_tool_gap_lease_stress_dataset()
    cap = 73_728  # 72K tokens: holds burst(32K) + ONE of (FAST 32K, SLOW 32K)
    rates = {}
    for pol in ("lru", "slru", "tlru", "priority", "agentic_lease"):
        cfg = SimConfig(
            capacity_tokens=cap,
            eviction_policy=pol,
            page_size=64,
            tlru_threshold_tokens=16_384,
            tlru_next_prompt_estimate_tokens=2_048,
        )
        rates[pol] = simulate_dataset(ds, cfg, collect_per_request=False).prefix_cache_hit_rate

    for base_pol in ("lru", "slru", "tlru", "priority"):
        assert rates["agentic_lease"] >= rates[base_pol] + 0.05, (
            f"Expected agentic_lease ({rates['agentic_lease']:.4f}) >> {base_pol} ({rates[base_pol]:.4f})"
        )


def test_demo_fixture_exists_compact_and_runs_all_6_policies(tmp_path: Path) -> None:
    """Zero-download quickstart fixture `data/demo_agentic_trace.json` is compact and runnable."""
    assert DEMO_TRACE.is_file(), f"Missing {DEMO_TRACE}"
    size_bytes = DEMO_TRACE.stat().st_size
    assert size_bytes < 200_000, f"Demo fixture too large: {size_bytes} bytes"
    raw_txt = DEMO_TRACE.read_text(encoding="utf-8")
    abs_home_marker = "/" + "Users" + "/"
    assert abs_home_marker not in raw_txt

    raw = json.loads(raw_txt)
    assert raw["metadata"]["schema"] == "sglang-agentic-trace-v2"
    assert len(raw["conversations"]) >= 5
    for conv in raw["conversations"]:
        assert [m["role"] for m in conv[0]["messages"]] == ["system", "user"]
        for turn in conv:
            assert turn.get("recorded_assistant_text")

    # Deterministic regeneration check
    regen = generate_demo_fixture(tmp_path / "regen_demo.json")
    assert regen.read_text(encoding="utf-8") == raw_txt

    ds = TraceDataset.from_agentic_trace(DEMO_TRACE)
    summary = ds.summary()
    assert summary["num_sessions"] == 5
    assert summary["subagent_requests"] > 0
    assert summary["num_requests"] >= 40

    for pol in ALL_SIX_POLICIES:
        cfg = SimConfig(
            capacity_tokens=16_384,
            eviction_policy=pol,
            page_size=64,
            tlru_threshold_tokens=4_096,
            tlru_next_prompt_estimate_tokens=512,
        )
        res = simulate_dataset(ds, cfg, collect_per_request=False)
        assert res.num_requests == summary["num_requests"]
        assert 0.0 < res.prefix_cache_hit_rate < 1.0


def test_heldout_20_determinism_and_oracle_alignment_mae_under_0_5pp() -> None:
    """Verify `specs/heldout_calibration_20.json` determinism & `MAE <= 0.5pp` oracle ledger."""
    assert HELDOUT_SPEC.is_file(), f"Missing {HELDOUT_SPEC}"
    assert CATALOG_JSON.is_file(), f"Missing {CATALOG_JSON}"
    assert ORACLE_ALIGNMENT_JSON.is_file(), f"Missing {ORACLE_ALIGNMENT_JSON}"

    spec = json.loads(HELDOUT_SPEC.read_text(encoding="utf-8"))
    assert len(spec["session_ids"]) == 20
    assert len(set(spec["session_ids"])) == 20
    assert spec["session_ids"] == sorted(spec["session_ids"])
    assert len(spec["regimes"]["single_long_context"]) == 7
    assert len(spec["regimes"]["multi_subagent_fork"]) == 7
    assert len(spec["regimes"]["long_tool_gap"]) == 6
    all_regimes = (
        set(spec["regimes"]["single_long_context"])
        | set(spec["regimes"]["multi_subagent_fork"])
        | set(spec["regimes"]["long_tool_gap"])
    )
    assert len(all_regimes) == 20

    # Re-deriving slices from catalog must reproduce exact same 20 session_ids
    catalog = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    assert catalog["summary"]["num_sessions"] == 393
    recomputed = select_scenario_slices(catalog, slice_size=25)
    assert recomputed["heldout_calibration_20"]["session_ids"] == spec["session_ids"]

    # Oracle alignment gate check (Tier 1 & Tier 2 MAE <= 0.5pp!)
    align = json.loads(ORACLE_ALIGNMENT_JSON.read_text(encoding="utf-8"))
    assert align["num_cells"] == 20
    assert align["summary"]["tier1_three_phase"]["mae_pp"] <= 0.5
    assert align["summary"]["tier2_continuous_batching"]["mae_pp"] <= 0.5
    assert align["summary"]["tier1_three_phase"]["passes_award_gate_0_5pp"] is True
    assert align["summary"]["tier2_continuous_batching"]["passes_award_gate_0_5pp"] is True
    assert align["summary"]["baseline_v0_vs_tier2"]["mae_pp"] > 1.0

    # Full 393-session Weka benchmark ledger check
    assert FULL_393_BENCH_JSON.is_file(), f"Missing {FULL_393_BENCH_JSON}"
    full_393 = json.loads(FULL_393_BENCH_JSON.read_text(encoding="utf-8"))
    assert full_393["dataset_summary"]["num_sessions"] == 393
    assert len(full_393["cells"]) == 24
    for pol in ("agentic_branch", "agentic_lease"):
        assert full_393["per_policy_summary"][pol]["mean_delta_vs_best_native_pp"] > 0.0

    # Clean hygiene: zero local home absolute paths in committed specs or ledgers
    abs_home_marker = "/" + "Users" + "/"
    for path in (
        HELDOUT_SPEC,
        CATALOG_JSON,
        ORACLE_ALIGNMENT_JSON,
        SLICES_BENCH_JSON,
        FULL_393_BENCH_JSON,
    ):
        assert path.is_file(), f"Missing expected artifact {path}"
        assert abs_home_marker not in path.read_text(encoding="utf-8"), f"Absolute path leak in {path}"
