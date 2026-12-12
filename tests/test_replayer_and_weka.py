"""Integration tests for Weka trace adapter, agentic-trace export, sweep & replayer."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from sglang_kvsim.evaluator import PolicyGridEvaluator
from sglang_kvsim.radix_sim import SimConfig, simulate_dataset
from sglang_kvsim.replayer import ClosedLoopReplayer, create_mock_sglang_app
from sglang_kvsim.schema import TraceDataset
from sglang_kvsim.weka_adapter import load_weka_traces

WEKA_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "weka_sample_5.jsonl"


def test_weka_load_and_agentic_trace_roundtrip(tmp_path: Path):
    assert WEKA_SAMPLE.exists(), f"Missing sample trace at {WEKA_SAMPLE}"
    ds = load_weka_traces(WEKA_SAMPLE, max_traces=3)
    summary = ds.summary()
    assert summary["num_sessions"] == 3
    assert summary["num_requests"] > 150
    assert summary["subagent_requests"] > 0

    out_json = tmp_path / "agentic_trace_v2.json"
    ds.save_agentic_trace(out_json)
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    # Upstream SGLang AgenticTraceDataset structural contract:
    assert "conversations" in raw and len(raw["conversations"]) >= 3
    first_turn = raw["conversations"][0][0]
    assert isinstance(first_turn["messages"], list) and "role" in first_turn["messages"][0]
    assert "prompt_tokens" in first_turn
    assert "session_id" in first_turn and "tool_call_delay_s" in first_turn

    ds2 = TraceDataset.from_agentic_trace(out_json)
    assert ds2.summary()["num_requests"] == summary["num_requests"]


def test_four_policy_grid_sweep_on_real_weka_traces():
    ds = load_weka_traces(WEKA_SAMPLE, max_traces=5, session_start_stride_s=30.0)
    evaluator = PolicyGridEvaluator(
        capacities_tokens=(65_536, 131_072, 262_144, 524_288),
        page_size=64,
    )
    report = evaluator.evaluate(ds)
    assert len(report.cells) == 16  # 4 policies x 4 capacities
    for cell in report.cells:
        assert 0.0 < cell.sim_hit_rate < 1.0
    # Monotonicity check for LRU as capacity increases from 64K to 512K
    lru_rates = [c.sim_hit_rate for c in report.cells if c.policy == "lru"]
    assert lru_rates[-1] >= lru_rates[0]


def test_closed_loop_replayer_matches_simulator_on_mock_sglang():
    ds = load_weka_traces(WEKA_SAMPLE, max_traces=1)
    # Keep single trajectory fast for unit test
    ds.sessions[0].turns = [t for t in ds.sessions[0].sorted_turns() if t.subagent_id is None][:12]
    for idx, t in enumerate(ds.sessions[0].turns):
        t.arrival_offset_s = float(idx * 2)
        t.api_time_s = 0.5
        t.tool_call_delay_s = 1.5 if idx > 0 else 0.0

    cfg = SimConfig(capacity_tokens=131_072, eviction_policy="lru", page_size=64)
    sim_res = simulate_dataset(ds, cfg)

    app = create_mock_sglang_app(cfg, unit_tokens=64)
    transport = httpx.ASGITransport(app=app)
    replayer = ClosedLoopReplayer("http://mock-sglang", replay_mode="recorded", time_scale=0.0)
    replay_summary = asyncio.run(replayer.replay_async(ds, transport=transport))

    assert replay_summary.successful_requests == sim_res.num_requests
    assert replay_summary.total_prompt_tokens == sim_res.total_input_tokens
    assert replay_summary.cache_hit_rate == pytest.approx(sim_res.prefix_cache_hit_rate, abs=1e-9)
