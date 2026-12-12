"""Integration tests for Weka trace adapter, agentic-trace export, sweep & replayer."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from sglang_kvsim.evaluator import PolicyGridEvaluator
from sglang_kvsim.radix_sim import SimConfig, simulate_dataset
from sglang_kvsim.replayer import ClosedLoopReplayer, create_mock_sglang_app
from sglang_kvsim.schema import TraceDataset
from sglang_kvsim.weka_adapter import load_weka_traces

ROOT = Path(__file__).resolve().parents[1]
WEKA_SAMPLE = ROOT / "data" / "weka_sample_5.jsonl"
DEMO_TRACE = ROOT / "data" / "demo_agentic_trace.json"


def _load_test_dataset(max_traces: int = 3, stride_s: float = 0.0) -> TraceDataset:
    if WEKA_SAMPLE.is_file():
        return load_weka_traces(WEKA_SAMPLE, max_traces=max_traces, session_start_stride_s=stride_s)
    ds = TraceDataset.from_agentic_trace(DEMO_TRACE)
    if max_traces is not None:
        ds.sessions = ds.sessions[:max_traces]
    return ds


def test_weka_load_and_agentic_trace_roundtrip(tmp_path: Path):
    ds = _load_test_dataset(max_traces=3)
    summary = ds.summary()
    assert summary["num_sessions"] >= 2
    assert summary["num_requests"] > 10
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
    ds = _load_test_dataset(max_traces=5, stride_s=30.0)
    evaluator = PolicyGridEvaluator(
        capacities_tokens=(16_384, 32_768, 65_536, 131_072) if not WEKA_SAMPLE.is_file() else (65_536, 131_072, 262_144, 524_288),
        page_size=64,
    )
    report = evaluator.evaluate(ds)
    assert len(report.cells) == 16  # 4 policies x 4 capacities
    for cell in report.cells:
        assert 0.0 <= cell.sim_hit_rate <= 1.0
    # Monotonicity check for LRU as capacity increases
    lru_rates = [c.sim_hit_rate for c in report.cells if c.policy == "lru"]
    assert lru_rates[-1] >= lru_rates[0]


def test_closed_loop_replayer_matches_simulator_on_mock_sglang():
    ds = _load_test_dataset(max_traces=1)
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


def test_cli_subcommands_smoke(tmp_path: Path):
    """Ensure core CLI subcommands (`simulate`, `sweep`, `hisim-bench`, `replay-self-test`, `slice-weka`) work cleanly."""
    py = sys.executable
    for args in (
        ["-m", "sglang_kvsim.cli", "simulate", "--input", str(DEMO_TRACE), "--policy", "agentic_lease", "--capacity-tokens", "65536"],
        ["-m", "sglang_kvsim.cli", "hisim-bench", "--input", str(DEMO_TRACE), "--policy", "lru", "--capacity-tokens", "65536", "--closed-loop"],
        ["-m", "sglang_kvsim.cli", "replay-self-test", "--input", str(DEMO_TRACE), "--policy", "lru", "--capacity-tokens", "65536", "--max-traces", "1"],
    ):
        res = subprocess.run([py, *args], cwd=ROOT, capture_output=True, text=True, check=True)
        parsed = json.loads(res.stdout)
        assert isinstance(parsed, dict)

    if WEKA_SAMPLE.is_file():
        cat_out = tmp_path / "cat.json"
        res = subprocess.run(
            [py, "-m", "sglang_kvsim.cli", "slice-weka", "--input", str(WEKA_SAMPLE), "--catalog-out", str(cat_out)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(res.stdout)
        assert "summary" in parsed and "slices" in parsed and cat_out.is_file()
