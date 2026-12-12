"""Integration tests for HiSim adapter, HiSim hooks, Prometheus scraping & GPU/mock calibration."""

from __future__ import annotations

import array
import asyncio
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest

from sglang_kvsim import hisim_adapter, hisim_hooks
from sglang_kvsim.hisim_adapter import (
    AgenticHisimDataset,
    BenchmarkConfig,
    HisimKVBenchRunner,
    export_hisim_collection_jsonl,
    from_hisim_collection_jsonl,
    register_with_hisim,
)
from sglang_kvsim.radix_sim import (
    CUSTOM_POLICY_REGISTRY,
    SimConfig,
    register_eviction_policy,
    simulate_dataset,
)
from sglang_kvsim.replayer import (
    ClosedLoopReplayer,
    calibrate_against_server,
    create_mock_sglang_app,
    parse_sglang_metrics_text,
    scrape_sglang_metrics,
)
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_vendor_hisim_on_path() -> bool:
    """Make vendored `hisim` importable if present (env override or relative vendor checkout)."""
    if importlib.util.find_spec("hisim") is not None:
        return True
    candidates: List[Path] = []
    env_src = os.environ.get("HISIM_SRC_DIR")
    if env_src:
        candidates.append(Path(env_src))
    candidates.append(REPO_ROOT / "vendor" / "tair-kvcache" / "hisim" / "src")
    candidates.append(Path.cwd() / "vendor" / "tair-kvcache" / "hisim" / "src")
    for cand in candidates:
        if (cand / "hisim" / "__init__.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return True
    return False


def _make_agentic_dataset(page_size: int = 64) -> TraceDataset:
    """Create a rich multi-session + subagent trace using compact `array.array` hash buffers."""
    sys_blocks = [10, 11, 12, 13]
    s0_t0 = TraceTurn(
        turn_id=0,
        session_id="sess_alpha",
        arrival_offset_s=0.0,
        tool_call_delay_s=0.0,
        api_time_s=0.5,
        input_tokens=8 * page_size,
        output_tokens=128,
        block_size=page_size,
        hash_ids=array.array("q", sys_blocks + [100, 101, 102, 103]),  # type: ignore[arg-type]
        priority=2,
    )
    s1_t0 = TraceTurn(
        turn_id=1,
        session_id="sess_beta",
        arrival_offset_s=1.0,
        tool_call_delay_s=0.0,
        api_time_s=0.5,
        input_tokens=8 * page_size,
        output_tokens=64,
        block_size=page_size,
        hash_ids=array.array("q", sys_blocks + [200, 201, 202, 203]),  # type: ignore[arg-type]
        priority=1,
    )
    s0_sub0 = TraceTurn(
        turn_id=2,
        session_id="sess_alpha",
        parent_session_id="sess_alpha",
        subagent_id="sess_alpha_sub1",
        arrival_offset_s=2.0,
        tool_call_delay_s=0.0,
        api_time_s=0.4,
        input_tokens=6 * page_size,
        output_tokens=64,
        block_size=page_size,
        hash_ids=array.array("q", sys_blocks + [300, 301]),  # type: ignore[arg-type]
        priority=0,
    )
    s0_t1 = TraceTurn(
        turn_id=3,
        session_id="sess_alpha",
        arrival_offset_s=3.0,
        tool_call_delay_s=2.5,
        api_time_s=0.6,
        input_tokens=12 * page_size,
        output_tokens=128,
        block_size=page_size,
        hash_ids=array.array("q", sys_blocks + [100, 101, 102, 103, 104, 105, 106, 107]),  # type: ignore[arg-type]
        priority=2,
    )
    s1_t1 = TraceTurn(
        turn_id=4,
        session_id="sess_beta",
        arrival_offset_s=4.5,
        tool_call_delay_s=3.0,
        api_time_s=0.5,
        input_tokens=12 * page_size,
        output_tokens=64,
        block_size=page_size,
        hash_ids=array.array("q", sys_blocks + [200, 201, 202, 203, 204, 205, 206, 207]),  # type: ignore[arg-type]
        priority=1,
    )
    s0_t2 = TraceTurn(
        turn_id=5,
        session_id="sess_alpha",
        arrival_offset_s=6.0,
        tool_call_delay_s=2.4,
        api_time_s=0.5,
        input_tokens=16 * page_size,
        output_tokens=128,
        block_size=page_size,
        hash_ids=array.array(
            "q",
            sys_blocks + [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111],
        ),  # type: ignore[arg-type]
        priority=2,
    )
    return TraceDataset(
        sessions=[
            TraceSession(session_id="sess_alpha", turns=[s0_t0, s0_sub0, s0_t1, s0_t2], block_size=page_size),
            TraceSession(session_id="sess_beta", turns=[s1_t0, s1_t1], block_size=page_size),
        ]
    )


def test_agentic_hisim_dataset_indexing_slicing_and_deterministic_tokens() -> None:
    ds = _make_agentic_dataset(page_size=64)
    hisim_ds = AgenticHisimDataset(ds)
    hisim_ds_repeat = AgenticHisimDataset(ds)

    assert hisim_ds.name == "agentic_trace"
    assert len(hisim_ds) == 6

    # Positive & negative indexing + out-of-range check
    req0 = hisim_ds[0]
    req_last = hisim_ds[-1]
    assert req0.custom_params["turn_id"] == 0
    assert req_last.custom_params["turn_id"] == 5
    with pytest.raises(IndexError):
        _ = hisim_ds[99]

    # Slicing returns list of GenericRequest
    sliced = hisim_ds[1:4]
    assert isinstance(sliced, list) and len(sliced) == 3
    assert [r.custom_params["turn_id"] for r in sliced] == [1, 2, 3]
    assert [r.custom_params["turn_id"] for r in hisim_ds[::2]] == [0, 2, 4]

    # Deterministic page-aligned token synthesis preserves shared prefix & diverges cleanly
    assert req0.token_ids is not None
    assert req0.token_ids == hisim_ds_repeat[0].token_ids
    assert len(req0.token_ids) == req0.input_length == 8 * 64
    req1 = hisim_ds[1]
    assert req1.token_ids is not None
    # First 4 blocks (256 tokens) are shared system prompt; block 5 diverges
    assert req0.token_ids[: 4 * 64] == req1.token_ids[: 4 * 64]
    assert req0.token_ids[4 * 64 : 5 * 64] != req1.token_ids[4 * 64 : 5 * 64]

    # Required custom_params keys
    required_keys = {
        "created_time",
        "session_id",
        "subagent_id",
        "trajectory_id",
        "turn_id",
        "tool_call_delay_s",
        "api_time_s",
        "priority",
        "block_size",
        "hash_ids",
    }
    for req in hisim_ds:
        assert required_keys.issubset(req.custom_params.keys())
        assert isinstance(req.custom_params["hash_ids"], list)
    assert hisim_ds[2].custom_params["subagent_id"] == "sess_alpha_sub1"
    assert hisim_ds[2].custom_params["trajectory_id"] == "sess_alpha_sub1"


def test_hisim_collection_jsonl_roundtrip(tmp_path: Path) -> None:
    ds = _make_agentic_dataset(page_size=64)
    hisim_ds = AgenticHisimDataset(ds)
    jsonl_path = tmp_path / "agentic_hisim_collection.jsonl"

    out = export_hisim_collection_jsonl(hisim_ds, jsonl_path)
    assert out.is_file()

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == len(hisim_ds)
    # Exact upstream `hisim/dataset/hisim_collection.py` fields present
    for row in lines:
        assert isinstance(row["input_ids"], list) and len(row["input_ids"]) > 0
        assert isinstance(row["output_length"], int)
        assert isinstance(row["created_time"], (int, float))

    reloaded = from_hisim_collection_jsonl(jsonl_path)
    assert len(reloaded) == len(hisim_ds)
    for orig, back in zip(hisim_ds, reloaded):
        assert back.token_ids == orig.token_ids
        assert back.input_length == orig.input_length
        assert back.output_length == orig.output_length
        for k in (
            "created_time",
            "session_id",
            "subagent_id",
            "trajectory_id",
            "turn_id",
            "tool_call_delay_s",
            "api_time_s",
            "priority",
            "block_size",
            "hash_ids",
        ):
            assert back.custom_params[k] == orig.custom_params[k]

    # Also verify compatibility with minimal vanilla HiSim collection JSONL (`timestamp` field)
    vanilla_path = tmp_path / "vanilla.jsonl"
    vanilla_path.write_text(
        json.dumps({"input_ids": [101, 102, 103, 104], "output_length": 16, "timestamp": 10.5}) + "\n"
        + json.dumps({"input_ids": [101, 102, 205, 206], "output_length": 8, "timestamp": 12.0}) + "\n",
        encoding="utf-8",
    )
    vanilla_ds = from_hisim_collection_jsonl(vanilla_path)
    assert len(vanilla_ds) == 2
    assert vanilla_ds[0].custom_params["created_time"] == pytest.approx(0.0)
    assert vanilla_ds[1].custom_params["created_time"] == pytest.approx(1.5)


def test_hisim_runner_direct_subclass_of_vendored_base_benchmark_runner() -> None:
    if not _ensure_vendor_hisim_on_path():
        pytest.skip("vendored hisim checkout not present")

    from hisim.simulation.base.runner import BaseBenchmarkRunner  # type: ignore[import-not-found]

    mod = hisim_adapter
    if not mod.HAS_HISIM_RUNNER:
        mod = importlib.reload(hisim_adapter)

    assert mod.HAS_HISIM_RUNNER is True
    assert issubclass(mod.HisimKVBenchRunner, BaseBenchmarkRunner)
    assert BaseBenchmarkRunner in mod.HisimKVBenchRunner.__mro__

    runner = mod.HisimKVBenchRunner(SimConfig(capacity_tokens=4096, eviction_policy="lru"))
    assert isinstance(runner, BaseBenchmarkRunner)

    reg = mod.register_with_hisim()
    assert reg["runner_registered"] is True


@pytest.mark.parametrize("policy", ["lru", "slru", "tlru", "priority"])
def test_hisim_kv_bench_runner_all_policies_parity_and_outputs(
    policy: str, tmp_path: Path
) -> None:
    ds = _make_agentic_dataset(page_size=64)
    hisim_ds = AgenticHisimDataset(ds)
    cfg = SimConfig(
        capacity_tokens=16 * 64,
        eviction_policy=policy,
        page_size=64,
        tlru_threshold_tokens=8 * 64,
        tlru_next_prompt_estimate_tokens=2 * 64,
    )
    sim_res = simulate_dataset(ds, cfg)

    out_dir = tmp_path / f"hisim_out_{policy}"
    runner = HisimKVBenchRunner(cfg, closed_loop=False, output_dir=out_dir)
    metrics = runner.benchmark(BenchmarkConfig(), hisim_ds)

    # Exact prefix_cache_reused_ratio parity with `simulate_dataset`
    assert metrics["prefix_cache_reused_ratio"] == pytest.approx(
        sim_res.prefix_cache_hit_rate, abs=1e-12
    )

    # Exact HiSim metric keys emitted
    expected_keys = {
        "num_requests",
        "completed",
        "total_input",
        "total_output",
        "duration",
        "prefix_cache_reused_ratio",
        "mean_ttft_ms",
        "mean_tpot_ms",
        "request_throughput",
        "input_throughput",
        "output_throughput",
    }
    assert expected_keys.issubset(metrics.keys())
    assert metrics["num_requests"] == 6
    assert metrics["completed"] == 6
    assert metrics["total_input"] == sim_res.total_input_tokens
    assert metrics["duration"] > 0.0
    assert metrics["request_throughput"] > 0.0

    # RequestStats-compatible dicts
    req_stats = runner.get_request_stats()
    assert len(req_stats) == 6
    req_stat_keys = {
        "rid",
        "last_event_time",
        "input_length",
        "output_length",
        "final_reused_tokens",
        "prefetch_complete_tokens",
        "queue_start",
        "queue_end",
        "created_time",
        "gen_token_latencies",
    }
    for st in req_stats:
        assert set(st.keys()) == req_stat_keys

    # metrics.json & request.jsonl artifacts written cleanly
    metrics_file = out_dir / "metrics.json"
    req_file = out_dir / "request.jsonl"
    assert metrics_file.is_file() and req_file.is_file()
    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8").strip())
    assert saved_metrics["prefix_cache_reused_ratio"] == pytest.approx(
        metrics["prefix_cache_reused_ratio"], abs=1e-12
    )
    saved_reqs = [json.loads(ln) for ln in req_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(saved_reqs) == 6


def test_hisim_kv_bench_runner_custom_policy_flush_cache_and_shutdown() -> None:
    policy_name = "test_hisim_reverse_prio"
    try:
        register_eviction_policy(
            policy_name, lambda node, _cfg, _now: (-node.priority, node.last_access_time)
        )
        ds = _make_agentic_dataset(page_size=64)
        hisim_ds = AgenticHisimDataset(ds)
        cfg = SimConfig(capacity_tokens=32 * 64, eviction_policy=policy_name, page_size=64)

        sim_res = simulate_dataset(ds, cfg)
        runner = HisimKVBenchRunner(cfg)

        m_cold_1 = runner.benchmark(BenchmarkConfig(), hisim_ds)
        assert m_cold_1["prefix_cache_reused_ratio"] == pytest.approx(
            sim_res.prefix_cache_hit_rate, abs=1e-12
        )

        # Second run WITHOUT flush_cache() reuses warm cache from first run -> strictly higher hit rate!
        m_warm = runner.benchmark(BenchmarkConfig(), hisim_ds)
        assert m_warm["prefix_cache_reused_ratio"] > m_cold_1["prefix_cache_reused_ratio"]

        # flush_cache() resets to cold state -> exact match to Run 1
        runner.flush_cache()
        m_cold_2 = runner.benchmark(BenchmarkConfig(), hisim_ds)
        assert m_cold_2["prefix_cache_reused_ratio"] == pytest.approx(
            m_cold_1["prefix_cache_reused_ratio"], abs=1e-12
        )

        runner.shutdown()
        with pytest.raises(RuntimeError):
            runner.benchmark(BenchmarkConfig(), hisim_ds)
    finally:
        CUSTOM_POLICY_REGISTRY.pop(policy_name, None)


def test_hisim_kv_bench_runner_open_loop_vs_closed_loop_timing_divergence() -> None:
    ds = _make_agentic_dataset(page_size=64)
    hisim_ds = AgenticHisimDataset(ds)
    cfg = SimConfig(capacity_tokens=32 * 64, eviction_policy="lru", page_size=64)

    # Pluggable latency function: slow prefill on uncached tokens, fast on cached tokens
    def latency_fn(turn: TraceTurn, matched_tokens: int) -> tuple[float, float]:
        uncached = max(0, turn.input_tokens - matched_tokens)
        ttft = 0.2 + 0.004 * uncached
        api = ttft + 0.005 * max(1, turn.output_tokens)
        return ttft, api

    runner_open = HisimKVBenchRunner(cfg, closed_loop=False, latency_fn=latency_fn)
    m_open = runner_open.benchmark(BenchmarkConfig(max_concurrency=1), hisim_ds)
    stats_open = {s["rid"]: s for s in runner_open.get_request_stats()}

    runner_closed = HisimKVBenchRunner(cfg, closed_loop=True, latency_fn=latency_fn)
    m_closed = runner_closed.benchmark(BenchmarkConfig(max_concurrency=1), hisim_ds)
    stats_closed = {s["rid"]: s for s in runner_closed.get_request_stats()}

    # In closed-loop, round k+1 of sess_alpha is scheduled strictly at
    # finish_t(round k) + tool_call_delay_s!
    expected_req3_created = stats_closed["req_0"]["last_event_time"] + 2.5
    assert stats_closed["req_3"]["created_time"] == pytest.approx(expected_req3_created, abs=1e-9)
    expected_req5_created = stats_closed["req_3"]["last_event_time"] + 2.4
    assert stats_closed["req_5"]["created_time"] == pytest.approx(expected_req5_created, abs=1e-9)

    # Open-loop fires `req_3` at its original static trace timestamp (3.0s) regardless of slow round 0!
    assert stats_open["req_3"]["created_time"] == pytest.approx(3.0, abs=1e-9)
    assert stats_closed["req_3"]["created_time"] > stats_open["req_3"]["created_time"] + 1.0
    assert m_closed["duration"] > m_open["duration"] + 0.5

    # Also verify open-loop `ignore_request_timestamp=True` with finite `request_rate`
    runner_poisson = HisimKVBenchRunner(cfg, closed_loop=False, seed=7)
    m_poisson = runner_poisson.benchmark(
        BenchmarkConfig(ignore_request_timestamp=True, request_rate=0.5), hisim_ds
    )
    assert m_poisson["completed"] == 6
    assert m_poisson["duration"] != pytest.approx(m_open["duration"], abs=1e-3)


def test_agentic_priority_hook_with_vendored_install_class_hooks() -> None:
    if not _ensure_vendor_hisim_on_path():
        pytest.skip("vendored hisim checkout not present")

    from hisim.hook import (  # type: ignore[import-not-found]
        BaseHook,
        install_class_hooks,
        remove_class_hooks,
    )

    mod = hisim_hooks
    if not mod.HAS_HISIM_HOOK:
        mod = importlib.reload(hisim_hooks)

    assert mod.HAS_HISIM_HOOK is True
    assert issubclass(mod.C_AgenticPriorityHook, BaseHook)
    mod.C_AgenticPriorityHook.reset_counters()

    DummyReqHook = mod.C_AgenticPriorityHook.for_target("DummySGLangReq", __name__)
    DummyCacheHook = mod.C_AgenticPriorityHook.for_target("DummyRadixCache", __name__)

    install_class_hooks([DummyReqHook, DummyCacheHook])
    try:
        class DummySGLangReq:
            def __init__(self, rid: str, sampling_params: Any = None, priority: int = 0) -> None:
                self.rid = rid
                self.sampling_params = sampling_params
                self.priority = priority

        class DummyNode:
            def __init__(self) -> None:
                self.session_id: Optional[str] = None

        class DummyRadixCache:
            def __init__(self) -> None:
                self.insert_log: List[Dict[str, Any]] = []

            def insert(
                self,
                key: List[int],
                value: Any = None,
                priority: Optional[int] = None,
                session_id: str = "",
            ) -> DummyNode:
                node = DummyNode()
                self.insert_log.append(
                    {"key": key, "priority": priority, "session_id": session_id}
                )
                return node

            def cache_finished_req(self, req: Any) -> DummyNode:
                # Calls insert() WITHOUT explicit priority/session_id; hook must forward both!
                return self.insert([1, 2, 3], value=[1, 2, 3])
    finally:
        remove_class_hooks()

    sp = SimpleNamespace(
        custom_params={
            "simulation": {
                "priority": 9,
                "session_id": "sess_hook_42",
                "subagent_id": "sub_hook_a",
                "trajectory_id": "traj_hook_1",
            }
        }
    )
    req = DummySGLangReq(rid="r1", sampling_params=sp)
    assert req.priority == 9
    assert getattr(req, "session_id") == "sess_hook_42"
    assert getattr(req, "subagent_id") == "sub_hook_a"
    assert getattr(req, "trajectory_id") == "traj_hook_1"

    cache = DummyRadixCache()
    node = cache.cache_finished_req(req)
    assert len(cache.insert_log) == 1
    assert cache.insert_log[0]["priority"] == 9
    assert cache.insert_log[0]["session_id"] == "sess_hook_42"
    assert getattr(node, "agentic_session_id") == "sess_hook_42"
    assert getattr(cache, "_agentic_session_priorities")["sess_hook_42"] == 9


def test_scrape_sglang_metrics_prometheus_json_and_replayer_turn0_messages() -> None:
    prom_sample = """
    # HELP sglang:cache_hit_rate The prefix cache hit rate.
    # TYPE sglang:cache_hit_rate gauge
    sglang:cache_hit_rate{model_name="Qwen/Qwen2.5-7B-Instruct",tp_rank="0"} 0.75
    # HELP sglang:cached_tokens_total Total cached prompt tokens.
    # TYPE sglang:cached_tokens_total counter
    sglang:cached_tokens_total{model_name="Qwen/Qwen2.5-7B-Instruct",tp_rank="0"} 1.5e+05 1700000000000
    # HELP sglang:prompt_tokens_total Total prompt tokens.
    # TYPE sglang:prompt_tokens_total counter
    sglang:prompt_tokens_total{model_name="Qwen/Qwen2.5-7B-Instruct",tp_rank="0"} 200000
    """
    parsed = parse_sglang_metrics_text(prom_sample)
    assert parsed["sglang:cache_hit_rate"] == pytest.approx(0.75)
    assert parsed["sglang:cached_tokens_total"] == pytest.approx(150_000.0)
    assert parsed["sglang:prompt_tokens_total"] == pytest.approx(200_000.0)

    json_parsed = parse_sglang_metrics_text(
        json.dumps({"sglang:cached_tokens_total": 800, "sglang:prompt_tokens_total": 1000})
    )
    assert json_parsed["sglang:cache_hit_rate"] == pytest.approx(0.8)

    # Verify mock server serves BOTH Prometheus text and JSON + exact calibration across policies
    ds = _make_agentic_dataset(page_size=64)
    for pol in ("lru", "slru", "tlru", "priority"):
        cfg = SimConfig(
            capacity_tokens=16 * 64,
            eviction_policy=pol,
            page_size=64,
            tlru_threshold_tokens=8 * 64,
            tlru_next_prompt_estimate_tokens=2 * 64,
        )
        app = create_mock_sglang_app(cfg, unit_tokens=64, model_name="test-model")
        transport = httpx.ASGITransport(app=app)

        cal = calibrate_against_server(
            ds,
            "http://mock-sglang",
            pol,
            cfg.capacity_tokens,
            page_size=64,
            tlru_threshold_tokens=cfg.tlru_threshold_tokens,
            tlru_next_prompt_estimate_tokens=cfg.tlru_next_prompt_estimate_tokens,
            respect_trace_order=True,
            transport=transport,
            sim_config=cfg,
        )
        assert cal.abs_err_pp == pytest.approx(0.0, abs=1e-9)
        assert cal.prometheus_cache_hit_rate is not None
        assert cal.prometheus_abs_err_pp == pytest.approx(0.0, abs=1e-9)

        # Explicitly verify both Prometheus text and Accept: application/json scraping
        prom_metrics = scrape_sglang_metrics("http://mock-sglang", transport=transport)
        json_metrics = scrape_sglang_metrics(
            "http://mock-sglang", transport=transport, accept="application/json"
        )
        assert prom_metrics["sglang:cache_hit_rate"] == pytest.approx(cal.server_hit_rate, abs=1e-9)
        assert json_metrics["sglang:cache_hit_rate"] == pytest.approx(cal.server_hit_rate, abs=1e-9)
        assert prom_metrics["sglang:prompt_tokens_total"] == pytest.approx(
            cal.server_total_prompt_tokens
        )

    # Verify ClosedLoopReplayer sends [system, user] on turn 0 when messages_delta is empty
    captured_payloads: List[Dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {
                    "prompt_tokens": body["extra_body"]["prompt_tokens_hint"],
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        )

    replayer = ClosedLoopReplayer("http://inspect", replay_mode="recorded", time_scale=0.0)
    asyncio.run(replayer.replay_async(ds, transport=httpx.MockTransport(handler)))
    assert len(captured_payloads) == 6
    # Turn 0 for each trajectory must start with [system, user]
    turn0_payloads = [p for p in captured_payloads if p["extra_body"]["turn_id"] in (0, 1, 2)]
    assert len(turn0_payloads) == 3
    for p in turn0_payloads:
        assert [m["role"] for m in p["messages"]] == ["system", "user"]
        assert isinstance(p["extra_body"]["hash_ids"], list)


def test_calibrate_sglang_gpu_script_mock_server_e2e(tmp_path: Path) -> None:
    report_path = tmp_path / "mock_gpu_cal_report.json"
    script_path = REPO_ROOT / "scripts" / "calibrate_sglang_gpu.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--mock-server",
            "--output",
            str(report_path),
            "--strict-gate",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.returncode == 0
    assert report_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(report["cells"]) == 16  # 4 policies x 4 capacities
    assert report["mean_abs_err_pp"] == pytest.approx(0.0, abs=1e-12)
    assert report["max_abs_err_pp"] == pytest.approx(0.0, abs=1e-12)
    assert report["passes_official_gate"] is True
    assert report["excellent_official_gate"] is True
    assert report["award_target_gate"] is True

    # Confirm all 4 policies actually produce distinct hit rates at 128K capacity
    cap_128k = {
        c["policy"]: c["sim_hit_rate"]
        for c in report["cells"]
        if c["capacity_tokens"] == 131_072
    }
    assert len(set(round(v, 6) for v in cap_128k.values())) == 4
    # Confirm Prometheus error is also 0.0pp across every cell
    for cell_key, cell_cal in report["metadata"]["per_cell_calibration"].items():
        assert cell_cal["prometheus_cache_hit_rate"] is not None, f"missing prom for {cell_key}"
        assert cell_cal["prometheus_abs_err_pp"] == pytest.approx(0.0, abs=1e-9)
