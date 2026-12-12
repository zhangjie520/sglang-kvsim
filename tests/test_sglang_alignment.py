"""Comprehensive SGLang semantic alignment, boundary, and upstream-oracle regression suite."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from sglang_kvsim.radix_sim import RadixCacheSimulator, SimConfig, simulate_dataset
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn
from sglang_kvsim.upstream_oracle import (
    ContinuousBatchingSGLangOracle,
    UpstreamSGLangRadixOracle,
    _default_sglang_root,
)
from sglang_kvsim.weka_adapter import load_weka_traces

ROOT = Path(__file__).resolve().parents[1]
WEKA_SAMPLE = ROOT / "data" / "weka_sample_5.jsonl"
HAS_VENDOR_SGLANG = _default_sglang_root() is not None


@pytest.mark.parametrize("policy", ["lru", "slru", "tlru", "priority"])
def test_lock_before_evict_never_evicts_own_matched_prefix(policy: str) -> None:
    """Critical SGLang invariant (`prefill_admission.py:1215,1527`):
    even when a request's matched prefix would rank lowest for eviction (e.g. TEL-safe
    under TLRU, probationary under SLRU, or lower priority under Priority), locking it
    before eviction guarantees it is NEVER evicted to make room for its own suffix.
    """
    t0 = TraceTurn(
        turn_id=0,
        session_id="s_high",
        arrival_offset_s=0.0,
        tool_call_delay_s=0.0,
        api_time_s=0.2,
        input_tokens=256,
        output_tokens=0,
        block_size=64,
        hash_ids=[10, 11, 12, 13],
        priority=5,
    )
    # Re-insert s_high to make it protected under SLRU (`hit_count >= 2`)
    t1 = TraceTurn(
        turn_id=1,
        session_id="s_high",
        arrival_offset_s=0.5,
        tool_call_delay_s=0.3,
        api_time_s=0.2,
        input_tokens=256,
        output_tokens=0,
        block_size=64,
        hash_ids=[10, 11, 12, 13],
        priority=5,
    )
    # Low-priority / probationary / TEL-safe prefix for s_low
    t2 = TraceTurn(
        turn_id=2,
        session_id="s_low",
        arrival_offset_s=1.0,
        tool_call_delay_s=0.0,
        api_time_s=0.2,
        input_tokens=256,
        output_tokens=0,
        block_size=64,
        hash_ids=[20, 21, 22, 23],
        priority=0,
    )
    # s_low returns and extends by +256 tokens; capacity=512 forces eviction of s_high, NOT s_low's locked prefix!
    t3 = TraceTurn(
        turn_id=3,
        session_id="s_low",
        arrival_offset_s=1.5,
        tool_call_delay_s=0.3,
        api_time_s=0.2,
        input_tokens=512,
        output_tokens=0,
        block_size=64,
        hash_ids=[20, 21, 22, 23, 24, 25, 26, 27],
        priority=0,
    )
    ds = TraceDataset(sessions=[TraceSession(session_id="mix", turns=[t0, t1, t2, t3])])
    cfg = SimConfig(
        capacity_tokens=512,
        eviction_policy=policy,
        page_size=64,
        tlru_threshold_tokens=512,
        tlru_next_prompt_estimate_tokens=0,
        match_max_minus_one=True,
        account_inflight_decode_kv=False,
    )
    res = simulate_dataset(ds, cfg)
    rec_t3 = [r for r in res.per_request if r.turn_id == 3][0]
    # All 4 prefix blocks (256 tokens) of s_low matched and stayed locked through eviction!
    assert rec_t3.matched_tokens == 256
    assert res.capacity_overflow_events == 0


@pytest.mark.parametrize("page_size", [1, 16, 64, 128])
def test_input_len_minus_one_and_page_size_alignment(page_size: int) -> None:
    """Upstream `managers/req.py:1235` caps prefix lookup at `input_len - 1` before page_aligned."""
    # Exact multiple of page_size: 2 * page_size tokens
    n_tok = 2 * page_size
    tokens = list(range(1, n_tok + 1))
    t0 = TraceTurn(
        turn_id=0,
        session_id="s1",
        arrival_offset_s=0.0,
        tool_call_delay_s=0.0,
        api_time_s=0.1,
        input_tokens=n_tok,
        output_tokens=0,
        block_size=1,
        token_ids=tokens,
    )
    # Identical repeated prompt of exact page multiple -> can match at most (n_tok - 1) // page_size * page_size
    t1 = TraceTurn(
        turn_id=1,
        session_id="s1",
        arrival_offset_s=0.5,
        tool_call_delay_s=0.4,
        api_time_s=0.1,
        input_tokens=n_tok,
        output_tokens=0,
        block_size=1,
        token_ids=list(tokens),
    )
    # Extended prompt by +1 token -> (n_tok + 1 - 1) // page_size * page_size == n_tok (full 2 pages!)
    t2 = TraceTurn(
        turn_id=2,
        session_id="s1",
        arrival_offset_s=1.0,
        tool_call_delay_s=0.4,
        api_time_s=0.1,
        input_tokens=n_tok + 1,
        output_tokens=0,
        block_size=1,
        token_ids=list(tokens) + [999999],
    )
    ds = TraceDataset(sessions=[TraceSession(session_id="s1", turns=[t0, t1, t2], block_size=1)])
    cfg = SimConfig(
        capacity_tokens=max(4096, n_tok * 4),
        eviction_policy="lru",
        page_size=page_size,
        match_max_minus_one=True,
        account_inflight_decode_kv=False,
    )
    res = simulate_dataset(ds, cfg)
    by_id = {r.turn_id: r for r in res.per_request}
    expected_t1 = ((n_tok - 1) // page_size) * page_size
    expected_t2 = ((n_tok + 1 - 1) // page_size) * page_size
    assert by_id[1].matched_tokens == expected_t1
    assert by_id[2].matched_tokens == expected_t2


def test_split_node_metadata_and_tlru_history_inheritance() -> None:
    """Splitting a node during `match_prefix` or `insert` must preserve `hit_count`,
    `lock_ref`, `priority`, and exact `unified_tree_core.py:1669-1676` TLRU metadata.
    """
    cfg = SimConfig(
        capacity_tokens=1024,
        eviction_policy="tlru",
        page_size=64,
        tlru_threshold_tokens=128,
        tlru_next_prompt_estimate_tokens=64,
    )
    sim = RadixCacheSimulator(cfg, unit_tokens=64)
    _, leaf = sim.insert([1, 2, 3, 4], access_time=1.0, priority=3)
    sim.insert([1, 2, 3, 4], access_time=2.0, priority=3)  # hit_count -> 2
    assert leaf.hit_count == 2
    assert leaf._tlru_history_len == 256
    assert leaf._tlru_cached_prefix_len == 256

    sim.inc_lock_ref(leaf)
    assert leaf.lock_ref == 1

    # Split at block 2 (128 tokens) via match_prefix
    matched, mid = sim.match_prefix([1, 2, 99], access_time=3.0)
    assert matched == 128
    assert mid.hit_count == 2
    assert mid.priority == 3
    assert mid.lock_ref == 1
    assert mid._tlru_cached_prefix_len == 128
    assert mid._tlru_history_len == 256  # Inherited high-water depth from child!
    assert leaf.parent is mid
    assert leaf.token_len == 128

    sim.dec_lock_ref(leaf)
    assert leaf.lock_ref == 0
    assert mid.lock_ref == 0
    assert leaf in sim.evictable_leaves
    assert mid not in sim.evictable_leaves


def test_split_prompt_priority_evicts_output_kv_before_prompt_kv() -> None:
    """Mirrors `radix_cache.py:570-586`: output KV suffix is split from prompt prefix
    with prompt boosted to `priority + 1` and NO double `hit_count` increment.
    """
    cfg = SimConfig(capacity_tokens=512, eviction_policy="priority", page_size=64)
    sim = RadixCacheSimulator(cfg, unit_tokens=64)
    prompt = [1, 2]
    full = [1, 2, 9001, 9002]
    _, out_leaf = sim.checkpoint_prompt_and_output(
        prompt, full, access_time=1.0, priority=1, split_prompt_priority=True
    )
    prompt_node = out_leaf.parent
    assert prompt_node is not None and prompt_node is not sim.root_node
    assert prompt_node.priority == 2  # priority + 1
    assert out_leaf.priority == 1
    # No double-count of hit_count from prompt boundary split!
    assert prompt_node.hit_count == 1
    assert out_leaf.hit_count == 1

    # Insert another unrelated branch with priority 1 (newer) and evict 128 tokens:
    # Output suffix (priority 1, older) MUST be evicted before prompt_node (priority 2)!
    sim.insert([50, 51], access_time=2.0, priority=1)
    evicted = sim.evict(128)
    assert evicted == 128
    assert out_leaf.evicted is True
    assert prompt_node.evicted is False


def test_concurrent_subagent_lock_ref_overlap() -> None:
    """Two concurrent subagents sharing a locked trunk keep it protected until BOTH unlock."""
    cfg = SimConfig(capacity_tokens=256, eviction_policy="lru", page_size=64)
    sim = RadixCacheSimulator(cfg, unit_tokens=64)
    _, trunk = sim.insert([1, 2], access_time=1.0)
    _, s1 = sim.insert([1, 2, 10], access_time=1.1)
    _, s2 = sim.insert([1, 2, 20], access_time=1.2)
    sim.inc_lock_ref(s1)
    sim.inc_lock_ref(s2)
    assert trunk.lock_ref == 2
    assert sim.evict(256) == 0  # Everything locked

    # Unlock s1 -> s1 becomes evictable, trunk still locked (lock_ref=1) by s2!
    sim.dec_lock_ref(s1)
    assert trunk.lock_ref == 1
    ev1 = sim.evict(256)
    assert ev1 == 64
    assert s1.evicted is True
    assert trunk.evicted is False

    # Unlock s2 -> both s2 and trunk become evictable in leaf-to-parent order
    sim.dec_lock_ref(s2)
    assert trunk.lock_ref == 0
    ev2 = sim.evict(256)
    assert ev2 == 192
    assert sim.total_cached_tokens == 0


@pytest.mark.skipif(not HAS_VENDOR_SGLANG, reason="vendor/sglang checkout not present")
def test_exported_agentic_trace_loads_in_upstream_sglang_dataset(tmp_path: Path) -> None:
    """Verify our exported JSON loads cleanly with verbatim upstream SGLang `AgenticTraceDataset`."""
    sglang_root = _default_sglang_root()
    assert sglang_root is not None
    trace_path = tmp_path / "upstream_compat.json"
    if WEKA_SAMPLE.is_file():
        ds = load_weka_traces(WEKA_SAMPLE, max_traces=2)
    else:
        ds = TraceDataset.from_agentic_trace(ROOT / "data" / "demo_agentic_trace.json")
    ds.save_agentic_trace(trace_path)

    # Load verbatim `vendor/sglang/python/sglang/benchmark/datasets/agentic_trace.py`
    saved = {}
    injected = []
    try:
        for name in ("transformers", "sglang", "sglang.benchmark", "sglang.benchmark.datasets"):
            if name in sys.modules:
                saved[name] = sys.modules[name]
            else:
                injected.append(name)
            sys.modules[name] = types.ModuleType(name)
        sys.modules["transformers"].PreTrainedTokenizerBase = object  # type: ignore[attr-defined]

        common_mod = types.ModuleType("sglang.benchmark.datasets.common")

        class BaseDataset:
            pass

        class DatasetRow:
            def __init__(self, prompt, prompt_len, output_len):
                self.prompt = prompt
                self.prompt_len = prompt_len
                self.output_len = output_len

        common_mod.BaseDataset = BaseDataset  # type: ignore[attr-defined]
        common_mod.DatasetRow = DatasetRow  # type: ignore[attr-defined]
        injected.append("sglang.benchmark.datasets.common")
        sys.modules["sglang.benchmark.datasets.common"] = common_mod

        spec = importlib.util.spec_from_file_location(
            "_upstream_agentic_trace",
            sglang_root / "python" / "sglang" / "benchmark" / "datasets" / "agentic_trace.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        loader = mod.AgenticTraceDataset(
            dataset_path=str(trace_path),
            num_requests=10,
            fixed_output_len=128,
            offset=0,
            max_turns=None,
        )
        rows = loader.load(tokenizer=None)
        assert len(rows) > 0
        # Turn 0 must contain BOTH system and user messages for chat-template compatibility
        first_turn_roles = [m["role"] for m in rows[0].prompt[0]]
        assert first_turn_roles == ["system", "user"]
    finally:
        for name in injected:
            sys.modules.pop(name, None)
        for name, orig in saved.items():
            sys.modules[name] = orig


@pytest.mark.skipif(
    not (HAS_VENDOR_SGLANG and WEKA_SAMPLE.is_file()),
    reason="vendor/sglang or sample Weka fixture unavailable",
)
def test_upstream_sglang_oracle_4_policies_x_4_capacities_mae_under_0_5pp() -> None:
    """Core Topic 3.2 award-target gate: verify MAE <= 0.5pp across 4 policies x 4 capacities
    against BOTH verbatim upstream `RadixCache` (Tier 1) and 50ms tick-quantized
    continuous-batching upstream SGLang scheduler (Tier 2).
    """
    ds = load_weka_traces(WEKA_SAMPLE, max_traces=3, session_start_stride_s=20.0)
    t1 = UpstreamSGLangRadixOracle()
    t2 = ContinuousBatchingSGLangOracle(
        chunked_prefill_size=8192, page_by_page_decode=True, scheduler_tick_s=0.05
    )

    policies = ("lru", "slru", "tlru", "priority")
    caps = (65_536, 131_072, 262_144, 524_288)
    errs_t1 = []
    errs_t2 = []
    for pol in policies:
        for cap in caps:
            cfg_3p = SimConfig(
                capacity_tokens=cap,
                eviction_policy=pol,
                page_size=64,
                tlru_threshold_tokens=65_536,
                tlru_next_prompt_estimate_tokens=4_096,
                lifecycle_mode="three_phase",
            )
            r_sim_3p = simulate_dataset(ds, cfg_3p, collect_per_request=False)
            r_t1 = t1.simulate(ds, cfg_3p)
            errs_t1.append(abs(r_sim_3p.prefix_cache_hit_rate - r_t1.prefix_cache_hit_rate) * 100.0)

            cfg_cb = SimConfig(
                capacity_tokens=cap,
                eviction_policy=pol,
                page_size=64,
                tlru_threshold_tokens=65_536,
                tlru_next_prompt_estimate_tokens=4_096,
                lifecycle_mode="continuous_batching",
                chunked_prefill_size=8192,
                decode_alloc_steps=0,
            )
            r_sim_cb = simulate_dataset(ds, cfg_cb, collect_per_request=False)
            r_t2 = t2.simulate(ds, cfg_cb)
            errs_t2.append(abs(r_sim_cb.prefix_cache_hit_rate - r_t2.prefix_cache_hit_rate) * 100.0)

    assert max(errs_t1) == 0.0
    mae_t2 = sum(errs_t2) / len(errs_t2)
    assert mae_t2 <= 0.5, f"Tier 2 MAE {mae_t2:.4f}pp exceeded 0.5pp award gate!"
    assert max(errs_t2) <= 1.0, f"Tier 2 max cell error {max(errs_t2):.4f}pp exceeded 1.0pp!"
