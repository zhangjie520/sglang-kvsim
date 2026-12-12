"""Unit and SGLang-policy-parity tests for `sglang_kvsim.radix_sim`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang_kvsim.radix_sim import RadixCacheSimulator, SimConfig, simulate_dataset
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn


UPSTREAM_EVICT_POLICY = (
    Path(__file__).resolve().parents[1]
    / "vendor"
    / "sglang"
    / "python"
    / "sglang"
    / "srt"
    / "mem_cache"
    / "evict_policy.py"
)


def _load_upstream_evict_policy():
    spec = importlib.util.spec_from_file_location("sglang_upstream_evict_policy", UPSTREAM_EVICT_POLICY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(
    not UPSTREAM_EVICT_POLICY.is_file(),
    reason="optional vendor/sglang checkout not present in fresh clone",
)
def test_upstream_evict_policy_priority_parity():
    """Verify exact priority tuple parity against upstream SGLang `evict_policy.py`."""
    up = _load_upstream_evict_policy()

    # Build paired simulated & upstream-mock TreeNodes
    for policy, cfg in [
        ("lru", SimConfig(capacity_tokens=100, eviction_policy="lru", page_size=1)),
        ("slru", SimConfig(capacity_tokens=100, eviction_policy="slru", page_size=1, slru_protected_threshold=2)),
        ("priority", SimConfig(capacity_tokens=100, eviction_policy="priority", page_size=1)),
        ("tlru", SimConfig(capacity_tokens=100, eviction_policy="tlru", page_size=1, tlru_threshold_tokens=4, tlru_next_prompt_estimate_tokens=1)),
    ]:
        sim = RadixCacheSimulator(cfg, unit_tokens=1)
        sim.insert([1, 2, 3, 4, 5, 6], 1.0, priority=1)
        sim.insert([1, 2, 3, 7, 8], 2.0, priority=3)
        sim.insert([1, 2, 3, 4, 5, 6], 3.0, priority=1)  # repeat bumps hit_count

        if policy == "lru":
            up_strat = up.LRUStrategy()
        elif policy == "slru":
            up_strat = up.SLRUStrategy(protected_threshold=2)
        elif policy == "priority":
            up_strat = up.PriorityStrategy()
        else:
            up_strat = up.TLRUStrategy(threshold=4, next_prompt_estimate=1)

        leaves = sorted(sim.evictable_leaves, key=lambda n: n.id)
        assert len(leaves) >= 2
        sim_order = sorted(leaves, key=lambda n: sim._ranker.priority_key(n))
        up_order = sorted(
            leaves,
            key=lambda n: (
                up_strat.get_priority(
                    SimpleNamespace(
                        last_access_time=n.last_access_time,
                        hit_count=n.hit_count,
                        creation_time=n.creation_time,
                        priority=n.priority,
                        key=n.key,
                        _tlru_history_len=n._tlru_history_len,
                        _tlru_cached_prefix_len=n._tlru_cached_prefix_len,
                    )
                ),
                n.id,
            ),
        )
        assert [n.id for n in sim_order] == [n.id for n in up_order]


def test_page_alignment_and_node_split():
    sim = RadixCacheSimulator(SimConfig(capacity_tokens=64, eviction_policy="lru", page_size=4), unit_tokens=1)
    # 6 tokens -> aligned to 4 tokens
    sim.insert([10, 11, 12, 13, 14, 15], 1.0)
    assert sim.total_cached_tokens == 4

    # Insert 8 tokens sharing first 4 -> extends cleanly
    matched, _ = sim.match_prefix([10, 11, 12, 13, 20, 21, 22, 23], 2.0)
    assert matched == 4
    sim.insert([10, 11, 12, 13, 20, 21, 22, 23], 2.0)
    assert sim.total_cached_tokens == 8

    # Insert 8 tokens diverging at offset 4 (page boundary) after extending leaf of len 8 -> splits node!
    sim.insert([10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33], 3.0)
    matched2, _ = sim.match_prefix([10, 11, 12, 13, 20, 21, 22, 23, 99, 98, 97, 96], 4.0)
    assert matched2 == 8


def test_slru_protects_hot_prefix_over_newer_cold_leaf():
    sim = RadixCacheSimulator(
        SimConfig(capacity_tokens=8, eviction_policy="slru", page_size=1, slru_protected_threshold=2),
        unit_tokens=1,
    )
    # Branch A inserted twice -> hit_count >= 2 (protected), last_access_time=2.0
    sim.insert([1, 2, 3, 4], 1.0)
    sim.insert([1, 2, 3, 4], 2.0)
    # Branch B inserted once -> hit_count == 1 (probationary), newer last_access_time=3.0
    sim.insert([5, 6, 7, 8], 3.0)

    evicted = sim.evict(4)
    assert evicted == 4
    # Protected branch A must remain despite older access time!
    hit_a, _ = sim.match_prefix([1, 2, 3, 4], 4.0)
    hit_b, _ = sim.match_prefix([5, 6, 7, 8], 4.0)
    assert hit_a == 4
    assert hit_b == 0


def test_tlru_evicts_excess_tail_before_older_branch():
    # Deep branch [1..8] has history_len=8. With threshold=4, next_est=0 -> budget=4.
    # Tail node [5,6,7,8] has cached_without_this_node=4 >= 4 => tel_safe=True!
    # Meanwhile older single-node branch [10..17] (len=8) has budget=4, cached_without=0 < 4 => tel_safe=False!
    sim = RadixCacheSimulator(
        SimConfig(
            capacity_tokens=16,
            eviction_policy="tlru",
            page_size=1,
            tlru_threshold_tokens=4,
            tlru_next_prompt_estimate_tokens=0,
        ),
        unit_tokens=1,
    )
    # Older branch [10..17] (last_access=1.0, tel_safe=False)
    sim.insert([10, 11, 12, 13, 14, 15, 16, 17], 1.0)
    # Newer deep branch [1..4] then [1..8] (last_access=3.0, tail [5..8] is tel_safe=True)
    sim.insert([1, 2, 3, 4], 2.0)
    sim.insert([1, 2, 3, 4, 5, 6, 7, 8], 3.0)

    evicted = sim.evict(4)
    assert evicted == 4
    # Tail [5..8] should be evicted first even though branch [10..17] is older!
    hit_old, _ = sim.match_prefix([10, 11, 12, 13, 14, 15, 16, 17], 4.0)
    hit_deep, _ = sim.match_prefix([1, 2, 3, 4, 5, 6, 7, 8], 4.0)
    assert hit_old == 8
    assert hit_deep == 4


def test_inflight_lock_ref_prevents_concurrent_eviction():
    # Session A runs t=0..10 with prefix [1,2,3,4] (256 tokens at block_size=64).
    # Session B arrives at t=1..2 needing 256 tokens in a 384-token cache:
    # A's prefix is inflight-locked so B cannot evict A!
    ds = TraceDataset(
        sessions=[
            TraceSession(
                session_id="A",
                turns=[
                    TraceTurn(
                        turn_id=0,
                        session_id="A",
                        arrival_offset_s=0.0,
                        tool_call_delay_s=0.0,
                        api_time_s=10.0,
                        input_tokens=256,
                        output_tokens=0,
                        block_size=64,
                        hash_ids=[1, 2, 3, 4],
                    ),
                    TraceTurn(
                        turn_id=2,
                        session_id="A",
                        arrival_offset_s=11.0,
                        tool_call_delay_s=1.0,
                        api_time_s=1.0,
                        input_tokens=320,
                        output_tokens=0,
                        block_size=64,
                        hash_ids=[1, 2, 3, 4, 5],
                    ),
                ],
            ),
            TraceSession(
                session_id="B",
                turns=[
                    TraceTurn(
                        turn_id=1,
                        session_id="B",
                        arrival_offset_s=1.0,
                        tool_call_delay_s=0.0,
                        api_time_s=1.0,
                        input_tokens=192,
                        output_tokens=0,
                        block_size=64,
                        hash_ids=[101, 102, 103],
                    )
                ],
            ),
        ]
    )
    # Capacity 384: A takes 256 (locked until t=10), B arrives at t=1 needing 192 -> 256+192=448 > 384
    # Since A is locked, B overflows rather than corrupting A's active KV; A's second turn at t=11 hits 256!
    res = simulate_dataset(ds, SimConfig(capacity_tokens=384, eviction_policy="lru", page_size=64))
    assert res.capacity_overflow_events == 1
    assert res.per_request[2].matched_tokens == 256
