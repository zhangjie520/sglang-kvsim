"""Causal online Agentic-Aware KV eviction policies and offline Belady Roofline Oracle.

Registers two 100% causal, online, zero-lookahead eviction policies into
`sglang_kvsim.radix_sim` without modifying core simulator files:

1. `agentic_branch` (`AB-LRU`, Fork-Aware Shared-Prefix & Subagent-Decay Eviction):
   Protects shared multi-trajectory trunks (`branch_hits > 0` or
   `distinct_trajectories >= 2`), demotes abandoned intra-session fork siblings,
   and applies bounded Hill completion mortality to unlocked exploratory
   subagent leaves so active short-turnaround subagents suffer zero starvation
   while finished subagent scratchpads are aggressively reaped ahead of waiting
   main-session spines.

2. `agentic_lease` (`AL-KV`, Tool-Wait Adaptive Lease + Recompute-Cost Eviction):
   Uses causal online EWMA tool turnaround (`node.session_ewma_delay_s`) and live
   elapsed idle time (`now_wall_s - node.last_wall_time`) to grant an inverse-EWMA
   soft lease shield to active main-session spines still within their expected
   tool-execution window (`idle_s <= lease_mult * clamp(ewma, min_lease, max_lease)`),
   weighted by prefix recompute value, while accelerating eviction of overdue/cold
   sessions, unverified one-shot turns, and expired subagent scratchpads.

Also provides `compute_belady_roofline`, an explicitly labeled **NON-CAUSAL**
offline Belady Next-Use Roofline Oracle quantifying the theoretical upper bound
on achievable prefix cache hit rate under identical serving lifecycle physics.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

from sglang_kvsim.radix_sim import (
    CUSTOM_POLICY_REGISTRY,
    RadixTreeNode,
    SimConfig,
    register_eviction_policy,
    simulate_dataset,
)
from sglang_kvsim.schema import TraceDataset

_INF_TIME = 1e18


def _is_superseded_intra_session_fork(
    node: RadixTreeNode,
    idle_s: float,
    min_idle_s: float,
) -> bool:
    """Detect causally whether `node` is an abandoned non-root fork sibling.

    Only inspects non-root fork points (`parent.parent is not None`) with at
    least two children, after `idle_s >= min_idle_s` so concurrent parallel
    subagents sharing a prefix are never prematurely penalized.
    """
    if idle_s < min_idle_s:
        return False
    parent = node.parent
    if parent is None or parent.parent is None or len(parent.children) < 2:
        return False
    for sib in parent.children.values():
        if sib is node:
            continue
        if (
            sib.children
            or sib.lock_ref > 0
            or sib.last_wall_time > node.last_wall_time + 1.0
        ):
            return True
    return False


def agentic_branch_priority(
    node: RadixTreeNode,
    cfg: SimConfig,
    now_wall_s: float,
) -> Tuple[Any, ...]:
    """`AB-LRU` (`agentic_branch`): 100% causal Fork-Aware Shared-Prefix & Subagent-Decay.

    Smaller returned tuple is evicted FIRST by `RadixCacheSimulator.evict()`.
    """
    params = cfg.policy_params
    t_sub = float(params.get("subagent_half_life_s", 90.0))
    sub_pow = float(params.get("subagent_hill_power", 3.0))
    max_sub_mult = float(params.get("subagent_max_decay_mult", 2.5))
    shared_boost = float(params.get("shared_prefix_boost", 1.25))
    branch_hit_scale = float(params.get("branch_hit_scale", 0.08))
    sup_mult = float(params.get("superseded_fork_mult", 3.5))
    sup_min_idle = float(params.get("superseded_min_idle_s", 15.0))
    depth_alpha = float(params.get("recompute_depth_weight", 0.0))

    idle_s = max(0.0, now_wall_s - node.last_wall_time)
    is_shared = (node.branch_hits > 0) or (node.distinct_trajectories >= 2)
    depth_w = (
        (max(node._tlru_cached_prefix_len, 4_096) / 65_536.0) ** depth_alpha
        if depth_alpha > 0.0
        else 1.0
    )

    if is_shared:
        # Bounded protection for multi-trajectory trunks shared by main + forked subagents
        # (capped so finished sessions never pin stale trunks indefinitely at large capacities).
        trunk_w = shared_boost * (1.0 + branch_hit_scale * min(node.branch_hits, 5)) * depth_w
        eff_idle = idle_s / trunk_w
        return (-eff_idle, node.last_access_time)

    if node.is_subagent:
        # Bounded Hill completion-mortality curve in [1.0, max_sub_mult]: near-1x for live
        # active subagents (idle << t_sub), smoothly demotes finished subagent scratchpads
        # (idle >= t_sub) ahead of waiting main spines without pinning overnight-dead mains.
        ip = idle_s ** sub_pow
        tp = max(t_sub, 1.0) ** sub_pow
        hazard = 1.0 + (max_sub_mult - 1.0) * (ip / (ip + tp))
        eff_idle = (idle_s * hazard) / depth_w
        return (-eff_idle, node.last_access_time)

    eff_idle = idle_s / depth_w
    if sup_mult > 1.0 and _is_superseded_intra_session_fork(node, idle_s, sup_min_idle):
        eff_idle *= sup_mult
    return (-eff_idle, node.last_access_time)


def agentic_lease_priority(
    node: RadixTreeNode,
    cfg: SimConfig,
    now_wall_s: float,
) -> Tuple[Any, ...]:
    """`AL-KV` (`agentic_lease`): 100% causal Tool-Wait Adaptive Lease + Recompute-Cost.

    Smaller returned tuple is evicted FIRST by `RadixCacheSimulator.evict()`.
    """
    params = cfg.policy_params
    lease_mult = float(params.get("lease_mult", 2.5))
    min_lease_s = float(params.get("min_lease_s", 10.0))
    max_lease_s = float(params.get("max_lease_s", 120.0))
    shield_bonus = float(params.get("shield_bonus", 0.65))
    tau_scale_s = float(params.get("tau_scale_s", 20.0))
    overdue_gain = float(params.get("overdue_gain", 0.15))
    t_sub = float(params.get("subagent_half_life_s", 90.0))
    sub_pow = float(params.get("subagent_hill_power", 3.0))
    max_sub_mult = float(params.get("subagent_max_decay_mult", 2.5))
    shared_boost = float(params.get("shared_prefix_boost", 1.25))
    branch_hit_scale = float(params.get("branch_hit_scale", 0.08))
    sup_mult = float(params.get("superseded_fork_mult", 3.5))
    sup_min_idle = float(params.get("superseded_min_idle_s", 15.0))
    oneshot_pen = float(params.get("oneshot_penalty", 1.18))
    oneshot_min_idle = float(params.get("oneshot_min_idle_s", 30.0))
    recomp_log_w = float(params.get("recompute_log_weight", 0.04))

    idle_s = max(0.0, now_wall_s - node.last_wall_time)
    is_shared = (node.branch_hits > 0) or (node.distinct_trajectories >= 2)
    recomp_w = (
        1.0 + recomp_log_w * math.log1p(node._tlru_cached_prefix_len / 65_536.0)
        if recomp_log_w > 0.0
        else 1.0
    )

    if is_shared:
        trunk_w = shared_boost * (1.0 + branch_hit_scale * min(node.branch_hits, 5)) * recomp_w
        return (-(idle_s / trunk_w), node.last_access_time)

    if node.is_subagent:
        ip = idle_s ** sub_pow
        tp = max(t_sub, 1.0) ** sub_pow
        hazard = 1.0 + (max_sub_mult - 1.0) * (ip / (ip + tp))
        return (-((idle_s * hazard) / recomp_w), node.last_access_time)

    ewma = node.session_ewma_delay_s
    if ewma <= 0.0:
        # Turn-1 main trajectory with no observed inter-turn reuse yet
        reuse_span = node.last_access_time - node.creation_time
        mult = oneshot_pen if (reuse_span <= 1.0 and idle_s >= oneshot_min_idle) else 1.0
        eff_idle = (idle_s * mult) / recomp_w
    else:
        clamped_ewma = min(max(ewma, min_lease_s), max_lease_s)
        lease_s = lease_mult * clamped_ewma
        # Inverse-EWMA soft lease shield: fast-turnaround active main spines earn stronger
        # retention than slow/human-paused trajectories without inverting fresh recency.
        shield_w = 1.0 + shield_bonus / (1.0 + clamped_ewma / max(tau_scale_s, 1.0))
        if idle_s <= lease_s:
            eff_idle = idle_s / (shield_w * recomp_w)
        else:
            excess_s = idle_s - lease_s
            overdue_mult = 1.0 + overdue_gain * math.log1p(excess_s / max(lease_s, 30.0))
            eff_idle = (lease_s / shield_w + excess_s * overdue_mult) / recomp_w

    if sup_mult > 1.0 and _is_superseded_intra_session_fork(node, idle_s, sup_min_idle):
        eff_idle *= sup_mult
    return (-eff_idle, node.last_access_time)


def register_agentic_policies() -> None:
    """Register `agentic_branch` and `agentic_lease` into `sglang_kvsim.radix_sim`."""
    register_eviction_policy("agentic_branch", agentic_branch_priority)
    register_eviction_policy("agentic_lease", agentic_lease_priority)


# Auto-register on import so `SimConfig(eviction_policy="agentic_branch"|"agentic_lease")` works directly.
register_agentic_policies()


@dataclass
class BeladyRooflineResult:
    """Offline non-causal Belady Next-Use Roofline Oracle metrics."""

    policy: str
    causal: bool
    capacity_tokens: int
    page_size: int
    lifecycle_mode: str
    num_requests: int
    total_input_tokens: int
    total_cached_tokens: int
    total_recompute_tokens: int
    total_evicted_tokens: int
    prefix_cache_hit_rate: float
    aligned_cache_hit_rate: float
    mean_request_hit_rate: float
    overflow_events: int
    note: str = (
        "NON-CAUSAL offline Belady MIN next-use oracle (clairvoyant upper bound; "
        "not realizable online)."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_belady_roofline(
    dataset: TraceDataset,
    capacity_tokens: int,
    page_size: int = 64,
    *,
    lifecycle_mode: str = "continuous_batching",
    chunked_prefill_size: int = 8_192,
    decode_alloc_steps: int = 8,
    match_max_minus_one: bool = True,
) -> BeladyRooflineResult:
    """Compute the offline **NON-CAUSAL** Belady Next-Use Roofline upper bound.

    Precomputes exact future arrival times for every aligned prefix block in `dataset`
    and evicts leaves whose earliest next use lies farthest in the future (or infinity
    if never reused again), under the exact same SGLang serving lifecycle as causal runs.
    """
    turns = dataset.all_turns()
    if not turns:
        return BeladyRooflineResult(
            policy="belady_oracle_noncausal",
            causal=False,
            capacity_tokens=capacity_tokens,
            page_size=page_size,
            lifecycle_mode=lifecycle_mode,
            num_requests=0,
            total_input_tokens=0,
            total_cached_tokens=0,
            total_recompute_tokens=0,
            total_evicted_tokens=0,
            prefix_cache_hit_rate=0.0,
            aligned_cache_hit_rate=0.0,
            mean_request_hit_rate=0.0,
            overflow_events=0,
        )

    _, unit_tokens = turns[0].packed_key_view()
    units_per_page = max(1, page_size // unit_tokens)

    # Index exact future arrival timestamps per (session_id, page_start_unit, first_unit_val)
    # when unit_tokens == page_size (Weka hash_ids), or (session_id, page_start_unit, first_page_bytes)
    # for general token_ids traces so collisions cannot occur.
    use_single_unit = units_per_page == 1
    future_uses: Dict[Tuple[Any, ...], List[float]] = {}
    for turn in turns:
        mv, u_tok = turn.packed_key_view()
        if match_max_minus_one:
            max_tok = ((turn.input_tokens - 1) // page_size) * page_size if turn.input_tokens > 1 else 0
        else:
            max_tok = (turn.input_tokens // page_size) * page_size
        max_units = min(len(mv), max_tok // u_tok)
        max_units = (max_units // units_per_page) * units_per_page
        arr_t = turn.arrival_offset_s
        sid = turn.session_id
        if use_single_unit:
            for pos in range(max_units):
                k = (sid, pos, int(mv[pos]))
                lst = future_uses.get(k)
                if lst is None:
                    future_uses[k] = [arr_t]
                else:
                    lst.append(arr_t)
        else:
            for pos in range(0, max_units, units_per_page):
                k = (sid, pos, mv[pos : pos + units_per_page].tobytes())
                lst = future_uses.get(k)
                if lst is None:
                    future_uses[k] = [arr_t]
                else:
                    lst.append(arr_t)

    def _belady_rank(node: RadixTreeNode, _cfg: SimConfig, now_wall_s: float) -> Tuple[Any, ...]:
        if not node.key:
            return (0.0,)
        start_unit = (node._tlru_cached_prefix_len - node.token_len) // node.unit_tokens
        if use_single_unit:
            key = (node.session_id, start_unit, int(node.key[0]))
        else:
            key = (node.session_id, start_unit, node.key[:units_per_page].tobytes())
        ulist = future_uses.get(key)
        if not ulist:
            next_use_t = _INF_TIME
        else:
            idx = bisect.bisect_right(ulist, now_wall_s)
            next_use_t = ulist[idx] if idx < len(ulist) else _INF_TIME
        # Smaller tuple evicted FIRST -> negate `next_use_t` so farthest future use pops first!
        return (-next_use_t, -node._tlru_cached_prefix_len)

    temp_name = "_belady_oracle_noncausal_tmp"
    register_eviction_policy(temp_name, _belady_rank)
    try:
        cfg = SimConfig(
            capacity_tokens=capacity_tokens,
            eviction_policy=temp_name,
            page_size=page_size,
            lifecycle_mode=lifecycle_mode,
            chunked_prefill_size=chunked_prefill_size,
            decode_alloc_steps=decode_alloc_steps,
            match_max_minus_one=match_max_minus_one,
        )
        res = simulate_dataset(dataset, cfg, collect_per_request=False)
    finally:
        CUSTOM_POLICY_REGISTRY.pop(temp_name, None)

    return BeladyRooflineResult(
        policy="belady_oracle_noncausal",
        causal=False,
        capacity_tokens=capacity_tokens,
        page_size=page_size,
        lifecycle_mode=lifecycle_mode,
        num_requests=res.num_requests,
        total_input_tokens=res.total_input_tokens,
        total_cached_tokens=res.total_cached_tokens,
        total_recompute_tokens=res.total_recompute_tokens,
        total_evicted_tokens=res.total_evicted_tokens,
        prefix_cache_hit_rate=res.prefix_cache_hit_rate,
        aligned_cache_hit_rate=res.aligned_cache_hit_rate,
        mean_request_hit_rate=res.mean_request_hit_rate,
        overflow_events=res.capacity_overflow_events,
    )
