"""Pure-CPU discrete-event Radix KV Cache simulator aligned with SGLang semantics."""

from __future__ import annotations

import array
import heapq
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sglang_kvsim.schema import TraceDataset, TraceTurn

INT64_MAX = (1 << 63) - 1
OFFICIAL_POLICIES = frozenset({"lru", "slru", "tlru", "priority"})

# Registry for pluggable custom eviction policies (e.g., Agentic-Aware policies)
# Signature: fn(node: RadixTreeNode, cfg: SimConfig, now_wall_s: float) -> Tuple[Any, ...]
PolicyRankFn = Callable[["RadixTreeNode", "SimConfig", float], Tuple[Any, ...]]
CUSTOM_POLICY_REGISTRY: Dict[str, PolicyRankFn] = {}


def register_eviction_policy(name: str, fn: PolicyRankFn) -> None:
    """Register a custom eviction priority function by lowercase policy name."""
    CUSTOM_POLICY_REGISTRY[name.lower()] = fn


def _ceil_align(x: int, page_size: int) -> int:
    if x <= 0:
        return 0
    return ((x + page_size - 1) // page_size) * page_size


def _to_key_view(raw_seq: Sequence[int] | memoryview) -> memoryview:
    """Convert any integer sequence or existing memoryview to an `int64` memoryview."""
    if isinstance(raw_seq, memoryview):
        if raw_seq.format == "q":
            return raw_seq
        return memoryview(array.array("q", raw_seq))
    if isinstance(raw_seq, array.array) and raw_seq.typecode == "q":
        return memoryview(raw_seq)
    return memoryview(array.array("q", raw_seq))


def _common_prefix_len(a: memoryview, b: memoryview, step: int) -> int:
    """Fast O(log L) zero-copy C-level memcmp common prefix length aligned to `step`."""
    limit = (min(len(a), len(b)) // step) * step
    if limit == 0:
        return 0
    # Fast path 1 (~98% of radix traversals): full match up to `limit`
    if a[:limit] == b[:limit]:
        return limit
    # Fast path 2: diverge on first page
    if a[:step] != b[:step]:
        return 0
    # Binary search on page index in [1, limit // step - 1]
    lo = 1
    hi = (limit // step) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        idx = mid * step
        if a[:idx] == b[:idx]:
            lo = mid
        else:
            hi = mid - 1
    return lo * step


@dataclass
class SimConfig:
    """Configuration for pure-CPU offline KV cache simulation aligned with SGLang."""

    capacity_tokens: int
    eviction_policy: str = "lru"
    page_size: int = 64
    slru_protected_threshold: int = 2
    tlru_threshold_tokens: int = 0
    tlru_next_prompt_estimate_tokens: int = 0
    # Upstream `managers/req.py:1235` caps prefix lookup at `input_len - 1` before page_aligned
    match_max_minus_one: bool = True
    # Lifecycle fidelity:
    # - "continuous_batching" (default): mirrors SGLang `--chunked-prefill-size` + progressive decode
    # - "three_phase": ARRIVAL -> single PREFILL_DONE -> FINISH (for ablation / no-chunk servers)
    # - "atomic_arrival": immediate arrival insert (legacy ablation baseline)
    lifecycle_mode: str = "continuous_batching"
    chunked_prefill_size: int = 8_192
    # 0 = exact page-by-page decode allocation (`ceil(output_tokens / page_size)` pages);
    # positive int = fixed number of progressive decode allocation steps.
    decode_alloc_steps: int = 0
    default_prefill_fraction: float = 0.25
    # Physical KV pool accounting during inflight prefill/decode
    ceil_align_physical_alloc: bool = True
    account_inflight_decode_kv: bool = True
    include_output_kv: bool = False
    # Mirrors `radix_cache.py:570-586` (split at prompt boundary on finish when output KV is cached)
    split_prompt_priority: bool = True
    # Mirrors `unified_tree_core.py:133-134,1195-1206,1723` monotonic clock + leaf-to-root gradient
    use_unified_logical_clock: bool = True
    # FCFS waiting queue admission control when active locked KV fills capacity
    enable_admission_queue: bool = False
    # Extra parameters for custom / Agentic-Aware policies
    policy_params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.capacity_tokens <= 0:
            raise ValueError(f"capacity_tokens must be positive, got {self.capacity_tokens}")
        if self.page_size <= 0:
            raise ValueError(f"page_size must be positive, got {self.page_size}")
        if self.lifecycle_mode not in {"continuous_batching", "three_phase", "atomic_arrival"}:
            raise ValueError(
                f"Unsupported lifecycle_mode={self.lifecycle_mode!r}; "
                "expected 'continuous_batching', 'three_phase', or 'atomic_arrival'."
            )
        if self.chunked_prefill_size < 0:
            raise ValueError(
                f"chunked_prefill_size must be >= 0, got {self.chunked_prefill_size}"
            )
        if self.decode_alloc_steps < 0:
            raise ValueError(f"decode_alloc_steps must be >= 0, got {self.decode_alloc_steps}")
        policy = self.eviction_policy.lower()
        if policy not in OFFICIAL_POLICIES and policy not in CUSTOM_POLICY_REGISTRY:
            known = sorted(OFFICIAL_POLICIES | set(CUSTOM_POLICY_REGISTRY))
            raise ValueError(
                f"Unsupported eviction_policy={self.eviction_policy!r}; expected one of {known}."
            )


class RadixTreeNode:
    """Radix tree node mirroring SGLang `TreeNode` + `UnifiedTreeNode` metadata."""

    __slots__ = (
        "id",
        "key",
        "unit_tokens",
        "children",
        "parent",
        "lock_ref",
        "last_access_time",
        "creation_time",
        "hit_count",
        "priority",
        "evicted",
        "_tlru_cached_prefix_len",
        "_tlru_history_len",
        # Causal online metadata for Agentic-Aware eviction strategies
        "session_id",
        "is_subagent",
        "branch_hits",
        "distinct_trajectories",
        "last_wall_time",
        "session_ewma_delay_s",
    )

    def __init__(
        self,
        node_id: int,
        key: memoryview,
        unit_tokens: int = 1,
        priority: int = 0,
        now: float = 0.0,
        wall_time: float = 0.0,
        session_id: str = "",
        is_subagent: bool = False,
    ) -> None:
        self.id = node_id
        self.key = key
        self.unit_tokens = unit_tokens
        self.children: Dict[bytes, RadixTreeNode] = {}
        self.parent: Optional[RadixTreeNode] = None
        self.lock_ref = 0
        self.last_access_time = now
        self.creation_time = now
        self.hit_count = 0
        self.priority = priority
        self.evicted = False
        self._tlru_cached_prefix_len = 0
        self._tlru_history_len = 0
        self.session_id = session_id
        self.is_subagent = is_subagent
        self.branch_hits = 0
        self.distinct_trajectories = 1 if session_id else 0
        self.last_wall_time = wall_time
        self.session_ewma_delay_s = 0.0

    @property
    def token_len(self) -> int:
        return len(self.key) * self.unit_tokens

    def __lt__(self, other: "RadixTreeNode") -> bool:
        return self.last_access_time < other.last_access_time


class _PolicyRanker:
    """Exact priority tuple calculators mirroring `sglang/srt/mem_cache/evict_policy.py`."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.policy = cfg.eviction_policy.lower()
        self.slru_threshold = cfg.slru_protected_threshold
        self.tlru_threshold = cfg.tlru_threshold_tokens
        self.tlru_next_est = cfg.tlru_next_prompt_estimate_tokens
        self._custom_fn = CUSTOM_POLICY_REGISTRY.get(self.policy)

    def priority_key(self, node: RadixTreeNode, now_wall_s: float = 0.0) -> Tuple[Any, ...]:
        if self.policy == "lru":
            return (node.last_access_time, node.id)
        if self.policy == "slru":
            is_protected = 1 if node.hit_count >= self.slru_threshold else 0
            return (is_protected, node.last_access_time, node.id)
        if self.policy == "priority":
            return (node.priority, node.last_access_time, node.id)
        if self.policy == "tlru":
            budget = max(node._tlru_history_len + self.tlru_next_est - self.tlru_threshold, 0)
            cached_without_this_node = node._tlru_cached_prefix_len - node.token_len
            tel_safe = cached_without_this_node >= budget
            return (-1 if tel_safe else 0, node.last_access_time, node.id)
        if self._custom_fn is not None:
            return self._custom_fn(node, self.cfg, now_wall_s) + (node.id,)
        raise ValueError(f"Unsupported policy: {self.policy}")


_EMPTY_VIEW = memoryview(array.array("q"))


class RadixCacheSimulator:
    """In-memory Radix KV cache tree with SGLang-faithful matching, locking & eviction."""

    def __init__(self, config: SimConfig, unit_tokens: int = 1) -> None:
        config.validate()
        if unit_tokens <= 0:
            raise ValueError(f"unit_tokens must be positive, got {unit_tokens}")
        if config.page_size % unit_tokens != 0 and unit_tokens % config.page_size != 0:
            raise ValueError(
                f"page_size={config.page_size} is incompatible with unit_tokens={unit_tokens}"
            )
        self.config = config
        self.unit_tokens = unit_tokens
        self.units_per_page = max(1, config.page_size // unit_tokens)
        self._ranker = _PolicyRanker(config)
        self._next_node_id = 0
        self._logical_clock = 0.0
        self.reset()

    def _alloc_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def _stamp_time(self, access_time: float) -> float:
        if self.config.use_unified_logical_clock:
            self._logical_clock += 1.0
            return self._logical_clock
        return access_time

    def reset(self) -> None:
        self._next_node_id = 0
        self._logical_clock = 0.0
        self.root_node = RadixTreeNode(
            node_id=self._alloc_id(),
            key=_EMPTY_VIEW,
            unit_tokens=self.unit_tokens,
            priority=-sys.maxsize,
            now=0.0,
        )
        self.root_node.lock_ref = 1
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self.evictable_leaves: set[RadixTreeNode] = set()

    @property
    def total_cached_tokens(self) -> int:
        return self.evictable_size_ + self.protected_size_

    def _align_key(
        self, raw_seq: Sequence[int] | memoryview, max_tokens: Optional[int] = None
    ) -> memoryview:
        mv = _to_key_view(raw_seq)
        n = len(mv)
        if max_tokens is not None:
            max_units = max(0, max_tokens // self.unit_tokens)
            if max_units < n:
                n = max_units
        aligned_units = (n // self.units_per_page) * self.units_per_page
        return mv[:aligned_units]

    def _child_key(self, key: memoryview) -> bytes:
        return key[: self.units_per_page].tobytes()

    def _set_tlru_lens_and_raise_history(
        self, node: RadixTreeNode, parent: RadixTreeNode
    ) -> None:
        node._tlru_cached_prefix_len = parent._tlru_cached_prefix_len + node.token_len
        if node._tlru_history_len < node._tlru_cached_prefix_len:
            node._tlru_history_len = node._tlru_cached_prefix_len
        cur: Optional[RadixTreeNode] = parent
        while cur is not None and cur._tlru_history_len < node._tlru_cached_prefix_len:
            cur._tlru_history_len = node._tlru_cached_prefix_len
            cur = cur.parent

    def _update_leaf_status(self, node: RadixTreeNode) -> None:
        if node is self.root_node or node.evicted or node.lock_ref > 0:
            self.evictable_leaves.discard(node)
            return
        if node.children:
            self.evictable_leaves.discard(node)
            return
        self.evictable_leaves.add(node)

    def _split_node(
        self,
        child: RadixTreeNode,
        split_units: int,
        stamp_time: float,
        wall_time: float,
    ) -> RadixTreeNode:
        assert child.parent is not None
        parent = child.parent
        prefix_key = child.key[:split_units]
        suffix_key = child.key[split_units:]

        new_node = RadixTreeNode(
            node_id=self._alloc_id(),
            key=prefix_key,
            unit_tokens=self.unit_tokens,
            priority=child.priority,
            now=stamp_time,
            wall_time=wall_time if wall_time > 0.0 else child.last_wall_time,
            session_id=child.session_id,
            is_subagent=child.is_subagent,
        )
        new_node.hit_count = child.hit_count
        new_node.lock_ref = child.lock_ref
        new_node.creation_time = child.creation_time
        new_node.branch_hits = child.branch_hits
        new_node.distinct_trajectories = child.distinct_trajectories
        new_node.session_ewma_delay_s = child.session_ewma_delay_s
        new_node.parent = parent
        new_node.children[self._child_key(suffix_key)] = child

        child.parent = new_node
        child.key = suffix_key
        parent.children[self._child_key(prefix_key)] = new_node

        # Exact TLRU inheritance & child timestamp refresh (`unified_tree_core.py:1669-1676,1723`)
        new_node._tlru_cached_prefix_len = parent._tlru_cached_prefix_len + new_node.token_len
        new_node._tlru_history_len = child._tlru_history_len
        if self.config.use_unified_logical_clock:
            child.last_access_time = stamp_time

        self._update_leaf_status(new_node)
        self._update_leaf_status(child)
        return new_node

    def match_prefix(
        self,
        raw_seq: Sequence[int] | memoryview,
        access_time: float,
        *,
        max_tokens: Optional[int] = None,
        session_id: str = "",
        is_subagent: bool = False,
        session_ewma_delay_s: float = 0.0,
    ) -> Tuple[int, RadixTreeNode]:
        """Match longest cached prefix and return `(matched_tokens, last_node)`."""
        key = self._align_key(raw_seq, max_tokens=max_tokens)
        stamp = self._stamp_time(access_time)
        if not key:
            self.root_node.last_access_time = stamp
            return 0, self.root_node

        node = self.root_node
        node.last_access_time = stamp
        matched_tokens = 0
        ck = self._child_key(key)

        while key and ck in node.children:
            child = node.children[ck]
            child.last_access_time = stamp
            child.last_wall_time = access_time
            if session_id and child.session_id and child.session_id != session_id:
                child.distinct_trajectories += 1
            elif is_subagent and not child.is_subagent:
                child.branch_hits += 1
                child.distinct_trajectories = max(child.distinct_trajectories, 2)
            if not is_subagent:
                child.is_subagent = False
                if session_ewma_delay_s > 0.0:
                    child.session_ewma_delay_s = session_ewma_delay_s
            prefix_units = _common_prefix_len(child.key, key, self.units_per_page)
            if prefix_units < len(child.key):
                new_node = self._split_node(child, prefix_units, stamp, access_time)
                matched_tokens += new_node.token_len
                node = new_node
                break
            matched_tokens += child.token_len
            node = child
            key = key[prefix_units:]
            if key:
                ck = self._child_key(key)

        # Mirror `unified_tree_core.py:1195-1206` (_match_post_processor):
        # stamp leaf -> root with strictly decreasing 1e-5 gradient so deeper nodes are newer.
        if self.config.use_unified_logical_clock and node is not self.root_node:
            cur_time = stamp
            cur: Optional[RadixTreeNode] = node
            while cur is not None:
                cur.last_access_time = cur_time
                cur_time -= 1e-5
                cur = cur.parent

        return matched_tokens, node

    def insert(
        self,
        raw_seq: Sequence[int] | memoryview,
        access_time: float,
        *,
        priority: int = 0,
        inserted_len_tokens: int = 0,
        session_id: str = "",
        is_subagent: bool = False,
        session_ewma_delay_s: float = 0.0,
    ) -> Tuple[int, RadixTreeNode]:
        """Insert aligned key into tree and return `(prefix_hit_tokens, last_node)`."""
        key = self._align_key(raw_seq)
        stamp = self._stamp_time(access_time)
        node = self.root_node
        node.last_access_time = stamp
        node.priority = max(node.priority, priority)
        if not key:
            return 0, node

        ck = self._child_key(key)
        total_prefix_tokens = 0

        while key and ck in node.children:
            child = node.children[ck]
            child.last_access_time = stamp
            child.last_wall_time = access_time
            if not is_subagent:
                child.is_subagent = False
                if session_ewma_delay_s > 0.0:
                    child.session_ewma_delay_s = session_ewma_delay_s
            prefix_units = _common_prefix_len(child.key, key, self.units_per_page)
            prefix_tokens = prefix_units * self.unit_tokens
            total_prefix_tokens += prefix_tokens
            key = key[prefix_units:]

            if prefix_units < len(child.key):
                new_node = self._split_node(child, prefix_units, stamp, access_time)
                new_node.priority = max(new_node.priority, priority)
                node = new_node
            else:
                child.priority = max(child.priority, priority)
                node = child

            if total_prefix_tokens > inserted_len_tokens:
                node.hit_count += 1
            if key:
                ck = self._child_key(key)

        if key:
            new_node = RadixTreeNode(
                node_id=self._alloc_id(),
                key=key,
                unit_tokens=self.unit_tokens,
                priority=priority,
                now=stamp,
                wall_time=access_time,
                session_id=session_id,
                is_subagent=is_subagent,
            )
            new_node.session_ewma_delay_s = session_ewma_delay_s
            new_node.parent = node
            if total_prefix_tokens + new_node.token_len > inserted_len_tokens:
                new_node.hit_count += 1
            node.children[ck] = new_node
            self.evictable_size_ += new_node.token_len
            self._set_tlru_lens_and_raise_history(new_node, node)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            node = new_node

        return total_prefix_tokens, node

    def checkpoint_prompt_and_output(
        self,
        prompt_seq: Sequence[int] | memoryview,
        full_seq: Sequence[int] | memoryview,
        access_time: float,
        *,
        priority: int = 0,
        inserted_len_tokens: int = 0,
        split_prompt_priority: bool = True,
        session_id: str = "",
        is_subagent: bool = False,
        session_ewma_delay_s: float = 0.0,
    ) -> Tuple[int, RadixTreeNode]:
        """Mirror `radix_cache.py:536-586` (`_insert_cache` + `split_prompt=True`)."""
        full_aligned = self._align_key(full_seq)
        prefix_hit, last_node = self.insert(
            full_aligned,
            access_time,
            priority=priority,
            inserted_len_tokens=inserted_len_tokens,
            session_id=session_id,
            is_subagent=is_subagent,
            session_ewma_delay_s=session_ewma_delay_s,
        )
        if split_prompt_priority:
            prompt_aligned = self._align_key(prompt_seq)
            prompt_len = len(prompt_aligned) * self.unit_tokens
            full_len = len(full_aligned) * self.unit_tokens
            if 0 < prompt_len < full_len:
                self.insert(
                    prompt_aligned,
                    access_time,
                    priority=min(priority + 1, INT64_MAX),
                    inserted_len_tokens=prompt_len,
                    session_id=session_id,
                    is_subagent=is_subagent,
                    session_ewma_delay_s=session_ewma_delay_s,
                )
        return prefix_hit, last_node

    def inc_lock_ref(self, node: RadixTreeNode) -> int:
        delta = 0
        while node is not self.root_node:
            if node.lock_ref == 0:
                self.evictable_size_ -= node.token_len
                self.protected_size_ += node.token_len
                delta -= node.token_len
            node.lock_ref += 1
            self._update_leaf_status(node)
            assert node.parent is not None
            node = node.parent
        return delta

    def dec_lock_ref(self, node: RadixTreeNode) -> int:
        delta = 0
        while node is not self.root_node:
            if node.lock_ref == 1:
                self.evictable_size_ += node.token_len
                self.protected_size_ -= node.token_len
                delta += node.token_len
            node.lock_ref -= 1
            self._update_leaf_status(node)
            assert node.parent is not None
            node = node.parent
        return delta

    def evict(self, num_tokens: int, *, now_wall_s: float = 0.0) -> int:
        """Evict at least `num_tokens` from evictable leaves using active policy."""
        if num_tokens <= 0 or not self.evictable_leaves:
            return 0

        ranker = self._ranker
        eviction_heap = [
            (ranker.priority_key(leaf, now_wall_s), leaf) for leaf in self.evictable_leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and eviction_heap:
            _, leaf = heapq.heappop(eviction_heap)
            if leaf.evicted or leaf.lock_ref > 0 or leaf.children:
                continue
            parent = leaf.parent
            assert parent is not None
            ck = self._child_key(leaf.key)
            removed = parent.children.pop(ck, None)
            assert removed is leaf
            leaf.evicted = True
            self.evictable_size_ -= leaf.token_len
            self.evictable_leaves.discard(leaf)
            num_evicted += leaf.token_len
            self._update_leaf_status(parent)

            if not parent.children and parent.lock_ref == 0 and parent is not self.root_node:
                heapq.heappush(
                    eviction_heap, (ranker.priority_key(parent, now_wall_s), parent)
                )

        return num_evicted


@dataclass
class RequestSimRecord:
    """Per-request KV cache simulation telemetry."""

    turn_id: int
    session_id: str
    subagent_id: Optional[str]
    arrival_offset_s: float
    finish_offset_s: float
    input_tokens: int
    aligned_tokens: int
    matched_tokens: int
    evicted_tokens: int
    queue_wait_s: float = 0.0

    @property
    def hit_rate(self) -> float:
        return (self.matched_tokens / self.input_tokens) if self.input_tokens > 0 else 0.0

    @property
    def recompute_tokens(self) -> int:
        return max(0, self.input_tokens - self.matched_tokens)


@dataclass
class SimulationResult:
    """Aggregate metrics returned by `simulate_dataset`."""

    policy: str
    capacity_tokens: int
    page_size: int
    num_requests: int
    total_input_tokens: int
    total_aligned_tokens: int
    total_cached_tokens: int
    total_evicted_tokens: int
    prefix_cache_hit_rate: float
    aligned_cache_hit_rate: float
    peak_cached_tokens: int
    peak_protected_tokens: int
    capacity_overflow_events: int
    per_request: List[RequestSimRecord] = field(default_factory=list)
    mean_request_hit_rate: float = 0.0
    total_recompute_tokens: int = 0
    queued_requests: int = 0


def _turn_key_with_optional_output(
    turn: TraceTurn, include_output_kv: bool
) -> Tuple[memoryview, int]:
    mv, unit_tokens = turn.packed_key_view()
    if not include_output_kv or turn.output_tokens <= 0:
        return mv, unit_tokens
    n_out_units = turn.output_tokens // unit_tokens
    if n_out_units <= 0:
        return mv, unit_tokens
    out_base = 9_000_000_000_000 + turn.turn_id * 1_000_000
    combined = array.array("q", mv)
    combined.extend(out_base + i for i in range(n_out_units))
    return memoryview(combined), unit_tokens


def simulate_dataset(
    dataset: TraceDataset,
    config: SimConfig,
    *,
    collect_per_request: bool = True,
) -> SimulationResult:
    """Run pure-CPU discrete-event KV cache simulation over a `TraceDataset`.

    Default `lifecycle_mode="continuous_batching"` faithfully models SGLang's
    runtime execution physics:
      - `ARRIVAL`: `match_prefix(input_len - 1)` -> `inc_lock_ref(matched_node)` ->
        allocate first chunk (`chunked_prefill_size`) with lock-safe eviction.
      - `PREFILL_CHUNK` (`scheduler.py:4858-4862`): incrementally checkpoint each
        completed prefill chunk into RadixCache, transfer lock atomically, and
        allocate the next chunk.
      - `DECODE_STEP`: progressively allocate decode KV pages across `[t_prefill, t_finish]`
        so mid-decode eviction pressure matches real SGLang continuous batching.
      - `FINISH` (`common.py:441-507`): optional output KV `checkpoint` with
        `split_prompt_priority`, then `dec_lock_ref` strictly AFTER checkpoint.
    """
    config.validate()
    turns = dataset.all_turns()
    if not turns:
        return SimulationResult(
            policy=config.eviction_policy,
            capacity_tokens=config.capacity_tokens,
            page_size=config.page_size,
            num_requests=0,
            total_input_tokens=0,
            total_aligned_tokens=0,
            total_cached_tokens=0,
            total_evicted_tokens=0,
            prefix_cache_hit_rate=0.0,
            aligned_cache_hit_rate=0.0,
            peak_cached_tokens=0,
            peak_protected_tokens=0,
            capacity_overflow_events=0,
            mean_request_hit_rate=0.0,
            total_recompute_tokens=0,
            queued_requests=0,
        )

    _, first_unit_tokens = turns[0].packed_key_view()
    sim = RadixCacheSimulator(config=config, unit_tokens=first_unit_tokens)

    # Event kinds: 0 = FINISH, 1 = DECODE_STEP, 2 = PREFILL_CHUNK/DONE, 3 = ARRIVAL
    events: List[Tuple[float, int, int, Any]] = []
    for turn in turns:
        heapq.heappush(events, (turn.arrival_offset_s, 3, turn.turn_id, turn))

    waiting_queue: deque[TraceTurn] = deque()
    # Online causal per-session EWMA of main-agent inter-turn tool delays
    session_last_finish: Dict[str, float] = {}
    session_ewma_delay: Dict[str, float] = {}

    records: List[RequestSimRecord] = []
    total_input_tokens = 0
    total_aligned_tokens = 0
    total_cached_tokens = 0
    total_evicted_tokens = 0
    sum_req_hit_rate = 0.0
    num_completed = 0
    peak_cached_tokens = 0
    peak_protected_tokens = 0
    overflow_events = 0
    queued_requests = 0

    inflight_uninserted_tokens = 0
    active_inflight_count = 0

    def _effective_pool_used() -> int:
        return sim.total_cached_tokens + inflight_uninserted_tokens

    def _max_match_tokens(turn: TraceTurn, aligned_prompt_tokens: int) -> int:
        if not config.match_max_minus_one:
            return aligned_prompt_tokens
        if turn.input_tokens <= 1:
            return 0
        return ((turn.input_tokens - 1) // config.page_size) * config.page_size

    def _evict_for(needed: int, now_t: float) -> int:
        nonlocal total_evicted_tokens, overflow_events
        if needed <= 0:
            return 0
        used = _effective_pool_used()
        if used + needed <= config.capacity_tokens:
            return 0
        evicted = sim.evict((used + needed) - config.capacity_tokens, now_wall_s=now_t)
        total_evicted_tokens += evicted
        if _effective_pool_used() + needed > config.capacity_tokens:
            overflow_events += 1
        return evicted

    def _schedule_decode_or_finish(
        turn: TraceTurn,
        lock_node: RadixTreeNode,
        aligned_tokens: int,
        trailing_prompt: int,
        now_t: float,
        finish_t: float,
        ewma_delay: float,
    ) -> None:
        nonlocal inflight_uninserted_tokens, peak_cached_tokens, peak_protected_tokens
        if trailing_prompt > 0:
            _evict_for(trailing_prompt, now_t)
            inflight_uninserted_tokens += trailing_prompt

        total_dec = (
            _ceil_align(turn.output_tokens, config.page_size)
            if config.account_inflight_decode_kv
            else 0
        )
        if config.lifecycle_mode == "continuous_batching":
            if config.decode_alloc_steps == 0:
                steps = max(1, total_dec // config.page_size) if total_dec > 0 else 1
            else:
                steps = config.decode_alloc_steps
        else:
            steps = 1
        if total_dec > 0 and steps > 1 and finish_t > now_t:
            step_dt = (finish_t - now_t) / steps
            step_inc = total_dec // steps
            rem = total_dec - step_inc * steps
            heapq.heappush(
                events,
                (
                    now_t + step_dt,
                    1,
                    turn.turn_id,
                    (
                        turn,
                        lock_node,
                        aligned_tokens,
                        trailing_prompt,
                        step_inc,
                        rem,
                        1,
                        steps,
                        step_dt,
                        finish_t,
                        ewma_delay,
                    ),
                ),
            )
        else:
            if total_dec > 0:
                _evict_for(total_dec, now_t)
                inflight_uninserted_tokens += total_dec
            heapq.heappush(
                events,
                (
                    finish_t,
                    0,
                    turn.turn_id,
                    (turn, lock_node, aligned_tokens, trailing_prompt + total_dec, ewma_delay),
                ),
            )
        peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())
        peak_protected_tokens = max(
            peak_protected_tokens, sim.protected_size_ + inflight_uninserted_tokens
        )

    def _admit_turn(turn: TraceTurn, now_t: float) -> bool:
        nonlocal inflight_uninserted_tokens, active_inflight_count
        nonlocal total_input_tokens, total_aligned_tokens, total_cached_tokens
        nonlocal sum_req_hit_rate, num_completed
        nonlocal peak_cached_tokens, peak_protected_tokens

        prompt_mv, unit_tokens = turn.packed_key_view()
        if unit_tokens != sim.unit_tokens:
            raise ValueError(
                f"Mixed unit_tokens in dataset ({sim.unit_tokens} vs {unit_tokens}); "
                "normalize traces to uniform representation before simulation."
            )

        is_sub = turn.subagent_id is not None
        ewma_delay = session_ewma_delay.get(turn.session_id, 0.0)
        if not is_sub and turn.session_id in session_last_finish:
            obs_delay = max(0.0, now_t - session_last_finish[turn.session_id])
            ewma_delay = obs_delay if ewma_delay <= 0.0 else (0.5 * obs_delay + 0.5 * ewma_delay)
            session_ewma_delay[turn.session_id] = ewma_delay

        aligned_seq = sim._align_key(prompt_mv)
        aligned_tokens = len(aligned_seq) * unit_tokens
        phys_prompt_tokens = (
            _ceil_align(turn.input_tokens, config.page_size)
            if config.ceil_align_physical_alloc
            else aligned_tokens
        )
        max_match = _max_match_tokens(turn, aligned_tokens)

        matched_tokens, matched_node = sim.match_prefix(
            prompt_mv,
            now_t,
            max_tokens=max_match,
            session_id=turn.session_id,
            is_subagent=is_sub,
            session_ewma_delay_s=ewma_delay,
        )
        uncached_prompt = max(0, phys_prompt_tokens - matched_tokens)

        # CRITICAL SGLang invariant (`prefill_admission.py:1215,1527`):
        # Lock matched prefix BEFORE any eviction so a request NEVER evicts its own prefix!
        sim.inc_lock_ref(matched_node)

        if (
            config.enable_admission_queue
            and active_inflight_count > 0
            and phys_prompt_tokens <= config.capacity_tokens
        ):
            if sim.protected_size_ + inflight_uninserted_tokens + uncached_prompt > config.capacity_tokens:
                sim.dec_lock_ref(matched_node)
                return False

        finish_t = now_t + max(0.0, turn.api_time_s)
        evicted_now = 0

        if config.lifecycle_mode == "atomic_arrival":
            evicted_now = _evict_for(uncached_prompt, now_t)
            active_inflight_count += 1
            _, prompt_node = sim.insert(
                aligned_seq,
                now_t,
                priority=turn.priority,
                inserted_len_tokens=matched_tokens,
                session_id=turn.session_id,
                is_subagent=is_sub,
                session_ewma_delay_s=ewma_delay,
            )
            sim.inc_lock_ref(prompt_node)
            sim.dec_lock_ref(matched_node)
            trailing = max(0, phys_prompt_tokens - aligned_tokens)
            _schedule_decode_or_finish(
                turn, prompt_node, aligned_tokens, trailing, now_t, finish_t, ewma_delay
            )
        elif config.lifecycle_mode == "three_phase" or config.chunked_prefill_size <= 0:
            evicted_now = _evict_for(uncached_prompt, now_t)
            active_inflight_count += 1
            inflight_uninserted_tokens += uncached_prompt
            ttft = (
                min(turn.ttft_s, max(0.0, turn.api_time_s))
                if (turn.ttft_s is not None and turn.ttft_s >= 0.0)
                else max(0.0, turn.api_time_s) * config.default_prefill_fraction
            )
            heapq.heappush(
                events,
                (
                    now_t + ttft,
                    2,
                    turn.turn_id,
                    (
                        turn,
                        matched_node,
                        matched_tokens,
                        phys_prompt_tokens,
                        uncached_prompt,
                        aligned_tokens,
                        phys_prompt_tokens,
                        0.0,
                        finish_t,
                        ewma_delay,
                    ),
                ),
            )
        else:
            # SGLang continuous batching with `--chunked-prefill-size`
            chunk_sz = config.chunked_prefill_size
            first_chunk = min(uncached_prompt, chunk_sz)
            evicted_now = _evict_for(first_chunk, now_t)
            active_inflight_count += 1
            inflight_uninserted_tokens += first_chunk

            ttft = (
                min(turn.ttft_s, max(0.0, turn.api_time_s))
                if (turn.ttft_s is not None and turn.ttft_s >= 0.0)
                else max(0.0, turn.api_time_s) * config.default_prefill_fraction
            )
            n_chunks = max(1, (uncached_prompt + chunk_sz - 1) // chunk_sz)
            chunk_dt = ttft / n_chunks
            heapq.heappush(
                events,
                (
                    now_t + chunk_dt,
                    2,
                    turn.turn_id,
                    (
                        turn,
                        matched_node,
                        matched_tokens,
                        matched_tokens + first_chunk,
                        first_chunk,
                        aligned_tokens,
                        phys_prompt_tokens,
                        chunk_dt,
                        finish_t,
                        ewma_delay,
                    ),
                ),
            )

        total_input_tokens += turn.input_tokens
        total_aligned_tokens += aligned_tokens
        total_cached_tokens += matched_tokens
        num_completed += 1
        if turn.input_tokens > 0:
            sum_req_hit_rate += matched_tokens / turn.input_tokens
        peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())
        peak_protected_tokens = max(
            peak_protected_tokens, sim.protected_size_ + inflight_uninserted_tokens
        )

        if collect_per_request:
            records.append(
                RequestSimRecord(
                    turn_id=turn.turn_id,
                    session_id=turn.session_id,
                    subagent_id=turn.subagent_id,
                    arrival_offset_s=turn.arrival_offset_s,
                    finish_offset_s=finish_t,
                    input_tokens=turn.input_tokens,
                    aligned_tokens=aligned_tokens,
                    matched_tokens=matched_tokens,
                    evicted_tokens=evicted_now,
                    queue_wait_s=max(0.0, now_t - turn.arrival_offset_s),
                )
            )
        return True

    while events:
        event_t, kind, _turn_id, payload = heapq.heappop(events)

        if kind == 3:
            # ARRIVAL
            turn: TraceTurn = payload
            if waiting_queue:
                waiting_queue.append(turn)
                queued_requests += 1
            elif not _admit_turn(turn, event_t):
                waiting_queue.append(turn)
                queued_requests += 1
            continue

        if kind == 2:
            # PREFILL_CHUNK / PREFILL_DONE (`scheduler.py:4858-4862` + `batch_result_processor.py:575-586`)
            (
                turn,
                lock_node,
                inserted_so_far,
                computed_tokens,
                held_chunk_tokens,
                aligned_tokens,
                phys_prompt_tokens,
                chunk_dt,
                finish_t,
                ewma_delay,
            ) = payload
            inflight_uninserted_tokens = max(0, inflight_uninserted_tokens - held_chunk_tokens)

            prompt_mv, _ = turn.packed_key_view()
            commit_tokens = min(
                aligned_tokens, (computed_tokens // config.page_size) * config.page_size
            )
            commit_units = commit_tokens // sim.unit_tokens
            is_sub = turn.subagent_id is not None

            _, new_lock = sim.insert(
                prompt_mv[:commit_units],
                event_t,
                priority=turn.priority,
                inserted_len_tokens=inserted_so_far,
                session_id=turn.session_id,
                is_subagent=is_sub,
                session_ewma_delay_s=ewma_delay,
            )
            sim.inc_lock_ref(new_lock)
            sim.dec_lock_ref(lock_node)

            if computed_tokens < phys_prompt_tokens and config.chunked_prefill_size > 0:
                next_chunk = min(phys_prompt_tokens - computed_tokens, config.chunked_prefill_size)
                _evict_for(next_chunk, event_t)
                inflight_uninserted_tokens += next_chunk
                heapq.heappush(
                    events,
                    (
                        min(event_t + chunk_dt, finish_t),
                        2,
                        turn.turn_id,
                        (
                            turn,
                            new_lock,
                            commit_tokens,
                            computed_tokens + next_chunk,
                            next_chunk,
                            aligned_tokens,
                            phys_prompt_tokens,
                            chunk_dt,
                            finish_t,
                            ewma_delay,
                        ),
                    ),
                )
            else:
                trailing = max(0, phys_prompt_tokens - aligned_tokens)
                _schedule_decode_or_finish(
                    turn, new_lock, aligned_tokens, trailing, event_t, finish_t, ewma_delay
                )
            continue

        if kind == 1:
            # DECODE_STEP: progressive decode KV page allocation
            (
                turn,
                lock_node,
                aligned_tokens,
                held_so_far,
                step_inc,
                rem,
                step_idx,
                total_steps,
                step_dt,
                finish_t,
                ewma_delay,
            ) = payload
            inc = step_inc + (rem if step_idx == total_steps else 0)
            if inc > 0:
                _evict_for(inc, event_t)
                inflight_uninserted_tokens += inc
                held_so_far += inc
            peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())
            peak_protected_tokens = max(
                peak_protected_tokens, sim.protected_size_ + inflight_uninserted_tokens
            )
            if step_idx < total_steps:
                heapq.heappush(
                    events,
                    (
                        min(event_t + step_dt, finish_t),
                        1,
                        turn.turn_id,
                        (
                            turn,
                            lock_node,
                            aligned_tokens,
                            held_so_far,
                            step_inc,
                            rem,
                            step_idx + 1,
                            total_steps,
                            step_dt,
                            finish_t,
                            ewma_delay,
                        ),
                    ),
                )
            else:
                heapq.heappush(
                    events,
                    (
                        finish_t,
                        0,
                        turn.turn_id,
                        (turn, lock_node, aligned_tokens, held_so_far, ewma_delay),
                    ),
                )
            continue

        # kind == 0: FINISH (`mem_cache/common.py:441-507` release_kv_cache)
        turn, lock_node, aligned_tokens, decode_hold, ewma_delay = payload
        inflight_uninserted_tokens = max(0, inflight_uninserted_tokens - decode_hold)
        is_sub = turn.subagent_id is not None

        if config.include_output_kv and turn.output_tokens > 0:
            prompt_mv, _ = turn.packed_key_view()
            full_mv, _ = _turn_key_with_optional_output(turn, True)
            full_aligned = sim._align_key(full_mv)
            full_aligned_tokens = len(full_aligned) * sim.unit_tokens
            extra_needed = max(0, full_aligned_tokens - aligned_tokens)
            if extra_needed > 0:
                _evict_for(extra_needed, event_t)
                sim.checkpoint_prompt_and_output(
                    prompt_mv,
                    full_mv,
                    event_t,
                    priority=turn.priority,
                    inserted_len_tokens=aligned_tokens,
                    split_prompt_priority=config.split_prompt_priority,
                    session_id=turn.session_id,
                    is_subagent=is_sub,
                    session_ewma_delay_s=ewma_delay,
                )

        # Unlock strictly AFTER checkpoint (`common.py:482-498`)
        sim.dec_lock_ref(lock_node)
        active_inflight_count = max(0, active_inflight_count - 1)
        if not is_sub:
            session_last_finish[turn.session_id] = event_t

        peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())
        peak_protected_tokens = max(
            peak_protected_tokens, sim.protected_size_ + inflight_uninserted_tokens
        )

        while waiting_queue:
            nxt = waiting_queue[0]
            if _admit_turn(nxt, event_t):
                waiting_queue.popleft()
            else:
                break

    hit_rate = (total_cached_tokens / total_input_tokens) if total_input_tokens > 0 else 0.0
    aligned_hit_rate = (
        (total_cached_tokens / total_aligned_tokens) if total_aligned_tokens > 0 else 0.0
    )
    mean_req_hr = (sum_req_hit_rate / num_completed) if num_completed > 0 else 0.0
    return SimulationResult(
        policy=config.eviction_policy,
        capacity_tokens=config.capacity_tokens,
        page_size=config.page_size,
        num_requests=num_completed,
        total_input_tokens=total_input_tokens,
        total_aligned_tokens=total_aligned_tokens,
        total_cached_tokens=total_cached_tokens,
        total_evicted_tokens=total_evicted_tokens,
        prefix_cache_hit_rate=hit_rate,
        aligned_cache_hit_rate=aligned_hit_rate,
        peak_cached_tokens=peak_cached_tokens,
        peak_protected_tokens=peak_protected_tokens,
        capacity_overflow_events=overflow_events,
        per_request=records,
        mean_request_hit_rate=mean_req_hr,
        total_recompute_tokens=max(0, total_input_tokens - total_cached_tokens),
        queued_requests=queued_requests,
    )
