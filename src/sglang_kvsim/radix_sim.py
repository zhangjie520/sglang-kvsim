"""Pure-CPU discrete-event Radix KV Cache simulator aligned with SGLang semantics."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sglang_kvsim.schema import TraceDataset, TraceTurn


@dataclass
class SimConfig:
    """Configuration for pure-CPU offline KV cache simulation."""

    capacity_tokens: int
    eviction_policy: str = "lru"
    page_size: int = 64
    slru_protected_threshold: int = 2
    tlru_threshold_tokens: int = 0
    tlru_next_prompt_estimate_tokens: int = 0
    include_output_kv: bool = False
    split_prompt_priority: bool = False

    def validate(self) -> None:
        if self.capacity_tokens <= 0:
            raise ValueError(f"capacity_tokens must be positive, got {self.capacity_tokens}")
        if self.page_size <= 0:
            raise ValueError(f"page_size must be positive, got {self.page_size}")
        policy = self.eviction_policy.lower()
        if policy not in {"lru", "slru", "tlru", "priority"}:
            raise ValueError(
                f"Unsupported eviction_policy={self.eviction_policy!r}; "
                "expected one of 'lru', 'slru', 'tlru', 'priority'."
            )


class RadixTreeNode:
    """Radix tree node mirroring SGLang `TreeNode` + `UnifiedTreeNode` TLRU metadata."""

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
    )

    def __init__(
        self,
        node_id: int,
        key: Tuple[int, ...] = (),
        unit_tokens: int = 1,
        priority: int = 0,
        now: float = 0.0,
    ) -> None:
        self.id = node_id
        self.key = key
        self.unit_tokens = unit_tokens
        self.children: Dict[Tuple[int, ...], RadixTreeNode] = {}
        self.parent: Optional[RadixTreeNode] = None
        self.lock_ref = 0
        self.last_access_time = now
        self.creation_time = now
        self.hit_count = 0
        self.priority = priority
        self.evicted = False
        self._tlru_cached_prefix_len = 0
        self._tlru_history_len = 0

    @property
    def token_len(self) -> int:
        return len(self.key) * self.unit_tokens


def _common_prefix_len(a: Tuple[int, ...], b: Tuple[int, ...], step: int) -> int:
    limit = min(len(a), len(b))
    matched = 0
    while matched + step <= limit and a[matched : matched + step] == b[matched : matched + step]:
        matched += step
    return matched


class _PolicyRanker:
    """Exact priority tuple calculators mirroring `sglang/srt/mem_cache/evict_policy.py`."""

    def __init__(self, cfg: SimConfig) -> None:
        self.policy = cfg.eviction_policy.lower()
        self.slru_threshold = cfg.slru_protected_threshold
        self.tlru_threshold = cfg.tlru_threshold_tokens
        self.tlru_next_est = cfg.tlru_next_prompt_estimate_tokens

    def priority_key(self, node: RadixTreeNode) -> Tuple[Any, ...]:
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
        raise ValueError(f"Unsupported policy: {self.policy}")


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
        self.reset()

    def _alloc_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def reset(self) -> None:
        self._next_node_id = 0
        self.root_node = RadixTreeNode(
            node_id=self._alloc_id(),
            key=(),
            unit_tokens=self.unit_tokens,
            priority=-(1 << 62),
            now=0.0,
        )
        self.root_node.lock_ref = 1
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self.evictable_leaves: set[RadixTreeNode] = set()

    @property
    def total_cached_tokens(self) -> int:
        return self.evictable_size_ + self.protected_size_

    def _align_key(self, raw_seq: Sequence[int]) -> Tuple[int, ...]:
        aligned_units = (len(raw_seq) // self.units_per_page) * self.units_per_page
        return tuple(raw_seq[:aligned_units])

    def _child_key(self, key: Tuple[int, ...]) -> Tuple[int, ...]:
        return key[: self.units_per_page]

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
        for child in node.children.values():
            if not child.evicted:
                self.evictable_leaves.discard(node)
                return
        self.evictable_leaves.add(node)

    def _split_node(
        self, child: RadixTreeNode, split_units: int, access_time: float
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
            now=access_time,
        )
        new_node.hit_count = child.hit_count
        new_node.lock_ref = child.lock_ref
        new_node.creation_time = child.creation_time
        new_node.parent = parent
        new_node.children[self._child_key(suffix_key)] = child

        child.parent = new_node
        child.key = suffix_key
        parent.children[self._child_key(prefix_key)] = new_node

        # Exact TLRU inheritance from `unified_tree_core.py:1673-1676`
        new_node._tlru_cached_prefix_len = parent._tlru_cached_prefix_len + new_node.token_len
        new_node._tlru_history_len = child._tlru_history_len

        self._update_leaf_status(new_node)
        self._update_leaf_status(child)
        return new_node

    def match_prefix(
        self, raw_seq: Sequence[int], access_time: float
    ) -> Tuple[int, RadixTreeNode]:
        """Match longest cached prefix and return `(matched_tokens, last_node)`."""
        key = self._align_key(raw_seq)
        if not key:
            return 0, self.root_node

        node = self.root_node
        node.last_access_time = access_time
        matched_tokens = 0
        ck = self._child_key(key)

        while key and ck in node.children:
            child = node.children[ck]
            child.last_access_time = access_time
            prefix_units = _common_prefix_len(child.key, key, self.units_per_page)
            if prefix_units < len(child.key):
                new_node = self._split_node(child, prefix_units, access_time)
                matched_tokens += new_node.token_len
                node = new_node
                break
            matched_tokens += child.token_len
            node = child
            key = key[prefix_units:]
            if key:
                ck = self._child_key(key)

        return matched_tokens, node

    def insert(
        self,
        raw_seq: Sequence[int],
        access_time: float,
        *,
        priority: int = 0,
        inserted_len_tokens: int = 0,
    ) -> Tuple[int, RadixTreeNode]:
        """Insert aligned key into tree and return `(prefix_hit_tokens, last_node)`."""
        key = self._align_key(raw_seq)
        node = self.root_node
        node.last_access_time = access_time
        node.priority = max(node.priority, priority)
        if not key:
            return 0, node

        ck = self._child_key(key)
        total_prefix_tokens = 0

        while key and ck in node.children:
            child = node.children[ck]
            child.last_access_time = access_time
            prefix_units = _common_prefix_len(child.key, key, self.units_per_page)
            prefix_tokens = prefix_units * self.unit_tokens
            total_prefix_tokens += prefix_tokens
            key = key[prefix_units:]

            if prefix_units < len(child.key):
                new_node = self._split_node(child, prefix_units, access_time)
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
                now=access_time,
            )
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

    def evict(self, num_tokens: int) -> int:
        """Evict at least `num_tokens` from evictable leaves using active policy."""
        if num_tokens <= 0 or not self.evictable_leaves:
            return 0

        eviction_heap = [
            (self._ranker.priority_key(leaf), leaf) for leaf in self.evictable_leaves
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

            if len(parent.children) == 0 and parent.lock_ref == 0 and parent is not self.root_node:
                heapq.heappush(eviction_heap, (self._ranker.priority_key(parent), parent))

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

    @property
    def hit_rate(self) -> float:
        return (self.matched_tokens / self.input_tokens) if self.input_tokens > 0 else 0.0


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


def _turn_key_with_optional_output(turn: TraceTurn, include_output_kv: bool) -> Tuple[List[int], int]:
    seq, unit_tokens = turn.key_sequence()
    if not include_output_kv or turn.output_tokens <= 0:
        return list(seq), unit_tokens
    n_out_units = turn.output_tokens // unit_tokens
    if n_out_units <= 0:
        return list(seq), unit_tokens
    # Deterministic synthetic block IDs for output KV slots when modeling decode tail
    out_base = 9_000_000_000_000 + turn.turn_id * 1_000_000
    return list(seq) + [out_base + i for i in range(n_out_units)], unit_tokens


def simulate_dataset(dataset: TraceDataset, config: SimConfig) -> SimulationResult:
    """Run pure-CPU discrete-event KV cache simulation over a `TraceDataset`.

    Models concurrent arrival/completion windows `[t_arrival, t_arrival + api_time_s]`
    with SGLang-style `lock_ref` protection while inflight, exact page alignment,
    eviction on allocation pressure, and per-request prefix hit tracking.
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
        )

    _, first_unit_tokens = turns[0].key_sequence()
    sim = RadixCacheSimulator(config=config, unit_tokens=first_unit_tokens)

    # Event heap tuples: (time_s, kind_order, turn_id, payload)
    # kind_order: 0 = FINISH (free lock first on exact ties), 1 = ARRIVAL
    events: List[Tuple[float, int, int, Any]] = []
    for turn in turns:
        heapq.heappush(events, (turn.arrival_offset_s, 1, turn.turn_id, turn))

    active_locks: Dict[int, RadixTreeNode] = {}
    records: List[RequestSimRecord] = []
    total_input_tokens = 0
    total_aligned_tokens = 0
    total_cached_tokens = 0
    total_evicted_tokens = 0
    peak_cached_tokens = 0
    peak_protected_tokens = 0
    overflow_events = 0

    while events:
        event_t, kind, turn_id, payload = heapq.heappop(events)
        if kind == 0:
            turn, lock_node = payload
            full_seq, _ = _turn_key_with_optional_output(turn, config.include_output_kv)
            sim.dec_lock_ref(lock_node)
            if config.include_output_kv and len(full_seq) > len(turn.key_sequence()[0]):
                prompt_aligned = (len(turn.key_sequence()[0]) // sim.units_per_page) * sim.units_per_page * sim.unit_tokens
                extra_needed = (len(full_seq) // sim.units_per_page) * sim.units_per_page * sim.unit_tokens - prompt_aligned
                if extra_needed > 0 and sim.total_cached_tokens + extra_needed > config.capacity_tokens:
                    evicted = sim.evict((sim.total_cached_tokens + extra_needed) - config.capacity_tokens)
                    total_evicted_tokens += evicted
                _, lock_node = sim.insert(
                    full_seq,
                    event_t,
                    priority=turn.priority,
                    inserted_len_tokens=prompt_aligned,
                )
            active_locks.pop(turn_id, None)
            peak_cached_tokens = max(peak_cached_tokens, sim.total_cached_tokens)
            peak_protected_tokens = max(peak_protected_tokens, sim.protected_size_)
            continue

        turn = payload
        raw_seq, unit_tokens = turn.key_sequence()
        if unit_tokens != sim.unit_tokens:
            raise ValueError(
                f"Mixed unit_tokens in dataset ({sim.unit_tokens} vs {unit_tokens}); "
                "normalize traces to uniform representation before simulation."
            )

        aligned_seq = sim._align_key(raw_seq)
        aligned_tokens = len(aligned_seq) * unit_tokens
        matched_tokens, _ = sim.match_prefix(aligned_seq, event_t)
        new_needed = max(0, aligned_tokens - matched_tokens)

        evicted_now = 0
        if sim.total_cached_tokens + new_needed > config.capacity_tokens:
            need_evict = (sim.total_cached_tokens + new_needed) - config.capacity_tokens
            evicted_now = sim.evict(need_evict)
            total_evicted_tokens += evicted_now
            if sim.total_cached_tokens + new_needed > config.capacity_tokens:
                overflow_events += 1

        # Re-match after eviction? No — matched_tokens prefix was either retained or not yet locked;
        # locking immediately protects the matched prefix + newly inserted KV tokens.
        _, last_node = sim.insert(
            aligned_seq,
            event_t,
            priority=turn.priority,
            inserted_len_tokens=0,
        )
        if config.split_prompt_priority and aligned_tokens > 0:
            # Mirror `radix_cache.py:570-586` optional prompt boundary boost
            sim.insert(
                aligned_seq,
                event_t,
                priority=min(turn.priority + 1, (1 << 62)),
                inserted_len_tokens=aligned_tokens,
            )

        sim.inc_lock_ref(last_node)
        active_locks[turn.turn_id] = last_node

        finish_t = event_t + max(0.0, turn.api_time_s)
        heapq.heappush(events, (finish_t, 0, turn.turn_id, (turn, last_node)))

        total_input_tokens += turn.input_tokens
        total_aligned_tokens += aligned_tokens
        total_cached_tokens += matched_tokens
        peak_cached_tokens = max(peak_cached_tokens, sim.total_cached_tokens)
        peak_protected_tokens = max(peak_protected_tokens, sim.protected_size_)

        records.append(
            RequestSimRecord(
                turn_id=turn.turn_id,
                session_id=turn.session_id,
                subagent_id=turn.subagent_id,
                arrival_offset_s=event_t,
                finish_offset_s=finish_t,
                input_tokens=turn.input_tokens,
                aligned_tokens=aligned_tokens,
                matched_tokens=matched_tokens,
                evicted_tokens=evicted_now,
            )
        )

    hit_rate = (total_cached_tokens / total_input_tokens) if total_input_tokens > 0 else 0.0
    aligned_hit_rate = (total_cached_tokens / total_aligned_tokens) if total_aligned_tokens > 0 else 0.0
    return SimulationResult(
        policy=config.eviction_policy,
        capacity_tokens=config.capacity_tokens,
        page_size=config.page_size,
        num_requests=len(records),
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
    )
