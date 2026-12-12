"""Pure-Python CPU Reference Oracle executing verbatim upstream SGLang RadixCache & EvictionStrategy.

Loads upstream `sglang/srt/mem_cache/evict_policy.py` and `radix_cache.py` directly from
a local SGLang checkout (e.g., `vendor/sglang`) without requiring PyTorch or CUDA, and
provides two independent verification tiers:

1. `UpstreamSGLangRadixOracle` (Tier 1): Verbatim upstream `RadixCache` + `evict_policy.py`
   (`LRUStrategy`, `SLRUStrategy`, `TLRUStrategy` + `UnifiedTreeCore` TLRU metadata hooks,
   `PriorityStrategy`) executing the exact SGLang 3-phase KV cache lifecycle.
2. `ContinuousBatchingSGLangOracle` (Tier 2): Full tick-by-tick continuous-batching
   scheduler driving verbatim upstream `RadixCache` with chunked prefill
   (`chunked_prefill_size=8192`), intermediate prefill checkpoints, incremental decode KV
   allocation, `fill_ids[:-1]` lookup cap, and FCFS waiting queue admission control.
"""

from __future__ import annotations

import array
import functools
import heapq
import importlib.util
import sys
import types
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sglang_kvsim.radix_sim import SimConfig
from sglang_kvsim.schema import TraceDataset, TraceTurn


def _default_sglang_root() -> Optional[Path]:
    """Locate vendored SGLang checkout relative to repository root."""
    here = Path(__file__).resolve()
    for parent in (here.parents[2], here.parents[3], Path.cwd()):
        cand = parent / "vendor" / "sglang" / "python" / "sglang" / "srt" / "mem_cache"
        if (cand / "radix_cache.py").is_file() and (cand / "evict_policy.py").is_file():
            return parent / "vendor" / "sglang"
    return None


class _FakeTensor:
    """Minimal pure-Python 1-D int64 tensor shim sufficient for upstream `RadixCache`."""

    __slots__ = ("_data",)

    def __init__(self, data: Sequence[int] | array.array) -> None:
        if isinstance(data, array.array) and data.typecode == "q":
            self._data = data
        else:
            self._data = array.array("q", data)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            return _FakeTensor(self._data[idx])
        return self._data[idx]

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(array.array("q", self._data))

    def to(self, dtype: Any = None, copy: bool = False) -> "_FakeTensor":
        return self.clone() if copy else self

    def tolist(self) -> List[int]:
        return self._data.tolist()


class _FakeIInfo:
    max = (1 << 63) - 1
    min = -(1 << 63)


def _load_upstream_sglang_modules(sglang_root: Path) -> Tuple[Any, Any]:
    """Dynamically load verbatim upstream `evict_policy.py` and `radix_cache.py` on CPU."""
    mem_cache_dir = sglang_root / "python" / "sglang" / "srt" / "mem_cache"
    evict_path = mem_cache_dir / "evict_policy.py"
    radix_path = mem_cache_dir / "radix_cache.py"
    if not evict_path.is_file() or not radix_path.is_file():
        raise FileNotFoundError(
            f"Upstream SGLang files not found under {mem_cache_dir}"
        )

    # Save any pre-existing modules so we leave global sys.modules clean after loading
    saved_modules: Dict[str, Any] = {}
    injected_names: List[str] = []

    def _inject(name: str, mod: types.ModuleType) -> None:
        if name in sys.modules:
            saved_modules[name] = sys.modules[name]
        else:
            injected_names.append(name)
        sys.modules[name] = mod

    try:
        # 1. Load verbatim upstream `evict_policy.py` (zero third-party runtime deps)
        ep_spec = importlib.util.spec_from_file_location(
            "_upstream_sglang_evict_policy", evict_path
        )
        assert ep_spec is not None and ep_spec.loader is not None
        evict_mod = importlib.util.module_from_spec(ep_spec)
        ep_spec.loader.exec_module(evict_mod)

        # 2. Construct lightweight CPU stubs strictly for `radix_cache.py` top-level imports
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
        fake_torch.device = str  # type: ignore[attr-defined]
        fake_torch.int64 = int  # type: ignore[attr-defined]
        fake_torch.iinfo = lambda _dt: _FakeIInfo()  # type: ignore[attr-defined]
        fake_torch.empty = lambda shape, dtype=None, device=None: _FakeTensor(  # type: ignore[attr-defined]
            [0] * (shape[0] if isinstance(shape, tuple) else int(shape))
        )
        fake_torch.cat = lambda seqs, dim=0: _FakeTensor(  # type: ignore[attr-defined]
            array.array("q", (x for t in seqs for x in t._data))
        )
        _inject("torch", fake_torch)

        # Stub package hierarchy for `sglang.*`
        for pkg in (
            "sglang",
            "sglang.srt",
            "sglang.srt.layers",
            "sglang.srt.layers.cp",
            "sglang.srt.managers",
            "sglang.srt.mem_cache",
            "sglang.srt.mem_cache.cpp_utils",
            "sglang.srt.multimodal",
            "sglang.srt.multimodal.cache",
            "sglang.srt.utils",
        ):
            _inject(pkg, types.ModuleType(pkg))

        _inject("sglang.srt.mem_cache.evict_policy", evict_mod)

        # cache_init_params
        cip_mod = types.ModuleType("sglang.srt.mem_cache.cache_init_params")

        @dataclass
        class CacheInitParams:
            disable: bool = False
            req_to_token_pool: Any = None
            token_to_kv_pool_allocator: Any = None
            page_size: int = 1
            is_eagle: bool = False
            eviction_policy: str = "lru"
            enable_metrics: bool = False
            enable_kv_cache_events: bool = False
            chunked_prefill_size: int = 8192

        cip_mod.CacheInitParams = CacheInitParams  # type: ignore[attr-defined]
        _inject("sglang.srt.mem_cache.cache_init_params", cip_mod)

        # layers.cp.base
        cp_mod = types.ModuleType("sglang.srt.layers.cp.base")
        cp_mod.get_cp_strategy = lambda: None  # type: ignore[attr-defined]
        cp_mod.is_cp_sharded_padded = lambda *_a, **_kw: False  # type: ignore[attr-defined]
        _inject("sglang.srt.layers.cp.base", cp_mod)

        # managers.mm_cache_proof
        mm_mod = types.ModuleType("sglang.srt.managers.mm_cache_proof")
        mm_mod.is_mm_page_proof_namespace = lambda _x: False  # type: ignore[attr-defined]
        _inject("sglang.srt.managers.mm_cache_proof", mm_mod)

        # mem_cache.base_prefix_cache
        bpc_mod = types.ModuleType("sglang.srt.mem_cache.base_prefix_cache")

        class _FlexStruct:
            def __init__(self, **kwargs: Any) -> None:
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class MatchPrefixParams(_FlexStruct):
            def __init__(self, key: Any, **kwargs: Any) -> None:
                super().__init__(key=key, **kwargs)

        class MatchResult(_FlexStruct):
            def __init__(
                self,
                device_indices: Any = None,
                last_device_node: Any = None,
                last_host_node: Any = None,
                device_prefix_len: int = 0,
                **kwargs: Any,
            ) -> None:
                super().__init__(
                    device_indices=device_indices,
                    last_device_node=last_device_node,
                    last_host_node=last_host_node,
                    device_prefix_len=device_prefix_len,
                    **kwargs,
                )

        class InsertParams(_FlexStruct):
            def __init__(
                self,
                key: Any = None,
                value: Any = None,
                chunked: bool = False,
                priority: int = 0,
                inserted_len: int = 0,
                **kwargs: Any,
            ) -> None:
                super().__init__(
                    key=key,
                    value=value,
                    chunked=chunked,
                    priority=priority,
                    inserted_len=inserted_len,
                    **kwargs,
                )

        class InsertResult(_FlexStruct):
            def __init__(self, prefix_len: int = 0, **kwargs: Any) -> None:
                super().__init__(prefix_len=prefix_len, **kwargs)

        class EvictParams(_FlexStruct):
            def __init__(self, num_tokens: int = 0, **kwargs: Any) -> None:
                super().__init__(num_tokens=num_tokens, **kwargs)

        class EvictResult(_FlexStruct):
            def __init__(self, num_tokens_evicted: int = 0, **kwargs: Any) -> None:
                super().__init__(num_tokens_evicted=num_tokens_evicted, **kwargs)

        class IncLockRefResult(_FlexStruct):
            def __init__(self, delta: int = 0, **kwargs: Any) -> None:
                super().__init__(delta=delta, **kwargs)

        class DecLockRefParams(_FlexStruct):
            def __init__(self, node: Any = None, **kwargs: Any) -> None:
                super().__init__(node=node, **kwargs)

        class DecLockRefResult(_FlexStruct):
            def __init__(self, delta: int = 0, **kwargs: Any) -> None:
                super().__init__(delta=delta, **kwargs)

        class BasePrefixCache:
            def __init__(self, params: Any = None) -> None:
                self.disable = getattr(params, "disable", False)
                self.page_size = getattr(params, "page_size", 1)
                self.device = "cpu"
                self.evicted_iteration = 0
                self.evict_time_iteration = 0.0

            def update_eviction_metrics(self, num_evicted: int, start_time: float) -> None:
                pass

        bpc_mod.BasePrefixCache = BasePrefixCache  # type: ignore[attr-defined]
        bpc_mod.MatchPrefixParams = MatchPrefixParams  # type: ignore[attr-defined]
        bpc_mod.MatchResult = MatchResult  # type: ignore[attr-defined]
        bpc_mod.InsertParams = InsertParams  # type: ignore[attr-defined]
        bpc_mod.InsertResult = InsertResult  # type: ignore[attr-defined]
        bpc_mod.EvictParams = EvictParams  # type: ignore[attr-defined]
        bpc_mod.EvictResult = EvictResult  # type: ignore[attr-defined]
        bpc_mod.IncLockRefResult = IncLockRefResult  # type: ignore[attr-defined]
        bpc_mod.DecLockRefParams = DecLockRefParams  # type: ignore[attr-defined]
        bpc_mod.DecLockRefResult = DecLockRefResult  # type: ignore[attr-defined]
        _inject("sglang.srt.mem_cache.base_prefix_cache", bpc_mod)

        # mem_cache.cpp_utils.native_hash
        nh_mod = types.ModuleType("sglang.srt.mem_cache.cpp_utils.native_hash")
        nh_mod.get_native_hash = functools.singledispatch(lambda _x: None)  # type: ignore[attr-defined]
        nh_mod.get_native_media_hash = functools.singledispatch(lambda _x: None)  # type: ignore[attr-defined]
        _inject("sglang.srt.mem_cache.cpp_utils.native_hash", nh_mod)

        # mem_cache.events
        ev_mod = types.ModuleType("sglang.srt.mem_cache.events")

        class KVCacheEventRecorder:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __getattr__(self, _name: str) -> Any:
                return lambda *args, **kwargs: None

        class LoRANameTable:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        ev_mod.KVCacheEventRecorder = KVCacheEventRecorder  # type: ignore[attr-defined]
        ev_mod.LoRANameTable = LoRANameTable  # type: ignore[attr-defined]
        _inject("sglang.srt.mem_cache.events", ev_mod)

        # mem_cache.utils -> wired directly to verbatim upstream `evict_policy.py`!
        ut_mod = types.ModuleType("sglang.srt.mem_cache.utils")

        def get_eviction_strategy(name: str, policy_config: Any = None, **kwargs: Any) -> Any:
            key = name.lower()
            if key == "lru":
                return evict_mod.LRUStrategy()
            if key == "slru":
                return evict_mod.SLRUStrategy(
                    protected_threshold=kwargs.get("protected_threshold", 2)
                )
            if key == "tlru":
                return evict_mod.TLRUStrategy(
                    threshold=kwargs.get("threshold", 0),
                    next_prompt_estimate=kwargs.get("next_prompt_estimate", 0),
                )
            if key == "priority":
                return evict_mod.PriorityStrategy()
            raise ValueError(f"Unknown upstream eviction strategy: {name}")

        ut_mod.get_eviction_strategy = get_eviction_strategy  # type: ignore[attr-defined]
        ut_mod.split_node_hash_value = lambda h, _s, _p: (None, None)  # type: ignore[attr-defined]
        _inject("sglang.srt.mem_cache.utils", ut_mod)

        # multimodal.cache.prefix_identity
        pi_mod = types.ModuleType("sglang.srt.multimodal.cache.prefix_identity")

        class MediaPrefixIdentity:
            boundaries: Tuple[Any, ...] = ()

            def slice(self, *_a: Any, **_kw: Any) -> "MediaPrefixIdentity":
                return self

            def __bool__(self) -> bool:
                return False

            def __eq__(self, other: object) -> bool:
                return isinstance(other, MediaPrefixIdentity)

            def __hash__(self) -> int:
                return 0

        pi_mod.EMPTY_MEDIA_PREFIX = MediaPrefixIdentity()  # type: ignore[attr-defined]
        pi_mod.MediaPrefixIdentity = MediaPrefixIdentity  # type: ignore[attr-defined]
        _inject("sglang.srt.multimodal.cache.prefix_identity", pi_mod)

        # utils.common
        uc_mod = types.ModuleType("sglang.srt.utils.common")
        uc_mod.ceil_align = lambda x, p: ((x + p - 1) // p) * p if x > 0 else 0  # type: ignore[attr-defined]
        _inject("sglang.srt.utils.common", uc_mod)

        # 3. Load verbatim upstream `radix_cache.py`
        rc_spec = importlib.util.spec_from_file_location(
            "_upstream_sglang_radix_cache", radix_path
        )
        assert rc_spec is not None and rc_spec.loader is not None
        radix_mod = importlib.util.module_from_spec(rc_spec)
        rc_spec.loader.exec_module(radix_mod)
        return evict_mod, radix_mod
    finally:
        for name in injected_names:
            sys.modules.pop(name, None)
        for name, orig in saved_modules.items():
            sys.modules[name] = orig


class _MockKVPoolAllocator:
    """Tracks freed segments for verbatim upstream `RadixCache.evict()`."""

    def __init__(self, page_size: int = 1) -> None:
        self.freed_tokens = 0
        self._next_slot = 1
        self.page_size = page_size
        self.device = "cpu"

    def alloc_dummy(self, length: int) -> _FakeTensor:
        start = self._next_slot
        self._next_slot += length
        return _FakeTensor(range(start, start + length))

    def free_segment(self, indices: Any, start_pos: int = 0) -> None:
        self.freed_tokens += len(indices)

    def free(self, indices: Any) -> None:
        self.freed_tokens += len(indices)


class _UpstreamRadixHarness:
    """Drives verbatim upstream SGLang `RadixCache` + `evict_policy.py` with deterministic clock.

    Patches ONLY `time.monotonic` (for deterministic replay) and attaches upstream
    `UnifiedTreeCore`'s exact TLRU high-water metadata (`unified_tree_core.py:201-220,
    1195-1206, 1669-1676, 1723`) so all 4 official policies (`lru`, `slru`, `tlru`,
    `priority`) execute verbatim upstream `evict_policy.py` priority functions.
    """

    def __init__(
        self,
        evict_mod: Any,
        radix_mod: Any,
        config: SimConfig,
        unit_tokens: int = 64,
    ) -> None:
        self.evict_mod = evict_mod
        self.radix_mod = radix_mod
        self.config = config
        self.unit_tokens = unit_tokens
        self.units_per_page = max(1, config.page_size // unit_tokens)
        self.allocator = _MockKVPoolAllocator(page_size=self.units_per_page)
        self._logical_clock = 0.0

        # Build CacheInitParams via module's own namespace
        params = types.SimpleNamespace(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=self.allocator,
            page_size=self.units_per_page,
            is_eagle=False,
            eviction_policy="lru",
            eviction_policy_config=None,
            enable_metrics=False,
            enable_kv_cache_events=False,
            dynamo_kv_event_format=False,
            kv_event_lora_names=None,
            chunked_prefill_size=8192,
        )
        self.cache = radix_mod.RadixCache(params)

        # Wire verbatim upstream EvictionStrategy from `evict_policy.py`
        pol = config.eviction_policy.lower()
        if pol == "lru":
            self.cache.eviction_strategy = evict_mod.LRUStrategy()
        elif pol == "slru":
            self.cache.eviction_strategy = evict_mod.SLRUStrategy(
                protected_threshold=config.slru_protected_threshold
            )
        elif pol == "tlru":
            # Scale token thresholds cleanly to key unit length (`len(node.key)`)
            self.cache.eviction_strategy = evict_mod.TLRUStrategy(
                threshold=config.tlru_threshold_tokens // unit_tokens,
                next_prompt_estimate=config.tlru_next_prompt_estimate_tokens // unit_tokens,
            )
        elif pol == "priority":
            self.cache.eviction_strategy = evict_mod.PriorityStrategy()
        else:
            raise ValueError(f"Unsupported upstream policy: {pol}")

        # Initialize upstream UnifiedTreeNode TLRU attributes on root
        self.cache.root_node._tlru_cached_prefix_len = 0
        self.cache.root_node._tlru_history_len = 0

        # Wrap upstream `_split_node` to maintain UnifiedTreeCore TLRU metadata + child stamp
        orig_split = self.cache._split_node

        def _tlru_aware_split(key: Any, child: Any, split_len: int) -> Any:
            parent = child.parent
            new_node = orig_split(key, child, split_len)
            new_node._tlru_cached_prefix_len = parent._tlru_cached_prefix_len + len(new_node.key)
            new_node._tlru_history_len = getattr(child, "_tlru_history_len", 0)
            if self.config.use_unified_logical_clock:
                child.last_access_time = new_node.last_access_time
            return new_node

        self.cache._split_node = _tlru_aware_split

    def _tick(self, wall_t: float) -> float:
        if self.config.use_unified_logical_clock:
            self._logical_clock += 1.0
            return self._logical_clock
        return wall_t

    def _with_clock(self, stamp: float, fn: Any) -> Any:
        orig_mono = self.radix_mod.time.monotonic
        self.radix_mod.time.monotonic = lambda: stamp
        try:
            return fn()
        finally:
            self.radix_mod.time.monotonic = orig_mono

    def _update_tlru_from_leaf(self, node: Any) -> None:
        """Maintain exact `unified_tree_core.py:201-220` TLRU prefix & high-water depths."""
        path: List[Any] = []
        cur = node
        while cur is not None:
            path.append(cur)
            cur = cur.parent
        path.reverse()
        running = 0
        for n in path:
            if n is self.cache.root_node:
                n._tlru_cached_prefix_len = 0
                if not hasattr(n, "_tlru_history_len"):
                    n._tlru_history_len = 0
                continue
            running += len(n.key)
            n._tlru_cached_prefix_len = running
            if not hasattr(n, "_tlru_history_len") or n._tlru_history_len < running:
                n._tlru_history_len = running
        # Raise ancestor high-water history_len monotonically
        cur = node.parent
        while cur is not None and getattr(cur, "_tlru_history_len", 0) < running:
            cur._tlru_history_len = running
            cur = cur.parent

    @property
    def total_cached_tokens(self) -> int:
        return (self.cache.evictable_size_ + self.cache.protected_size_) * self.unit_tokens

    @property
    def protected_tokens(self) -> int:
        return self.cache.protected_size_ * self.unit_tokens

    @property
    def evictable_tokens(self) -> int:
        return self.cache.evictable_size_ * self.unit_tokens

    def match_prefix(
        self, seq: Sequence[int], wall_t: float, *, max_tokens: Optional[int] = None
    ) -> Tuple[int, Any]:
        arr = array.array("q", seq)
        limit_units: Optional[int] = None
        if max_tokens is not None:
            limit_units = max(0, max_tokens // self.unit_tokens)
        key = self.radix_mod.RadixKey(arr, limit=limit_units)
        stamp = self._tick(wall_t)
        res = self._with_clock(
            stamp,
            lambda: self.cache.match_prefix(
                self.radix_mod.MatchPrefixParams(key=key)
            ),
        )
        node = res.last_device_node
        if self.config.use_unified_logical_clock and node is not self.cache.root_node:
            cur_time = stamp
            cur = node
            while cur is not None:
                cur.last_access_time = cur_time
                cur_time -= 1e-5
                cur = cur.parent
        matched_units = (
            len(res.device_indices)
            if res.device_indices is not None
            else int(getattr(res, "device_prefix_len", 0) or 0)
        )
        return matched_units * self.unit_tokens, node

    def insert(
        self,
        seq: Sequence[int],
        wall_t: float,
        *,
        priority: int = 0,
        inserted_len_tokens: int = 0,
    ) -> Tuple[int, Any]:
        arr = array.array("q", seq)
        aligned_units = (len(arr) // self.units_per_page) * self.units_per_page
        key = self.radix_mod.RadixKey(arr[:aligned_units])
        val = self.allocator.alloc_dummy(aligned_units)
        stamp = self._tick(wall_t)

        def _do() -> Tuple[int, Any]:
            prefix_units, last_node = self.cache._insert_helper(
                self.cache.root_node,
                key,
                val,
                priority=priority,
                inserted_len=inserted_len_tokens // self.unit_tokens,
            )
            return prefix_units, last_node

        prefix_units, last_node = self._with_clock(stamp, _do)
        self._update_tlru_from_leaf(last_node)
        return prefix_units * self.unit_tokens, last_node

    def inc_lock_ref(self, node: Any) -> int:
        return self.cache.inc_lock_ref(node).delta * self.unit_tokens

    def dec_lock_ref(self, node: Any) -> int:
        res = self.cache.dec_lock_ref(node)
        return (res.delta if hasattr(res, "delta") else int(res)) * self.unit_tokens

    def evict(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        need_units = (num_tokens + self.unit_tokens - 1) // self.unit_tokens
        res = self.cache.evict(self.radix_mod.EvictParams(num_tokens=need_units))
        return res.num_tokens_evicted * self.unit_tokens


@dataclass
class OracleRunResult:
    """Reference hit rates produced by upstream SGLang oracle."""

    oracle_name: str
    policy: str
    capacity_tokens: int
    total_input_tokens: int
    total_cached_tokens: int
    prefix_cache_hit_rate: float
    prometheus_batch_hit_rate: float
    total_evicted_tokens: int
    num_requests: int
    chunk_checkpoints: int = 0


class UpstreamSGLangRadixOracle:
    """Tier 1 Oracle: drives verbatim upstream SGLang `RadixCache` + `evict_policy.py`."""

    def __init__(self, sglang_root: Optional[str | Path] = None) -> None:
        root = Path(sglang_root) if sglang_root else _default_sglang_root()
        if root is None:
            raise FileNotFoundError(
                "Could not locate vendor/sglang checkout; pass `sglang_root` explicitly."
            )
        self.sglang_root = root
        self.evict_mod, self.radix_mod = _load_upstream_sglang_modules(root)

    def simulate(self, dataset: TraceDataset, config: SimConfig) -> OracleRunResult:
        turns = dataset.all_turns()
        if not turns:
            return OracleRunResult(
                oracle_name="upstream_sglang_radix",
                policy=config.eviction_policy,
                capacity_tokens=config.capacity_tokens,
                total_input_tokens=0,
                total_cached_tokens=0,
                prefix_cache_hit_rate=0.0,
                prometheus_batch_hit_rate=0.0,
                total_evicted_tokens=0,
                num_requests=0,
            )

        _, unit_tokens = turns[0].key_sequence()
        harness = _UpstreamRadixHarness(
            self.evict_mod, self.radix_mod, config=config, unit_tokens=unit_tokens
        )

        def _ceil_align(x: int) -> int:
            return ((x + config.page_size - 1) // config.page_size) * config.page_size if x > 0 else 0

        events: List[Tuple[float, int, int, Any]] = []
        for turn in turns:
            heapq.heappush(events, (turn.arrival_offset_s, 2, turn.turn_id, turn))

        inflight_uninserted = 0
        total_in = 0
        total_hit = 0
        total_evicted = 0
        batch_hits: List[float] = []

        while events:
            event_t, kind, _tid, payload = heapq.heappop(events)
            if kind == 2:
                turn: TraceTurn = payload
                seq, _ = turn.key_sequence()
                aligned_tokens = (len(seq) // harness.units_per_page) * harness.units_per_page * unit_tokens
                phys_prompt = _ceil_align(turn.input_tokens) if config.ceil_align_physical_alloc else aligned_tokens
                max_match = (
                    ((turn.input_tokens - 1) // config.page_size) * config.page_size
                    if (config.match_max_minus_one and turn.input_tokens > 1)
                    else (0 if config.match_max_minus_one else aligned_tokens)
                )
                matched, mnode = harness.match_prefix(seq, event_t, max_tokens=max_match)
                harness.inc_lock_ref(mnode)
                new_alloc = max(0, phys_prompt - matched)
                used = harness.total_cached_tokens + inflight_uninserted
                if used + new_alloc > config.capacity_tokens:
                    total_evicted += harness.evict((used + new_alloc) - config.capacity_tokens)

                total_in += turn.input_tokens
                total_hit += matched
                if turn.input_tokens > 0:
                    batch_hits.append(matched / turn.input_tokens)

                finish_t = event_t + max(0.0, turn.api_time_s)
                if config.lifecycle_mode == "atomic_arrival":
                    _, pnode = harness.insert(
                        seq, event_t, priority=turn.priority, inserted_len_tokens=matched
                    )
                    harness.inc_lock_ref(pnode)
                    harness.dec_lock_ref(mnode)
                    dec_hold = _ceil_align(turn.output_tokens) if config.account_inflight_decode_kv else 0
                    if dec_hold > 0:
                        used2 = harness.total_cached_tokens + inflight_uninserted
                        if used2 + dec_hold > config.capacity_tokens:
                            total_evicted += harness.evict((used2 + dec_hold) - config.capacity_tokens)
                        inflight_uninserted += dec_hold
                    heapq.heappush(events, (finish_t, 0, turn.turn_id, (pnode, dec_hold)))
                else:
                    inflight_uninserted += new_alloc
                    ttft = (
                        min(turn.ttft_s, max(0.0, turn.api_time_s))
                        if (turn.ttft_s is not None and turn.ttft_s >= 0.0)
                        else max(0.0, turn.api_time_s) * config.default_prefill_fraction
                    )
                    trailing = max(0, phys_prompt - aligned_tokens)
                    heapq.heappush(
                        events,
                        (
                            event_t + ttft,
                            1,
                            turn.turn_id,
                            (turn, mnode, matched, new_alloc, trailing, finish_t),
                        ),
                    )
            elif kind == 1:
                turn, mnode, matched, new_alloc, trailing, finish_t = payload
                inflight_uninserted = max(0, inflight_uninserted - new_alloc)
                seq, _ = turn.key_sequence()
                _, pnode = harness.insert(
                    seq, event_t, priority=turn.priority, inserted_len_tokens=matched
                )
                harness.inc_lock_ref(pnode)
                harness.dec_lock_ref(mnode)
                dec_alloc = _ceil_align(turn.output_tokens) if config.account_inflight_decode_kv else 0
                dec_hold = trailing + dec_alloc
                if dec_hold > 0:
                    used = harness.total_cached_tokens + inflight_uninserted
                    if used + dec_hold > config.capacity_tokens:
                        total_evicted += harness.evict((used + dec_hold) - config.capacity_tokens)
                    inflight_uninserted += dec_hold
                heapq.heappush(events, (finish_t, 0, turn.turn_id, (pnode, dec_hold)))
            else:
                pnode, dec_hold = payload
                inflight_uninserted = max(0, inflight_uninserted - dec_hold)
                harness.dec_lock_ref(pnode)

        return OracleRunResult(
            oracle_name="upstream_sglang_radix",
            policy=config.eviction_policy,
            capacity_tokens=config.capacity_tokens,
            total_input_tokens=total_in,
            total_cached_tokens=total_hit,
            prefix_cache_hit_rate=(total_hit / total_in) if total_in > 0 else 0.0,
            prometheus_batch_hit_rate=(sum(batch_hits) / len(batch_hits)) if batch_hits else 0.0,
            total_evicted_tokens=total_evicted,
            num_requests=len(turns),
        )


class ContinuousBatchingSGLangOracle:
    """Tier 2 Oracle: SGLang continuous-batching scheduler driving verbatim upstream RadixCache.

    Models finer-grained real SGLang serving physics omitted by simple 1-step simulators:
    - Chunked prefill (`chunked_prefill_size`, default 8192) with intermediate
      `checkpoint_kv_cache` between prefill chunks (`scheduler.py:4858-4862`);
    - Progressive decode KV page allocation across `[t_prefill, t_finish]` (multiple steps);
    - Exact `fill_ids[:-1]` prefix cap (`req.py:1235`) and `release_kv_cache` unlock order;
    - Optional FCFS waiting queue admission control (`enable_admission_queue`).
    """

    def __init__(
        self,
        sglang_root: Optional[str | Path] = None,
        *,
        chunked_prefill_size: int = 8_192,
        decode_alloc_steps: Optional[int] = None,
        page_by_page_decode: bool = True,
        scheduler_tick_s: float = 0.05,
    ) -> None:
        self.tier1 = UpstreamSGLangRadixOracle(sglang_root=sglang_root)
        self.chunked_prefill_size = max(64, chunked_prefill_size)
        self.decode_alloc_steps = decode_alloc_steps
        self.page_by_page_decode = page_by_page_decode
        self.scheduler_tick_s = max(0.0, scheduler_tick_s)

    def simulate(self, dataset: TraceDataset, config: SimConfig) -> OracleRunResult:
        turns = dataset.all_turns()
        if not turns:
            return OracleRunResult(
                oracle_name="continuous_batching_sglang",
                policy=config.eviction_policy,
                capacity_tokens=config.capacity_tokens,
                total_input_tokens=0,
                total_cached_tokens=0,
                prefix_cache_hit_rate=0.0,
                prometheus_batch_hit_rate=0.0,
                total_evicted_tokens=0,
                num_requests=0,
            )

        _, unit_tokens = turns[0].key_sequence()
        harness = _UpstreamRadixHarness(
            self.tier1.evict_mod, self.tier1.radix_mod, config=config, unit_tokens=unit_tokens
        )

        def _ceil_align(x: int) -> int:
            return ((x + config.page_size - 1) // config.page_size) * config.page_size if x > 0 else 0

        def _quantize(t: float) -> float:
            if self.scheduler_tick_s <= 0.0:
                return t
            return round(t / self.scheduler_tick_s) * self.scheduler_tick_s

        # Event kinds: 0 = FINISH, 1 = DECODE_STEP, 2 = PREFILL_CHUNK, 3 = ARRIVAL
        events: List[Tuple[float, int, int, Any]] = []
        for turn in turns:
            heapq.heappush(events, (_quantize(turn.arrival_offset_s), 3, turn.turn_id, turn))

        waiting_queue: deque[TraceTurn] = deque()
        inflight_uninserted = 0
        active_reqs = 0
        total_in = 0
        total_hit = 0
        total_evicted = 0
        chunk_checkpoints = 0
        batch_hits: List[float] = []

        def _admit(turn: TraceTurn, now_t: float) -> bool:
            nonlocal inflight_uninserted, active_reqs, total_in, total_hit, total_evicted
            seq, _ = turn.key_sequence()
            aligned_tokens = (len(seq) // harness.units_per_page) * harness.units_per_page * unit_tokens
            phys_prompt = _ceil_align(turn.input_tokens)
            max_match = (
                ((turn.input_tokens - 1) // config.page_size) * config.page_size
                if (config.match_max_minus_one and turn.input_tokens > 1)
                else (0 if config.match_max_minus_one else aligned_tokens)
            )
            matched, mnode = harness.match_prefix(seq, now_t, max_tokens=max_match)
            harness.inc_lock_ref(mnode)

            uncached_prompt = max(0, phys_prompt - matched)
            first_chunk = min(uncached_prompt, self.chunked_prefill_size)
            if (
                config.enable_admission_queue
                and active_reqs > 0
                and phys_prompt <= config.capacity_tokens
            ):
                if harness.protected_tokens + inflight_uninserted + uncached_prompt > config.capacity_tokens:
                    harness.dec_lock_ref(mnode)
                    return False

            used = harness.total_cached_tokens + inflight_uninserted
            if used + first_chunk > config.capacity_tokens:
                total_evicted += harness.evict((used + first_chunk) - config.capacity_tokens)
            inflight_uninserted += first_chunk
            active_reqs += 1

            total_in += turn.input_tokens
            total_hit += matched
            if turn.input_tokens > 0:
                batch_hits.append(matched / turn.input_tokens)

            ttft = (
                min(turn.ttft_s, max(0.0, turn.api_time_s))
                if (turn.ttft_s is not None and turn.ttft_s >= 0.0)
                else max(0.0, turn.api_time_s) * config.default_prefill_fraction
            )
            finish_t = now_t + max(0.0, turn.api_time_s)
            n_chunks = max(1, (uncached_prompt + self.chunked_prefill_size - 1) // self.chunked_prefill_size)
            chunk_dt = ttft / n_chunks if n_chunks > 0 else 0.0

            heapq.heappush(
                events,
                (
                    _quantize(now_t + chunk_dt),
                    2,
                    turn.turn_id,
                    (
                        turn,
                        mnode,
                        matched,
                        matched + first_chunk,
                        first_chunk,
                        aligned_tokens,
                        phys_prompt,
                        chunk_dt,
                        finish_t,
                    ),
                ),
            )
            return True

        while events:
            event_t, kind, _tid, payload = heapq.heappop(events)
            if kind == 3:
                turn: TraceTurn = payload
                if waiting_queue:
                    waiting_queue.append(turn)
                elif not _admit(turn, event_t):
                    waiting_queue.append(turn)
            elif kind == 2:
                (
                    turn,
                    lock_node,
                    inserted_so_far,
                    computed_tokens,
                    held_chunk_tokens,
                    aligned_tokens,
                    phys_prompt,
                    chunk_dt,
                    finish_t,
                ) = payload
                inflight_uninserted = max(0, inflight_uninserted - held_chunk_tokens)
                seq, _ = turn.key_sequence()
                commit_tokens = min(aligned_tokens, (computed_tokens // config.page_size) * config.page_size)
                commit_units = commit_tokens // unit_tokens
                _, new_lock = harness.insert(
                    seq[:commit_units],
                    event_t,
                    priority=turn.priority,
                    inserted_len_tokens=inserted_so_far,
                )
                harness.inc_lock_ref(new_lock)
                harness.dec_lock_ref(lock_node)
                chunk_checkpoints += 1

                if computed_tokens < phys_prompt:
                    # Schedule next prefill chunk (`scheduler.py:4858-4862`)
                    next_chunk = min(phys_prompt - computed_tokens, self.chunked_prefill_size)
                    used = harness.total_cached_tokens + inflight_uninserted
                    if used + next_chunk > config.capacity_tokens:
                        total_evicted += harness.evict((used + next_chunk) - config.capacity_tokens)
                    inflight_uninserted += next_chunk
                    heapq.heappush(
                        events,
                        (
                            _quantize(min(event_t + chunk_dt, finish_t)),
                            2,
                            turn.turn_id,
                            (
                                turn,
                                new_lock,
                                commit_tokens,
                                computed_tokens + next_chunk,
                                next_chunk,
                                aligned_tokens,
                                phys_prompt,
                                chunk_dt,
                                finish_t,
                            ),
                        ),
                    )
                else:
                    # Prefill finished -> step-by-step decode KV allocation until finish_t
                    trailing = max(0, phys_prompt - aligned_tokens)
                    total_dec = _ceil_align(turn.output_tokens) if config.account_inflight_decode_kv else 0
                    if trailing > 0:
                        used = harness.total_cached_tokens + inflight_uninserted
                        if used + trailing > config.capacity_tokens:
                            total_evicted += harness.evict((used + trailing) - config.capacity_tokens)
                        inflight_uninserted += trailing
                    if total_dec > 0 and finish_t > event_t:
                        if self.decode_alloc_steps is not None:
                            steps = max(1, self.decode_alloc_steps)
                        elif self.page_by_page_decode:
                            # Literal 1-page-per-step decode allocation (exact GPU KV pool behavior)
                            steps = max(1, total_dec // config.page_size)
                        else:
                            steps = 4
                        step_dt = (finish_t - event_t) / steps
                        step_inc = total_dec // steps
                        rem = total_dec - step_inc * steps
                        heapq.heappush(
                            events,
                            (
                                _quantize(event_t + step_dt),
                                1,
                                turn.turn_id,
                                (new_lock, trailing, 0, step_inc, rem, 1, steps, step_dt, finish_t),
                            ),
                        )
                    else:
                        if total_dec > 0:
                            used = harness.total_cached_tokens + inflight_uninserted
                            if used + total_dec > config.capacity_tokens:
                                total_evicted += harness.evict((used + total_dec) - config.capacity_tokens)
                            inflight_uninserted += total_dec
                        heapq.heappush(
                            events,
                            (finish_t, 0, turn.turn_id, (new_lock, trailing + total_dec)),
                        )
            elif kind == 1:
                lock_node, held_so_far, dec_allocated, step_inc, rem, step_idx, total_steps, step_dt, finish_t = payload
                inc = step_inc + (rem if step_idx == total_steps else 0)
                if inc > 0:
                    used = harness.total_cached_tokens + inflight_uninserted
                    if used + inc > config.capacity_tokens:
                        total_evicted += harness.evict((used + inc) - config.capacity_tokens)
                    inflight_uninserted += inc
                    held_so_far += inc
                    dec_allocated += inc
                if step_idx < total_steps:
                    heapq.heappush(
                        events,
                        (
                            _quantize(min(event_t + step_dt, finish_t)),
                            1,
                            _tid,
                            (lock_node, held_so_far, dec_allocated, step_inc, rem, step_idx + 1, total_steps, step_dt, finish_t),
                        ),
                    )
                else:
                    heapq.heappush(events, (_quantize(finish_t), 0, _tid, (lock_node, held_so_far)))
            else:
                lock_node, total_held = payload
                inflight_uninserted = max(0, inflight_uninserted - total_held)
                harness.dec_lock_ref(lock_node)
                active_reqs = max(0, active_reqs - 1)
                while waiting_queue:
                    if _admit(waiting_queue[0], event_t):
                        waiting_queue.popleft()
                    else:
                        break

        return OracleRunResult(
            oracle_name="continuous_batching_sglang",
            policy=config.eviction_policy,
            capacity_tokens=config.capacity_tokens,
            total_input_tokens=total_in,
            total_cached_tokens=total_hit,
            prefix_cache_hit_rate=(total_hit / total_in) if total_in > 0 else 0.0,
            prometheus_batch_hit_rate=(sum(batch_hits) / len(batch_hits)) if batch_hits else 0.0,
            total_evicted_tokens=total_evicted,
            num_requests=len(turns),
            chunk_checkpoints=chunk_checkpoints,
        )
