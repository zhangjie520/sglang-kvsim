"""HiSim & sglang-simulator interoperability adapter for `sglang-kvsim`.

Provides:
- `AgenticHisimDataset`: implements HiSim (`hisim.dataset.base_dataset.BaseDataset`)
  and `sglang-simulator` dataset protocol with deterministic page-aligned token
  synthesis from Weka/AgentX block `hash_ids` and zero hard external dependencies.
- `export_hisim_collection_jsonl` / `from_hisim_collection_jsonl`: JSONL round-trip
  compatible with upstream `hisim/dataset/hisim_collection.py`.
- `register_with_hisim`: registers `AgenticHisimDataset` and `HisimKVBenchRunner`
  with HiSim registries when `hisim` is importable.
- `HisimKVBenchRunner`: implements HiSim `BaseBenchmarkRunner` backed by
  `sglang_kvsim.radix_sim`, supporting LRU/SLRU/TLRU/Priority + custom policies,
  open-loop and closed-loop multi-turn virtual-clock replay, `flush_cache()`,
  HiSim-verbatim metric keys, `RequestStats` dicts, and `metrics.json` /
  `request.jsonl` artifact emission.
"""

from __future__ import annotations

import array
import heapq
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    overload,
)

import numpy as np

from sglang_kvsim.radix_sim import (
    RadixCacheSimulator,
    RadixTreeNode,
    SimConfig,
    _ceil_align,
    _turn_key_with_optional_output,
)
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn

# ---------------------------------------------------------------------------
# Optional dynamic inheritance from vendored/installed `hisim` (zero hard deps)
# ---------------------------------------------------------------------------

try:
    from hisim.dataset.base_dataset import (  # type: ignore[import-not-found]
        BaseDataset as _HisimBaseDataset,
        GenericRequest as _HisimGenericRequest,
    )

    HAS_HISIM_DATASET = True
except Exception:
    HAS_HISIM_DATASET = False

    @dataclass
    class _HisimGenericRequest:  # type: ignore[no-redef]
        """HiSim `GenericRequest`-compatible request container."""

        prompt: Optional[str] = None
        token_ids: Optional[List[int]] = None
        input_length: int = -1
        output_length: int = -1
        custom_params: Dict[str, Any] = field(default_factory=dict)

        def __post_init__(self) -> None:
            if self.prompt is None and self.token_ids is None:
                raise ValueError("Invalid Request")

    class _HisimBaseDataset:  # type: ignore[no-redef]
        """Fallback `BaseDataset` protocol matching `hisim/dataset/base_dataset.py`."""

        def __init__(self, tokenizer: Any = None, args: Any = None) -> None:
            self.tokenizer = tokenizer
            self.args = args
            self._name = ""

        @overload
        def __getitem__(self, index: int) -> _HisimGenericRequest: ...

        @overload
        def __getitem__(self, index: slice) -> List[_HisimGenericRequest]: ...

        def __getitem__(self, index: int | slice) -> Any:
            raise NotImplementedError

        def __len__(self) -> int:
            raise NotImplementedError

        @property
        def name(self) -> str:
            if self._name:
                return self._name
            return self.__class__.__name__


try:
    from hisim.simulation.base.runner import (  # type: ignore[import-not-found]
        BaseBenchmarkRunner as _HisimBaseBenchmarkRunner,
    )

    HAS_HISIM_RUNNER = True
except Exception:
    HAS_HISIM_RUNNER = False

    class _HisimBaseBenchmarkRunner:  # type: ignore[no-redef]
        """Fallback `BaseBenchmarkRunner` matching `hisim/simulation/base/runner.py`."""

        def __init__(self) -> None:
            pass

        def benchmark(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        def flush_cache(self) -> None:
            raise NotImplementedError

        def shutdown(self) -> None:
            raise NotImplementedError


try:
    from hisim.simulation.types import (  # type: ignore[import-not-found]
        BenchmarkConfig as _HisimBenchmarkConfig,
        RequestStats as _HisimRequestStats,
    )

    HAS_HISIM_TYPES = True
except Exception:
    HAS_HISIM_TYPES = False

    @dataclass
    class _HisimBenchmarkConfig:  # type: ignore[no-redef]
        """Fallback `BenchmarkConfig` matching `hisim/simulation/types.py`."""

        request_rate: float = float("inf")
        max_concurrency: Optional[int] = None
        with_queue_start: bool = False
        ignore_request_timestamp: bool = False

    @dataclass
    class _HisimRequestStats:  # type: ignore[no-redef]
        """Fallback `RequestStats` matching `hisim/simulation/types.py`."""

        rid: str = ""
        last_event_time: float = 1.0
        input_length: int = 1
        output_length: int = 1
        final_reused_tokens: int = 0
        prefetch_complete_tokens: int = 0
        queue_start: float = -1.0
        queue_end: float = -1.0
        created_time: float = -1.0
        gen_token_latencies: List[float] = field(default_factory=list)

        def is_complete(self) -> bool:
            return True


GenericRequest = _HisimGenericRequest
BenchmarkConfig = _HisimBenchmarkConfig
RequestStats = _HisimRequestStats

# Signature: fn(turn, matched_tokens) -> api_time_s | (ttft_s, api_time_s)
LatencyFn = Callable[[TraceTurn, int], float | Tuple[float, float]]


# ---------------------------------------------------------------------------
# Deterministic page-aligned token synthesis from block hash IDs
# ---------------------------------------------------------------------------


def _splitmix64(x: int) -> int:
    """Platform-independent deterministic 64-bit mixer."""
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _hash_to_page_tokens(
    hash_id: int,
    block_size: int,
    *,
    vocab_size: int = 128_000,
    min_token_id: int = 100,
) -> List[int]:
    """Deterministically expand one block hash ID into `block_size` valid token IDs.

    Encodes all 64 mixed bits across the first four tokens of the page (when
    `block_size >= 4`) so distinct hashes never collide on page-aligned prefix
    comparisons while keeping every token ID inside `[min_token_id, vocab_size - 100)`.
    """
    usable = max(256, vocab_size - min_token_id - 100)
    u = int(hash_id) & 0xFFFFFFFFFFFFFFFF
    if block_size == 1:
        return [min_token_id + (u % usable)]
    z = _splitmix64(u)
    t0 = min_token_id + (z % usable)
    t1 = min_token_id + ((z >> 16) % usable)
    t2 = min_token_id + ((z >> 32) % usable)
    t3 = min_token_id + ((z >> 48) % usable)
    if block_size == 2:
        return [t0, t1]
    if block_size == 3:
        return [t0, t1, t2]
    page = [t0, t1, t2, t3]
    if block_size > 4:
        page.extend([t0] * (block_size - 4))
    return page


def synthesize_token_ids_from_hashes(
    hash_ids: Sequence[int] | array.array,
    block_size: int = 64,
    *,
    target_length: Optional[int] = None,
    vocab_size: int = 128_000,
    salt: int = 0,
    page_cache: Optional[Dict[int, List[int]]] = None,
) -> List[int]:
    """Deterministically materialize page-aligned `token_ids` from block `hash_ids`."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    tokens: List[int] = []
    cache = page_cache if page_cache is not None else {}
    for raw_h in hash_ids:
        h = int(raw_h)
        page = cache.get(h)
        if page is None:
            page = _hash_to_page_tokens(h, block_size, vocab_size=vocab_size)
            cache[h] = page
        tokens.extend(page)

    if target_length is not None and target_length > 0:
        if len(tokens) > target_length:
            tokens = tokens[:target_length]
        elif len(tokens) < target_length:
            rem = target_length - len(tokens)
            usable = max(256, vocab_size - 200)
            z = _splitmix64((salt + 1) * 0x517CC1B727220A95)
            tokens.extend(100 + ((z + i) % usable) for i in range(rem))
    elif not tokens:
        usable = max(256, vocab_size - 200)
        z = _splitmix64(salt + 17)
        tokens = [100 + (z % usable)]

    return tokens


def _to_int_list(seq: Sequence[int] | array.array | None) -> List[int]:
    if not seq:
        return []
    if isinstance(seq, array.array):
        return seq.tolist()
    return [int(x) for x in seq]


def _load_trace_dataset_from_path(path: str | Path) -> TraceDataset:
    src = Path(path)
    if src.suffix.lower() == ".jsonl":
        # Distinguish Weka AgentX JSONL vs HiSim collection JSONL by peeking first row.
        with src.open("r", encoding="utf-8") as fh:
            first_row: Optional[Dict[str, Any]] = None
            for line in fh:
                line = line.strip()
                if line:
                    first_row = json.loads(line)
                    break
        if first_row is not None and "requests" in first_row:
            from sglang_kvsim.weka_adapter import load_weka_traces

            return load_weka_traces(src)
        return from_hisim_collection_jsonl(src).to_trace_dataset()
    return TraceDataset.from_agentic_trace(src)


# ---------------------------------------------------------------------------
# AgenticHisimDataset
# ---------------------------------------------------------------------------


class AgenticHisimDataset(_HisimBaseDataset):
    """HiSim & `sglang-simulator` compatible `BaseDataset` for agentic traces.

    Supports both direct construction from a `TraceDataset` / file path AND
    HiSim registry construction `AgenticHisimDataset(tokenizer=..., args=DatasetArgs(...))`.
    """

    def __init__(
        self,
        dataset: Optional[TraceDataset | str | Path | Sequence[Any]] = None,
        tokenizer: Any = None,
        args: Any = None,
        *,
        filepath: Optional[str | Path] = None,
        synthesize_token_ids: bool = True,
        vocab_size: int = 128_000,
        normalize_timestamps: bool = True,
    ) -> None:
        # Support positional HiSim BaseDataset(tokenizer, args) call convention.
        if (
            dataset is not None
            and not isinstance(dataset, (TraceDataset, str, Path, list, tuple))
            and args is None
            and tokenizer is not None
        ):
            args = tokenizer
            tokenizer = dataset
            dataset = None

        super().__init__(tokenizer=tokenizer, args=args)
        self._name = "agentic_trace"
        self.vocab_size = vocab_size
        self.synthesize_token_ids = synthesize_token_ids
        self.normalize_timestamps = normalize_timestamps

        self._requests: List[GenericRequest] = []
        self._trace_dataset: Optional[TraceDataset] = None

        resolved_path = filepath
        if resolved_path is None and isinstance(dataset, (str, Path)):
            resolved_path = dataset
            dataset = None
        if resolved_path is None and args is not None and getattr(args, "filepath", ""):
            resolved_path = args.filepath

        if isinstance(dataset, TraceDataset):
            self._trace_dataset = dataset
            self._requests = self._build_requests_from_trace(dataset)
        elif isinstance(dataset, (list, tuple)):
            self._requests = list(dataset)
        elif resolved_path is not None:
            loaded = _load_trace_dataset_from_path(resolved_path)
            self._trace_dataset = loaded
            self._requests = self._build_requests_from_trace(loaded)

        num_prompts = getattr(args, "num_prompts", -1) if args is not None else -1
        if num_prompts is not None and num_prompts > 0:
            self._requests = self._requests[:num_prompts]

    def _build_requests_from_trace(self, trace_ds: TraceDataset) -> List[GenericRequest]:
        turns = trace_ds.all_turns()
        if not turns:
            return []

        min_ts = min(t.arrival_offset_s for t in turns) if self.normalize_timestamps else 0.0
        page_cache: Dict[int, List[int]] = {}
        reqs: List[GenericRequest] = []

        for turn in turns:
            raw_tokens = _to_int_list(turn.token_ids)
            raw_hashes = _to_int_list(turn.hash_ids)
            traj_id = turn.subagent_id or turn.session_id
            synthesized = False

            token_ids: Optional[List[int]]
            prompt: Optional[str] = None
            if raw_tokens:
                token_ids = raw_tokens
            elif self.synthesize_token_ids:
                token_ids = synthesize_token_ids_from_hashes(
                    raw_hashes,
                    block_size=turn.block_size,
                    target_length=turn.input_tokens if turn.input_tokens > 0 else None,
                    vocab_size=self.vocab_size,
                    salt=turn.turn_id,
                    page_cache=page_cache,
                )
                synthesized = True
            else:
                token_ids = None
                if turn.messages_delta:
                    prompt = "\n".join(
                        f"{m.get('role', 'user')}: {m.get('content', '')}"
                        for m in turn.messages_delta
                    )
                else:
                    prompt = (
                        f"[agentic session={turn.session_id} trajectory={traj_id} "
                        f"turn={turn.turn_id} tokens={turn.input_tokens}]"
                    )

            input_len = turn.input_tokens if turn.input_tokens > 0 else (len(token_ids) if token_ids else 0)
            custom_params: Dict[str, Any] = {
                "created_time": float(turn.arrival_offset_s - min_ts),
                "session_id": turn.session_id,
                "subagent_id": turn.subagent_id,
                "trajectory_id": traj_id,
                "turn_id": int(turn.turn_id),
                "tool_call_delay_s": float(turn.tool_call_delay_s),
                "api_time_s": float(turn.api_time_s),
                "priority": int(turn.priority),
                "block_size": int(turn.block_size),
                "hash_ids": raw_hashes,
            }
            if turn.ttft_s is not None:
                custom_params["ttft_s"] = float(turn.ttft_s)
            if turn.parent_session_id is not None:
                custom_params["parent_session_id"] = turn.parent_session_id
            if synthesized:
                custom_params["_synthesized_token_ids"] = True

            reqs.append(
                GenericRequest(
                    prompt=prompt,
                    token_ids=token_ids,
                    input_length=int(input_len),
                    output_length=int(turn.output_tokens),
                    custom_params=custom_params,
                )
            )
        return reqs

    @overload
    def __getitem__(self, index: int) -> GenericRequest: ...

    @overload
    def __getitem__(self, index: slice) -> List[GenericRequest]: ...

    def __getitem__(self, index: int | slice) -> GenericRequest | List[GenericRequest]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self._requests))
            return [self._requests[i] for i in range(start, stop, step)]
        if index < -len(self._requests) or index >= len(self._requests):
            raise IndexError(f"Index {index} out of range for dataset of length {len(self._requests)}")
        return self._requests[index]

    def __len__(self) -> int:
        return len(self._requests)

    def __iter__(self) -> Iterator[GenericRequest]:
        return iter(self._requests)

    @property
    def name(self) -> str:
        return self._name or "agentic_trace"

    def to_trace_dataset(self) -> TraceDataset:
        """Convert contained `GenericRequest` items back into a canonical `TraceDataset`."""
        if self._trace_dataset is not None and len(self._trace_dataset.all_turns()) == len(self._requests):
            return self._trace_dataset
        return requests_to_trace_dataset(self._requests)


# ---------------------------------------------------------------------------
# HiSim Collection JSONL export / import & registry registration
# ---------------------------------------------------------------------------


def export_hisim_collection_jsonl(
    dataset: AgenticHisimDataset | TraceDataset | Sequence[GenericRequest],
    path: str | Path,
) -> Path:
    """Export dataset to JSONL compatible with `hisim/dataset/hisim_collection.py`.

    Each line emits required HiSim keys (`input_ids`, `output_length`, `created_time`)
    alongside agentic trajectory metadata (`session_id`, `subagent_id`,
    `trajectory_id`, `turn_id`, `tool_call_delay_s`, `api_time_s`, `priority`,
    `block_size`, `hash_ids`) for lossless round-trip fidelity.
    """
    if isinstance(dataset, TraceDataset):
        hisim_ds: Sequence[GenericRequest] = AgenticHisimDataset(dataset)
    else:
        hisim_ds = dataset

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, req in enumerate(hisim_ds):
            cp = dict(getattr(req, "custom_params", None) or {})
            input_ids = _to_int_list(getattr(req, "token_ids", None))
            if not input_ids:
                raw_hashes = _to_int_list(cp.get("hash_ids"))
                block_size = int(cp.get("block_size", 64))
                target_len = int(getattr(req, "input_length", 0) or 0)
                input_ids = synthesize_token_ids_from_hashes(
                    raw_hashes,
                    block_size=block_size,
                    target_length=target_len if target_len > 0 else None,
                    salt=int(cp.get("turn_id", idx)),
                )

            row: Dict[str, Any] = {
                "input_ids": input_ids,
                "input_length": int(
                    getattr(req, "input_length", len(input_ids))
                    if getattr(req, "input_length", -1) > 0
                    else len(input_ids)
                ),
                "output_length": int(getattr(req, "output_length", 0)),
                "created_time": float(cp.get("created_time", 0.0)),
                "session_id": str(cp.get("session_id", f"session_{idx}")),
                "subagent_id": cp.get("subagent_id"),
                "trajectory_id": str(
                    cp.get("trajectory_id", cp.get("subagent_id") or cp.get("session_id", f"session_{idx}"))
                ),
                "turn_id": int(cp.get("turn_id", idx)),
                "tool_call_delay_s": float(cp.get("tool_call_delay_s", 0.0)),
                "api_time_s": float(cp.get("api_time_s", 0.5)),
                "priority": int(cp.get("priority", 0)),
                "block_size": int(cp.get("block_size", 64)),
                "hash_ids": _to_int_list(cp.get("hash_ids")),
            }
            if cp.get("ttft_s") is not None:
                row["ttft_s"] = float(cp["ttft_s"])
            if cp.get("parent_session_id") is not None:
                row["parent_session_id"] = cp["parent_session_id"]
            if cp.get("_synthesized_token_ids"):
                row["_synthesized_token_ids"] = True

            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def from_hisim_collection_jsonl(
    path: str | Path,
    *,
    normalize_timestamps: bool = True,
) -> AgenticHisimDataset:
    """Load a HiSim collection JSONL file (vanilla or agentic-enriched) into `AgenticHisimDataset`."""
    src_path = Path(path)
    raw_rows: List[Dict[str, Any]] = []
    with src_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw_rows.append(json.loads(line))

    if not raw_rows:
        return AgenticHisimDataset(dataset=[])

    time_field = "created_time" if "created_time" in raw_rows[0] else "timestamp"
    min_ts = (
        min(float(r.get(time_field, 0.0)) for r in raw_rows)
        if normalize_timestamps
        else 0.0
    )

    requests: List[GenericRequest] = []
    for idx, row in enumerate(raw_rows):
        input_ids = _to_int_list(row.get("input_ids"))
        input_len = int(row.get("input_length", len(input_ids)))
        out_len = int(row.get("output_length", 0))
        sid = str(row.get("session_id", f"session_{idx}"))
        sub_id = row.get("subagent_id")
        traj_id = str(row.get("trajectory_id", sub_id or sid))
        created_t = float(row.get(time_field, 0.0)) - min_ts

        custom_params: Dict[str, Any] = {
            "created_time": created_t,
            "session_id": sid,
            "subagent_id": sub_id,
            "trajectory_id": traj_id,
            "turn_id": int(row.get("turn_id", idx)),
            "tool_call_delay_s": float(row.get("tool_call_delay_s", 0.0)),
            "api_time_s": float(row.get("api_time_s", 0.5)),
            "priority": int(row.get("priority", 0)),
            "block_size": int(row.get("block_size", 64)),
            "hash_ids": _to_int_list(row.get("hash_ids")),
        }
        if row.get("ttft_s") is not None:
            custom_params["ttft_s"] = float(row["ttft_s"])
        if row.get("parent_session_id") is not None:
            custom_params["parent_session_id"] = row["parent_session_id"]
        if row.get("_synthesized_token_ids"):
            custom_params["_synthesized_token_ids"] = True

        requests.append(
            GenericRequest(
                prompt=None,
                token_ids=input_ids,
                input_length=input_len,
                output_length=out_len,
                custom_params=custom_params,
            )
        )

    return AgenticHisimDataset(dataset=requests, normalize_timestamps=normalize_timestamps)


def register_with_hisim(dataset_name: str = "agentic_trace") -> Dict[str, bool]:
    """Register `AgenticHisimDataset` and `HisimKVBenchRunner` with HiSim if available."""
    status = {"dataset_registered": False, "runner_registered": False}
    try:
        import hisim.dataset as hisim_dataset  # type: ignore[import-not-found]

        registry = getattr(hisim_dataset, "dataset_registry", None)
        if isinstance(registry, dict):
            registry[dataset_name] = AgenticHisimDataset
            status["dataset_registered"] = True
    except Exception:
        pass

    try:
        from hisim.simulation.base.runner import (  # type: ignore[import-not-found]
            BaseBenchmarkRunner as LiveBaseBenchmarkRunner,
        )

        if not issubclass(HisimKVBenchRunner, LiveBaseBenchmarkRunner):
            LiveBaseBenchmarkRunner.register(HisimKVBenchRunner)
        status["runner_registered"] = True
    except Exception:
        pass

    return status


# ---------------------------------------------------------------------------
# Conversion helper: HiSim BaseDataset / GenericRequest list -> TraceTurns
# ---------------------------------------------------------------------------


def requests_to_trace_dataset(
    dataset: AgenticHisimDataset | TraceDataset | Sequence[GenericRequest] | Any,
) -> TraceDataset:
    """Normalize any `TraceDataset`, `AgenticHisimDataset`, or HiSim `BaseDataset`."""
    if isinstance(dataset, TraceDataset):
        return dataset
    if isinstance(dataset, AgenticHisimDataset) and dataset._trace_dataset is not None:
        if len(dataset._trace_dataset.all_turns()) == len(dataset._requests):
            return dataset._trace_dataset

    sessions_map: Dict[str, List[TraceTurn]] = {}
    for idx in range(len(dataset)):
        req = dataset[idx]
        cp = dict(getattr(req, "custom_params", None) or {})
        sid = str(cp.get("session_id", f"session_{idx}"))
        sub_id = cp.get("subagent_id")
        turn_id = int(cp.get("turn_id", idx))
        created_time = float(cp.get("created_time", 0.0))
        tool_delay = float(cp.get("tool_call_delay_s", 0.0))
        api_time = float(cp.get("api_time_s", 0.5))
        ttft_raw = cp.get("ttft_s")
        priority = int(cp.get("priority", 0))
        block_size = int(cp.get("block_size", 64))
        hash_ids = _to_int_list(cp.get("hash_ids"))
        raw_token_ids = _to_int_list(getattr(req, "token_ids", None))
        synthesized = bool(cp.get("_synthesized_token_ids", False))

        # Prefer hash_ids fast path when token_ids were deterministically synthesized
        # from hash_ids; otherwise keep raw token_ids verbatim.
        if synthesized and hash_ids:
            use_token_ids: List[int] = []
            use_hash_ids = hash_ids
        else:
            use_token_ids = raw_token_ids
            use_hash_ids = hash_ids

        in_len = int(getattr(req, "input_length", -1))
        if in_len <= 0:
            in_len = len(raw_token_ids) if raw_token_ids else len(hash_ids) * block_size
        out_len = max(0, int(getattr(req, "output_length", 0)))

        turn = TraceTurn(
            turn_id=turn_id,
            session_id=sid,
            arrival_offset_s=created_time,
            tool_call_delay_s=tool_delay,
            api_time_s=api_time,
            input_tokens=in_len,
            output_tokens=out_len,
            block_size=block_size,
            hash_ids=use_hash_ids,
            token_ids=use_token_ids,
            parent_session_id=cp.get("parent_session_id"),
            subagent_id=sub_id,
            ttft_s=float(ttft_raw) if ttft_raw is not None else None,
            priority=priority,
        )
        sessions_map.setdefault(sid, []).append(turn)

    sessions = [
        TraceSession(
            session_id=sid,
            turns=sorted(turns, key=lambda t: (t.arrival_offset_s, t.turn_id)),
            block_size=turns[0].block_size if turns else 64,
        )
        for sid, turns in sessions_map.items()
    ]
    return TraceDataset(sessions=sessions, metadata={"source": "hisim_dataset"})


# ---------------------------------------------------------------------------
# HiSim metrics calculation (matches `hisim/simulation/utils.py:calc_metrics`)
# ---------------------------------------------------------------------------


def _compute_hisim_metrics(
    stats: List[RequestStats],
    *,
    time_cost_s: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ttfts: List[float] = []
    tpots: List[float] = []
    itls: List[float] = []
    e2e_latencies: List[float] = []
    queue_durs: List[float] = []
    total_dur_s = 1e-9
    total_input = 0
    total_output = 0
    completed = 0
    total_reused_tokens = 0
    total_disk_hit_tokens = 0

    for req in stats:
        if not req.is_complete():
            continue
        completed += 1
        if req.gen_token_latencies:
            ttfts.append(req.gen_token_latencies[0])
            if len(req.gen_token_latencies) > 1:
                tail = req.gen_token_latencies[1:]
                tpots.append(float(np.mean(tail)))
                itls.extend(tail)
            e2e_latencies.append(float(sum(req.gen_token_latencies)))
        else:
            ttfts.append(0.0)
            e2e_latencies.append(0.0)
        queue_durs.append(max(0.0, req.queue_end - req.queue_start))
        total_dur_s = max(total_dur_s, req.last_event_time)
        total_input += req.input_length
        total_output += req.output_length
        total_reused_tokens += req.final_reused_tokens
        total_disk_hit_tokens += req.prefetch_complete_tokens

    def _mean_ms(vals: List[float]) -> float:
        return float(np.mean(vals) * 1000.0) if vals else 0.0

    def _median_ms(vals: List[float]) -> float:
        return float(np.median(vals) * 1000.0) if vals else 0.0

    def _std_ms(vals: List[float]) -> float:
        return float(np.std(vals) * 1000.0) if vals else 0.0

    def _pct_ms(vals: List[float], p: float) -> float:
        return float(np.percentile(vals, p) * 1000.0) if vals else 0.0

    def _max_ms(vals: List[float]) -> float:
        return float(np.max(vals) * 1000.0) if vals else 0.0

    n_req = len(stats)
    metrics: Dict[str, Any] = {
        "num_requests": n_req,
        "completed": completed,
        "total_input": total_input,
        "total_output": total_output,
        "duration": float(total_dur_s),
        "request_throughput": float(n_req / total_dur_s),
        "input_throughput": float(total_input / total_dur_s),
        "output_throughput": float(total_output / total_dur_s),
        "total_throughput": float((total_input + total_output) / total_dur_s),
        "prefix_cache_reused_ratio": 0.0 if total_input == 0 else float(total_reused_tokens / total_input),
        "disk_prefetch_ratio": 0.0 if total_input == 0 else float(total_disk_hit_tokens / total_input),
        "mean_ttft_ms": _mean_ms(ttfts),
        "median_ttft_ms": _median_ms(ttfts),
        "std_ttft_ms": _std_ms(ttfts),
        "p90_ttft_ms": _pct_ms(ttfts, 90),
        "p95_ttft_ms": _pct_ms(ttfts, 95),
        "p99_ttft_ms": _pct_ms(ttfts, 99),
        "mean_queue_ms": _mean_ms(queue_durs),
        "mean_tpot_ms": _mean_ms(tpots),
        "median_tpot_ms": _median_ms(tpots),
        "std_tpot_ms": _std_ms(tpots),
        "p90_tpot_ms": _pct_ms(tpots, 90),
        "p95_tpot_ms": _pct_ms(tpots, 95),
        "p99_tpot_ms": _pct_ms(tpots, 99),
        "mean_itl_ms": _mean_ms(itls),
        "median_itl_ms": _median_ms(itls),
        "std_itl_ms": _std_ms(itls),
        "p90_itl_ms": _pct_ms(itls, 90),
        "p95_itl_ms": _pct_ms(itls, 95),
        "p99_itl_ms": _pct_ms(itls, 99),
        "max_itl_ms": _max_ms(itls),
        "mean_e2e_latency_ms": _mean_ms(e2e_latencies),
        "median_e2e_latency_ms": _median_ms(e2e_latencies),
        "std_e2e_latency_ms": _std_ms(e2e_latencies),
        "p90_e2e_latency_ms": _pct_ms(e2e_latencies, 90),
        "p95_e2e_latency_ms": _pct_ms(e2e_latencies, 95),
        "p99_e2e_latency_ms": _pct_ms(e2e_latencies, 99),
        "time_cost": float(time_cost_s),
    }
    if extra:
        metrics.update(extra)
    return metrics


# ---------------------------------------------------------------------------
# HisimKVBenchRunner
# ---------------------------------------------------------------------------


class HisimKVBenchRunner(_HisimBaseBenchmarkRunner):
    """HiSim `BaseBenchmarkRunner` backed by pure-CPU `sglang_kvsim.radix_sim`.

    Supports:
    - All official SGLang eviction policies (`lru`, `slru`, `tlru`, `priority`)
      plus any policy registered via `register_eviction_policy`.
    - Open-loop replay (`closed_loop=False`) honoring `BenchmarkConfig`
      (`ignore_request_timestamp`, `request_rate`, `max_concurrency`).
    - Closed-loop multi-turn virtual-clock replay (`closed_loop=True`), where
      round `k+1` of a trajectory is scheduled at `finish_t(k) + tool_call_delay_s`
      using either trace `api_time_s` or a pluggable `latency_fn(turn, matched_tokens)`.
    - Warm cache persistence across `benchmark()` calls until `flush_cache()`.
    - Verbatim HiSim `metrics.json`, `request.jsonl`, and `RequestStats` outputs.
    """

    def __init__(
        self,
        sim_config: SimConfig,
        *,
        closed_loop: bool = False,
        latency_fn: Optional[LatencyFn] = None,
        output_dir: Optional[str | Path] = None,
        seed: int = 42,
        unit_tokens: Optional[int] = None,
    ) -> None:
        super().__init__()
        sim_config.validate()
        self.sim_config = sim_config
        self.closed_loop = closed_loop
        self.latency_fn = latency_fn
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.seed = seed
        self._explicit_unit_tokens = unit_tokens
        self._cache: Optional[RadixCacheSimulator] = (
            RadixCacheSimulator(config=sim_config, unit_tokens=unit_tokens)
            if unit_tokens is not None
            else None
        )
        self._last_request_stats: List[RequestStats] = []
        self._last_metrics: Optional[Dict[str, Any]] = None
        self._is_shutdown = False

    def _ensure_cache(self, unit_tokens: int) -> RadixCacheSimulator:
        if self._cache is None or self._cache.unit_tokens != unit_tokens:
            self._cache = RadixCacheSimulator(config=self.sim_config, unit_tokens=unit_tokens)
        return self._cache

    def flush_cache(self) -> None:
        """Reset the underlying Radix KV cache to a completely cold state."""
        if self._cache is not None:
            self._cache.reset()

    def get_request_stats(self) -> List[Dict[str, Any]]:
        """Return per-request statistics as `RequestStats`-compatible dicts."""
        return [asdict(item) for item in self._last_request_stats]

    def shutdown(self) -> None:
        """Release runner state and mark the runner shut down."""
        self.flush_cache()
        self._cache = None
        self._is_shutdown = True

    def _resolve_latencies(
        self,
        turn: TraceTurn,
        matched_tokens: int,
    ) -> Tuple[float, float]:
        cfg = self.sim_config
        if self.latency_fn is not None:
            raw = self.latency_fn(turn, matched_tokens)
            if isinstance(raw, tuple):
                ttft_s, api_time_s = float(raw[0]), float(raw[1])
            else:
                api_time_s = float(raw)
                ttft_s = (
                    min(float(turn.ttft_s), api_time_s)
                    if (turn.ttft_s is not None and turn.ttft_s >= 0.0)
                    else api_time_s * cfg.default_prefill_fraction
                )
            api_time_s = max(0.0, api_time_s)
            ttft_s = max(0.0, min(ttft_s, api_time_s))
            return ttft_s, api_time_s

        api_time_s = max(0.0, float(turn.api_time_s))
        ttft_s = (
            min(float(turn.ttft_s), api_time_s)
            if (turn.ttft_s is not None and turn.ttft_s >= 0.0)
            else api_time_s * cfg.default_prefill_fraction
        )
        return max(0.0, ttft_s), api_time_s

    @staticmethod
    def _unpack_benchmark_config(
        benchmark_config: Any,
    ) -> Tuple[float, Optional[int], bool]:
        if benchmark_config is None:
            return float("inf"), None, False
        if isinstance(benchmark_config, dict):
            rate = float(benchmark_config.get("request_rate", float("inf")))
            max_conc = benchmark_config.get("max_concurrency")
            ignore_ts = bool(benchmark_config.get("ignore_request_timestamp", False))
            return rate, int(max_conc) if max_conc is not None else None, ignore_ts
        rate = float(getattr(benchmark_config, "request_rate", float("inf")))
        max_conc = getattr(benchmark_config, "max_concurrency", None)
        ignore_ts = bool(getattr(benchmark_config, "ignore_request_timestamp", False))
        return rate, int(max_conc) if max_conc is not None else None, ignore_ts

    def benchmark(
        self,
        benchmark_config: Optional[BenchmarkConfig | Dict[str, Any]] = None,
        dataset: Optional[AgenticHisimDataset | TraceDataset | Sequence[GenericRequest] | Any] = None,
        *,
        closed_loop: Optional[bool] = None,
        output_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Execute KV cache simulation and return HiSim-compatible aggregate metrics."""
        if self._is_shutdown:
            raise RuntimeError("Cannot call benchmark() on a shut-down HisimKVBenchRunner.")
        if dataset is None:
            raise ValueError("`dataset` must be provided to HisimKVBenchRunner.benchmark().")

        t_wall_start = time.perf_counter()
        use_closed_loop = self.closed_loop if closed_loop is None else closed_loop
        request_rate, max_concurrency, ignore_ts = self._unpack_benchmark_config(benchmark_config)
        cfg = self.sim_config
        cfg.validate()

        trace_ds = requests_to_trace_dataset(dataset)
        turns = trace_ds.all_turns()
        out_path = Path(output_dir) if output_dir is not None else self.output_dir

        if not turns:
            self._last_request_stats = []
            metrics = _compute_hisim_metrics(
                [],
                time_cost_s=time.perf_counter() - t_wall_start,
                extra={
                    "policy": cfg.eviction_policy,
                    "capacity_tokens": cfg.capacity_tokens,
                    "page_size": cfg.page_size,
                    "closed_loop": use_closed_loop,
                    "total_reused_tokens": 0,
                    "total_evicted_tokens": 0,
                    "peak_cached_tokens": 0,
                    "capacity_overflow_events": 0,
                    "queued_requests": 0,
                },
            )
            self._last_metrics = metrics
            if out_path is not None:
                self._write_outputs(out_path, metrics, [])
            return metrics

        _, first_unit_tokens = turns[0].packed_key_view()
        sim = self._ensure_cache(first_unit_tokens)

        # Event kinds: 0 = FINISH, 1 = DECODE_STEP, 2 = PREFILL_CHUNK/DONE, 3 = ARRIVAL
        events: List[Tuple[float, int, int, Any]] = []
        trajectories: Dict[Tuple[str, str], List[TraceTurn]] = {}

        if use_closed_loop:
            for sess in trace_ds.sessions:
                grouped: Dict[str, List[TraceTurn]] = {}
                for turn in sess.sorted_turns():
                    traj_id = turn.subagent_id or sess.session_id
                    grouped.setdefault(traj_id, []).append(turn)
                for traj_id, traj_turns in grouped.items():
                    trajectories[(sess.session_id, traj_id)] = traj_turns

            rng = np.random.default_rng(self.seed)
            yield_delay = 0.0
            ordered_trajs = sorted(
                trajectories.items(),
                key=lambda kv: (kv[1][0].arrival_offset_s, kv[0][0], kv[1][0].turn_id),
            )
            for traj_key, traj_turns in ordered_trajs:
                first_turn = traj_turns[0]
                if ignore_ts:
                    arr_t = yield_delay
                    if not math.isinf(request_rate) and request_rate > 0:
                        yield_delay += float(rng.exponential(1.0 / request_rate))
                else:
                    arr_t = float(first_turn.arrival_offset_s)
                heapq.heappush(
                    events, (arr_t, 3, first_turn.turn_id, (first_turn, arr_t, traj_key, 0))
                )
        else:
            rng = np.random.default_rng(self.seed)
            yield_delay = 0.0
            for turn in turns:
                if ignore_ts:
                    arr_t = yield_delay
                    if not math.isinf(request_rate) and request_rate > 0:
                        yield_delay += float(rng.exponential(1.0 / request_rate))
                else:
                    arr_t = float(turn.arrival_offset_s)
                heapq.heappush(events, (arr_t, 3, turn.turn_id, (turn, arr_t, None, -1)))

        waiting_queue: deque[Tuple[TraceTurn, float, Optional[Tuple[str, str]], int]] = deque()
        session_last_finish: Dict[str, float] = {}
        session_ewma_delay: Dict[str, float] = {}

        stats_list_raw: List[RequestStats] = []
        total_evicted_tokens = 0
        peak_cached_tokens = 0
        overflow_events = 0
        queued_requests = 0

        inflight_uninserted_tokens = 0
        active_inflight_count = 0

        def _effective_pool_used() -> int:
            return sim.total_cached_tokens + inflight_uninserted_tokens

        def _max_match_tokens(turn: TraceTurn, aligned_prompt_tokens: int) -> int:
            if not cfg.match_max_minus_one:
                return aligned_prompt_tokens
            if turn.input_tokens <= 1:
                return 0
            return ((turn.input_tokens - 1) // cfg.page_size) * cfg.page_size

        def _evict_for(needed: int, now_t: float) -> int:
            nonlocal total_evicted_tokens, overflow_events
            if needed <= 0:
                return 0
            used = _effective_pool_used()
            if used + needed <= cfg.capacity_tokens:
                return 0
            evicted = sim.evict((used + needed) - cfg.capacity_tokens, now_wall_s=now_t)
            total_evicted_tokens += evicted
            if _effective_pool_used() + needed > cfg.capacity_tokens:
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
            traj_key: Optional[Tuple[str, str]],
            round_idx: int,
        ) -> None:
            nonlocal inflight_uninserted_tokens, peak_cached_tokens
            if trailing_prompt > 0:
                _evict_for(trailing_prompt, now_t)
                inflight_uninserted_tokens += trailing_prompt

            total_dec = (
                _ceil_align(turn.output_tokens, cfg.page_size)
                if cfg.account_inflight_decode_kv
                else 0
            )
            if cfg.lifecycle_mode == "continuous_batching":
                if cfg.decode_alloc_steps == 0:
                    steps = max(1, total_dec // cfg.page_size) if total_dec > 0 else 1
                else:
                    steps = cfg.decode_alloc_steps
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
                            traj_key,
                            round_idx,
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
                        (
                            turn,
                            lock_node,
                            aligned_tokens,
                            trailing_prompt + total_dec,
                            ewma_delay,
                            traj_key,
                            round_idx,
                        ),
                    ),
                )
            peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())

        def _admit_turn(
            turn: TraceTurn,
            scheduled_arrival_t: float,
            now_t: float,
            traj_key: Optional[Tuple[str, str]],
            round_idx: int,
        ) -> bool:
            nonlocal inflight_uninserted_tokens, active_inflight_count, peak_cached_tokens

            if max_concurrency is not None and active_inflight_count >= max_concurrency:
                return False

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
                ewma_delay = (
                    obs_delay if ewma_delay <= 0.0 else (0.5 * obs_delay + 0.5 * ewma_delay)
                )
                session_ewma_delay[turn.session_id] = ewma_delay

            aligned_seq = sim._align_key(prompt_mv)
            aligned_tokens = len(aligned_seq) * unit_tokens
            phys_prompt_tokens = (
                _ceil_align(turn.input_tokens, cfg.page_size)
                if cfg.ceil_align_physical_alloc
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

            # Lock matched prefix BEFORE eviction (SGLang invariant)
            sim.inc_lock_ref(matched_node)

            if (
                cfg.enable_admission_queue
                and active_inflight_count > 0
                and phys_prompt_tokens <= cfg.capacity_tokens
            ):
                if (
                    sim.protected_size_ + inflight_uninserted_tokens + uncached_prompt
                    > cfg.capacity_tokens
                ):
                    sim.dec_lock_ref(matched_node)
                    return False

            ttft_s, api_time_s = self._resolve_latencies(turn, matched_tokens)
            finish_t = now_t + api_time_s

            if cfg.lifecycle_mode == "atomic_arrival":
                _evict_for(uncached_prompt, now_t)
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
                    turn,
                    prompt_node,
                    aligned_tokens,
                    trailing,
                    now_t,
                    finish_t,
                    ewma_delay,
                    traj_key,
                    round_idx,
                )
            elif cfg.lifecycle_mode == "three_phase" or cfg.chunked_prefill_size <= 0:
                _evict_for(uncached_prompt, now_t)
                active_inflight_count += 1
                inflight_uninserted_tokens += uncached_prompt
                heapq.heappush(
                    events,
                    (
                        now_t + ttft_s,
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
                            traj_key,
                            round_idx,
                        ),
                    ),
                )
            else:
                chunk_sz = cfg.chunked_prefill_size
                first_chunk = min(uncached_prompt, chunk_sz)
                _evict_for(first_chunk, now_t)
                active_inflight_count += 1
                inflight_uninserted_tokens += first_chunk

                n_chunks = max(1, (uncached_prompt + chunk_sz - 1) // chunk_sz)
                chunk_dt = ttft_s / n_chunks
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
                            traj_key,
                            round_idx,
                        ),
                    ),
                )

            queue_wait = max(0.0, now_t - scheduled_arrival_t)
            first_token_lat = queue_wait + ttft_s
            out_len = max(0, turn.output_tokens)
            if out_len > 1:
                decode_dur = max(0.0, api_time_s - ttft_s)
                tpot = decode_dur / (out_len - 1)
                gen_lats = [first_token_lat] + [tpot] * (out_len - 1)
            else:
                gen_lats = [first_token_lat]

            stats_list_raw.append(
                RequestStats(
                    rid=f"req_{turn.turn_id}",
                    last_event_time=finish_t,
                    input_length=int(turn.input_tokens),
                    output_length=int(turn.output_tokens),
                    final_reused_tokens=int(matched_tokens),
                    prefetch_complete_tokens=0,
                    queue_start=float(scheduled_arrival_t),
                    queue_end=float(now_t),
                    created_time=float(scheduled_arrival_t),
                    gen_token_latencies=gen_lats,
                )
            )
            peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())
            return True

        while events:
            event_t, kind, _turn_id, payload = heapq.heappop(events)

            if kind == 3:
                turn, sched_arr_t, traj_key, round_idx = payload
                if waiting_queue:
                    waiting_queue.append((turn, sched_arr_t, traj_key, round_idx))
                    queued_requests += 1
                elif not _admit_turn(turn, sched_arr_t, event_t, traj_key, round_idx):
                    waiting_queue.append((turn, sched_arr_t, traj_key, round_idx))
                    queued_requests += 1
                continue

            if kind == 2:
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
                    traj_key,
                    round_idx,
                ) = payload
                inflight_uninserted_tokens = max(0, inflight_uninserted_tokens - held_chunk_tokens)

                prompt_mv, _ = turn.packed_key_view()
                commit_tokens = min(
                    aligned_tokens, (computed_tokens // cfg.page_size) * cfg.page_size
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

                if computed_tokens < phys_prompt_tokens and cfg.chunked_prefill_size > 0:
                    next_chunk = min(
                        phys_prompt_tokens - computed_tokens, cfg.chunked_prefill_size
                    )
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
                                traj_key,
                                round_idx,
                            ),
                        ),
                    )
                else:
                    trailing = max(0, phys_prompt_tokens - aligned_tokens)
                    _schedule_decode_or_finish(
                        turn,
                        new_lock,
                        aligned_tokens,
                        trailing,
                        event_t,
                        finish_t,
                        ewma_delay,
                        traj_key,
                        round_idx,
                    )
                continue

            if kind == 1:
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
                    traj_key,
                    round_idx,
                ) = payload
                inc = step_inc + (rem if step_idx == total_steps else 0)
                if inc > 0:
                    _evict_for(inc, event_t)
                    inflight_uninserted_tokens += inc
                    held_so_far += inc
                peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())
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
                                traj_key,
                                round_idx,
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
                            (
                                turn,
                                lock_node,
                                aligned_tokens,
                                held_so_far,
                                ewma_delay,
                                traj_key,
                                round_idx,
                            ),
                        ),
                    )
                continue

            # kind == 0: FINISH
            turn, lock_node, aligned_tokens, decode_hold, ewma_delay, traj_key, round_idx = payload
            inflight_uninserted_tokens = max(0, inflight_uninserted_tokens - decode_hold)
            is_sub = turn.subagent_id is not None

            if cfg.include_output_kv and turn.output_tokens > 0:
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
                        split_prompt_priority=cfg.split_prompt_priority,
                        session_id=turn.session_id,
                        is_subagent=is_sub,
                        session_ewma_delay_s=ewma_delay,
                    )

            sim.dec_lock_ref(lock_node)
            active_inflight_count = max(0, active_inflight_count - 1)
            if not is_sub:
                session_last_finish[turn.session_id] = event_t
            peak_cached_tokens = max(peak_cached_tokens, _effective_pool_used())

            # Closed-loop multi-turn virtual-clock trigger:
            # Schedule round k+1 at finish_t(k) + tool_call_delay_s!
            if use_closed_loop and traj_key is not None:
                traj_turns = trajectories[traj_key]
                next_idx = round_idx + 1
                if next_idx < len(traj_turns):
                    next_turn = traj_turns[next_idx]
                    next_arr = event_t + max(0.0, float(next_turn.tool_call_delay_s))
                    heapq.heappush(
                        events,
                        (next_arr, 3, next_turn.turn_id, (next_turn, next_arr, traj_key, next_idx)),
                    )

            while waiting_queue:
                nxt_turn, nxt_arr, nxt_traj, nxt_ridx = waiting_queue[0]
                if _admit_turn(nxt_turn, nxt_arr, event_t, nxt_traj, nxt_ridx):
                    waiting_queue.popleft()
                else:
                    break

        stats_list = sorted(stats_list_raw, key=lambda r: (r.created_time, r.rid))
        if stats_list:
            min_created = stats_list[0].created_time
            if min_created != 0.0:
                for item in stats_list:
                    item.created_time -= min_created
                    item.queue_start -= min_created
                    item.queue_end -= min_created
                    item.last_event_time -= min_created

        self._last_request_stats = stats_list
        total_reused = sum(r.final_reused_tokens for r in stats_list)
        metrics = _compute_hisim_metrics(
            stats_list,
            time_cost_s=time.perf_counter() - t_wall_start,
            extra={
                "policy": cfg.eviction_policy,
                "capacity_tokens": cfg.capacity_tokens,
                "page_size": cfg.page_size,
                "closed_loop": use_closed_loop,
                "total_reused_tokens": total_reused,
                "total_evicted_tokens": total_evicted_tokens,
                "peak_cached_tokens": peak_cached_tokens,
                "capacity_overflow_events": overflow_events,
                "queued_requests": queued_requests,
            },
        )
        self._last_metrics = metrics

        if out_path is not None:
            self._write_outputs(out_path, metrics, stats_list)

        return metrics

    @staticmethod
    def _write_outputs(
        output_dir: Path,
        metrics: Dict[str, Any],
        stats_list: List[RequestStats],
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "metrics.json").open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        with (output_dir / "request.jsonl").open("w", encoding="utf-8") as fh:
            for item in stats_list:
                fh.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
