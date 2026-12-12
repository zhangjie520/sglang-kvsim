"""Closed-loop multi-turn replayer, Prometheus metrics scraper, mock SGLang server & calibration."""

from __future__ import annotations

import array
import asyncio
import concurrent.futures
import json
import math
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import httpx

from sglang_kvsim.radix_sim import (
    RadixCacheSimulator,
    SimConfig,
    SimulationResult,
    _ceil_align,
    simulate_dataset,
)
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{([^}]*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)"
    r"(?:\s+\d+)?$"
)


def _seq_to_int_list(seq: Sequence[int] | array.array | None) -> List[int]:
    """Convert `array.array` or any int sequence cleanly into a JSON-serializable `list[int]`."""
    if not seq:
        return []
    if isinstance(seq, array.array):
        return seq.tolist()
    return [int(x) for x in seq]


def parse_sglang_metrics_text(raw_text: str) -> Dict[str, float]:
    """Parse SGLang `/metrics` payload in either Prometheus text format or JSON format.

    Extracts standard SGLang KV cache metrics including:
    - `sglang:cache_hit_rate`
    - `sglang:cached_tokens_total`
    - `sglang:prompt_tokens_total`
    as well as any other numeric Prometheus series.
    """
    stripped = raw_text.strip()
    if not stripped:
        return {}

    # JSON `/metrics` support
    if stripped.startswith("{"):
        parsed_json = json.loads(stripped)
        out_json: Dict[str, float] = {}
        for k, v in parsed_json.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out_json[str(k)] = float(v)
        if (
            "sglang:cache_hit_rate" not in out_json
            and "sglang:cached_tokens_total" in out_json
            and "sglang:prompt_tokens_total" in out_json
            and out_json["sglang:prompt_tokens_total"] > 0
        ):
            out_json["sglang:cache_hit_rate"] = (
                out_json["sglang:cached_tokens_total"] / out_json["sglang:prompt_tokens_total"]
            )
        return out_json

    # Prometheus text exposition format
    series_vals: Dict[str, List[float]] = {}
    for line in stripped.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, _labels, raw_val = match.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isnan(val):
            continue
        series_vals.setdefault(name, []).append(val)

    metrics: Dict[str, float] = {}
    for name, vals in series_vals.items():
        if not vals:
            continue
        if len(vals) == 1:
            metrics[name] = vals[0]
        elif name.endswith(("_total", "_count", "_sum")):
            metrics[name] = float(sum(vals))
        else:
            metrics[name] = float(sum(vals) / len(vals))

    if (
        "sglang:cache_hit_rate" not in metrics
        and "sglang:cached_tokens_total" in metrics
        and "sglang:prompt_tokens_total" in metrics
        and metrics["sglang:prompt_tokens_total"] > 0
    ):
        metrics["sglang:cache_hit_rate"] = (
            metrics["sglang:cached_tokens_total"] / metrics["sglang:prompt_tokens_total"]
        )
    return metrics


async def scrape_sglang_metrics_async(
    base_url: str,
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    timeout_s: float = 10.0,
    api_key: Optional[str] = None,
    accept: Optional[str] = None,
) -> Dict[str, float]:
    """Async fetch and parse `/metrics` from a live or mock SGLang server."""
    url = f"{base_url.rstrip('/')}/metrics"
    headers: Dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if accept:
        headers["Accept"] = accept

    client_kwargs: Dict[str, Any] = {"timeout": timeout_s, "headers": headers}
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return parse_sglang_metrics_text(resp.text)


def scrape_sglang_metrics(
    base_url: str,
    *,
    transport: Optional[httpx.BaseTransport | httpx.AsyncBaseTransport] = None,
    timeout_s: float = 10.0,
    api_key: Optional[str] = None,
    accept: Optional[str] = None,
) -> Dict[str, float]:
    """Fetch and parse SGLang `/metrics` (both Prometheus text format and JSON).

    Accepts either a real server URL (`transport=None`), a sync `httpx.BaseTransport`,
    or an async `httpx.ASGITransport` for in-process mock testing.
    """
    if isinstance(transport, httpx.AsyncBaseTransport):
        coro = scrape_sglang_metrics_async(
            base_url,
            transport=transport,
            timeout_s=timeout_s,
            api_key=api_key,
            accept=accept,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    url = f"{base_url.rstrip('/')}/metrics"
    headers: Dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if accept:
        headers["Accept"] = accept

    client_kwargs: Dict[str, Any] = {"timeout": timeout_s, "headers": headers}
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return parse_sglang_metrics_text(resp.text)


@dataclass
class ReplayTurnOutput:
    """Telemetry from one closed-loop replayed turn."""

    session_id: str
    trajectory_id: str
    turn_id: int
    round_index: int
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    ttft_s: float
    latency_s: float
    success: bool
    error: Optional[str] = None


@dataclass
class ReplaySummary:
    """Aggregate closed-loop replay metrics aligned with SGLang server metrics."""

    replay_mode: str
    num_sessions: int
    num_requests: int
    successful_requests: int
    total_prompt_tokens: int
    total_cached_tokens: int
    cache_hit_rate: float
    duration_s: float
    mean_ttft_ms: float
    per_turn: List[ReplayTurnOutput] = field(default_factory=list)


@dataclass
class ServerCalibrationResult:
    """Side-by-side calibration output comparing CPU simulator against a live/mock SGLang server."""

    policy: str
    capacity_tokens: int
    page_size: int
    sim_hit_rate: float
    server_hit_rate: float
    prometheus_cache_hit_rate: Optional[float]
    abs_err_pp: float
    prometheus_abs_err_pp: Optional[float]
    sim_total_input_tokens: int
    sim_total_cached_tokens: int
    server_total_prompt_tokens: int
    server_total_cached_tokens: int
    num_requests: int
    successful_requests: int
    sim_result: SimulationResult
    replay_summary: ReplaySummary
    prometheus_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy,
            "capacity_tokens": self.capacity_tokens,
            "page_size": self.page_size,
            "sim_hit_rate": self.sim_hit_rate,
            "server_hit_rate": self.server_hit_rate,
            "prometheus_cache_hit_rate": self.prometheus_cache_hit_rate,
            "abs_err_pp": self.abs_err_pp,
            "prometheus_abs_err_pp": self.prometheus_abs_err_pp,
            "sim_total_input_tokens": self.sim_total_input_tokens,
            "sim_total_cached_tokens": self.sim_total_cached_tokens,
            "server_total_prompt_tokens": self.server_total_prompt_tokens,
            "server_total_cached_tokens": self.server_total_cached_tokens,
            "num_requests": self.num_requests,
            "successful_requests": self.successful_requests,
            "prometheus_metrics": dict(self.prometheus_metrics),
        }


def _deterministic_assistant_reply(turn: TraceTurn) -> str:
    """Synthesize a fixed-length placeholder reply when raw text was redacted."""
    if turn.recorded_assistant_text is not None:
        return turn.recorded_assistant_text
    # Each space-separated word approximates ~1 token cleanly for mock/reconciliation tests
    n_words = max(1, min(turn.output_tokens, 64))
    return " ".join(f"tok{turn.turn_id}_{i}" for i in range(n_words))


def _build_turn_messages(
    turn: TraceTurn,
    session_id: str,
    trajectory_id: str,
    round_idx: int,
) -> List[Dict[str, str]]:
    """Build chat messages for a turn, always sending `[system, user]` on turn 0 when empty."""
    if turn.messages_delta:
        return list(turn.messages_delta)
    if round_idx == 0:
        return [
            {
                "role": "system",
                "content": (
                    f"Agentic workspace session={session_id} trajectory={trajectory_id}."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"[turn={turn.turn_id} sid={session_id} in={turn.input_tokens}]"
                ),
            },
        ]
    return [
        {
            "role": "user",
            "content": (
                f"[tool-result turn={turn.turn_id} sid={session_id} "
                f"delay_s={turn.tool_call_delay_s:.2f} in={turn.input_tokens}]"
            ),
        }
    ]


class ClosedLoopReplayer:
    """Async closed-loop replayer faithful to Topic 3.1/3.2 turn & tool-delay semantics.

    Unlike upstream `server_traffic.py` (which sends the next turn immediately with no
    tool-call gap and always feeds live generated text), `ClosedLoopReplayer`:
    - Waits `tool_call_delay_s * time_scale` after receiving round `k`'s reply before
      sending round `k+1`;
    - Launches concurrent subagent trajectories at their trace-recorded offsets;
    - Sends `[system, user]` on turn 0 when `messages_delta` is empty (matching SGLang
      chat templates) and handles `array.array` hash/token buffers cleanly;
    - Supports `replay_mode="recorded"` (appending recorded assistant history so
      simulator and real SGLang server see identical prefix tokens!) as well as `"live"`.
    """

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        *,
        replay_mode: Literal["recorded", "live"] = "recorded",
        time_scale: float = 0.0,
        max_concurrency: Optional[int] = None,
        timeout_s: float = 60.0,
        api_key: Optional[str] = None,
        respect_trace_order: bool = False,
        send_extra_body: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.replay_mode = replay_mode
        self.time_scale = max(0.0, time_scale)
        self.max_concurrency = max_concurrency
        self.timeout_s = timeout_s
        self.api_key = api_key
        self.respect_trace_order = respect_trace_order
        self.send_extra_body = send_extra_body

    def _build_payload(
        self,
        history: List[Dict[str, str]],
        session_id: str,
        trajectory_id: str,
        turn: TraceTurn,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(history),
            "max_tokens": max(1, turn.output_tokens),
            "temperature": 0.0,
            "stream": False,
        }
        if self.send_extra_body:
            extra: Dict[str, Any] = {
                "session_id": session_id,
                "trajectory_id": trajectory_id,
                "subagent_id": turn.subagent_id,
                "turn_id": int(turn.turn_id),
                "block_size": int(turn.block_size),
                "hash_ids": _seq_to_int_list(turn.hash_ids),
                "prompt_tokens_hint": int(turn.input_tokens),
                "output_tokens_hint": int(turn.output_tokens),
                "priority": int(turn.priority),
            }
            if turn.token_ids:
                extra["token_ids"] = _seq_to_int_list(turn.token_ids)
            payload["extra_body"] = extra
        return payload

    async def _send_turn(
        self,
        client: httpx.AsyncClient,
        sem: Optional[asyncio.Semaphore],
        history: List[Dict[str, str]],
        session_id: str,
        trajectory_id: str,
        turn: TraceTurn,
        round_idx: int,
    ) -> ReplayTurnOutput:
        msgs = _build_turn_messages(turn, session_id, trajectory_id, round_idx)
        history.extend(msgs)
        payload = self._build_payload(history, session_id, trajectory_id, turn)

        req_start = time.perf_counter()
        try:
            if sem is not None:
                async with sem:
                    resp = await client.post(
                        f"{self.base_url}/v1/chat/completions", json=payload
                    )
            else:
                resp = await client.post(
                    f"{self.base_url}/v1/chat/completions", json=payload
                )
            latency = time.perf_counter() - req_start
            resp.raise_for_status()
            body = resp.json()
            usage = body.get("usage", {})
            prompt_details = usage.get("prompt_tokens_details") or {}
            cached_tokens = int(
                prompt_details.get("cached_tokens", usage.get("cached_tokens", 0))
            )
            prompt_tokens = int(usage.get("prompt_tokens", turn.input_tokens))
            comp_tokens = int(usage.get("completion_tokens", turn.output_tokens))
            live_reply = (
                body.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

            assistant_content = (
                _deterministic_assistant_reply(turn)
                if self.replay_mode == "recorded"
                else str(live_reply)
            )
            history.append({"role": "assistant", "content": assistant_content})

            return ReplayTurnOutput(
                session_id=session_id,
                trajectory_id=trajectory_id,
                turn_id=turn.turn_id,
                round_index=round_idx,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                output_tokens=comp_tokens,
                ttft_s=latency,
                latency_s=latency,
                success=True,
            )
        except Exception as exc:
            latency = time.perf_counter() - req_start
            return ReplayTurnOutput(
                session_id=session_id,
                trajectory_id=trajectory_id,
                turn_id=turn.turn_id,
                round_index=round_idx,
                prompt_tokens=turn.input_tokens,
                cached_tokens=0,
                output_tokens=0,
                ttft_s=latency,
                latency_s=latency,
                success=False,
                error=str(exc),
            )

    async def _run_trajectory(
        self,
        client: httpx.AsyncClient,
        sem: Optional[asyncio.Semaphore],
        session_id: str,
        trajectory_id: str,
        turns: List[TraceTurn],
        t0_wall: float,
    ) -> List[ReplayTurnOutput]:
        if not turns:
            return []

        first_arrival = turns[0].arrival_offset_s * self.time_scale
        if first_arrival > 0:
            elapsed = time.perf_counter() - t0_wall
            if first_arrival > elapsed:
                await asyncio.sleep(first_arrival - elapsed)

        history: List[Dict[str, str]] = []
        outputs: List[ReplayTurnOutput] = []

        for idx, turn in enumerate(turns):
            if idx > 0 and self.time_scale > 0 and turn.tool_call_delay_s > 0:
                await asyncio.sleep(turn.tool_call_delay_s * self.time_scale)

            out = await self._send_turn(
                client, sem, history, session_id, trajectory_id, turn, idx
            )
            outputs.append(out)
            if not out.success:
                break

        return outputs

    async def replay_async(
        self,
        dataset: TraceDataset,
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> ReplaySummary:
        """Execute closed-loop replay across all sessions & subagents."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        sem = asyncio.Semaphore(self.max_concurrency) if self.max_concurrency else None
        t0 = time.perf_counter()

        client_kwargs: Dict[str, Any] = {"timeout": self.timeout_s, "headers": headers}
        if transport is not None:
            client_kwargs["transport"] = transport

        all_turns: List[ReplayTurnOutput] = []
        async with httpx.AsyncClient(**client_kwargs) as client:
            if self.respect_trace_order and self.time_scale == 0.0:
                # Deterministic global-arrival dispatch preserving per-trajectory closed-loop history.
                histories: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
                round_indices: Dict[Tuple[str, str], int] = {}
                failed_trajs: set[Tuple[str, str]] = set()
                for turn in dataset.all_turns():
                    traj_id = turn.subagent_id or turn.session_id
                    traj_key = (turn.session_id, traj_id)
                    if traj_key in failed_trajs:
                        continue
                    hist = histories.setdefault(traj_key, [])
                    r_idx = round_indices.get(traj_key, 0)
                    round_indices[traj_key] = r_idx + 1
                    out = await self._send_turn(
                        client, sem, hist, turn.session_id, traj_id, turn, r_idx
                    )
                    all_turns.append(out)
                    if not out.success:
                        failed_trajs.add(traj_key)
            else:
                tasks = []
                for sess in dataset.sessions:
                    grouped: Dict[str, List[TraceTurn]] = {}
                    for turn in sess.sorted_turns():
                        traj_id = turn.subagent_id or sess.session_id
                        grouped.setdefault(traj_id, []).append(turn)
                    for traj_id, traj_turns in grouped.items():
                        tasks.append(
                            asyncio.create_task(
                                self._run_trajectory(
                                    client, sem, sess.session_id, traj_id, traj_turns, t0
                                )
                            )
                        )
                nested_results = await asyncio.gather(*tasks)
                all_turns = [item for sub in nested_results for item in sub]

        duration = time.perf_counter() - t0
        ok = [r for r in all_turns if r.success]
        total_prompt = sum(r.prompt_tokens for r in ok)
        total_cached = sum(r.cached_tokens for r in ok)
        mean_ttft_ms = (
            (sum(r.ttft_s for r in ok) / len(ok) * 1000.0) if ok else 0.0
        )
        return ReplaySummary(
            replay_mode=self.replay_mode,
            num_sessions=len(dataset.sessions),
            num_requests=len(all_turns),
            successful_requests=len(ok),
            total_prompt_tokens=total_prompt,
            total_cached_tokens=total_cached,
            cache_hit_rate=(total_cached / total_prompt) if total_prompt > 0 else 0.0,
            duration_s=duration,
            mean_ttft_ms=mean_ttft_ms,
            per_turn=all_turns,
        )


def create_mock_sglang_app(
    sim_config: SimConfig,
    unit_tokens: int = 64,
    *,
    model_name: str = "mock-sglang",
    eviction_policy: Optional[str] = None,
    tlru_threshold_tokens: Optional[int] = None,
    tlru_next_prompt_estimate_tokens: Optional[int] = None,
):
    """Build an in-process FastAPI server mirroring SGLang `/v1/chat/completions`, `/metrics`, `/flush_cache`.

    Supports all 4 official eviction policies (`lru`, `slru`, `tlru`, `priority`) plus
    registered custom policies, `tlru_threshold_tokens`, `match_max_minus_one`,
    lock-before-evict, chunked-prefill / decode KV accounting, and Prometheus text
    `/metrics` (or JSON when `Accept: application/json`).
    """
    from fastapi import FastAPI, Header
    from fastapi.responses import JSONResponse, PlainTextResponse

    cfg_updates: Dict[str, Any] = {}
    if eviction_policy is not None:
        cfg_updates["eviction_policy"] = eviction_policy
    if tlru_threshold_tokens is not None:
        cfg_updates["tlru_threshold_tokens"] = tlru_threshold_tokens
    if tlru_next_prompt_estimate_tokens is not None:
        cfg_updates["tlru_next_prompt_estimate_tokens"] = tlru_next_prompt_estimate_tokens
    cfg = replace(sim_config, **cfg_updates) if cfg_updates else sim_config
    cfg.validate()

    app = FastAPI(title="Mock SGLang Server (sglang-kvsim)")
    cache = RadixCacheSimulator(config=cfg, unit_tokens=unit_tokens)
    state: Dict[str, Any] = {
        "clock": 0.0,
        "total_prompt": 0,
        "total_cached": 0,
        "total_evicted": 0,
        "num_requests": 0,
    }

    @app.get("/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok", "policy": cfg.eviction_policy}

    @app.post("/flush_cache")
    async def flush_cache() -> Dict[str, Any]:
        cache.reset()
        state["clock"] = 0.0
        state["total_prompt"] = 0
        state["total_cached"] = 0
        state["total_evicted"] = 0
        state["num_requests"] = 0
        return {"status": "flushed"}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Dict[str, Any]) -> Dict[str, Any]:
        extra = req.get("extra_body") or {}
        if unit_tokens == 1 and extra.get("token_ids"):
            key_seq = [int(x) for x in extra["token_ids"]]
        else:
            key_seq = [int(x) for x in extra.get("hash_ids", [])]

        prompt_tokens = int(extra.get("prompt_tokens_hint", len(key_seq) * unit_tokens))
        output_tokens = int(extra.get("output_tokens_hint", req.get("max_tokens", 1)))
        priority = int(extra.get("priority", 0))
        session_id = str(extra.get("session_id", ""))
        is_subagent = extra.get("subagent_id") is not None

        state["clock"] += 1.0
        t_now = float(state["clock"])

        aligned_seq = cache._align_key(key_seq)
        aligned_tokens = len(aligned_seq) * unit_tokens
        phys_prompt = (
            _ceil_align(prompt_tokens, cfg.page_size)
            if cfg.ceil_align_physical_alloc
            else aligned_tokens
        )
        if cfg.match_max_minus_one:
            max_match = (
                ((prompt_tokens - 1) // cfg.page_size) * cfg.page_size
                if prompt_tokens > 1
                else 0
            )
        else:
            max_match = aligned_tokens

        matched, mnode = cache.match_prefix(
            key_seq,
            t_now,
            max_tokens=max_match,
            session_id=session_id,
            is_subagent=is_subagent,
        )
        uncached_prompt = max(0, phys_prompt - matched)

        # CRITICAL SGLang invariant: lock matched prefix BEFORE any eviction!
        cache.inc_lock_ref(mnode)

        def _evict_if_needed(needed: int) -> None:
            if needed <= 0:
                return
            if cache.total_cached_tokens + needed > cfg.capacity_tokens:
                ev = cache.evict(
                    (cache.total_cached_tokens + needed) - cfg.capacity_tokens,
                    now_wall_s=t_now,
                )
                state["total_evicted"] += ev

        if cfg.lifecycle_mode == "continuous_batching" and cfg.chunked_prefill_size > 0:
            chunk_sz = cfg.chunked_prefill_size
            lock_node = mnode
            inserted_so_far = matched
            computed = matched
            first_iter = True
            while computed < phys_prompt or first_iter:
                first_iter = False
                chunk = min(max(0, phys_prompt - computed), chunk_sz)
                _evict_if_needed(chunk)
                computed += chunk
                commit_tokens = min(
                    aligned_tokens, (computed // cfg.page_size) * cfg.page_size
                )
                commit_units = commit_tokens // unit_tokens
                _, new_lock = cache.insert(
                    aligned_seq[:commit_units],
                    t_now,
                    priority=priority,
                    inserted_len_tokens=inserted_so_far,
                    session_id=session_id,
                    is_subagent=is_subagent,
                )
                cache.inc_lock_ref(new_lock)
                cache.dec_lock_ref(lock_node)
                lock_node = new_lock
                inserted_so_far = commit_tokens
        else:
            _evict_if_needed(uncached_prompt)
            _, lock_node = cache.insert(
                aligned_seq,
                t_now,
                priority=priority,
                inserted_len_tokens=matched,
                session_id=session_id,
                is_subagent=is_subagent,
            )
            cache.inc_lock_ref(lock_node)
            cache.dec_lock_ref(mnode)

        # Trailing partial prompt page + inflight decode KV allocation while prompt stays locked
        trailing = max(0, phys_prompt - aligned_tokens)
        total_dec = (
            _ceil_align(output_tokens, cfg.page_size)
            if (cfg.account_inflight_decode_kv and output_tokens > 0)
            else 0
        )
        _evict_if_needed(trailing + total_dec)

        # Optional output KV checkpoint mirroring `radix_cache.py:570-586`
        if cfg.include_output_kv and output_tokens > 0:
            n_out_units = output_tokens // unit_tokens
            if n_out_units > 0:
                turn_id = int(extra.get("turn_id", state["num_requests"]))
                out_base = 9_000_000_000_000 + turn_id * 1_000_000
                full_arr = array.array("q", aligned_seq)
                full_arr.extend(out_base + i for i in range(n_out_units))
                full_aligned = cache._align_key(full_arr)
                extra_needed = max(0, len(full_aligned) * unit_tokens - aligned_tokens)
                if extra_needed > 0:
                    _evict_if_needed(extra_needed)
                    cache.checkpoint_prompt_and_output(
                        aligned_seq,
                        full_arr,
                        t_now,
                        priority=priority,
                        inserted_len_tokens=aligned_tokens,
                        split_prompt_priority=cfg.split_prompt_priority,
                        session_id=session_id,
                        is_subagent=is_subagent,
                    )

        # Unlock strictly after checkpoint
        cache.dec_lock_ref(lock_node)

        state["total_prompt"] += prompt_tokens
        state["total_cached"] += matched
        state["num_requests"] += 1
        return {
            "id": f"mock-{extra.get('turn_id', state['num_requests'])}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": max(1, output_tokens),
                "total_tokens": prompt_tokens + max(1, output_tokens),
                "prompt_tokens_details": {"cached_tokens": matched},
            },
        }

    @app.get("/metrics")
    async def metrics(accept: Optional[str] = Header(default=None)):
        tp = state["total_prompt"]
        tc = state["total_cached"]
        hit_rate = (tc / tp) if tp > 0 else 0.0
        accept_hdr = (accept or "").lower()
        if "application/json" in accept_hdr:
            return JSONResponse(
                {
                    "sglang:cache_hit_rate": hit_rate,
                    "sglang:cached_tokens_total": float(tc),
                    "sglang:prompt_tokens_total": float(tp),
                    "sglang:evicted_tokens_total": float(state["total_evicted"]),
                    "sglang:radix_cache_tokens": float(cache.total_cached_tokens),
                    "sglang:num_requests_total": float(state["num_requests"]),
                }
            )
        labels = f'model_name="{model_name}",policy="{cfg.eviction_policy}"'
        body = (
            "# HELP sglang:cache_hit_rate The prefix cache hit rate.\n"
            "# TYPE sglang:cache_hit_rate gauge\n"
            f"sglang:cache_hit_rate{{{labels}}} {hit_rate:.12g}\n"
            "# HELP sglang:cached_tokens_total Total cached prompt tokens.\n"
            "# TYPE sglang:cached_tokens_total counter\n"
            f"sglang:cached_tokens_total{{{labels}}} {float(tc):.12g}\n"
            "# HELP sglang:prompt_tokens_total Total prompt tokens processed.\n"
            "# TYPE sglang:prompt_tokens_total counter\n"
            f"sglang:prompt_tokens_total{{{labels}}} {float(tp):.12g}\n"
            "# HELP sglang:evicted_tokens_total Total evicted KV cache tokens.\n"
            "# TYPE sglang:evicted_tokens_total counter\n"
            f"sglang:evicted_tokens_total{{{labels}}} {float(state['total_evicted']):.12g}\n"
            "# HELP sglang:radix_cache_tokens Current cached KV tokens in RadixCache.\n"
            "# TYPE sglang:radix_cache_tokens gauge\n"
            f"sglang:radix_cache_tokens{{{labels}}} {float(cache.total_cached_tokens):.12g}\n"
        )
        return PlainTextResponse(
            body, media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    return app


async def calibrate_against_server_async(
    dataset: TraceDataset,
    base_url: str,
    policy: str,
    capacity_tokens: int,
    *,
    page_size: int = 64,
    tlru_threshold_tokens: int = 65_536,
    tlru_next_prompt_estimate_tokens: int = 4_096,
    slru_protected_threshold: int = 2,
    match_max_minus_one: bool = True,
    lifecycle_mode: str = "continuous_batching",
    chunked_prefill_size: int = 8_192,
    decode_alloc_steps: int = 0,
    include_output_kv: bool = False,
    account_inflight_decode_kv: bool = True,
    model: str = "default",
    replay_mode: Literal["recorded", "live"] = "recorded",
    time_scale: float = 0.0,
    max_concurrency: Optional[int] = None,
    respect_trace_order: bool = False,
    send_extra_body: bool = True,
    timeout_s: float = 60.0,
    api_key: Optional[str] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    flush_before_replay: bool = False,
    sim_config: Optional[SimConfig] = None,
) -> ServerCalibrationResult:
    """Async calibration of offline `sglang-kvsim` against a live or mock SGLang server."""
    cfg = sim_config or SimConfig(
        capacity_tokens=capacity_tokens,
        eviction_policy=policy,
        page_size=page_size,
        slru_protected_threshold=slru_protected_threshold,
        tlru_threshold_tokens=tlru_threshold_tokens,
        tlru_next_prompt_estimate_tokens=tlru_next_prompt_estimate_tokens,
        match_max_minus_one=match_max_minus_one,
        lifecycle_mode=lifecycle_mode,
        chunked_prefill_size=chunked_prefill_size,
        decode_alloc_steps=decode_alloc_steps,
        include_output_kv=include_output_kv,
        account_inflight_decode_kv=account_inflight_decode_kv,
    )
    sim_res = simulate_dataset(dataset, cfg)

    if flush_before_replay:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        ckw: Dict[str, Any] = {"timeout": timeout_s, "headers": headers}
        if transport is not None:
            ckw["transport"] = transport
        try:
            async with httpx.AsyncClient(**ckw) as client:
                await client.post(f"{base_url.rstrip('/')}/flush_cache")
        except Exception:
            pass

    metrics_before: Dict[str, float] = {}
    try:
        metrics_before = await scrape_sglang_metrics_async(
            base_url, transport=transport, timeout_s=min(timeout_s, 10.0), api_key=api_key
        )
    except Exception:
        metrics_before = {}

    replayer = ClosedLoopReplayer(
        base_url=base_url,
        model=model,
        replay_mode=replay_mode,
        time_scale=time_scale,
        max_concurrency=max_concurrency,
        timeout_s=timeout_s,
        api_key=api_key,
        respect_trace_order=respect_trace_order,
        send_extra_body=send_extra_body,
    )
    replay_summary = await replayer.replay_async(dataset, transport=transport)

    metrics_after: Dict[str, float] = {}
    try:
        metrics_after = await scrape_sglang_metrics_async(
            base_url, transport=transport, timeout_s=min(timeout_s, 10.0), api_key=api_key
        )
    except Exception:
        metrics_after = {}

    prom_hit_rate: Optional[float] = None
    if metrics_after:
        before_c = metrics_before.get("sglang:cached_tokens_total", 0.0)
        before_p = metrics_before.get("sglang:prompt_tokens_total", 0.0)
        after_c = metrics_after.get("sglang:cached_tokens_total")
        after_p = metrics_after.get("sglang:prompt_tokens_total")
        if (
            after_c is not None
            and after_p is not None
            and (after_p - before_p) > 0
            and before_p > 0
        ):
            prom_hit_rate = (after_c - before_c) / (after_p - before_p)
        elif "sglang:cache_hit_rate" in metrics_after:
            prom_hit_rate = metrics_after["sglang:cache_hit_rate"]
        elif after_c is not None and after_p is not None and after_p > 0:
            prom_hit_rate = after_c / after_p

    server_hit_rate = (
        replay_summary.cache_hit_rate
        if replay_summary.total_prompt_tokens > 0
        else (prom_hit_rate if prom_hit_rate is not None else 0.0)
    )
    abs_err_pp = abs(sim_res.prefix_cache_hit_rate - server_hit_rate) * 100.0
    prom_err_pp = (
        abs(sim_res.prefix_cache_hit_rate - prom_hit_rate) * 100.0
        if prom_hit_rate is not None
        else None
    )

    return ServerCalibrationResult(
        policy=cfg.eviction_policy,
        capacity_tokens=cfg.capacity_tokens,
        page_size=cfg.page_size,
        sim_hit_rate=sim_res.prefix_cache_hit_rate,
        server_hit_rate=server_hit_rate,
        prometheus_cache_hit_rate=prom_hit_rate,
        abs_err_pp=abs_err_pp,
        prometheus_abs_err_pp=prom_err_pp,
        sim_total_input_tokens=sim_res.total_input_tokens,
        sim_total_cached_tokens=sim_res.total_cached_tokens,
        server_total_prompt_tokens=replay_summary.total_prompt_tokens,
        server_total_cached_tokens=replay_summary.total_cached_tokens,
        num_requests=replay_summary.num_requests,
        successful_requests=replay_summary.successful_requests,
        sim_result=sim_res,
        replay_summary=replay_summary,
        prometheus_metrics=metrics_after,
    )


def calibrate_against_server(
    dataset: TraceDataset,
    base_url: str,
    policy: str,
    capacity_tokens: int,
    *,
    page_size: int = 64,
    tlru_threshold_tokens: int = 65_536,
    tlru_next_prompt_estimate_tokens: int = 4_096,
    slru_protected_threshold: int = 2,
    match_max_minus_one: bool = True,
    lifecycle_mode: str = "continuous_batching",
    chunked_prefill_size: int = 8_192,
    decode_alloc_steps: int = 0,
    include_output_kv: bool = False,
    account_inflight_decode_kv: bool = True,
    model: str = "default",
    replay_mode: Literal["recorded", "live"] = "recorded",
    time_scale: float = 0.0,
    max_concurrency: Optional[int] = None,
    respect_trace_order: bool = False,
    send_extra_body: bool = True,
    timeout_s: float = 60.0,
    api_key: Optional[str] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    flush_before_replay: bool = False,
    sim_config: Optional[SimConfig] = None,
) -> ServerCalibrationResult:
    """Calibrate offline `sglang-kvsim` against a live or mock SGLang server."""
    coro = calibrate_against_server_async(
        dataset=dataset,
        base_url=base_url,
        policy=policy,
        capacity_tokens=capacity_tokens,
        page_size=page_size,
        tlru_threshold_tokens=tlru_threshold_tokens,
        tlru_next_prompt_estimate_tokens=tlru_next_prompt_estimate_tokens,
        slru_protected_threshold=slru_protected_threshold,
        match_max_minus_one=match_max_minus_one,
        lifecycle_mode=lifecycle_mode,
        chunked_prefill_size=chunked_prefill_size,
        decode_alloc_steps=decode_alloc_steps,
        include_output_kv=include_output_kv,
        account_inflight_decode_kv=account_inflight_decode_kv,
        model=model,
        replay_mode=replay_mode,
        time_scale=time_scale,
        max_concurrency=max_concurrency,
        respect_trace_order=respect_trace_order,
        send_extra_body=send_extra_body,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
        flush_before_replay=flush_before_replay,
        sim_config=sim_config,
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()
