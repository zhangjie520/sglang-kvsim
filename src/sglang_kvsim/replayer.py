"""Closed-loop multi-turn replayer (supporting recorded assistant history & live mode)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

import httpx

from sglang_kvsim.radix_sim import RadixCacheSimulator, SimConfig
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn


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


def _deterministic_assistant_reply(turn: TraceTurn) -> str:
    """Synthesize a fixed-length placeholder reply when raw text was redacted."""
    if turn.recorded_assistant_text is not None:
        return turn.recorded_assistant_text
    # Each space-separated word approximates ~1 token cleanly for mock/reconciliation tests
    n_words = max(1, min(turn.output_tokens, 64))
    return " ".join(f"tok{turn.turn_id}_{i}" for i in range(n_words))


class ClosedLoopReplayer:
    """Async closed-loop replayer faithful to Topic 3.1/3.2 turn & tool-delay semantics.

    Unlike upstream `server_traffic.py` (which sends the next turn immediately with no
    tool-call gap and always feeds live generated text), `ClosedLoopReplayer`:
    - Waits `tool_call_delay_s * time_scale` after receiving round `k`'s reply before
      sending round `k+1`;
    - Launches concurrent subagent trajectories at their trace-recorded offsets;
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
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.replay_mode = replay_mode
        self.time_scale = max(0.0, time_scale)
        self.max_concurrency = max_concurrency
        self.timeout_s = timeout_s
        self.api_key = api_key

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

            msgs = turn.messages_delta or [
                {
                    "role": "system" if idx == 0 else "user",
                    "content": f"[turn={turn.turn_id} sid={session_id} in={turn.input_tokens}]",
                }
            ]
            history.extend(msgs)

            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": list(history),
                "max_tokens": max(1, turn.output_tokens),
                "temperature": 0.0,
                "stream": False,
                # Extra trace hints ignored by OpenAI endpoints, usable by mock/instrumented servers
                "extra_body": {
                    "session_id": session_id,
                    "trajectory_id": trajectory_id,
                    "turn_id": turn.turn_id,
                    "hash_ids": list(turn.hash_ids),
                    "prompt_tokens_hint": turn.input_tokens,
                    "priority": turn.priority,
                },
            }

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

                outputs.append(
                    ReplayTurnOutput(
                        session_id=session_id,
                        trajectory_id=trajectory_id,
                        turn_id=turn.turn_id,
                        round_index=idx,
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        output_tokens=comp_tokens,
                        ttft_s=latency,
                        latency_s=latency,
                        success=True,
                    )
                )
            except Exception as exc:
                latency = time.perf_counter() - req_start
                outputs.append(
                    ReplayTurnOutput(
                        session_id=session_id,
                        trajectory_id=trajectory_id,
                        turn_id=turn.turn_id,
                        round_index=idx,
                        prompt_tokens=turn.input_tokens,
                        cached_tokens=0,
                        output_tokens=0,
                        ttft_s=latency,
                        latency_s=latency,
                        success=False,
                        error=str(exc),
                    )
                )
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
        tasks = []
        t0 = time.perf_counter()

        client_kwargs: Dict[str, Any] = {"timeout": self.timeout_s, "headers": headers}
        if transport is not None:
            client_kwargs["transport"] = transport

        async with httpx.AsyncClient(**client_kwargs) as client:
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

        duration = time.perf_counter() - t0
        all_turns = [item for sub in nested_results for item in sub]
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


def create_mock_sglang_app(sim_config: SimConfig, unit_tokens: int = 64):
    """Build an in-process FastAPI server implementing SGLang `/v1/chat/completions` + `/metrics`.

    Allows closed-loop end-to-end verification of `ClosedLoopReplayer` on CPU without GPU.
    """
    from fastapi import FastAPI

    app = FastAPI(title="Mock SGLang Server (sglang-kvsim)")
    cache = RadixCacheSimulator(config=sim_config, unit_tokens=unit_tokens)
    state = {"clock": 0.0, "total_prompt": 0, "total_cached": 0}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Dict[str, Any]) -> Dict[str, Any]:
        extra = req.get("extra_body") or {}
        hash_ids = [int(x) for x in extra.get("hash_ids", [])]
        prompt_tokens = int(extra.get("prompt_tokens_hint", len(hash_ids) * unit_tokens))
        priority = int(extra.get("priority", 0))
        state["clock"] += 1.0
        t_now = state["clock"]

        max_match = (
            ((prompt_tokens - 1) // sim_config.page_size) * sim_config.page_size
            if (sim_config.match_max_minus_one and prompt_tokens > 1)
            else (0 if sim_config.match_max_minus_one else len(cache._align_key(hash_ids)) * unit_tokens)
        )
        matched, mnode = cache.match_prefix(hash_ids, t_now, max_tokens=max_match)
        cache.inc_lock_ref(mnode)
        aligned_tokens = len(cache._align_key(hash_ids)) * unit_tokens
        needed = max(0, aligned_tokens - matched)
        if cache.total_cached_tokens + needed > sim_config.capacity_tokens:
            cache.evict((cache.total_cached_tokens + needed) - sim_config.capacity_tokens)
        _, node = cache.insert(hash_ids, t_now, priority=priority, inserted_len_tokens=matched)
        cache.inc_lock_ref(node)
        cache.dec_lock_ref(mnode)
        cache.dec_lock_ref(node)

        state["total_prompt"] += prompt_tokens
        state["total_cached"] += matched
        return {
            "id": f"mock-{extra.get('turn_id', 0)}",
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
                "completion_tokens": int(req.get("max_tokens", 1)),
                "total_tokens": prompt_tokens + int(req.get("max_tokens", 1)),
                "prompt_tokens_details": {"cached_tokens": matched},
            },
        }

    @app.get("/metrics")
    async def metrics() -> Dict[str, Any]:
        tp = state["total_prompt"]
        tc = state["total_cached"]
        return {"sglang:cache_hit_rate": (tc / tp) if tp > 0 else 0.0}

    return app
