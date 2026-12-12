"""Adapter for SemiAnalysis/WEKA AgentX traces (`semianalysisai/cc-traces-weka-*`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn


def _extract_trajectory_turns(
    raw_requests: List[Dict[str, Any]],
    session_id: str,
    block_size: int,
    start_turn_id: int,
    parent_session_id: Optional[str] = None,
    subagent_id: Optional[str] = None,
    hash_namespace_offset: int = 0,
) -> tuple[List[TraceTurn], List[Dict[str, Any]], int]:
    """Convert a linear sequence of proxy requests into TraceTurn objects.

    Returns (turns, nested_subagent_entries, next_turn_id).
    """
    turns: List[TraceTurn] = []
    subagents: List[Dict[str, Any]] = []
    turn_id = start_turn_id
    prev_end_s: Optional[float] = None

    for req in raw_requests:
        if req.get("type") == "subagent":
            subagents.append(req)
            continue

        t_arrival = float(req.get("t", 0.0))
        api_time = max(0.0, float(req.get("api_time", 0.0) or 0.0))
        if prev_end_s is None:
            delay = 0.0
        else:
            delay = max(0.0, t_arrival - prev_end_s)
        prev_end_s = t_arrival + api_time

        raw_hashes = [int(h) for h in req.get("hash_ids", [])]
        if hash_namespace_offset:
            scoped_hashes = [hash_namespace_offset + h for h in raw_hashes]
        else:
            scoped_hashes = raw_hashes

        in_tokens = int(req.get("in", len(raw_hashes) * block_size))
        out_tokens = int(req.get("out", 0))
        turns.append(
            TraceTurn(
                turn_id=turn_id,
                session_id=session_id,
                arrival_offset_s=t_arrival,
                tool_call_delay_s=delay,
                api_time_s=api_time,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                block_size=block_size,
                hash_ids=scoped_hashes,
                model=str(req.get("model", "unknown")),
                request_type=str(req.get("type", "s")),
                parent_session_id=parent_session_id,
                subagent_id=subagent_id,
                ttft_s=float(req["ttft"]) if req.get("ttft") is not None else None,
                priority=1 if subagent_id is None else 0,
            )
        )
        turn_id += 1

    return turns, subagents, turn_id


def load_weka_traces(
    path: str | Path,
    *,
    max_traces: Optional[int] = None,
    session_start_stride_s: float = 0.0,
    scope_local_hashes: bool = True,
) -> TraceDataset:
    """Load AgentX Weka JSONL traces into canonical `TraceDataset`.

    Args:
        path: Path to `traces.jsonl` (each line is one Weka session trace).
        max_traces: Optional cap on number of top-level traces to load.
        session_start_stride_s: Optional arrival offset applied per session index
            (`idx * session_start_stride_s`) to simulate multi-tenant staggered arrival.
            Default `0.0` aligns all traces at `t=0.0` (maximum concurrency) or retains
            trace timestamps as-is.
        scope_local_hashes: When `hash_id_scope == "local"` in the Weka file, offset
            each session's integer hash IDs by a unique 64-bit-safe stride so sessions
            do not spuriously collide in a shared Radix tree!
    """
    src_path = Path(path)
    sessions: List[TraceSession] = []
    global_turn_id = 0

    with src_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if max_traces is not None and idx >= max_traces:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            session_id = str(row.get("id", f"weka_{idx}"))
            block_size = int(row.get("block_size", 64))
            hash_scope = str(row.get("hash_id_scope", "local"))
            # Weka `local` hash IDs start from 0 per trace; namespace per trace!
            ns_offset = (idx + 1) * 1_000_000_000 if (scope_local_hashes and hash_scope == "local") else 0
            shift_s = idx * session_start_stride_s

            main_turns, subagent_entries, global_turn_id = _extract_trajectory_turns(
                row.get("requests", []),
                session_id=session_id,
                block_size=block_size,
                start_turn_id=global_turn_id,
                hash_namespace_offset=ns_offset,
            )

            all_turns: List[TraceTurn] = list(main_turns)
            for sub in subagent_entries:
                sub_id = str(sub.get("agent_id", f"{session_id}_sub_{len(all_turns)}"))
                sub_turns, _, global_turn_id = _extract_trajectory_turns(
                    sub.get("requests", []),
                    session_id=session_id,
                    block_size=block_size,
                    start_turn_id=global_turn_id,
                    parent_session_id=session_id,
                    subagent_id=sub_id,
                    hash_namespace_offset=ns_offset,
                )
                all_turns.extend(sub_turns)

            if shift_s:
                for t in all_turns:
                    t.arrival_offset_s += shift_s

            sessions.append(
                TraceSession(
                    session_id=session_id,
                    turns=sorted(all_turns, key=lambda t: (t.arrival_offset_s, t.turn_id)),
                    models=[str(m) for m in row.get("models", [])],
                    block_size=block_size,
                    metadata={
                        "hash_id_scope": hash_scope,
                        "raw_request_count": len(row.get("requests", [])),
                    },
                )
            )

    return TraceDataset(
        sessions=sessions,
        metadata={
            "source": str(src_path),
            "format": "weka-agentx",
            "session_start_stride_s": session_start_stride_s,
            "scope_local_hashes": scope_local_hashes,
        },
    )
