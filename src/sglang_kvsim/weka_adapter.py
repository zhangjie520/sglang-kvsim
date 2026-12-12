"""Adapter for SemiAnalysis/WEKA AgentX traces (`semianalysisai/cc-traces-weka-*`)."""

from __future__ import annotations

import array
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn

try:
    import msgspec

    _JSON_DECODE = msgspec.json.decode
except ImportError:  # pragma: no cover
    _JSON_DECODE = json.loads


def _extract_trajectory_turns(
    raw_requests: List[Dict[str, Any]],
    session_id: str,
    block_size: int,
    start_turn_id: int,
    parent_session_id: Optional[str] = None,
    subagent_id: Optional[str] = None,
    hash_namespace_offset: int = 0,
    compact_hashes: bool = True,
) -> Tuple[List[TraceTurn], List[Dict[str, Any]], int]:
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

        raw_hashes = req.get("hash_ids", [])
        if hash_namespace_offset:
            if compact_hashes:
                scoped_hashes: Any = array.array(
                    "q", (hash_namespace_offset + int(h) for h in raw_hashes)
                )
            else:
                scoped_hashes = [hash_namespace_offset + int(h) for h in raw_hashes]
        else:
            if compact_hashes:
                scoped_hashes = array.array("q", (int(h) for h in raw_hashes))
            else:
                scoped_hashes = [int(h) for h in raw_hashes]

        in_tokens = int(req.get("in", len(raw_hashes) * block_size))
        out_tokens = int(req.get("out", 0))
        ttft_raw = req.get("ttft")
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
                ttft_s=float(ttft_raw) if ttft_raw is not None else None,
                priority=1 if subagent_id is None else 0,
            )
        )
        turn_id += 1

    return turns, subagents, turn_id


def iter_weka_sessions(
    path: str | Path,
    *,
    max_traces: Optional[int] = None,
    session_start_stride_s: float = 0.0,
    scope_local_hashes: bool = True,
    session_ids: Optional[Iterable[str]] = None,
    compact_hashes: bool = True,
) -> Iterator[TraceSession]:
    """Stream AgentX Weka JSONL sessions with low memory overhead."""
    src_path = Path(path)
    allowed: Optional[Set[str]] = set(session_ids) if session_ids is not None else None
    global_turn_id = 0
    yielded = 0

    with src_path.open("rb") as fh:
        for idx, raw_line in enumerate(fh):
            if max_traces is not None and yielded >= max_traces:
                break
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            row = _JSON_DECODE(raw_line)
            session_id = str(row.get("id", f"weka_{idx}"))
            if allowed is not None and session_id not in allowed:
                continue

            block_size = int(row.get("block_size", 64))
            hash_scope = str(row.get("hash_id_scope", "local"))
            # Weka `local` hash IDs start from 0 per trace (max observed 238,450);
            # a 1e9 stride per trace index eliminates cross-session hash collisions.
            ns_offset = (
                (idx + 1) * 1_000_000_000
                if (scope_local_hashes and hash_scope == "local")
                else 0
            )
            shift_s = yielded * session_start_stride_s

            main_turns, subagent_entries, global_turn_id = _extract_trajectory_turns(
                row.get("requests", []),
                session_id=session_id,
                block_size=block_size,
                start_turn_id=global_turn_id,
                hash_namespace_offset=ns_offset,
                compact_hashes=compact_hashes,
            )

            all_turns: List[TraceTurn] = list(main_turns)
            sub_group_count = 0
            for sub in subagent_entries:
                sub_group_count += 1
                sub_id = str(sub.get("agent_id", f"{session_id}_sub_{sub_group_count}"))
                sub_turns, nested_subs, global_turn_id = _extract_trajectory_turns(
                    sub.get("requests", []),
                    session_id=session_id,
                    block_size=block_size,
                    start_turn_id=global_turn_id,
                    parent_session_id=session_id,
                    subagent_id=sub_id,
                    hash_namespace_offset=ns_offset,
                    compact_hashes=compact_hashes,
                )
                all_turns.extend(sub_turns)
                # Guard against multi-level subagent nesting in future corpora
                for sub2 in nested_subs:
                    sub2_id = str(sub2.get("agent_id", f"{sub_id}_nested"))
                    sub2_turns, _, global_turn_id = _extract_trajectory_turns(
                        sub2.get("requests", []),
                        session_id=session_id,
                        block_size=block_size,
                        start_turn_id=global_turn_id,
                        parent_session_id=sub_id,
                        subagent_id=sub2_id,
                        hash_namespace_offset=ns_offset,
                        compact_hashes=compact_hashes,
                    )
                    all_turns.extend(sub2_turns)

            if shift_s:
                for t in all_turns:
                    t.arrival_offset_s += shift_s

            sorted_turns = sorted(all_turns, key=lambda t: (t.arrival_offset_s, t.turn_id))
            main_delays = [
                t.tool_call_delay_s for t in main_turns if t.tool_call_delay_s > 0
            ]
            max_in = max((t.input_tokens for t in sorted_turns), default=0)
            yield TraceSession(
                session_id=session_id,
                turns=sorted_turns,
                models=[str(m) for m in row.get("models", [])],
                block_size=block_size,
                metadata={
                    "hash_id_scope": hash_scope,
                    "raw_request_count": len(row.get("requests", [])),
                    "main_requests": len(main_turns),
                    "subagent_groups": sub_group_count,
                    "subagent_requests": len(sorted_turns) - len(main_turns),
                    "max_input_tokens": max_in,
                    "max_tool_delay_s": max(main_delays) if main_delays else 0.0,
                    "mean_tool_delay_s": (
                        sum(main_delays) / len(main_delays) if main_delays else 0.0
                    ),
                },
            )
            yielded += 1


def load_weka_traces(
    path: str | Path,
    *,
    max_traces: Optional[int] = None,
    session_start_stride_s: float = 0.0,
    scope_local_hashes: bool = True,
    session_ids: Optional[Iterable[str]] = None,
    compact_hashes: bool = True,
) -> TraceDataset:
    """Load AgentX Weka JSONL traces into canonical `TraceDataset`."""
    src_path = Path(path)
    sessions = list(
        iter_weka_sessions(
            src_path,
            max_traces=max_traces,
            session_start_stride_s=session_start_stride_s,
            scope_local_hashes=scope_local_hashes,
            session_ids=session_ids,
            compact_hashes=compact_hashes,
        )
    )
    return TraceDataset(
        sessions=sessions,
        metadata={
            "source": src_path.name,
            "format": "weka-agentx",
            "session_start_stride_s": session_start_stride_s,
            "scope_local_hashes": scope_local_hashes,
        },
    )
