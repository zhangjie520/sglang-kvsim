"""Canonical trace schema and SGLang `agentic-trace` interoperability."""

from __future__ import annotations

import array
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class TraceTurn:
    """One model request inside an agent session or subagent trajectory."""

    turn_id: int
    session_id: str
    arrival_offset_s: float
    tool_call_delay_s: float
    api_time_s: float
    input_tokens: int
    output_tokens: int
    block_size: int = 64
    hash_ids: List[int] = field(default_factory=list)
    token_ids: List[int] = field(default_factory=list)
    model: str = "default"
    request_type: str = "s"
    parent_session_id: Optional[str] = None
    subagent_id: Optional[str] = None
    ttft_s: Optional[float] = None
    priority: int = 0
    messages_delta: List[Dict[str, str]] = field(default_factory=list)
    recorded_assistant_text: Optional[str] = None
    _packed_key_cache: Optional[Tuple[memoryview, int]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def key_sequence(self) -> Tuple[Sequence[int], int]:
        """Return (sequence, unit_tokens) preferring token_ids when available, else hash_ids."""
        if self.token_ids:
            return self.token_ids, 1
        return self.hash_ids, self.block_size

    def packed_key_view(self) -> Tuple[memoryview, int]:
        """Return zero-copy `int64` memoryview and unit_tokens, cached for fast repeated sweeps."""
        cached = self._packed_key_cache
        if cached is not None:
            return cached
        seq, unit_tokens = self.key_sequence()
        if isinstance(seq, array.array) and seq.typecode == "q":
            arr = seq
        else:
            arr = array.array("q", seq)
        mv = memoryview(arr)
        self._packed_key_cache = (mv, unit_tokens)
        return mv, unit_tokens

    def invalidate_key_cache(self) -> None:
        """Clear cached key view if `hash_ids` or `token_ids` was mutated in-place."""
        self._packed_key_cache = None


@dataclass
class TraceSession:
    """A full agent session (main turns plus optional concurrent subagent turns)."""

    session_id: str
    turns: List[TraceTurn]
    models: List[str] = field(default_factory=list)
    block_size: int = 64
    metadata: Dict[str, Any] = field(default_factory=dict)

    def sorted_turns(self) -> List[TraceTurn]:
        """Return turns in deterministic arrival order."""
        return sorted(self.turns, key=lambda t: (t.arrival_offset_s, t.turn_id))


@dataclass
class TraceDataset:
    """Collection of agentic sessions ready for CPU simulation and closed-loop replay."""

    sessions: List[TraceSession]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def all_turns(self) -> List[TraceTurn]:
        """Flatten all turns across sessions ordered by arrival timestamp."""
        turns: List[TraceTurn] = []
        for sess in self.sessions:
            turns.extend(sess.turns)
        return sorted(turns, key=lambda t: (t.arrival_offset_s, t.session_id, t.turn_id))

    def to_sglang_agentic_trace(self, include_subagents: bool = True) -> Dict[str, Any]:
        """Export to extended SGLang `bench_serving` (`agentic-trace`) JSON format.

        Maintains strict compatibility with upstream
        `sglang.benchmark.datasets.agentic_trace.AgenticTraceDataset`
        (`metadata` + `conversations`, where turn 0 includes `[system, user]`
        messages and subsequent turns hold non-assistant message deltas), while
        preserving `session_id`, `parent_session_id`, `subagent_id`,
        `arrival_offset_s`, `tool_call_delay_s`, `api_time_s`, `ttft_s`,
        `output_tokens`, `block_size`, `hash_ids`, `priority`, and
        `recorded_assistant_text` for deterministic closed-loop alignment.
        """
        conversations: List[List[Dict[str, Any]]] = []
        for sess in self.sessions:
            grouped: Dict[str, List[TraceTurn]] = {}
            for turn in sess.sorted_turns():
                if not include_subagents and turn.subagent_id is not None:
                    continue
                traj_key = turn.subagent_id or sess.session_id
                grouped.setdefault(traj_key, []).append(turn)

            for traj_key, traj_turns in grouped.items():
                conv_turns: List[Dict[str, Any]] = []
                for idx, turn in enumerate(traj_turns):
                    if turn.messages_delta:
                        msgs = turn.messages_delta
                    elif idx == 0:
                        # Upstream `AgenticTraceDataset` & chat templates expect
                        # `[system, user]` on turn 0 rather than a lone system msg.
                        msgs = [
                            {
                                "role": "system",
                                "content": (
                                    f"Agentic workspace session={turn.session_id} "
                                    f"trajectory={traj_key}."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"[synthetic-turn session={turn.session_id} "
                                    f"turn={turn.turn_id} tokens={turn.input_tokens}]"
                                ),
                            },
                        ]
                    else:
                        msgs = [
                            {
                                "role": "user",
                                "content": (
                                    f"[tool-result session={turn.session_id} "
                                    f"turn={turn.turn_id} delay_s={turn.tool_call_delay_s:.2f} "
                                    f"tokens={turn.input_tokens}]"
                                ),
                            }
                        ]

                    hash_list = (
                        turn.hash_ids.tolist()
                        if isinstance(turn.hash_ids, array.array)
                        else list(turn.hash_ids)
                    )
                    entry: Dict[str, Any] = {
                        "messages": msgs,
                        "prompt_tokens": turn.input_tokens,
                        "output_tokens": turn.output_tokens,
                        "session_id": turn.session_id,
                        "trajectory_id": traj_key,
                        "parent_session_id": turn.parent_session_id,
                        "subagent_id": turn.subagent_id,
                        "arrival_offset_s": round(turn.arrival_offset_s, 6),
                        "tool_call_delay_s": round(turn.tool_call_delay_s, 6),
                        "api_time_s": round(turn.api_time_s, 6),
                        "ttft_s": round(turn.ttft_s, 6) if turn.ttft_s is not None else None,
                        "block_size": turn.block_size,
                        "hash_ids": hash_list,
                        "priority": turn.priority,
                        "recorded_assistant_text": turn.recorded_assistant_text,
                    }
                    if turn.token_ids:
                        entry["token_ids"] = (
                            turn.token_ids.tolist()
                            if isinstance(turn.token_ids, array.array)
                            else list(turn.token_ids)
                        )
                    conv_turns.append(entry)
                if conv_turns:
                    conversations.append(conv_turns)

        return {
            "metadata": {
                **self.metadata,
                "schema": "sglang-agentic-trace-v2",
                "num_sessions": len(self.sessions),
                "num_trajectories": len(conversations),
            },
            "conversations": conversations,
        }

    def save_agentic_trace(self, path: str | Path, include_subagents: bool = True) -> Path:
        """Write extended SGLang `agentic-trace` JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_sglang_agentic_trace(include_subagents=include_subagents)
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return out_path

    @classmethod
    def from_agentic_trace(cls, path: str | Path) -> "TraceDataset":
        """Load standard or extended SGLang `agentic-trace` JSON into `TraceDataset`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        conversations = data.get("conversations", [])
        sessions_map: Dict[str, List[TraceTurn]] = {}
        turn_counter = 0

        for traj_idx, conv in enumerate(conversations):
            prev_end = 0.0
            for turn_idx, raw_turn in enumerate(conv):
                sid = str(raw_turn.get("session_id") or f"session_{traj_idx}")
                arrival = float(raw_turn.get("arrival_offset_s", prev_end))
                api_time = float(raw_turn.get("api_time_s", 0.5))
                delay = float(
                    raw_turn.get(
                        "tool_call_delay_s",
                        max(0.0, arrival - prev_end) if turn_idx > 0 else 0.0,
                    )
                )
                prev_end = arrival + api_time
                ttft_raw = raw_turn.get("ttft_s")
                turn = TraceTurn(
                    turn_id=turn_counter,
                    session_id=sid,
                    arrival_offset_s=arrival,
                    tool_call_delay_s=delay,
                    api_time_s=api_time,
                    input_tokens=int(raw_turn.get("prompt_tokens", 0)),
                    output_tokens=int(raw_turn.get("output_tokens", 220)),
                    block_size=int(raw_turn.get("block_size", 64)),
                    hash_ids=[int(x) for x in raw_turn.get("hash_ids", [])],
                    token_ids=[int(x) for x in raw_turn.get("token_ids", [])],
                    parent_session_id=raw_turn.get("parent_session_id"),
                    subagent_id=raw_turn.get("subagent_id"),
                    ttft_s=float(ttft_raw) if ttft_raw is not None else None,
                    priority=int(raw_turn.get("priority", 0)),
                    messages_delta=list(raw_turn.get("messages", [])),
                    recorded_assistant_text=raw_turn.get("recorded_assistant_text"),
                )
                sessions_map.setdefault(sid, []).append(turn)
                turn_counter += 1

        sessions = [
            TraceSession(
                session_id=sid,
                turns=turns,
                block_size=turns[0].block_size if turns else 64,
            )
            for sid, turns in sessions_map.items()
        ]
        return cls(sessions=sessions, metadata=dict(data.get("metadata", {})))

    def summary(self) -> Dict[str, Any]:
        """Compute basic dataset statistics."""
        turns = self.all_turns()
        sub_turns = sum(1 for t in turns if t.subagent_id is not None)
        delays = [t.tool_call_delay_s for t in turns if t.tool_call_delay_s > 0]
        return {
            "num_sessions": len(self.sessions),
            "num_requests": len(turns),
            "main_requests": len(turns) - sub_turns,
            "subagent_requests": sub_turns,
            "total_input_tokens": sum(t.input_tokens for t in turns),
            "total_output_tokens": sum(t.output_tokens for t in turns),
            "max_input_tokens": max((t.input_tokens for t in turns), default=0),
            "mean_tool_delay_s": round(sum(delays) / len(delays), 3) if delays else 0.0,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize dataset to plain JSON-compatible dictionary."""
        sessions_out = []
        for s in self.sessions:
            d = asdict(s)
            for t in d["turns"]:
                if isinstance(t.get("hash_ids"), array.array):
                    t["hash_ids"] = t["hash_ids"].tolist()
                if isinstance(t.get("token_ids"), array.array):
                    t["token_ids"] = t["token_ids"].tolist()
            sessions_out.append(d)
        return {
            "metadata": self.metadata,
            "sessions": sessions_out,
        }
