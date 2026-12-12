"""Weka AgentX corpus profiler, deterministic scenario slicer, and synthetic demo fixture builder.

Provides zero-absolute-path corpus cataloging for `semianalysisai/cc-traces-weka-*`,
stratified scenario slice definitions (`single_long_context`, `multi_subagent_fork`,
`long_tool_gap`, and disjoint `heldout_calibration_20`), plus a compact Apache-2.0
synthetic multi-session agentic trace (`demo_agentic_trace.json`) for zero-download
quickstart and CI testing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn

try:
    import msgspec

    _JSON_DECODE = msgspec.json.decode
except ImportError:  # pragma: no cover
    _JSON_DECODE = json.loads


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def _extract_subagent_requests_recursive(
    sub_entries: Sequence[Dict[str, Any]],
) -> Tuple[int, List[Dict[str, Any]]]:
    """Count subagent groups and flatten all nested non-container subagent requests."""
    group_count = 0
    flat_reqs: List[Dict[str, Any]] = []
    for entry in sub_entries:
        group_count += 1
        nested_subs: List[Dict[str, Any]] = []
        for req in entry.get("requests", []):
            if req.get("type") == "subagent":
                nested_subs.append(req)
            else:
                flat_reqs.append(req)
        if nested_subs:
            sub_g, sub_r = _extract_subagent_requests_recursive(nested_subs)
            group_count += sub_g
            flat_reqs.extend(sub_r)
    return group_count, flat_reqs


def profile_weka_corpus(
    path: str | Path,
    *,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Fast streaming scan of a Weka AgentX JSONL corpus into a structured catalog.

    Emits only the source filename (`Path(path).name`) with zero local absolute paths.
    """
    src_path = Path(path)
    sessions_catalog: List[Dict[str, Any]] = []
    all_main_delays: List[float] = []

    total_requests = 0
    total_main_requests = 0
    total_subagent_groups = 0
    total_subagent_requests = 0
    total_input_tokens = 0
    total_output_tokens = 0
    global_max_input = 0

    with src_path.open("rb") as fh:
        for idx, raw_line in enumerate(fh):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            row = _JSON_DECODE(raw_line)
            session_id = str(row.get("id", f"weka_{idx}"))
            block_size = int(row.get("block_size", 64))
            hash_scope = str(row.get("hash_id_scope", "local"))
            models = [str(m) for m in row.get("models", [])]

            raw_reqs = row.get("requests", [])
            main_reqs: List[Dict[str, Any]] = []
            sub_entries: List[Dict[str, Any]] = []
            for req in raw_reqs:
                if req.get("type") == "subagent":
                    sub_entries.append(req)
                else:
                    main_reqs.append(req)

            sub_groups, sub_reqs = _extract_subagent_requests_recursive(sub_entries)

            prev_end: Optional[float] = None
            main_delays: List[float] = []
            min_t: Optional[float] = None
            max_end: float = 0.0
            main_in_tok = 0
            main_out_tok = 0
            max_main_in = 0

            for req in main_reqs:
                t_arr = float(req.get("t", 0.0))
                api_t = max(0.0, float(req.get("api_time", 0.0) or 0.0))
                if prev_end is not None:
                    delay = max(0.0, t_arr - prev_end)
                    main_delays.append(delay)
                    all_main_delays.append(delay)
                end_t = t_arr + api_t
                prev_end = end_t
                if min_t is None or t_arr < min_t:
                    min_t = t_arr
                if end_t > max_end:
                    max_end = end_t
                in_tok = int(req.get("in", len(req.get("hash_ids", [])) * block_size))
                out_tok = int(req.get("out", 0))
                main_in_tok += in_tok
                main_out_tok += out_tok
                if in_tok > max_main_in:
                    max_main_in = in_tok

            sub_in_tok = 0
            sub_out_tok = 0
            max_sub_in = 0
            for req in sub_reqs:
                t_arr = float(req.get("t", 0.0))
                api_t = max(0.0, float(req.get("api_time", 0.0) or 0.0))
                end_t = t_arr + api_t
                if min_t is None or t_arr < min_t:
                    min_t = t_arr
                if end_t > max_end:
                    max_end = end_t
                in_tok = int(req.get("in", len(req.get("hash_ids", [])) * block_size))
                out_tok = int(req.get("out", 0))
                sub_in_tok += in_tok
                sub_out_tok += out_tok
                if in_tok > max_sub_in:
                    max_sub_in = in_tok

            sess_reqs = len(main_reqs) + len(sub_reqs)
            sess_in = main_in_tok + sub_in_tok
            sess_out = main_out_tok + sub_out_tok
            sess_max_in = max(max_main_in, max_sub_in)
            duration_s = max(0.0, max_end - (min_t if min_t is not None else 0.0))

            sorted_delays = sorted(main_delays)
            max_delay = sorted_delays[-1] if sorted_delays else 0.0
            mean_delay = (sum(sorted_delays) / len(sorted_delays)) if sorted_delays else 0.0
            p90_delay = _percentile(sorted_delays, 0.90)
            gaps_60 = sum(1 for d in sorted_delays if d >= 60.0)
            gaps_300 = sum(1 for d in sorted_delays if d >= 300.0)

            tags: List[str] = []
            if sub_groups == 0 and sess_max_in >= 262_144:
                tags.append("single_long_context")
            if sub_groups >= 5:
                tags.append("multi_subagent_fork")
            if max_delay >= 300.0:
                tags.append("long_tool_gap")

            sessions_catalog.append(
                {
                    "index": idx,
                    "session_id": session_id,
                    "block_size": block_size,
                    "hash_id_scope": hash_scope,
                    "models": models,
                    "num_requests": sess_reqs,
                    "main_requests": len(main_reqs),
                    "subagent_groups": sub_groups,
                    "subagent_requests": len(sub_reqs),
                    "total_input_tokens": sess_in,
                    "total_output_tokens": sess_out,
                    "main_input_tokens": main_in_tok,
                    "subagent_input_tokens": sub_in_tok,
                    "max_input_tokens": sess_max_in,
                    "max_main_input_tokens": max_main_in,
                    "duration_s": round(duration_s, 3),
                    "max_tool_delay_s": round(max_delay, 3),
                    "mean_tool_delay_s": round(mean_delay, 3),
                    "p90_tool_delay_s": round(p90_delay, 3),
                    "num_gaps_ge_60s": gaps_60,
                    "num_gaps_ge_300s": gaps_300,
                    "scenario_tags": tags,
                }
            )

            total_requests += sess_reqs
            total_main_requests += len(main_reqs)
            total_subagent_groups += sub_groups
            total_subagent_requests += len(sub_reqs)
            total_input_tokens += sess_in
            total_output_tokens += sess_out
            if sess_max_in > global_max_input:
                global_max_input = sess_max_in

    all_main_delays.sort()
    scenario_counts = {
        "single_long_context": sum(
            1 for s in sessions_catalog if "single_long_context" in s["scenario_tags"]
        ),
        "multi_subagent_fork": sum(
            1 for s in sessions_catalog if "multi_subagent_fork" in s["scenario_tags"]
        ),
        "long_tool_gap": sum(
            1 for s in sessions_catalog if "long_tool_gap" in s["scenario_tags"]
        ),
        "pure_single_sessions": sum(1 for s in sessions_catalog if s["subagent_groups"] == 0),
    }

    catalog: Dict[str, Any] = {
        "schema": "weka-agentx-catalog-v1",
        "source": src_path.name,
        "summary": {
            "num_sessions": len(sessions_catalog),
            "num_requests": total_requests,
            "main_requests": total_main_requests,
            "subagent_groups": total_subagent_groups,
            "subagent_requests": total_subagent_requests,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "max_input_tokens": global_max_input,
            "scenario_counts": scenario_counts,
            "main_delay_quantiles_s": {
                "p25": round(_percentile(all_main_delays, 0.25), 3),
                "p50": round(_percentile(all_main_delays, 0.50), 3),
                "p75": round(_percentile(all_main_delays, 0.75), 3),
                "p90": round(_percentile(all_main_delays, 0.90), 3),
                "p95": round(_percentile(all_main_delays, 0.95), 3),
                "p99": round(_percentile(all_main_delays, 0.99), 3),
            },
        },
        "sessions": sessions_catalog,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")

    return catalog


def _quantile_sample_deterministic(
    pool: Sequence[Dict[str, Any]],
    k: int,
    exclude_ids: set[str],
) -> List[Dict[str, Any]]:
    """Deterministically sample `k` evenly spaced quantile items from a pre-sorted pool."""
    avail = [row for row in pool if row["session_id"] not in exclude_ids]
    if k <= 0 or not avail:
        return []
    if len(avail) <= k:
        return list(avail)
    if k == 1:
        return [avail[0]]
    n = len(avail)
    picked_indices: List[int] = []
    used_idx: set[int] = set()
    for i in range(k):
        idx = int(round(i * (n - 1) / (k - 1)))
        while idx in used_idx and idx + 1 < n:
            idx += 1
        while idx in used_idx and idx - 1 >= 0:
            idx -= 1
        used_idx.add(idx)
        picked_indices.append(idx)
    return [avail[i] for i in picked_indices]


def _slice_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "num_sessions": len(rows),
        "num_requests": sum(int(r["num_requests"]) for r in rows),
        "main_requests": sum(int(r["main_requests"]) for r in rows),
        "subagent_groups": sum(int(r["subagent_groups"]) for r in rows),
        "subagent_requests": sum(int(r["subagent_requests"]) for r in rows),
        "total_input_tokens": sum(int(r["total_input_tokens"]) for r in rows),
        "max_input_tokens": max((int(r["max_input_tokens"]) for r in rows), default=0),
        "max_tool_delay_s": round(
            max((float(r["max_tool_delay_s"]) for r in rows), default=0.0), 3
        ),
    }


def select_scenario_slices(
    catalog: Dict[str, Any],
    *,
    slice_size: int = 25,
    heldout_output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Build deterministic scenario slices and the stratified 20-session held-out split.

    Regimes:
      1. `single_long_context`: `subagent_groups == 0` and `max_input_tokens >= 262_144`
         (falls back to longest pure single-session traces if fewer than `slice_size`).
      2. `multi_subagent_fork`: `subagent_groups >= 5` ranked by subagent volume.
      3. `long_tool_gap`: `max_tool_delay_s >= 300.0` (preferring `main_requests >= 10`)
         ranked by mean/max tool-call delay.
      4. `heldout_calibration_20`: deterministic disjoint stratified 20-session split
         (7 `single_long_context` + 7 `multi_subagent_fork` + 6 `long_tool_gap`).
    """
    sessions: List[Dict[str, Any]] = list(catalog.get("sessions", []))

    # 1. single_long_context
    slc_strict = [
        s for s in sessions if s["subagent_groups"] == 0 and s["max_input_tokens"] >= 262_144
    ]
    slc_pool = (
        slc_strict
        if len(slc_strict) >= slice_size
        else [s for s in sessions if s["subagent_groups"] == 0]
    )
    slc_ranked = sorted(
        slc_pool,
        key=lambda s: (-int(s["max_input_tokens"]), -int(s["total_input_tokens"]), s["session_id"]),
    )
    slc_top = slc_ranked[:slice_size]

    # 2. multi_subagent_fork
    msf_strict = [s for s in sessions if s["subagent_groups"] >= 5]
    msf_pool = msf_strict if msf_strict else [s for s in sessions if s["subagent_groups"] > 0]
    msf_ranked = sorted(
        msf_pool,
        key=lambda s: (
            -int(s["subagent_requests"]),
            -int(s["subagent_groups"]),
            -int(s["total_input_tokens"]),
            s["session_id"],
        ),
    )
    msf_top = msf_ranked[:slice_size]

    # 3. long_tool_gap
    ltg_strict = [
        s for s in sessions if float(s["max_tool_delay_s"]) >= 300.0 and int(s["main_requests"]) >= 10
    ]
    if len(ltg_strict) < slice_size:
        ltg_strict = [s for s in sessions if float(s["max_tool_delay_s"]) >= 300.0]
    ltg_ranked = sorted(
        ltg_strict,
        key=lambda s: (
            -float(s["mean_tool_delay_s"]),
            -float(s["max_tool_delay_s"]),
            -int(s["total_input_tokens"]),
            s["session_id"],
        ),
    )
    ltg_top = ltg_ranked[:slice_size]

    # 4. heldout_calibration_20: strictly disjoint 7 + 7 + 6 stratified across quantiles
    chosen: set[str] = set()
    h_slc = _quantile_sample_deterministic(slc_ranked, 7, chosen)
    chosen.update(s["session_id"] for s in h_slc)

    h_msf = _quantile_sample_deterministic(msf_ranked, 7, chosen)
    chosen.update(s["session_id"] for s in h_msf)

    # Prefer pure long-tool-gap sessions not already qualifying for slc_strict / msf_strict
    ltg_pure = [
        s
        for s in ltg_ranked
        if s["session_id"] not in chosen
        and not (s["subagent_groups"] == 0 and s["max_input_tokens"] >= 262_144)
        and s["subagent_groups"] < 5
    ]
    h_ltg = _quantile_sample_deterministic(ltg_pure, 6, chosen)
    chosen.update(s["session_id"] for s in h_ltg)
    if len(h_ltg) < 6:
        extra = _quantile_sample_deterministic(ltg_ranked, 6 - len(h_ltg), chosen)
        h_ltg.extend(extra)
        chosen.update(s["session_id"] for s in extra)

    heldout_rows = h_slc + h_msf + h_ltg
    regime_map: Dict[str, str] = {}
    for row in h_slc:
        regime_map[row["session_id"]] = "single_long_context"
    for row in h_msf:
        regime_map[row["session_id"]] = "multi_subagent_fork"
    for row in h_ltg:
        regime_map[row["session_id"]] = "long_tool_gap"

    heldout_rows_sorted = sorted(heldout_rows, key=lambda r: r["session_id"])
    heldout_spec: Dict[str, Any] = {
        "schema": "heldout-calibration-split-v1",
        "name": "heldout_calibration_20",
        "source": str(catalog.get("source", "weka_full_traces.jsonl")),
        "selection_policy": {
            "method": "deterministic_quantile_stratified_disjoint",
            "quotas": {
                "single_long_context": 7,
                "multi_subagent_fork": 7,
                "long_tool_gap": 6,
            },
            "rules": {
                "single_long_context": "subagent_groups == 0 and max_input_tokens >= 262144",
                "multi_subagent_fork": "subagent_groups >= 5",
                "long_tool_gap": "max_tool_delay_s >= 300.0 and main_requests >= 10 (preferring pure gap regime)",
            },
        },
        "summary": _slice_stats(heldout_rows_sorted),
        "session_ids": [r["session_id"] for r in heldout_rows_sorted],
        "regimes": {
            "single_long_context": sorted(r["session_id"] for r in h_slc),
            "multi_subagent_fork": sorted(r["session_id"] for r in h_msf),
            "long_tool_gap": sorted(r["session_id"] for r in h_ltg),
        },
        "sessions": [
            {
                "session_id": r["session_id"],
                "regime": regime_map[r["session_id"]],
                "num_requests": r["num_requests"],
                "main_requests": r["main_requests"],
                "subagent_groups": r["subagent_groups"],
                "subagent_requests": r["subagent_requests"],
                "total_input_tokens": r["total_input_tokens"],
                "max_input_tokens": r["max_input_tokens"],
                "max_tool_delay_s": r["max_tool_delay_s"],
                "mean_tool_delay_s": r["mean_tool_delay_s"],
            }
            for r in heldout_rows_sorted
        ],
    }

    if heldout_output_path is not None:
        out = Path(heldout_output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(heldout_spec, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "source": str(catalog.get("source", "weka_full_traces.jsonl")),
        "slice_size": slice_size,
        "single_long_context": {
            "criterion": "subagent_groups == 0 and max_input_tokens >= 262144",
            "eligible_count": len(slc_ranked),
            "eligible_stats": _slice_stats(slc_ranked),
            "selected_stats": _slice_stats(slc_top),
            "session_ids": sorted(s["session_id"] for s in slc_top),
        },
        "multi_subagent_fork": {
            "criterion": "subagent_groups >= 5",
            "eligible_count": len(msf_ranked),
            "eligible_stats": _slice_stats(msf_ranked),
            "selected_stats": _slice_stats(msf_top),
            "session_ids": sorted(s["session_id"] for s in msf_top),
        },
        "long_tool_gap": {
            "criterion": "max_tool_delay_s >= 300.0 and main_requests >= 10",
            "eligible_count": len(ltg_ranked),
            "eligible_stats": _slice_stats(ltg_ranked),
            "selected_stats": _slice_stats(ltg_top),
            "session_ids": sorted(s["session_id"] for s in ltg_top),
        },
        "heldout_calibration_20": heldout_spec,
    }


def generate_demo_fixture(out_path: str | Path) -> Path:
    """Create a compact (<150 KB) Apache-2.0 synthetic multi-session agentic trace.

    Covers all three agentic KV-cache regimes:
      - `demo_single_long_01`: steady single-trajectory long-context growth
      - `demo_multi_subagent_02`: main spine + 4 parallel exploratory subagents
      - `demo_long_tool_gap_03`: long build/test tool delays interleaved with short bursts
    Includes `[system, user]` turn-0 messages and `recorded_assistant_text` for
    out-of-the-box SGLang `AgenticTraceDataset` and closed-loop replayer execution.
    """
    block_size = 64
    turn_id = 0
    sessions: List[TraceSession] = []

    def _make_messages(
        session_id: str, traj_id: str, idx: int, summary_note: str
    ) -> List[Dict[str, str]]:
        if idx == 0:
            return [
                {
                    "role": "system",
                    "content": (
                        f"You are an autonomous software engineering assistant "
                        f"(session={session_id}, trajectory={traj_id})."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Task init ({summary_note}): inspect repo and plan edits.",
                },
            ]
        return [
            {
                "role": "user",
                "content": f"Tool output turn {idx} ({summary_note}): continue next step.",
            }
        ]

    # --- Session 1: single_long_context (10 turns, growing prefix 48 -> 138 blocks = 3K -> 8.8K tok) ---
    s1_turns: List[TraceTurn] = []
    s1_base = 10_000
    s1_hashes = [s1_base + i for i in range(48)]
    t_cursor = 0.0
    for idx in range(10):
        if idx > 0:
            s1_hashes = s1_hashes + [s1_base + 1_000 + idx * 10 + j for j in range(10)]
        delay = 0.0 if idx == 0 else 4.0
        api_t = 0.8
        s1_turns.append(
            TraceTurn(
                turn_id=turn_id,
                session_id="demo_single_long_01",
                arrival_offset_s=t_cursor,
                tool_call_delay_s=delay,
                api_time_s=api_t,
                ttft_s=0.2,
                input_tokens=len(s1_hashes) * block_size,
                output_tokens=192,
                block_size=block_size,
                hash_ids=list(s1_hashes),
                priority=1,
                messages_delta=_make_messages(
                    "demo_single_long_01", "demo_single_long_01", idx, "single-long-context"
                ),
                recorded_assistant_text=f"Step {idx}: analyzed module dependency graph and updated patch.",
            )
        )
        turn_id += 1
        t_cursor += api_t + 4.0
    sessions.append(
        TraceSession(
            session_id="demo_single_long_01",
            turns=s1_turns,
            models=["synthetic-demo-v1"],
            block_size=block_size,
            metadata={"regime": "single_long_context"},
        )
    )

    # --- Session 2: multi_subagent_fork (main spine + 4 parallel subagents sharing 48-block trunk) ---
    s2_turns: List[TraceTurn] = []
    s2_base = 20_000
    s2_shared_trunk = [s2_base + i for i in range(48)]
    s2_main_hashes = list(s2_shared_trunk) + [s2_base + 500 + i for i in range(24)]
    t_main = 2.0
    for idx in range(7):
        if idx > 0:
            s2_main_hashes = s2_main_hashes + [s2_base + 2_000 + idx * 8 + j for j in range(8)]
        delay = 0.0 if idx == 0 else (14.0 if idx in (2, 4) else 5.0)
        api_t = 0.9
        s2_turns.append(
            TraceTurn(
                turn_id=turn_id,
                session_id="demo_multi_subagent_02",
                arrival_offset_s=t_main,
                tool_call_delay_s=delay,
                api_time_s=api_t,
                ttft_s=0.22,
                input_tokens=len(s2_main_hashes) * block_size,
                output_tokens=256,
                block_size=block_size,
                hash_ids=list(s2_main_hashes),
                priority=1,
                messages_delta=_make_messages(
                    "demo_multi_subagent_02", "demo_multi_subagent_02", idx, "main-orchestrator"
                ),
                recorded_assistant_text=f"Main turn {idx}: merged subagent findings and planned verification.",
            )
        )
        turn_id += 1
        # Spawn 2 parallel subagents during tool waits after turn 1 and turn 3
        if idx in (1, 3):
            wave = 0 if idx == 1 else 2
            for sub_i in range(2):
                sub_idx = wave + sub_i
                sub_id = f"demo_multi_subagent_02_sub_{sub_idx}"
                sub_tail = [s2_base + 5_000 + sub_idx * 200 + k for k in range(36)]
                sub_t = t_main + api_t + 0.8 + sub_i * 0.6
                for st in range(3):
                    cur_hashes = list(s2_shared_trunk) + sub_tail + [
                        s2_base + 7_000 + sub_idx * 50 + st * 6 + k for k in range(6)
                    ]
                    s2_turns.append(
                        TraceTurn(
                            turn_id=turn_id,
                            session_id="demo_multi_subagent_02",
                            parent_session_id="demo_multi_subagent_02",
                            subagent_id=sub_id,
                            arrival_offset_s=sub_t,
                            tool_call_delay_s=0.0 if st == 0 else 1.5,
                            api_time_s=0.6,
                            ttft_s=0.15,
                            input_tokens=len(cur_hashes) * block_size,
                            output_tokens=160,
                            block_size=block_size,
                            hash_ids=cur_hashes,
                            priority=0,
                            messages_delta=_make_messages(
                                "demo_multi_subagent_02", sub_id, st, f"subagent-explore-{sub_idx}"
                            ),
                            recorded_assistant_text=f"Subagent {sub_id} step {st}: inspected candidate file.",
                        )
                    )
                    turn_id += 1
                    sub_t += 2.1
        t_main += api_t + (14.0 if idx in (1, 3) else 5.0)
    sessions.append(
        TraceSession(
            session_id="demo_multi_subagent_02",
            turns=sorted(s2_turns, key=lambda t: (t.arrival_offset_s, t.turn_id)),
            models=["synthetic-demo-v1"],
            block_size=block_size,
            metadata={"regime": "multi_subagent_fork"},
        )
    )

    # --- Session 3: long_tool_gap (long test/build waits of 45s and 90s) ---
    s3_turns: List[TraceTurn] = []
    s3_base = 30_000
    s3_hashes = [s3_base + i for i in range(64)]
    s3_delays = [0.0, 6.0, 45.0, 7.0, 90.0, 6.0, 5.0]
    t_s3 = 4.0
    for idx, delay in enumerate(s3_delays):
        if idx > 0:
            t_s3 += delay
            s3_hashes = s3_hashes + [s3_base + 1_000 + idx * 8 + j for j in range(8)]
        api_t = 0.85
        s3_turns.append(
            TraceTurn(
                turn_id=turn_id,
                session_id="demo_long_tool_gap_03",
                arrival_offset_s=t_s3,
                tool_call_delay_s=delay,
                api_time_s=api_t,
                ttft_s=0.2,
                input_tokens=len(s3_hashes) * block_size,
                output_tokens=192,
                block_size=block_size,
                hash_ids=list(s3_hashes),
                priority=1,
                messages_delta=_make_messages(
                    "demo_long_tool_gap_03", "demo_long_tool_gap_03", idx, "long-tool-gap"
                ),
                recorded_assistant_text=f"Build/test turn {idx}: verified CI output after {delay:.0f}s wait.",
            )
        )
        turn_id += 1
        t_s3 += api_t
    sessions.append(
        TraceSession(
            session_id="demo_long_tool_gap_03",
            turns=s3_turns,
            models=["synthetic-demo-v1"],
            block_size=block_size,
            metadata={"regime": "long_tool_gap"},
        )
    )

    # --- Sessions 4 & 5: short cold burst tasks creating multi-tenant cache contention ---
    for burst_idx, start_t in enumerate((22.0, 78.0), start=4):
        sid = f"demo_short_burst_0{burst_idx}"
        b_base = burst_idx * 10_000
        b_turns: List[TraceTurn] = []
        b_hashes = [b_base + i for i in range(44)]
        bt = start_t
        for idx in range(3):
            if idx > 0:
                b_hashes = b_hashes + [b_base + 500 + idx * 6 + j for j in range(6)]
            b_turns.append(
                TraceTurn(
                    turn_id=turn_id,
                    session_id=sid,
                    arrival_offset_s=bt,
                    tool_call_delay_s=0.0 if idx == 0 else 2.5,
                    api_time_s=0.5,
                    ttft_s=0.12,
                    input_tokens=len(b_hashes) * block_size,
                    output_tokens=128,
                    block_size=block_size,
                    hash_ids=list(b_hashes),
                    priority=1,
                    messages_delta=_make_messages(sid, sid, idx, "short-burst"),
                    recorded_assistant_text=f"Burst task {sid} turn {idx} completed.",
                )
            )
            turn_id += 1
            bt += 3.0
        sessions.append(
            TraceSession(
                session_id=sid,
                turns=b_turns,
                models=["synthetic-demo-v1"],
                block_size=block_size,
                metadata={"regime": "short_burst_contention"},
            )
        )

    dataset = TraceDataset(
        sessions=sessions,
        metadata={
            "source": "synthetic-demo-apache2",
            "license": "Apache-2.0",
            "regimes": ["single_long_context", "multi_subagent_fork", "long_tool_gap"],
        },
    )
    return dataset.save_agentic_trace(out_path, include_subagents=True)
