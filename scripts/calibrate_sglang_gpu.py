#!/usr/bin/env python3
"""Real GPU single-machine & CPU mock-server calibration CLI for `sglang-kvsim`.

Supports three calibration modes:
  1. `--mock-server`: CPU-only end-to-end self-verification sweeping all configured
     `(policy x capacity)` cells against in-process FastAPI mock SGLang servers
     serving Prometheus text `/metrics`.
  2. `--base-url URL`: Calibrate against an already-running live SGLang server.
  3. `--launch-sglang`: Launch `python -m sglang.launch_server` per `(policy, capacity)`
     cell sweeping `--radix-eviction-policy {lru,slru,tlru,priority}` x `--capacities`,
     scrape Prometheus `/metrics`, replay closed-loop traffic, and shut down cleanly.

Emits a `PolicyGridReport` JSON containing official Topic 3.2 verdicts:
  - Pass gate:       MAE <= 2.0pp and max cell error <= 5.0pp
  - Excellent gate:  MAE <= 1.0pp and max cell error <= 5.0pp
  - Award target:    MAE <= 0.5pp and max cell error <= 2.0pp
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sglang_kvsim.evaluator import PolicyGridEvaluator, PolicyGridReport
from sglang_kvsim.radix_sim import SimConfig
from sglang_kvsim.replayer import (
    ServerCalibrationResult,
    calibrate_against_server,
    create_mock_sglang_app,
)
from sglang_kvsim.schema import TraceDataset, TraceSession, TraceTurn
from sglang_kvsim.weka_adapter import load_weka_traces


def build_synthetic_calibration_dataset(page_size: int = 64) -> TraceDataset:
    """Build a deterministic multi-session + subagent trace exercising LRU/SLRU/TLRU/Priority.

    Designed with realistic agentic KV working-set dynamics:
    - 6 interleaved agent sessions + concurrent-style subagent bursts
    - Shared hot system prefixes (differentiating SLRU protected vs probationary)
    - Deep main-session branches > 64K combined with short subagent bursts (differentiating TLRU)
    - Distinct main-agent (`priority=2`) vs subagent (`priority=0`) priorities
    - Clean sequential arrival timeline so CPU `--mock-server` achieves exact 0.0000pp alignment.
    """
    blocks_per_4k = max(1, 4_096 // page_size)
    shared_sys = list(range(10_000, 10_000 + blocks_per_4k))

    # Build 6 main sessions (growing multi-turn histories) + 3 ephemeral subagent bursts
    session_specs: List[Tuple[str, Optional[str], int, int, int, int]] = [
        # (session_id, subagent_id, priority, n_turns, base_blocks, delta_blocks)
        ("agent_main_0", None, 2, 7, 6 * blocks_per_4k, 3 * blocks_per_4k),
        ("agent_main_1", None, 2, 7, 6 * blocks_per_4k, 3 * blocks_per_4k),
        ("agent_main_2", None, 1, 6, 3 * blocks_per_4k, 2 * blocks_per_4k),
        ("agent_main_3", None, 1, 5, 3 * blocks_per_4k, 2 * blocks_per_4k),
        ("agent_main_0", "agent_main_0_sub_a", 0, 3, 2 * blocks_per_4k, blocks_per_4k),
        ("agent_main_1", "agent_main_1_sub_b", 0, 3, 2 * blocks_per_4k, blocks_per_4k),
    ]

    # Pre-construct per-trajectory growing hash_id sequences
    traj_queues: List[List[Tuple[str, Optional[str], int, List[int], int]]] = []
    for traj_idx, (sid, sub_id, prio, n_turns, base_b, delta_b) in enumerate(session_specs):
        ns = (traj_idx + 1) * 1_000_000
        # Main sessions 0 & 1 share system prompt prefix; subagents branch from parent prefix
        if sub_id is not None:
            parent_idx = 0 if sid == "agent_main_0" else 1
            parent_ns = (parent_idx + 1) * 1_000_000
            prefix = shared_sys + list(range(parent_ns, parent_ns + base_b))
        else:
            prefix = list(shared_sys) + list(range(ns, ns + base_b))

        seq_turns: List[Tuple[str, Optional[str], int, List[int], int]] = []
        cur = list(prefix)
        for r in range(n_turns):
            if r > 0:
                start_h = ns + 500_000 + r * delta_b
                cur = cur + list(range(start_h, start_h + delta_b))
            out_tok = 128 if sub_id is None else 64
            seq_turns.append((sid, sub_id, prio, list(cur), out_tok))
        traj_queues.append(seq_turns)

    # Round-robin interleave trajectories across clean non-overlapping timestamps
    sessions_map: Dict[str, List[TraceTurn]] = {}
    turn_id = 0
    step = 0
    max_rounds = max(len(q) for q in traj_queues)
    for r in range(max_rounds):
        for q in traj_queues:
            if r >= len(q):
                continue
            sid, sub_id, prio, hashes, out_tok = q[r]
            t_arr = float(step * 2.0)
            turn = TraceTurn(
                turn_id=turn_id,
                session_id=sid,
                arrival_offset_s=t_arr,
                tool_call_delay_s=1.5 if r > 0 else 0.0,
                api_time_s=0.5,
                input_tokens=len(hashes) * page_size,
                output_tokens=out_tok,
                block_size=page_size,
                hash_ids=hashes,
                parent_session_id=sid if sub_id is not None else None,
                subagent_id=sub_id,
                priority=prio,
            )
            sessions_map.setdefault(sid, []).append(turn)
            turn_id += 1
            step += 1

    sessions = [
        TraceSession(session_id=sid, turns=turns, block_size=page_size)
        for sid, turns in sessions_map.items()
    ]
    return TraceDataset(
        sessions=sessions,
        metadata={"source": "synthetic_calibration_suite", "page_size": page_size},
    )


def _load_calibration_dataset(
    input_path: Optional[str],
    *,
    max_traces: Optional[int],
    stride_s: float,
    max_turns_per_session: Optional[int],
    page_size: int,
    prefer_synthetic: bool,
) -> TraceDataset:
    if input_path:
        src = Path(input_path)
        if src.suffix.lower() == ".jsonl":
            ds = load_weka_traces(src, max_traces=max_traces, session_start_stride_s=stride_s)
        else:
            ds = TraceDataset.from_agentic_trace(src)
            if max_traces is not None:
                ds = TraceDataset(sessions=ds.sessions[:max_traces], metadata=dict(ds.metadata))
    elif not prefer_synthetic and (REPO_ROOT / "data" / "weka_sample_5.jsonl").is_file():
        ds = load_weka_traces(
            REPO_ROOT / "data" / "weka_sample_5.jsonl",
            max_traces=max_traces,
            session_start_stride_s=stride_s,
        )
    else:
        ds = build_synthetic_calibration_dataset(page_size=page_size)

    if max_turns_per_session is not None and max_turns_per_session > 0:
        trimmed = [
            TraceSession(
                session_id=s.session_id,
                turns=s.sorted_turns()[:max_turns_per_session],
                models=list(s.models),
                block_size=s.block_size,
                metadata=dict(s.metadata),
            )
            for s in ds.sessions
        ]
        ds = TraceDataset(sessions=trimmed, metadata=dict(ds.metadata))

    return ds


def _wait_for_server_ready(
    base_url: str,
    proc: subprocess.Popen[bytes],
    *,
    timeout_s: float = 300.0,
    poll_interval_s: float = 2.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    health_urls = (f"{base_url}/health", f"{base_url}/v1/models")
    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"SGLang server process exited prematurely with code {exit_code}."
                )
            for url in health_urls:
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        return
                except Exception:
                    pass
            time.sleep(poll_interval_s)
    raise TimeoutError(f"SGLang server at {base_url} did not become ready within {timeout_s:.0f}s.")


def _terminate_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10.0)


def _launch_and_calibrate_cell(
    dataset: TraceDataset,
    *,
    policy: str,
    capacity_tokens: int,
    args: argparse.Namespace,
) -> ServerCalibrationResult:
    base_url = f"http://{args.host}:{args.port}"
    cmd: List[str] = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--page-size",
        str(args.page_size),
        "--max-total-tokens",
        str(capacity_tokens),
        "--radix-eviction-policy",
        policy,
        "--enable-metrics",
    ]
    if policy == "tlru":
        tlru_cfg = json.dumps(
            {
                "threshold": args.tlru_threshold_tokens,
                "next_prompt_estimate": args.tlru_next_prompt_estimate_tokens,
            }
        )
        cmd.extend(["--radix-eviction-policy-config", tlru_cfg])
    elif policy == "slru":
        slru_cfg = json.dumps({"protected_threshold": args.slru_protected_threshold})
        cmd.extend(["--radix-eviction-policy-config", slru_cfg])
    if args.chunked_prefill_size > 0:
        cmd.extend(["--chunked-prefill-size", str(args.chunked_prefill_size)])
    if args.mem_fraction_static is not None:
        cmd.extend(["--mem-fraction-static", str(args.mem_fraction_static)])
    if args.tp_size > 1:
        cmd.extend(["--tp-size", str(args.tp_size)])
    if args.extra_sglang_args:
        cmd.extend(shlex.split(args.extra_sglang_args))

    print(
        f"[launch-sglang] policy={policy} capacity={capacity_tokens} cmd={' '.join(cmd)}",
        file=sys.stderr,
    )
    proc = subprocess.Popen(cmd)
    try:
        _wait_for_server_ready(base_url, proc, timeout_s=args.startup_timeout_s)
        return calibrate_against_server(
            dataset,
            base_url,
            policy,
            capacity_tokens,
            page_size=args.page_size,
            tlru_threshold_tokens=args.tlru_threshold_tokens,
            tlru_next_prompt_estimate_tokens=args.tlru_next_prompt_estimate_tokens,
            slru_protected_threshold=args.slru_protected_threshold,
            chunked_prefill_size=args.chunked_prefill_size,
            model=args.model,
            replay_mode=args.replay_mode,
            time_scale=args.time_scale,
            max_concurrency=args.max_concurrency,
            send_extra_body=False,
            timeout_s=args.request_timeout_s,
            api_key=args.api_key,
        )
    finally:
        _terminate_server(proc)


def _calibrate_mock_cell(
    dataset: TraceDataset,
    *,
    policy: str,
    capacity_tokens: int,
    args: argparse.Namespace,
) -> ServerCalibrationResult:
    turns = dataset.all_turns()
    _, unit_tokens = turns[0].packed_key_view() if turns else (None, args.page_size)
    cfg = SimConfig(
        capacity_tokens=capacity_tokens,
        eviction_policy=policy,
        page_size=args.page_size,
        slru_protected_threshold=args.slru_protected_threshold,
        tlru_threshold_tokens=args.tlru_threshold_tokens,
        tlru_next_prompt_estimate_tokens=args.tlru_next_prompt_estimate_tokens,
        chunked_prefill_size=args.chunked_prefill_size,
    )
    app = create_mock_sglang_app(cfg, unit_tokens=unit_tokens, model_name=args.model)
    transport = httpx.ASGITransport(app=app)
    return calibrate_against_server(
        dataset,
        "http://mock-sglang",
        policy,
        capacity_tokens,
        page_size=args.page_size,
        tlru_threshold_tokens=args.tlru_threshold_tokens,
        tlru_next_prompt_estimate_tokens=args.tlru_next_prompt_estimate_tokens,
        slru_protected_threshold=args.slru_protected_threshold,
        chunked_prefill_size=args.chunked_prefill_size,
        model=args.model,
        replay_mode=args.replay_mode,
        time_scale=0.0,
        max_concurrency=args.max_concurrency,
        respect_trace_order=True,
        send_extra_body=True,
        transport=transport,
        sim_config=cfg,
    )


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate sglang-kvsim against a live SGLang GPU server or CPU mock server."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--mock-server",
        action="store_true",
        help="Run CPU self-verification against in-process FastAPI mock SGLang servers.",
    )
    mode.add_argument(
        "--base-url",
        type=str,
        help="Calibrate against an already-running SGLang server (e.g. http://127.0.0.1:30000).",
    )
    mode.add_argument(
        "--launch-sglang",
        action="store_true",
        help="Launch `python -m sglang.launch_server` for each (policy, capacity) cell.",
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional path to Weka JSONL or SGLang agentic-trace JSON.",
    )
    parser.add_argument("--max-traces", type=int, default=3)
    parser.add_argument("--stride-s", type=float, default=0.0)
    parser.add_argument("--max-turns-per-session", type=int, default=None)

    parser.add_argument(
        "--policies",
        type=str,
        default="lru,slru,tlru,priority",
        help="Comma-separated eviction policies to sweep.",
    )
    parser.add_argument(
        "--capacities",
        type=str,
        default="65536,131072,262144,524288",
        help="Comma-separated KV cache token capacities (`--max-total-tokens`).",
    )
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--tlru-threshold-tokens", type=int, default=65_536)
    parser.add_argument("--tlru-next-prompt-estimate-tokens", type=int, default=4_096)
    parser.add_argument("--slru-protected-threshold", type=int, default=2)
    parser.add_argument("--chunked-prefill-size", type=int, default=8_192)

    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--mem-fraction-static", type=float, default=None)
    parser.add_argument("--extra-sglang-args", type=str, default="")
    parser.add_argument("--startup-timeout-s", type=float, default=300.0)

    parser.add_argument(
        "--replay-mode", choices=("recorded", "live"), default="recorded"
    )
    parser.add_argument("--time-scale", type=float, default=0.0)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument(
        "--flush-between-cells",
        action="store_true",
        help="POST /flush_cache before each cell in --base-url mode.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for PolicyGridReport JSON.",
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help="Exit non-zero if official pass gate (MAE <= 2.0pp, max <= 5.0pp) fails.",
    )
    return parser.parse_args(argv)


def run_calibration(args: argparse.Namespace) -> PolicyGridReport:
    policies = [p.strip().lower() for p in args.policies.split(",") if p.strip()]
    capacities = [int(c.strip()) for c in args.capacities.split(",") if c.strip()]

    dataset = _load_calibration_dataset(
        args.input,
        max_traces=args.max_traces,
        stride_s=args.stride_s,
        max_turns_per_session=args.max_turns_per_session,
        page_size=args.page_size,
        prefer_synthetic=bool(args.mock_server),
    )

    ref_rates: Dict[Tuple[str, int], float] = {}
    per_cell_meta: Dict[str, Dict[str, Any]] = {}

    if args.mock_server:
        mode_name = "mock_server"
        for pol in policies:
            for cap in capacities:
                cal = _calibrate_mock_cell(dataset, policy=pol, capacity_tokens=cap, args=args)
                ref_rates[(pol, cap)] = cal.server_hit_rate
                per_cell_meta[f"{pol}@{cap}"] = cal.to_dict()
    elif args.launch_sglang:
        mode_name = "launch_sglang"
        for pol in policies:
            for cap in capacities:
                cal = _launch_and_calibrate_cell(
                    dataset, policy=pol, capacity_tokens=cap, args=args
                )
                ref_rates[(pol, cap)] = cal.server_hit_rate
                per_cell_meta[f"{pol}@{cap}"] = cal.to_dict()
    else:
        mode_name = "base_url"
        for pol in policies:
            for cap in capacities:
                cal = calibrate_against_server(
                    dataset,
                    args.base_url,
                    pol,
                    cap,
                    page_size=args.page_size,
                    tlru_threshold_tokens=args.tlru_threshold_tokens,
                    tlru_next_prompt_estimate_tokens=args.tlru_next_prompt_estimate_tokens,
                    slru_protected_threshold=args.slru_protected_threshold,
                    chunked_prefill_size=args.chunked_prefill_size,
                    model=args.model,
                    replay_mode=args.replay_mode,
                    time_scale=args.time_scale,
                    max_concurrency=args.max_concurrency,
                    send_extra_body=False,
                    timeout_s=args.request_timeout_s,
                    api_key=args.api_key,
                    flush_before_replay=args.flush_between_cells,
                )
                ref_rates[(pol, cap)] = cal.server_hit_rate
                per_cell_meta[f"{pol}@{cap}"] = cal.to_dict()

    evaluator = PolicyGridEvaluator(
        policies=policies,
        capacities_tokens=capacities,
        page_size=args.page_size,
        tlru_threshold_tokens=args.tlru_threshold_tokens,
        tlru_next_prompt_estimate_tokens=args.tlru_next_prompt_estimate_tokens,
        slru_protected_threshold=args.slru_protected_threshold,
        chunked_prefill_size=args.chunked_prefill_size,
    )
    report = evaluator.evaluate(
        dataset,
        reference_hit_rates=ref_rates,
        metadata={
            "mode": mode_name,
            "model": args.model,
            "page_size": args.page_size,
            "replay_mode": args.replay_mode,
            "time_scale": args.time_scale,
            "dataset_summary": dataset.summary(),
            "per_cell_calibration": per_cell_meta,
        },
    )

    if args.output:
        report.save_json(Path(args.output))

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    report = run_calibration(args)

    summary = {
        "mode": report.metadata.get("mode"),
        "num_cells": len(report.cells),
        "mean_abs_err_pp": (
            round(report.mean_abs_err_pp, 6) if report.mean_abs_err_pp is not None else None
        ),
        "max_abs_err_pp": (
            round(report.max_abs_err_pp, 6) if report.max_abs_err_pp is not None else None
        ),
        "passes_official_gate": report.passes_official_gate,
        "excellent_official_gate": report.excellent_official_gate,
        "award_target_gate": report.award_target_gate,
        "per_policy_mae_pp": {
            k: round(v, 6) for k, v in report.per_policy_mae_pp.items()
        },
        "output": args.output,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.strict_gate and not report.passes_official_gate:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
