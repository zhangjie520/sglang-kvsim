"""CLI entrypoint for `sglang-kvsim`."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from sglang_kvsim.evaluator import PolicyGridEvaluator
from sglang_kvsim.radix_sim import SimConfig, simulate_dataset
from sglang_kvsim.replayer import ClosedLoopReplayer, create_mock_sglang_app
from sglang_kvsim.weka_adapter import load_weka_traces


def main() -> None:
    parser = argparse.ArgumentParser(prog="sglang-kvsim")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert-weka", help="Convert Weka JSONL to SGLang agentic-trace JSON.")
    p_conv.add_argument("--input", required=True)
    p_conv.add_argument("--output", required=True)
    p_conv.add_argument("--max-traces", type=int, default=None)
    p_conv.add_argument("--stride-s", type=float, default=0.0)

    p_sim = sub.add_parser("simulate", help="Run single CPU KV cache simulation.")
    p_sim.add_argument("--input", required=True)
    p_sim.add_argument("--policy", default="lru", choices=("lru", "slru", "tlru", "priority"))
    p_sim.add_argument("--capacity-tokens", type=int, default=131_072)
    p_sim.add_argument("--page-size", type=int, default=64)
    p_sim.add_argument("--max-traces", type=int, default=None)

    p_sweep = sub.add_parser("sweep", help="Run 4-policy x N-capacity Topic 3.2 benchmark sweep.")
    p_sweep.add_argument("--input", required=True)
    p_sweep.add_argument("--capacities", default="65536,131072,262144,524288")
    p_sweep.add_argument("--max-traces", type=int, default=None)
    p_sweep.add_argument("--stride-s", type=float, default=0.0)
    p_sweep.add_argument("--report-out", default=None)

    p_rep = sub.add_parser("replay-self-test", help="Run closed-loop replay against in-process mock server.")
    p_rep.add_argument("--input", required=True)
    p_rep.add_argument("--capacity-tokens", type=int, default=131_072)
    p_rep.add_argument("--max-traces", type=int, default=2)

    args = parser.parse_args()

    if args.cmd == "convert-weka":
        ds = load_weka_traces(
            args.input, max_traces=args.max_traces, session_start_stride_s=args.stride_s
        )
        out = ds.save_agentic_trace(args.output)
        print(json.dumps({"saved": str(out), **ds.summary()}, indent=2))
        return

    if args.cmd == "simulate":
        ds = load_weka_traces(args.input, max_traces=args.max_traces)
        res = simulate_dataset(
            ds,
            SimConfig(
                capacity_tokens=args.capacity_tokens,
                eviction_policy=args.policy,
                page_size=args.page_size,
            ),
        )
        print(
            json.dumps(
                {
                    "policy": res.policy,
                    "capacity_tokens": res.capacity_tokens,
                    "num_requests": res.num_requests,
                    "total_input_tokens": res.total_input_tokens,
                    "total_cached_tokens": res.total_cached_tokens,
                    "prefix_cache_hit_rate": round(res.prefix_cache_hit_rate, 6),
                    "total_evicted_tokens": res.total_evicted_tokens,
                    "peak_cached_tokens": res.peak_cached_tokens,
                    "peak_protected_tokens": res.peak_protected_tokens,
                    "overflow_events": res.capacity_overflow_events,
                },
                indent=2,
            )
        )
        return

    if args.cmd == "sweep":
        caps = [int(x.strip()) for x in args.capacities.split(",") if x.strip()]
        ds = load_weka_traces(
            args.input, max_traces=args.max_traces, session_start_stride_s=args.stride_s
        )
        ev = PolicyGridEvaluator(capacities_tokens=caps)
        rep = ev.evaluate(ds)
        if args.report_out:
            rep.save_json(Path(args.report_out))
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return

    if args.cmd == "replay-self-test":
        ds = load_weka_traces(args.input, max_traces=args.max_traces)
        cfg = SimConfig(capacity_tokens=args.capacity_tokens, eviction_policy="lru", page_size=64)
        app = create_mock_sglang_app(cfg, unit_tokens=64)
        transport = httpx.ASGITransport(app=app)
        replayer = ClosedLoopReplayer("http://mock-sglang", replay_mode="recorded", time_scale=0.0)
        summary = asyncio.run(replayer.replay_async(ds, transport=transport))
        print(
            json.dumps(
                {
                    "replay_mode": summary.replay_mode,
                    "num_sessions": summary.num_sessions,
                    "num_requests": summary.num_requests,
                    "successful_requests": summary.successful_requests,
                    "total_prompt_tokens": summary.total_prompt_tokens,
                    "total_cached_tokens": summary.total_cached_tokens,
                    "cache_hit_rate": round(summary.cache_hit_rate, 6),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
