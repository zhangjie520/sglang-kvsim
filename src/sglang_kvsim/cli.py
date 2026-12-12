"""CLI entrypoint for `sglang-kvsim` (ModelScope AI Open 2027 Topic 3.2)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

import sglang_kvsim.agentic_policies  # noqa: F401 — auto-registers agentic_branch & agentic_lease
from sglang_kvsim.evaluator import PolicyGridEvaluator
from sglang_kvsim.hisim_adapter import AgenticHisimDataset, HisimKVBenchRunner
from sglang_kvsim.radix_sim import SimConfig, simulate_dataset
from sglang_kvsim.replayer import (
    ClosedLoopReplayer,
    calibrate_against_server,
    create_mock_sglang_app,
)
from sglang_kvsim.schema import TraceDataset
from sglang_kvsim.slicer import profile_weka_corpus, select_scenario_slices
from sglang_kvsim.weka_adapter import load_weka_traces

ALL_POLICY_CHOICES = ("lru", "slru", "tlru", "priority", "agentic_branch", "agentic_lease")


def _load_any_dataset(
    path: str, *, max_traces: int | None = None, stride_s: float = 0.0
) -> TraceDataset:
    p = Path(path)
    if p.suffix.lower() == ".json":
        ds = TraceDataset.from_agentic_trace(p)
        if max_traces is not None:
            ds.sessions = ds.sessions[:max_traces]
        return ds
    return load_weka_traces(p, max_traces=max_traces, session_start_stride_s=stride_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="sglang-kvsim",
        description="SGLang Agentic KV Cache Simulator, HiSim Adapter & Closed-Loop Replayer",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert-weka", help="Convert Weka JSONL to SGLang agentic-trace JSON.")
    p_conv.add_argument("--input", required=True)
    p_conv.add_argument("--output", required=True)
    p_conv.add_argument("--max-traces", type=int, default=None)
    p_conv.add_argument("--stride-s", type=float, default=0.0)

    p_slice = sub.add_parser("slice-weka", help="Profile Weka JSONL and emit scenario slice specs.")
    p_slice.add_argument("--input", required=True)
    p_slice.add_argument("--catalog-out", default=None)

    p_sim = sub.add_parser("simulate", help="Run single pure-CPU KV cache simulation.")
    p_sim.add_argument("--input", required=True)
    p_sim.add_argument("--policy", default="lru", choices=ALL_POLICY_CHOICES)
    p_sim.add_argument("--capacity-tokens", type=int, default=262_144)
    p_sim.add_argument("--page-size", type=int, default=64)
    p_sim.add_argument("--chunked-prefill-size", type=int, default=8_192)
    p_sim.add_argument("--max-traces", type=int, default=None)
    p_sim.add_argument("--stride-s", type=float, default=0.0)

    p_sweep = sub.add_parser("sweep", help="Run policy x capacity Topic 3.2 benchmark sweep.")
    p_sweep.add_argument("--input", required=True)
    p_sweep.add_argument("--policies", default="lru,slru,tlru,priority")
    p_sweep.add_argument("--capacities", default="65536,131072,262144,524288")
    p_sweep.add_argument("--max-traces", type=int, default=None)
    p_sweep.add_argument("--stride-s", type=float, default=0.0)
    p_sweep.add_argument("--report-out", default=None)

    p_hisim = sub.add_parser("hisim-bench", help="Run pure-CPU HiSim-compatible benchmark runner.")
    p_hisim.add_argument("--input", required=True)
    p_hisim.add_argument("--policy", default="lru", choices=ALL_POLICY_CHOICES)
    p_hisim.add_argument("--capacity-tokens", type=int, default=262_144)
    p_hisim.add_argument("--closed-loop", action="store_true")
    p_hisim.add_argument("--output-dir", default=None)
    p_hisim.add_argument("--max-traces", type=int, default=5)

    p_rep = sub.add_parser("replay-self-test", help="Run closed-loop replay against mock SGLang.")
    p_rep.add_argument("--input", required=True)
    p_rep.add_argument("--policy", default="lru", choices=("lru", "slru", "tlru", "priority"))
    p_rep.add_argument("--capacity-tokens", type=int, default=131_072)
    p_rep.add_argument("--max-traces", type=int, default=2)

    p_cal = sub.add_parser("calibrate-server", help="Calibrate simulator against a live SGLang server.")
    p_cal.add_argument("--input", required=True)
    p_cal.add_argument("--base-url", required=True)
    p_cal.add_argument("--policy", default="lru", choices=("lru", "slru", "tlru", "priority"))
    p_cal.add_argument("--capacity-tokens", type=int, required=True)
    p_cal.add_argument("--model", default="default")
    p_cal.add_argument("--time-scale", type=float, default=0.0)
    p_cal.add_argument("--max-traces", type=int, default=None)

    args = parser.parse_args()

    if args.cmd == "convert-weka":
        ds = load_weka_traces(
            args.input, max_traces=args.max_traces, session_start_stride_s=args.stride_s
        )
        out = ds.save_agentic_trace(args.output)
        print(json.dumps({"saved": str(out), **ds.summary()}, indent=2))
        return

    if args.cmd == "slice-weka":
        catalog = profile_weka_corpus(args.input, output_path=args.catalog_out)
        slices = select_scenario_slices(catalog)
        summary = {}
        for name, spec in slices.items():
            if isinstance(spec, dict) and "session_ids" in spec:
                sids = list(spec["session_ids"])
                summary[name] = {"count": len(sids), "sample_ids": sids[:3]}
            elif hasattr(spec, "session_ids"):
                sids = list(spec.session_ids)
                summary[name] = {"count": len(sids), "sample_ids": sids[:3]}
        print(json.dumps({"summary": catalog.get("summary", {}), "slices": summary}, indent=2))
        return

    if args.cmd == "simulate":
        ds = _load_any_dataset(args.input, max_traces=args.max_traces, stride_s=args.stride_s)
        res = simulate_dataset(
            ds,
            SimConfig(
                capacity_tokens=args.capacity_tokens,
                eviction_policy=args.policy,
                page_size=args.page_size,
                chunked_prefill_size=args.chunked_prefill_size,
            ),
            collect_per_request=False,
        )
        print(
            json.dumps(
                {
                    "policy": res.policy,
                    "capacity_tokens": res.capacity_tokens,
                    "num_requests": res.num_requests,
                    "total_input_tokens": res.total_input_tokens,
                    "total_cached_tokens": res.total_cached_tokens,
                    "total_recompute_tokens": res.total_recompute_tokens,
                    "prefix_cache_hit_rate": round(res.prefix_cache_hit_rate, 6),
                    "mean_request_hit_rate": round(res.mean_request_hit_rate, 6),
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
        policies = [p.strip() for p in args.policies.split(",") if p.strip()]
        caps = [int(x.strip()) for x in args.capacities.split(",") if x.strip()]
        ds = _load_any_dataset(args.input, max_traces=args.max_traces, stride_s=args.stride_s)
        ev = PolicyGridEvaluator(policies=policies, capacities_tokens=caps)
        rep = ev.evaluate(ds, collect_session_attribution=len(ds.sessions) <= 50)
        if args.report_out:
            rep.save_json(Path(args.report_out))
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return

    if args.cmd == "hisim-bench":
        ds = _load_any_dataset(args.input, max_traces=args.max_traces)
        h_ds = AgenticHisimDataset(ds)
        runner = HisimKVBenchRunner(
            SimConfig(capacity_tokens=args.capacity_tokens, eviction_policy=args.policy),
            closed_loop=args.closed_loop,
            output_dir=args.output_dir,
        )
        metrics = runner.benchmark({}, h_ds)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return

    if args.cmd == "replay-self-test":
        ds = _load_any_dataset(args.input, max_traces=args.max_traces)
        cfg = SimConfig(capacity_tokens=args.capacity_tokens, eviction_policy=args.policy, page_size=64)
        app = create_mock_sglang_app(cfg, unit_tokens=64)
        transport = httpx.ASGITransport(app=app)
        replayer = ClosedLoopReplayer("http://mock-sglang", replay_mode="recorded", time_scale=0.0)
        summary = asyncio.run(replayer.replay_async(ds, transport=transport))
        print(
            json.dumps(
                {
                    "replay_mode": summary.replay_mode,
                    "policy": args.policy,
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
        return

    if args.cmd == "calibrate-server":
        ds = _load_any_dataset(args.input, max_traces=args.max_traces)
        report = calibrate_against_server(
            ds,
            args.base_url,
            policy=args.policy,
            capacity_tokens=args.capacity_tokens,
            model=args.model,
            time_scale=args.time_scale,
            send_extra_body=False,
        )
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
