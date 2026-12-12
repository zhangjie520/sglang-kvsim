# SGLang Agentic KV Cache Simulator & Closed-Loop Replayer (`sglang-kvsim`)

ModelScope AI Open 2027 (魔搭 AI 公开赛 2027) — **Topic 3.2 Baseline v0**  
*(Apache-2.0 License)*

## Components

- `sglang_kvsim.schema`: Extended SGLang `agentic-trace` format preserving `session_id`, `parent_session_id`, `subagent_id`, `arrival_offset_s`, `tool_call_delay_s`, `block_size`, `hash_ids`, and `recorded_assistant_text` while remaining compatible with `sglang.benchmark.datasets.agentic_trace.AgenticTraceDataset`.
- `sglang_kvsim.weka_adapter`: Normalizer for `semianalysisai/cc-traces-weka-062126` traces including nested subagent trajectories.
- `sglang_kvsim.radix_sim`: Pure-CPU discrete-event Radix KV cache simulator aligned with SGLang `radix_cache.py`, `evict_policy.py`, and `unified_tree_core.py` (`lru`, `slru`, `tlru`, `priority`, `page_size` alignment, and inflight `lock_ref` protection).
- `sglang_kvsim.replayer`: Async closed-loop replayer supporting `recorded` assistant history replay and `live` serving modes, plus an in-process mock SGLang ASGI app for CPU self-tests.
- `sglang_kvsim.evaluator`: Topic 3.2 `4 policies × N capacities` sweep and MAE/max-error attribution engine.

## Quick Start

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/sglang-kvsim sweep --input data/weka_sample_5.jsonl --stride-s 30 --report-out ledger/baseline_v0_report.json
.venv/bin/sglang-kvsim replay-self-test --input data/weka_sample_5.jsonl
```
