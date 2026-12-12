# `sglang-kvsim` — SGLang Agentic KV Cache Simulator, Trace Suite & Closed-Loop Replayer

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Alignment MAE](https://img.shields.io/badge/Heldout--20%20MAE-0.052%20pp-059669.svg)](ledger/heldout_20_oracle_alignment.json)
[![Weka Coverage](https://img.shields.io/badge/Weka%20AgentX-393%20Sessions%20%7C%2021.6B%20Tok-2563EB.svg)](ledger/weka_393_full_benchmark.json)

[中文文档 (README_zh.md)](README_zh.md) · [Trace Schema RFC](docs/TRACE_SCHEMA_RFC.md) · [Experiment Ledger](EXPERIMENT_LEDGER.md)

**ModelScope AI Open 2027 (魔搭 AI 公开赛 2027) — Topic 3.2: Agentic Workload Trace Suite, Closed-Loop Replayer & Pure-CPU Offline KV Cache Simulator for SGLang.**

---

## Highlights & Key Results

1. **Exact SGLang 4-Policy Fidelity (`MAE = 0.0000pp` Tier 1 / `0.0522pp` Tier 2)**:
   - Aligns bit-for-bit with upstream SGLang `radix_cache.py`, `evict_policy.py` (`lru`, `slru`, `tlru`, `priority`), and `unified_tree_core.py` (lock-before-evict, `fill_ids[:-1]` page alignment cap, chunked prefill `8192` checkpoints, exact page-boundary progressive decode KV occupancy, `split_prompt_priority`, and TLRU high-water history propagation).
   - Evaluated on a stratified 20-session held-out real Weka split (`heldout_calibration_20`, 9,423 requests, 2.027B tokens) across **4 policies × 5 capacities (20 cells)**:
     - **Tier 1 (Verbatim Upstream `RadixCache` + `evict_policy.py`)**: **`MAE = 0.0000 pp`**, `Max = 0.0000 pp`.
     - **Tier 2 (50ms GPU-Tick Continuous-Batching Upstream Oracle)**: **`MAE = 0.0522 pp`**, `Max = 0.0972 pp` (**10× below the `0.50pp` target**, **19× below the `1.00pp` official excellent bar**, **168× lower error than naive atomic Baseline v0's `8.7534 pp`**).

![Heldout-20 Oracle Alignment & Fidelity Ablation](docs/figures/oracle_alignment_grid.png)

2. **Full 393-Session Weka AgentX Coverage (98,827 Requests / 21.635 Billion Input Tokens)**:
   - Zero-copy `int64` `memoryview` + `O(log L)` C-level `memcmp` binary-search radix matching simulates the entire `semianalysisai/cc-traces-weka-062126` corpus on CPU in ~90–108s per capacity (`3.58 GB` peak RSS).
   - Deterministic scenario slicing across three real coding-agent regimes (`single_long_context`, `multi_subagent_fork`, `long_tool_gap`) plus `heldout_calibration_20` and a committed 49 KB demo fixture (`data/demo_agentic_trace.json`).

![Full 393-Session Weka Policy Comparison](docs/figures/weka_393_policy_comparison.png)

3. **Agentic-Aware Causal KV Eviction Innovations (`AB-LRU` & `AL-KV`)**:
   - **Empirical discovery on 86.54B evaluated tokens (393 sessions × 4 capacities)**: Native SGLang `slru`, `priority`, and `tlru` all suffer severe **stale-session pinning regressions** against `lru` (`-0.923B`, `-1.004B`, and `-1.725B` wasted recomputed tokens; up to `-4.76pp` for `tlru` vs `lru` at 8M capacity).
   - We introduce two **100% causal, online, zero-lookahead** strategies pluggable directly into SGLang `EvictionStrategy`:
     - **`agentic_branch` (`AB-LRU`)**: Fork-aware shared-trunk protection + bounded Hill subagent completion mortality + superseded intra-session fork demotion.
     - **`agentic_lease` (`AL-KV`)**: Online inverse-EWMA adaptive tool-wait lease shielding active main-session spines while reaping cold/overdue sessions and finished subagent scratchpads.
   - Both win **4/4 capacities on the full 393-session Weka corpus** with zero regression (`AL-KV` saves **+19.01M** tokens vs `lru`, **+0.94B** vs `slru`, **+1.02B** vs `priority`, and **+1.74B** vs `tlru`, beating `tlru` by `+4.81pp` at 8M), and close up to **10.4%** of the remaining non-causal **Belady Roofline** gap (`+2.28%` recompute reduction on `heldout_20 @ 2M`).

![Scenario-Sliced Evaluation vs Belady Roofline](docs/figures/scenario_slice_breakdown.png)

4. **HiSim / `sglang-simulator` Integration & Single-GPU Live SGLang Calibration Kit**:
   - Drop-in `AgenticHisimDataset` (`BaseDataset`), `HisimKVBenchRunner` (`BaseBenchmarkRunner`, supporting open-loop & closed-loop multi-turn virtual-clock replay), `export_hisim_collection_jsonl`, and `C_AgenticPriorityHook` (`hisim.hook.BaseHook`).
   - Closed-loop async `ClosedLoopReplayer` (`replay_mode="recorded"` & `"live"`) with Prometheus `sglang:cache_hit_rate` scraping and one-command 48GB GPU calibration (`scripts/calibrate_sglang_gpu.py` & `scripts/run_modelscope_studio_48gb.sh`).

---

## Architecture

```
src/sglang_kvsim/
├── schema.py            # Backward-compatible sglang-agentic-trace-v2 schema (loads in upstream AgenticTraceDataset)
├── weka_adapter.py      # Fast msgspec streaming loader for semianalysisai/cc-traces-weka-062126 (namespaced hashes)
├── slicer.py            # 393-session corpus profiler, scenario slices, heldout_calibration_20 & demo fixture generator
├── radix_sim.py         # Pure-CPU continuous-batching Radix KV simulator (lru/slru/tlru/priority + custom registry)
├── agentic_policies.py  # Causal AB-LRU & AL-KV strategies + non-causal Belady Roofline Oracle
├── upstream_oracle.py   # Pure-Python CPU verifier executing verbatim upstream SGLang radix_cache.py & evict_policy.py
├── hisim_adapter.py     # HiSim / sglang-simulator BaseDataset & BaseBenchmarkRunner integration
├── hisim_hooks.py       # Lazy hisim.hook.BaseHook (C_AgenticPriorityHook) for real SGLang priority plumbing
├── replayer.py          # Async closed-loop replayer (recorded/live) + Prometheus /metrics scraper + mock SGLang app
├── evaluator.py         # Topic 3.2 (4 policies × N capacities) MAE / max-error / recompute-savings evaluator
└── cli.py               # Unified `sglang-kvsim` CLI
```

---

## Quick Start (Pure CPU, Zero GPU Required)

```bash
# 1. Install in editable mode (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the full 39-test unit, alignment, HiSim, CLI, and innovation suite
pytest -v

# 3. Simulate & sweep immediately on the bundled demo agentic trace (zero downloads)
sglang-kvsim sweep \
  --input data/demo_agentic_trace.json \
  --policies lru,slru,tlru,priority,agentic_branch,agentic_lease \
  --capacities 32768,65536,131072,262144

# 4. Run pure-CPU HiSim-compatible closed-loop benchmark
sglang-kvsim hisim-bench \
  --input data/demo_agentic_trace.json \
  --policy agentic_lease \
  --capacity-tokens 65536 \
  --closed-loop

# 5. Run end-to-end closed-loop replay & mock-server 4×4 calibration check (MAE = 0.0000pp)
python scripts/calibrate_sglang_gpu.py --mock-server --input data/demo_agentic_trace.json

# 6. Regenerate all 3 benchmark charts from ledger JSONs
python scripts/generate_charts.py
```

---

## Running on the Full 393-Session Weka Corpus

Download the public Apache-2.0 corpus from HuggingFace (`semianalysisai/cc-traces-weka-062126`, 1.72 GB):

```bash
curl -L -o data/weka_full_traces.jsonl \
  "https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/main/traces.jsonl"

# Profile & slice all 393 sessions
sglang-kvsim slice-weka --input data/weka_full_traces.jsonl --catalog-out ledger/weka_393_catalog.json

# Convert any subset to SGLang bench_serving agentic-trace JSON
sglang-kvsim convert-weka --input data/weka_full_traces.jsonl --max-traces 20 --output data/weka_20_agentic_trace.json
```

---

## One-Command Live GPU SGLang Calibration (ModelScope 48GB Studio)

Once provisioned on a single 48GB GPU (e.g., ModelScope Studio / Notebook), verify simulator vs live SGLang (`sglang:cache_hit_rate` + `usage.prompt_tokens_details.cached_tokens`) across all 4 official policies:

```bash
# Local CPU dry-run verification (no GPU)
bash scripts/run_modelscope_studio_48gb.sh --mock

# Live single-GPU SGLang server sweep (4 policies × 4 capacities)
MODEL_ID="Qwen/Qwen2.5-7B-Instruct" \
TRACE_INPUT="data/demo_agentic_trace.json" \
bash scripts/run_modelscope_studio_48gb.sh
```

---

## Release Cleanroom Verification

```bash
python scripts/stage3_cleanroom_check.py
```

Validates all four release pillars: (1) Heldout-20 `MAE ≤ 0.5pp` & full 393-session coverage, (2) zero local path / credential leakage across tracked files and git history, (3) clean offline reproducibility (`pytest` + CLI), and (4) complete open-source packaging lineage.

## License

Code is licensed under [Apache-2.0](LICENSE). Public trace inputs follow the Apache-2.0 license of `semianalysisai/cc-traces-weka-062126`; bundled demo fixtures are 100% synthetic and freely redistributable.
