# Experiment Ledger — ModelScope AI Open 2027 Topic 3.2 (`sglang-kvsim`)

> Status: **v0.2.0 Complete** · Target: **`MAE ≤ 0.50pp`** (Official Pass `≤ 2.0pp`, Excellent `≤ 1.0pp`)  
> Corpus: `semianalysisai/cc-traces-weka-062126` (**393 sessions / 98,827 requests / 21.635B input tokens / 1,697 subagent groups**)

---

## 1. Fidelity Alignment — `heldout_calibration_20` (4 Policies × 5 Capacities = 20 Cells)

Dataset: 20 stratified held-out sessions (9,423 requests, 2.027B input tokens, `page_size=64`, `stride=20s`, capacities `128K / 256K / 512K / 1M / 2M`).

| Evaluation Tier / Ablation | Overall MAE | Max Cell Err | `lru` | `slru` | `tlru` | `priority` | Gate (`≤ 0.5pp`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Tier 1 · Verbatim Upstream `RadixCache` + `evict_policy.py` (3-phase)** | **0.0000 pp** | **0.0000 pp** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| **Tier 2 · Verbatim Upstream CB (`chunk=8192`, page-exact decode, 50ms tick)** | **0.0522 pp** | **0.0972 pp** | 0.0504 | 0.0516 | 0.0550 | 0.0519 | **PASS (10× margin)** |
| **Closed-Loop Mock SGLang Server + Prometheus `sglang:cache_hit_rate` (16 cells)** | **0.0000 pp** | **0.0000 pp** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **PASS** |
| *Ablation: Baseline v0 (atomic arrival, no `fill_ids[:-1]`, no chunk/decode) vs T1* | 3.7812 pp | 6.0742 pp | — | — | — | — | FAIL |
| *Ablation: Baseline v0 vs Tier 2 CB (50ms tick)* | 8.7534 pp | 18.6027 pp | 8.7690 | 8.7549 | 8.8221 | 8.6677 | FAIL (**168× worse**) |

**Key SGLang Root Causes Eliminated (`8.7534pp → 0.0522pp`)**:
1. Lock-before-evict (`inc_lock_ref(matched_node)` strictly before `evict()`, `prefill_admission.py:1215,1527`).
2. `fill_ids[:-1]` lookup cap before `page_aligned(page_size)` (`managers/req.py:1235`).
3. Chunked prefill checkpoints (`--chunked-prefill-size 8192`, `scheduler.py:4858-4862`) + exact page-boundary progressive decode KV allocation.
4. `UnifiedTreeCore` TLRU high-water `_tlru_history_len` inheritance, monotonic clock `1e-5` path gradient, and `split_prompt_priority` (`radix_cache.py:570-586`).

---

## 2. Full 393-Session Weka Corpus Benchmark (98,827 Reqs / 21.635B Input Tokens)

Mode: Continuous batching (`chunk=8192`, `page_size=64`, `stride=10s`, 24 full-corpus runs = 86.54B evaluated tokens, peak RSS 3.58 GB).

| Capacity | `lru` (best native) | `slru` | `tlru` | `priority` | **`agentic_branch` (AB-LRU)** | **`agentic_lease` (AL-KV)** | `AL-KV` vs `lru` | `AL-KV` vs `tlru` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1M** | 27.343% | 27.335% | 27.090% | 27.177% | **27.347%** | **27.355%** | +0.012 pp (+2.62M) | +0.265 pp (+0.057B) |
| **2M** | 41.971% | 41.849% | 41.053% | 41.470% | **41.979%** | **41.975%** | +0.004 pp (+0.97M) | +0.923 pp (+0.200B) |
| **4M** | 56.650% | 55.625% | 54.602% | 55.572% | **56.663%** | **56.666%** | +0.016 pp (+3.41M) | +2.064 pp (+0.446B) |
| **8M** | 76.267% | 73.157% | 71.512% | 73.370% | **76.293%** | **76.323%** | +0.055 pp (+12.00M) | +4.811 pp (+1.041B) |
| **4-Cap Recompute Saved** | 0.000B | **-0.923B** | **-1.725B** | **-1.004B** | **+11.17M** *(4/4 wins)* | **+19.01M** *(4/4 wins)* | **+19.01M** | **+1.744B** |

**Core Systems Finding**: Native SGLang `slru` / `priority` / `tlru` regress **-0.923B to -1.725B** tokens against `lru` at high capacity (up to `-4.76pp` for `tlru` at 8M) due to **stale-session pinning**. Both causal policies (`AB-LRU` & `AL-KV`) eliminate stale pinning via bounded Hill subagent mortality and inverse-EWMA adaptive tool-wait leases, winning **4/4 capacities** with zero regression.

---

## 3. Scenario-Sliced Benchmarks (`Cap = 2M`, `stride = 15s`) + Non-Causal Belady* Roofline

| Slice (25 sess; `heldout_20` = 20 sess) | Input Tokens | `tlru` | `priority` | `slru` | `lru` | **`AB-LRU`** | **`AL-KV`** | Belady* (Non-Causal) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_long_context` (0 subagents) | 2.32B | 92.41% | 94.05% | 93.78% | 94.05% | 94.05% | **94.08%** (+0.56% sav) | 95.12% |
| `multi_subagent_fork` (972 sub-groups) | 7.01B | 86.57% | 87.19% | 89.27% | 89.78% | **89.85%** (+3.28pp vs tlru) | **89.82%** | 91.93% |
| `long_tool_gap` (max delay ≥ 300s) | 0.70B | 92.38% | 93.81% | 93.30% | 94.27% | **94.32%** (+0.77% sav) | 94.26% | 95.45% |
| `heldout_calibration_20` (`stride=20s`) | 2.03B | 95.06% | 96.31% | 96.70% | 97.31% | **97.37%** (+2.28% sav) | **97.35%** | 97.89% |

---

## 4. Engineering, HiSim Integration & Verification Status

- **HiSim / `sglang-simulator` Compatibility**: `AgenticHisimDataset`, `HisimKVBenchRunner` (verified direct `BaseBenchmarkRunner` subclass), `export_hisim_collection_jsonl`, and `C_AgenticPriorityHook` (verified with `hisim.hook.install_class_hooks`).
- **GPU Live Calibration Kit**: `scripts/calibrate_sglang_gpu.py` (forwarding `--radix-eviction-policy-config` for `tlru`/`slru`) + `scripts/run_modelscope_studio_48gb.sh` ready for 1-command ModelScope 48GB Studio calibration.
- **Unit & Integration Tests**: **39 / 39 passed** (`tests/test_{kvsim,replayer_and_weka,sglang_alignment,hisim_integration,slicer_and_innovations}.py`), fresh-clone safe with `data/demo_agentic_trace.json`.
- **Ledgers**: `ledger/{heldout_20_oracle_alignment,weka_393_catalog,weka_393_full_benchmark,weka_scenario_slices_benchmark}.json`.
