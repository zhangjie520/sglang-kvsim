# Architectural Decision Record — `sglang-kvsim` (ModelScope AI Open 2027 Topic 3.2)

> Version: `0.2.0` · License: Apache-2.0  
> Official Topic: **3.2 — Agentic Workload Trace Suite, Closed-Loop Replayer & Pure-CPU Offline KV Cache Simulator for SGLang**  
> Upstream References:
> - `sgl-project/sglang` (`python/sglang/srt/mem_cache/{radix_cache.py,evict_policy.py,unified_cache/unified_tree_core.py}`, `python/sglang/benchmark/datasets/agentic_trace.py`, `tools/sglang-simulator`)
> - `alibaba/tair-kvcache/hisim`
> - `semianalysisai/cc-traces-weka-062126` (393 sessions, 98,827 model requests, 21.635B input tokens, 1,697 subagent groups)

---

## ADR-1 · Backward-Compatible `sglang-agentic-trace-v2` Schema

- **Context**: Upstream `sglang.benchmark.datasets.agentic_trace.AgenticTraceDataset` only consumes `turn["messages"]` and `conversation[0]["prompt_tokens"]`, omitting inter-turn tool-call delays, concurrent subagent fan-out topology, 64-token privacy-preserving block hashes (`hash_ids`), and recorded assistant text for deterministic reconciliation.
- **Decision**: Define `sglang-agentic-trace-v2` (`src/sglang_kvsim/schema.py`, RFC in `docs/TRACE_SCHEMA_RFC.md`) as a strict superset of v1:
  - Turn `0` always emits `[{"role": "system", ...}, {"role": "user", ...}]` when synthesizing fallback deltas so upstream `AgenticTraceDataset.load()` and chat templates accept it verbatim (verified in `tests/test_sglang_alignment.py`).
  - Weka `hash_id_scope == "local"` integer hashes (max observed `238,450`) are deterministically namespaced per trace by `(trace_idx + 1) * 1_000_000_000` to prevent spurious cross-session prefix collisions in multi-tenant shared Radix trees.

---

## ADR-2 · Five SGLang Semantic Invariants Driving `< 0.50pp` Fidelity (`8.7534pp → 0.0522pp`)

Auditing verbatim upstream SGLang (`c06d907`) and ablating against our two-tier upstream reference oracle (`src/sglang_kvsim/upstream_oracle.py`) surfaced five load-bearing invariants:

1. **`fill_ids[:-1]` Lookup Cap (`managers/req.py:1235`)**: SGLang caps prefix lookup at `input_len - 1` before `RadixKey.page_aligned(page_size)` so prefill always retains at least 1 token to compute. On exact page multiples (all Weka traces have `in == len(hash_ids) * 64`), omitting this cap systematically overcounts hits by up to 1 page per turn.
2. **Lock-Before-Evict (`prefill_admission.py:1215,1527`)**: `inc_lock_ref(matched_node)` executes strictly *before* KV pool allocation/eviction so a request never evicts its own just-matched prefix under `slru`, `tlru`, or `priority`. `match_prefix` updates recency without incrementing `hit_count`; `hit_count` increments only during `insert` past `inserted_len`.
3. **Chunked Prefill (`--chunked-prefill-size 8192`) + Exact Page-Boundary Progressive Decode**:
   - Upfront prompt allocation falsely flushes concurrent sessions (`-3.9pp` to `-5.2pp` distortion at 512K); modeling `8192`-token incremental prefill checkpoints (`scheduler.py:4858-4862`) restores realistic shared-chunk visibility and eviction timing.
   - Upfront decode allocation misses mid-decode leaf evictions triggered when concurrent requests unlock leaves (`+2.5pp` to `+4.0pp` distortion); modeling exact `page_size`-boundary decode allocation (`decode_alloc_steps=0`) eliminates this bias.
4. **Exact 4-Policy Heap Keys & `split_prompt_priority`**:
   - `lru`: `(last_access_time, node_id)`
   - `slru`: `(1 if hit_count >= protected_threshold else 0, last_access_time, node_id)`
   - `tlru`: `(-1 if cached_without_this_node >= max(_tlru_history_len + next_prompt_estimate - threshold, 0) else 0, last_access_time, node_id)` with `UnifiedTreeCore` monotonic logical clock, leaf-to-root `1e-5` path gradient, split child timestamp refresh, and `_tlru_history_len` high-water inheritance (`unified_tree_core.py:201-220,1195-1206,1669-1676,1723`).
   - `priority`: `(priority, last_access_time, node_id)` with prompt/output boundary split boosting prompt nodes to `priority + 1` on finish without double-counting `hit_count` (`radix_cache.py:570-586`).
5. **High-Throughput Zero-Copy Radix Matching**: Storing block hashes in `array('q')` and matching via zero-copy `memoryview` + `O(log L)` C-level `memcmp` binary search simulates all 393 Weka sessions (98,827 requests, 21.635B tokens) in ~90–108s on CPU at `3.58 GB` peak RSS.

---

## ADR-3 · Causal Agentic-Aware Eviction (`AB-LRU` & `AL-KV`) vs Native Stale-Pinning

- **Empirical Finding**: Across 86.54B evaluated tokens (393 sessions × 4 capacities `1M–8M`), native `slru`, `priority`, and `tlru` regress **-0.923B**, **-1.004B**, and **-1.725B** recomputed tokens vs `lru` (up to `-4.76pp` at 8M) because static protection pins completed long sessions in cache.
- **Decision**: Introduce two strictly causal, zero-lookahead strategies (`src/sglang_kvsim/agentic_policies.py`):
  - `agentic_branch` (`AB-LRU`): bounded shared-trunk protection + Hill completion-mortality curve for unlocked subagent scratchpads + superseded intra-session fork demotion.
  - `agentic_lease` (`AL-KV`): online inverse-EWMA adaptive tool-wait lease shielding active main-session spines during expected tool waits while accelerating eviction of overdue/cold sessions.
- Both achieve **4/4 capacity wins with zero regression** across all 393 sessions and save **+0.94B–1.74B** recomputed tokens over `slru`/`priority`/`tlru`.

---

## ADR-4 · HiSim Integration & Live Single-GPU Calibration Path

- `src/sglang_kvsim/hisim_adapter.py` & `hisim_hooks.py` provide dependency-free `AgenticHisimDataset`, `HisimKVBenchRunner` (verified direct `BaseBenchmarkRunner` subclass), `hisim_collection` JSONL I/O, and `C_AgenticPriorityHook` (`hisim.hook.BaseHook`) compatible with both `alibaba/tair-kvcache/hisim` and `sglang/tools/sglang-simulator`.
- `scripts/calibrate_sglang_gpu.py` & `scripts/run_modelscope_studio_48gb.sh` automate live single-GPU SGLang calibration across `lru`/`slru`/`tlru`/`priority` (forwarding `--radix-eviction-policy-config` for `tlru`/`slru`, replaying in `recorded` mode, scraping Prometheus `sglang:cache_hit_rate`, and emitting a `PolicyGridReport`).
