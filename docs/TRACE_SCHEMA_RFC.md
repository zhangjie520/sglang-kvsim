# RFC: Backward-Compatible `sglang-agentic-trace-v2` Extension for SGLang `bench_serving`

> Target upstream module: `python/sglang/benchmark/datasets/agentic_trace.py` & `python/sglang/benchmark/server_traffic.py`  
> Reference corpus: `semianalysisai/cc-traces-weka-062126` (393 sessions, 98,827 model requests, 21.635B input tokens, 1,697 subagent groups)  
> License: Apache-2.0

## 1. Motivation

Upstream SGLang `AgenticTraceDataset` (`python/sglang/benchmark/datasets/agentic_trace.py`) supports multi-turn conversations via:

```json
{
  "metadata": {},
  "conversations": [
    [
      {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "prompt_tokens": 73821},
      {"messages": [{"role": "user", "content": "..."}], "prompt_tokens": 74894}
    ]
  ]
}
```

However, real coding-agent workloads (e.g., Claude Code / Weka AgentX traces) exhibit four properties critical to KV cache hit-rate fidelity that v1 cannot represent:

1. **Inter-turn tool-call wait intervals (`tool_call_delay_s`)**: Agents pause seconds to minutes between rounds while bash/test/search tools run. Sending round `k+1` immediately (`delay=0`) eliminates multi-tenant eviction pressure during tool waits and overstates cache hit rates.
2. **Concurrent subagent fan-out (`session_id`, `parent_session_id`, `subagent_id`, `arrival_offset_s`)**: One coding session spawns up to 10 concurrent subagent trajectories sharing the main prefix while diverging on exploratory suffixes. Modeling them as independent flat conversations loses `lock_ref` overlap and shared-trunk topology.
3. **Privacy-preserving block hashes (`block_size`, `hash_ids`)**: Public production traces (such as `semianalysisai/cc-traces-weka-062126`) redact raw text into 64-token KV prefix block hashes (`hash_id_scope: "local"`). Supporting `hash_ids` natively allows exact pure-CPU offline simulation and cross-server reconciliation without leaking proprietary prompts.
4. **Deterministic reconciliation (`recorded_assistant_text`, `output_tokens`, `api_time_s`, `ttft_s`, `priority`)**: When reconciling an offline simulator against a live SGLang server (`--radix-eviction-policy {lru,slru,tlru,priority}`), feeding live non-deterministic model generations into round `k+1` diverges prompt lengths from the simulator. Appending `recorded_assistant_text` in `replay_mode="recorded"` guarantees the server and simulator observe identical prefix tokens.

## 2. Backward-Compatible Schema (`sglang-agentic-trace-v2`)

Every v2 file remains a **strict superset** of v1 and loads verbatim with upstream `AgenticTraceDataset.load()` without modifying a single line of upstream code (empirically verified in `tests/test_sglang_alignment.py::test_exported_agentic_trace_loads_in_upstream_sglang_dataset`).

```json
{
  "metadata": {
    "schema": "sglang-agentic-trace-v2",
    "source": "weka_sample_5.jsonl",
    "format": "weka-agentx",
    "num_sessions": 5,
    "num_trajectories": 29
  },
  "conversations": [
    [
      {
        "messages": [
          {"role": "system", "content": "..."},
          {"role": "user", "content": "..."}
        ],
        "prompt_tokens": 18432,
        "output_tokens": 412,
        "session_id": "002001296e8a8c38ad9d7cc436d691afc602",
        "trajectory_id": "002001296e8a8c38ad9d7cc436d691afc602",
        "parent_session_id": null,
        "subagent_id": null,
        "arrival_offset_s": 0.0,
        "tool_call_delay_s": 0.0,
        "api_time_s": 4.215,
        "ttft_s": 0.892,
        "block_size": 64,
        "hash_ids": [1000000001, 1000000002, "..."],
        "priority": 1,
        "recorded_assistant_text": "optional deterministic reply for recorded replay"
      }
    ]
  ]
}
```

### Field Semantics & Rules

| Field | Type | Default | Semantics |
| :--- | :--- | :--- | :--- |
| `messages` | `list[{role, content}]` | required | Non-assistant message delta; turn `0` **must** include `[system, user]` (or `[user]`) for chat-template compatibility. |
| `prompt_tokens` | `int` | required | Total prompt tokens for this request (`len(hash_ids) * block_size` in Weka). |
| `output_tokens` | `int` | `220` | Recorded completion tokens for decode KV occupancy & `max_tokens`. |
| `session_id` | `str` | `session_{idx}` | Root agentic session identifier shared by main stream & spawned subagents. |
| `trajectory_id` | `str` | `subagent_id or session_id` | Independent closed-loop turn stream within a session. |
| `parent_session_id` | `str \| null` | `null` | Parent session ID when this trajectory is a forked subagent. |
| `subagent_id` | `str \| null` | `null` | Unique subagent group identifier (`null` for main-agent stream). |
| `arrival_offset_s` | `float` | `0.0` | Trajectory launch / turn arrival timestamp relative to trace `t = 0`. |
| `tool_call_delay_s` | `float` | `0.0` | Closed-loop wait between round `k` finish and round `k+1` dispatch (`max(0, t_{k+1} - (t_k + api_time_k))`). |
| `api_time_s` | `float` | `0.5` | Recorded end-to-end model latency for offline event simulation. |
| `ttft_s` | `float \| null` | `null` | Recorded time-to-first-token (prefill completion checkpoint boundary). |
| `block_size` | `int` | `64` | Prefix hash block granularity in tokens. |
| `hash_ids` | `list[int]` | `[]` | Globally namespaced prefix block hashes (`local` per-trace Weka IDs are offset by `(trace_idx + 1) * 1e9` to prevent spurious cross-session hits). |
| `priority` | `int` | `0` | Request cache priority (`1` for main-agent turns, `0` for exploratory subagents; compatible with `--radix-eviction-policy priority`). |
| `recorded_assistant_text` | `str \| null` | `null` | Deterministic assistant text used when `replay_mode="recorded"`. |

## 3. Proposed Upstream SGLang PR Checklist

1. **`agentic_trace.py`**: Parse optional v2 turn fields into `DatasetRow.extra_args` without breaking existing v1 callers.
2. **`server_traffic.py`**: Add `--agentic-replay-mode {live,recorded}` and `--agentic-time-scale <float>` so closed-loop traffic honors `tool_call_delay_s` and launches subagent trajectories concurrently at `arrival_offset_s`.
3. **`tools/sglang-simulator` / `HiSim`**: Register `AgenticHisimDataset` (`src/sglang_kvsim/hisim_adapter.py`) and `C_AgenticPriorityHook` (`src/sglang_kvsim/hisim_hooks.py`) for unified Topic 3.1 / 3.2 offline orchestration benchmarks.
