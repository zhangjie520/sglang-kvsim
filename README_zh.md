# `sglang-kvsim` — SGLang Agentic KV 缓存离线仿真器、轨迹集与闭环回放器

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Alignment MAE](https://img.shields.io/badge/Heldout--20%20MAE-0.052%20pp-059669.svg)](ledger/heldout_20_oracle_alignment.json)
[![Weka Coverage](https://img.shields.io/badge/Weka%20AgentX-393%20会话%20%7C%20216亿%20Token-2563EB.svg)](ledger/weka_393_full_benchmark.json)

[English Documentation (README.md)](README.md) · [轨迹格式 RFC](docs/TRACE_SCHEMA_RFC.md) · [实验总账](EXPERIMENT_LEDGER.md)

**魔搭 AI 公开赛 2027（ModelScope AI Open 2027）— 课题 3.2：Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器。**

---

## 核心亮点与量化结果

1. **SGLang 官方 4 策略行为精确对齐（Tier 1 `MAE = 0.0000pp` / Tier 2 `0.0522pp`）**：
   - 逐行对齐 SGLang 上游 `radix_cache.py`、`evict_policy.py`（`lru` / `slru` / `tlru` / `priority`）与 `unified_tree_core.py`，攻克 4 大真实服务端语义漂移根因：**先锁后逐出**（`prefill_admission.py:1215,1527`）、**`fill_ids[:-1]` 尾裁剪**（`managers/req.py:1235`）、**Chunked Prefill 8192 分块 Checkpoint + 逐页渐进式 Decode KV 占用**，以及 **TLRU 高水位历史继承与 `split_prompt_priority`**。
   - 在分层留出的 20 会话真实 Weka 校准集（`heldout_calibration_20`，9,423 请求 / 20.27 亿输入 token）的 **4 策略 × 5 容量（20 格）** 网格上：
     - **Tier 1（纯 CPU 逐字加载上游 `RadixCache` + `evict_policy.py`）**：**`MAE = 0.0000 pp`**，最大单格误差 `0.0000 pp`；
     - **Tier 2（50ms GPU 步长量化连续批处理上游调度 Oracle）**：**`MAE = 0.0522 pp`**，最大单格误差 `0.0972 pp`（远优于 `≤ 0.50pp` 冲奖线与 `≤ 1.00pp` 官方优秀线，相比朴素 Baseline v0 的 `8.7534 pp` 误差降低 **168 倍**）。

![Heldout-20 上游对齐与误差消融](docs/figures/oracle_alignment_grid.png)

2. **全量 393 会话 Weka AgentX 真实轨迹覆盖（98,827 请求 / 216.35 亿输入 Token）**：
   - 采用零拷贝 `int64` `memoryview` 与 `O(log L)` C 级 `memcmp` 二分前缀匹配，在纯 CPU 笔记本上单次全量 393 会话仿真仅需约 `90–108s`（峰值内存 `3.58 GB`）。
   - 提供确定性分场景切片（单会话长上下文 `single_long_context`、多子 Agent 并发分叉 `multi_subagent_fork`、长工具调用间隔 `long_tool_gap`、`heldout_calibration_20`）以及内置 49 KB 脱敏合成 Demo 轨迹（`data/demo_agentic_trace.json`），开箱即跑无需先下大文件。

![全量 393 会话 Weka 策略对比](docs/figures/weka_393_policy_comparison.png)

3. **超越原生策略的纯因果在线 Agentic-Aware KV 淘汰创新（`AB-LRU` & `AL-KV`）**：
   - **全量 865.4 亿 token 评测（393 会话 × 4 容量）的关键系统发现**：在真实多租户编码 Agent 负载下，原生 `slru` / `priority` / `tlru` 均因**已完结长会话陈旧钉死（stale-session pinning）**导致相对 `lru` 显著退化（分别多浪费 **9.23 亿 / 10.04 亿 / 17.25 亿** 重计算 token，8M 容量下 `tlru` 较 `lru` 低 `4.76pp`）。
   - 提出两套 **100% 因果在线、零未来窥探、可直接接入 SGLang `EvictionStrategy`** 的新策略：
     - **`agentic_branch`（`AB-LRU`）**：分支共享主干保护 + 有界 Hill 子 Agent 完结衰减曲线 + 同会话弃用分叉降权；
     - **`agentic_lease`（`AL-KV`）**：基于在线逆向 EWMA 的自适应工具等待租约保护（保护仍在工具等待窗口内的主会话主干，过期立即加速回收）。
   - 两套策略在全量 393 会话上均实现 **4/4 容量全胜且零退化**（`AL-KV` 较 `lru` 节省 **1,901 万** 重计算 token，较 `slru` / `priority` / `tlru` 分别节省 **9.4 亿 / 10.2 亿 / 17.4 亿** token，8M 容量较 `tlru` 高 `+4.81pp`），并在 `heldout_20 @ 2M` 上收敛多达 **10.4%** 的非因果 **Belady Roofline** 剩余理论空间（重计算降低 `+2.28%`）。

![分场景切片与 Belady Roofline 对比](docs/figures/scenario_slice_breakdown.png)

4. **HiSim / `sglang-simulator` 无缝集成与单机真机 GPU 校准套件**：
   - 完整实现 `AgenticHisimDataset`（`BaseDataset`）、`HisimKVBenchRunner`（`BaseBenchmarkRunner`，支持开环与多轮闭环虚拟时钟仿真）、`hisim_collection` JSONL 互转与 `C_AgenticPriorityHook`（已验证兼容 `hisim.hook.install_class_hooks`）。
   - 异步闭环回放器 `ClosedLoopReplayer` 支持 `recorded`（确定性对账）与 `live` 双模式，内置 Prometheus `sglang:cache_hit_rate` 抓取与魔搭免费 48GB Studio 一键校准脚本（`scripts/calibrate_sglang_gpu.py`、`scripts/run_modelscope_studio_48gb.sh`）。

---

## 快速上手（纯 CPU，零 GPU 依赖）

```bash
# 1. 一键可编辑安装（Python 3.11+）
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. 运行全部 39 项单测（对齐边界 / 上游 Oracle / HiSim / CLI / 闭环回放 / 创新策略）
pytest -v

# 3. 使用内置 Demo 轨迹一键跑 6 策略 × 4 容量基准（无需下载大文件）
sglang-kvsim sweep \
  --input data/demo_agentic_trace.json \
  --policies lru,slru,tlru,priority,agentic_branch,agentic_lease \
  --capacities 32768,65536,131072,262144

# 4. 运行 HiSim 兼容纯 CPU 闭环基准
sglang-kvsim hisim-bench \
  --input data/demo_agentic_trace.json \
  --policy agentic_lease \
  --capacity-tokens 65536 \
  --closed-loop

# 5. 运行闭环回放器 + Mock SGLang 4×4 校准自检（MAE = 0.0000pp）
python scripts/calibrate_sglang_gpu.py --mock-server --input data/demo_agentic_trace.json

# 6. 从 JSON 实验账本一键重绘 3 张基准图
python scripts/generate_charts.py
```

---

## 魔搭 48GB Studio 单机真机 SGLang 一键校准

立项后可在魔搭免费 48GB GPU Studio/Notebook 一键拉起真实 SGLang Server，对 `lru` / `slru` / `tlru` / `priority` 四策略实测 `sglang:cache_hit_rate` 与 `cached_tokens` 并自动生成 MAE 对账报告：

```bash
# 本地纯 CPU Mock 验证（免 GPU）
bash scripts/run_modelscope_studio_48gb.sh --mock

# 单机真机 GPU 4 策略 × 4 容量全自动校准
MODEL_ID="Qwen/Qwen2.5-7B-Instruct" \
TRACE_INPUT="data/demo_agentic_trace.json" \
bash scripts/run_modelscope_studio_48gb.sh
```

---

## 发布清场质检（Release Cleanroom Verification）

```bash
python scripts/stage3_cleanroom_check.py
```

自动校验四大支柱：留出集 `MAE ≤ 0.5pp` 与全量 393 会话覆盖、全仓库与 Git 历史零路径/密钥泄露、离线干净复现（`pytest` + CLI），以及完整开源交付物血统。

## 开源许可

本项目代码采用 [Apache-2.0](LICENSE) 协议；Weka 轨迹沿用 `semianalysisai/cc-traces-weka-062126` 的 Apache-2.0 协议，内置 Demo 轨迹均为纯合成脱敏数据，可自由再分发。
