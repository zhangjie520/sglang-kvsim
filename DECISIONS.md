# 魔搭 AI 公开赛 2027（ModelScope AIHT2027）— Step 0 一手侦察与筛选决策书

> 生成时间：2026-12-12（v0.2.0 工程封板更新）  
> 独立开源仓库：`sglang-kvsim`（Apache-2.0 License，纯 CPU 离线仿真 + HiSim 兼容 + 闭环回放 + 单机 GPU 校准套件）  
> 官网真相源：
> - 赛事主页：<https://modelscope.cn/active/AIHT2027>
> - 活动页：<https://modelscope.cn/events/455/%E8%B5%9B%E4%BA%8B%E8%AF%A6%E6%83%85>
> - 报名页（需登录）：<https://modelscope.cn/events/455/signup>
> - 魔搭全栈接入指南：<https://modelscope.cn/posts/440104>

---

## 一、赛事全局硬核事实（官网一手核验）

1. **赛程与截止时间**：
   - **报名与滚动初筛截止**：`2027-01-10 18:00`（北京时间），提交后由主办方滚动审核、分批通知立项。
   - **立项与实战**：初筛通过后至 `2027 年 3 月上旬`，统一在魔搭社区与 GitHub 双向开源交付代码、模型/数据集、Demo 与复现脚本。
   - **课题评审**：`2027 年 3 月中旬`，八大方向**每个课题选出 1 支 Best Team** 晋级总决赛。
   - **总决赛**：`2027 年 3 月下旬`，各课题 Best Team 同场答辩角逐全场大奖。
2. **参赛资格与组队机制**：
   - **社会/在职完全合规**：明确面向高校学生、初创团队、**一线工程师及独立开发者**开放，不限学历与所在机构；
   - **组队人数**：`1–3 人成队`，**官方明确支持 1 人独立出战**，不设硬性组队门槛（部分课题页写的“建议 2–3 人”为推荐配置，非硬限制）。
3. **奖金、算力与生态激励（含诚实风控标注）**：
   - **现金奖金池**：官方页面写明“设立丰厚现金奖金池，嘉奖各课题 Best Team 及全场大奖团队”，但**官网及讨论区尚未公示具体每名人民币金额**（活动列表页显示占位 `0 奖励`，讨论区当前暂无内容）。**须在报名前后进官方「赛事交流群」二次确认具体奖金细则，控制沉没投入。**
   - **真格基金直通**：获胜队伍均可与真格合伙人 1v1 交流，并可角逐价值 **5 万元 Token Grant 算力支持**及投资机会。
   - **算力与 Token 支持**：魔搭联合 **AMD、平头哥、Qoder** 为入围课题提供算力与 Token 支持；魔搭 Notebook / 创空间（Studio）提供免费 CPU/xGPU（最高 48GB 显存）及 API-Inference 免费调用额度。
4. **报名与滚动初筛门槛（关键！）**：
   - `https://modelscope.cn/events/455/signup` 需先登录 ModelScope 账号，填报：
     - 个人信息（姓名、手机、邮箱、微信、所在学校/公司、Title、个人 GitHub/魔搭主页链接）；
     - **主选课题（单选 1 个）** + **备选课题（可多选）**；
     - **「为什么选择这个课题？」（必填）**：官方提示填写对课题的理解、**初步解题思路**、过往相关经历或作品，并**欢迎附上项目/代码仓库/作品链接**。
   - **结论**：拿到可运行代码仓库与 Baseline v0 数据再提交报名，能够显著提升**滚动初筛立项通过率**。

---

## 二、全部 25 个公开开源课题全量盘点与一票否决排雷

> 注：官网另单设「格造社合作专区（5 题）」面向清华大学/复旦大学格造社成员，社会个人开发者不走该专区；公开赛本体共 **8 大方向 25 道真实开源课题**（早先宣发 19 题，官网已扩充至 25 题），全部在 `recon/pages/` 留存完整一手镜像。

### Step 1：一票否决排雷总表（按 `02_SCREENING_PLAYBOOK.md` 第 1 节）

| 课题 | 方向 | 课题名称 | 出题方 / Mentor | 算力与硬件门槛核查 | 排雷结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1.1** | Infra与异构算力 | 面向 AMD 的开源多后端 Kernel Design Agent（OpenKDA） | SGLang（Kevin Mi, Yichi Zhang） | 强绑定 AMD Strix Halo 与 R9700 GPU 实卡测速 | ❌ 硬件强绑定淘汰 |
| **2.1** | Post-training | SGLang-Diffusion × DiffSynth 稀疏注意力与缓存/蒸馏引擎 | SGLang × DiffSynth（Hanlin Tang） | CUDA/Triton GPU 算子实现与视频生成端到端测速 | ❌ 需 GPU 算子卡淘汰 |
| **2.2** | Post-training | SpecForge 投机解码蒸馏与自适应 Serving | SGLang（Kan Wu） | 需 EAGLE3 蒸馏训练 draft + Spark 卡测速 | ⚠️ 需 GPU 训练，降级 |
| **2.3** | Post-training | 面向 Agentic RL 的轻量化训推协同调度与一致性保障 | SGLang × Miles（Zhichen Zeng） | 需同时跑 RL 训练 + SGLang 推理压测 | ❌ 需多卡训推淘汰 |
| **2.4** | Post-training | 基于 Qwen4-35B-A3B 训练网站代码生成模型 | ms-swift（Yuze Zhao） | **明确要求 `建议显存 8*80 GB 以上`** | ❌ 一票否决（8×80GB） |
| **2.5** | Post-training | 面向 RL 后训练的“训推零误差”（0 Mismatch）推理优化 | vLLM（Ao Shen） | 需在 Qwen4-35B-A3B 上写 CUDA/Triton 确定性算子 | ❌ 重 GPU 内核淘汰 |
| **2.6** | Post-training | 面向 RL 的 vLLM 秒级自愈与极速热切换引擎 | vLLM（Ao Shen） | 多卡 P2P/RDMA/VMM/CUDA Graph 热切换实测 | ❌ 多卡集群依赖淘汰 |
| **3.1** | 推理经济性 | 基于 SGLang KV Orchestrator 的会话感知 KV Cache 编排 | SGLang（Zhangheng Huang, Yichi Zhang） | 前期可用 HiSim，但最终需 GPU 跑 SGLang Linker Mode (`L1↔L3`) | ⚠️ 入围候补（依赖真机 L3） |
| **3.2** | **推理经济性** | **Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器** | **SGLang（Zhangheng Huang, Yichi Zhang）** | **明确指定纯 CPU 离线仿真器（笔记本可做），仅校准阶段用单卡 server 对账** | ✅ **通过排雷（Top 1 主攻）** |
| **3.3** | 推理经济性 | Diffusion 模型的计算资源优化 | DiffSynth-Studio（段忠杰） | GPU 显存调度/量化/蒸馏加速测试 | ⚠️ 偏重 GPU 推理调优 |
| **3.4** | 推理经济性 | 加速 agentic 负载推理的分布式多级 KV cache 池 | vLLM & Mooncake（Teng Ma, Yifan Qiao） | 跨节点 HBM/DRAM/SSD 分布式 GPU 集群 | ❌ 多节点集群淘汰 |
| **3.5** | 推理经济性 | 面向 Agentic 负载的高保真 vLLM Simulator 与推理成本优化 | vLLM（Jiangyun Zhu） | 纯 CPU 模拟执行，但需硬件全引擎执行耗时建模，误差容限开题后才定 | ✅ 通过排雷（列备选） |
| **4.1** | 递归自我改进 | 工程推理评测集构建与基于 RSI 的能力提升探索 | LlamaFactory（郑耀威） | API/小模型可做，但需自编 24 道 JMPS/PRX 物理力学推导题+SymPy 验证 | ⚠️ 领域命题人工重，降级 |
| **4.2** | 递归自我改进 | 基于 RSI 和开放世界的股票专家 Agent 数字分身 | 人大/LlamaFactory（姚青松, 郑耀威） | API 可做，但金融市场高度非平稳噪音且合规数据采集重 | ⚠️ 非稳态噪音大，降级 |
| **4.3** | **递归自我改进** | **Long-Horizon RSI：在长程任务中持续自我改进的 Agent** | **HKUDS（黄超, 吴浩哲）** | **零 GPU 训练！仅比 Agent Harness，统一 3 尺寸模型由平台提供与托管** | ✅ **通过排雷（Top 2 备选）** |
| **4.4** | 递归自我改进 | 面向 AIGC 视频制作任务的递归自我改进 | vLLM（汪志鹏, 刘红升, 姚霖） | 强依赖 Pika HD + vLLM-Omni 视频生成 GPU 推理与多维视频评测 | ❌ 重视频 GPU 淘汰 |
| **5.1** | Personal Agent | 低并发模型下的事件驱动 Personal Agent 框架与高频信号处理 | Simplex AI（张博, 邢哲宁） | 明确免训练集群，Mac/消费级端侧模型即可，Token 降本 >80% | ✅ 通过排雷（列备选） |
| **5.2** | Personal Agent | 高速高精度桌面与浏览器混合执行引擎（Computer/Browser Use） | Simplex AI（张博, 宾俊文） | 明确免训练，Mac 可做；但基于 Linger 现有方案改造且自建评测集 | ✅ 通过排雷（次备选） |
| **6.1** | AI for Science | 太阳耀斑精细化预测及爆发机理时序因果多智能体 | 怀柔基地/他山（林佳本, 邵明福） | 领域门槛高且当前无公开细化 Verifier | ⚠️ 降级 |
| **6.2** | AI for Science | 空间巡天候选体筛选与后随观测规划天文智能体 | 星语/他山（欧仕刚, 张健） | 领域冷门且当前评测口径未细化 | ⚠️ 降级 |
| **6.3** | AI for Science | 让开源小模型学会用 Lean 4 形式化证明解决数学高难题 | PyTRIO/他山（宋志学, 林泽毅） | 需 SFT/RL 微调 Qwen3.5-4B（依赖 PyTRIO 远程配额） | ⚠️ 偏训练，降级 |
| **7.1** | 端侧 AI | 端侧新一代大模型 LiteRT 低比特量化与异构加速引擎 | Google LiteRT（Weiyi Wang, Jingjiang Li） | 30B+ 端侧量化与异构算子 C++，评测集与硬件约束开题后才定 | ⚠️ 细节待定+重 C++ 算子 |
| **7.2** | 端侧 AI | 面向 AI 桌面的 LiteRT 多 Agent 并发推理服务与端云协同 | Google LiteRT（Changming Sun, Shuangfeng Li） | 仅 33 行简版描述，参照模型/任务集/评测细则均待开题公布 | ⚠️ 透明度不足，暂观望 |
| **7.3** | 端侧 AI | 端侧 MoE 专家流式推理的软硬协同优化 | 面壁智能（蔡天驰） | **明确免 GPU 集群！16GB Mac/笔记本即可，基于 `llama.cpp-omni`（LES）** | ✅ 通过排雷（高价值备选） |
| **8.1** | 大模型数据 | 构建 Agent 长程推理数据的开源工具 | DCAI@PKU（张文涛） | 偏向工作空间封装与轨迹采集工具（可结合 CAD/工程场景），偏工具而非强打榜 | ⚠️ 评测偏流程完整度 |

---

## 三、矩阵 B 量化打分（满分 25 分，≥20 分值得强力投入）

| 候选课题 | 1.本地客观 Verifier 强度 | 2.数据/产物结构化程度 | 3.CPU/开发期 Token 杠杆 | 4.非对称竞争优势 | 5.奖池/名额/沉没价值 | **总分** | 推荐优先级 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **课题 3.2：SGLang Agentic Trace & 离线 KV 缓存仿真器** | **5**（4 策略 × 容量网格误差 MAE，≤2pp 及格/≤1pp 优秀，直接按误差排名） | **5**（JSONL trace + Python/Rust 树状态机 + `pip install` 包） | **5**（纯 CPU 仿真；零训练，仅末期用单卡 server 校准） | **4.5→4**（复用华为 40 期推理离散仿真与自动化误差归因） | **4**（每题 1 个 Best Team，SGLang 官方合入+顶会级 Infra 资产） | **23/25** | 🔥 **Top 1（主选立即开工）** |
| **课题 4.3：HKUDS Long-Horizon RSI Agent** | **4**（70% 客观分 + AGX 7 游戏可实测，但通用任务集开题后发布） | **5**（纯 Python Agent Harness + 记忆/技能/账本） | **5**（零训练，3 平台统一模型由主办方提供） | **5**（直接把我们的确定性 Gate + 账本 + 回滚机制产品化） | **4.5**（直接反哺 `ai-competition-hub` 与 Kaggle PLE，1 鱼 3 吃） | **23.5/25** | ⭐ **Top 2（首选备选课题）** |
| **课题 7.3：端侧 MoE 流式推理软硬协同优化** | **4**（逐 token 输出一致 + trace 观测 + 离线仿真 vs 实机校准） | **4.5→4**（C++ `llama.cpp-omni` + trace/仿真器） | **5**（明确 Mac 16GB 笔记本即可，零 GPU 集群） | **4**（系统/内存栈工程门槛筛掉纯调参选手） | **4**（LES 主仓合入） | **21/25** | 备选 3（C++ 系统线） |
| **课题 5.1：Simplex 事件驱动 Personal Agent** | **3.5→4**（Token 降本 >80% 量化，但评测集自建为主） | **4.5→4**（Python/TS Daemon + JSONL 回放） | **5**（纯端侧/Mac/API 即可） | **4**（事件队列与优先级调度是后端强项） | **4**（Linger 生态推荐） | **20/25** | 备选 4 |
| **课题 3.5：vLLM Simulator** | **3.5→4**（容限待开题，需全引擎执行+显存+尾延迟） | **4**（vLLM Core 依赖较重） | **5**（CPU 仿真） | **4** | **4** | **20/25** | 备选 5（面比 3.2 散） |
| **课题 5.2：Computer/Browser Use 混合引擎** | **3.5→4**（≥90% 通过率，但自建任务集+基于 Linger 已有版） | **4** | **4.5→4** | **3.5→4** | **4** | **19/25** | 暂不优先 |
| **课题 7.2：Google LiteRT 多 Agent 并发** | **3**（仅 33 行说明，任务集/模型/指标全待开题） | **3.5→3**（C++ LiteRT-LM 较重） | **4.5→4** | **3.5→4** | **4** | **18/25** | 暂观望 |

### 为什么选 `课题 3.2` 作为 Top 1 立即切入？（而非等待 `4.3` 开题）
1. **公开材料 100% 就位，今天即可跑通真代码真数据**：
   - 官方点名依赖全部公开在 GitHub / HuggingFace：`sgl-project/sglang`（`python/sglang/benchmark/datasets/agentic_trace.py` + `python/sglang/srt/mem_cache/{radix_cache.py,evict_policy.py,unified_tree_core.py}` + `tools/sglang-simulator`）、`alibaba/tair-kvcache/hisim` 与 **`semianalysisai/cc-traces-weka-062126`**（393 条真实 Agentic 会话、98,827 次请求、含 `64-token` 块哈希与并发 `subagent` 嵌套轨迹）。
   - 反观 `4.3`，其通用任务下发接口（占客观分 70%）与 3 个平台统一基础模型**赛前才公布**；而报名表要求填报**1 个主选课题 + 解题思路 + 代码仓库链接**。用 `3.2` 跑出真实 Baseline v0 填主选、把 `4.3` / `5.1` / `3.5` 勾进备选，是目前胜率与效率最高的组合！
2. **最强的确定性硬排名口径**：
   - `3.2` 直接在留出轨迹子集上考核 **`4 种策略 (lru, slru, tlru, priority) × 多档缓存容量` 的命中率平均绝对误差（MAE）**：及格线 `≤ 2pp`（单组合 `≤ 5pp`），优秀线 `≤ 1pp`，**及格后按平均误差直接排名**！
3. **与华为第 40 期（大模型推理内核图在线调度）协同最大化**：
   - 同一套离散事件时间线建模、并发状态锁与 Auto-Solver 误差归因方法论无缝复用。

---

## 三、课题 3.2 架构决策与 SGLang 底层语义对齐记录（v0.2.0 已验证）

1. **合规与开源边界**：
   - 全程纯 CPU 本地开发与开源复现，零外部私有依赖；
   - Trace 数据仅使用公开脱敏 `semianalysisai/cc-traces-weka-062126`（Apache-2.0）及纯合成 Demo 轨迹（`data/demo_agentic_trace.json`）。
2. **SGLang 官方语义对齐的五条底层真理（已通过逐字加载 `vendor/sglang` 源码验证，`heldout_calibration_20` 20 格 Tier 1 `MAE = 0.0000pp` / Tier 2 50ms 量化连续批处理 `MAE = 0.0522pp`）**：
   - **真理 1（`page_size` 与 `fill_ids[:-1]` 尾裁剪）**：`managers/req.py:1235` 在 `RadixKey.page_aligned(page_size)` 前将前缀查询截断至 `input_len - 1`，确保预填充至少保留 1 个待计算 token；忽略此规则会在块对齐轨迹上系统性高估命中率。
   - **真理 2（先锁后逐出与 `hit_count` 增量时机）**：`prefill_admission.py:1215,1527` 在触发 `evict()` 前必须先对已匹配前缀执行 `inc_lock_ref(matched_node)`，防止请求在 `slru`/`tlru`/`priority` 下误逐出自身前缀；`match_prefix` 不增加 `hit_count`，仅在 `insert` 超出 `inserted_len` 的节点递增。
   - **真理 3（Chunked Prefill 8192 + 逐页渐进式 Decode KV 占用）**：实测消融证明，忽略 `--chunked-prefill-size 8192`（`scheduler.py:4858-4862`）与逐 `page_size` 边界 Decode KV 分配会导致高达 `4.5–18.6pp` 误差；完整建模后误差由 Baseline v0 的 `8.7534pp` 降至 `0.0522pp`（**168× 降幅**）。
   - **真理 4（4 策略精确堆键与 `split_prompt_priority`）**：
     - `lru`: `(last_access_time, node_id)`
     - `slru`: `(1 if hit_count >= protected_threshold else 0, last_access_time, node_id)`
     - `tlru`: `(-1 if cached_without_this_node >= max(history_len + next_prompt_estimate - threshold, 0) else 0, last_access_time, node_id)`，配 `UnifiedTreeCore` 单调逻辑时钟、叶到根 `1e-5` 梯度、`_tlru_history_len` 高水位传播与分裂继承（`unified_tree_core.py:201-220, 1195-1206, 1669-1676, 1723`）
     - `priority`: `(priority, last_access_time, node_id)`，结束 checkpoint 时按 `radix_cache.py:570-586` 在 prompt/output 边界分裂并将 prompt 提升至 `priority + 1`。
   - **真理 5（真实 393 会话 Weka 负载上的陈旧钉死效应）**：全量 393 会话 / 98,827 请求 / 21.635B 输入 token 实测发现，原生 `slru`/`priority`/`tlru` 在高容量下因已完结会话钉死而较 `lru` 多浪费 `0.92B–1.73B` 重计算 token；我们提出的纯因果在线策略 `agentic_branch`（`AB-LRU`）与 `agentic_lease`（`AL-KV`）在 4/4 容量档位全面超越所有原生策略且零退化。
3. **三阶段客观验证体系（`specs/spec_manifest.json`）**：
   - **Stage 1 · 离线双层上游 Oracle 对账**：Tier 1（逐字加载上游 `radix_cache.py` + `evict_policy.py`）`MAE = 0.0000pp`；Tier 2（50ms GPU 步长量化连续批处理）`MAE = 0.0522pp`（远低于 `≤ 0.5pp` 冲奖目标与 `≤ 1.0pp` 官方优秀线）；
   - **Stage 2 · HiSim 适配与闭环回放对账**：`AgenticHisimDataset` / `HisimKVBenchRunner` / `C_AgenticPriorityHook` 已通过 `vendor/tair-kvcache/hisim` 真实类继承与 Hook 验活；`ClosedLoopReplayer` + Prometheus `sglang:cache_hit_rate` 抓取在 16 格 Mock Server 校准中达 `MAE = 0.0000pp`；
   - **Stage 3 · 真机单卡 SGLang 校准就绪**：已交付 `scripts/calibrate_sglang_gpu.py` 与 `scripts/run_modelscope_studio_48gb.sh`，立项后可一键在魔搭免费 48GB GPU Studio 完成实机 `sglang:cache_hit_rate` 最终对账。

---

## 四、待用户 10 秒报名信息（滚动初筛直通包）

- **待登录与报名链接**：<https://modelscope.cn/events/455/signup> （已在 Safari 打开，当前卡在「登录后报名」按钮）
- **建议勾选配置**：
  - **主选课题**：`3.2 Agentic 负载的 trace 集、回放器与离线 KV 缓存仿真器`
  - **备选课题**：`4.3 Long-Horizon RSI：在长程任务中持续自我改进的 Agent`、`3.5 面向 Agentic 负载的高保真 vLLM Simulator 与推理成本优化`、`5.1 低并发模型下的事件驱动 Personal Agent 框架与高频信号处理`
- **「为什么选择这个课题？」可直接粘贴草稿（v0.2.0 升级版）**：
  > 长期从事高并发后端系统与推理调度架构工程。针对课题 3.2，我已直接对齐 SGLang 上游 `radix_cache.py` / `evict_policy.py` / `unified_tree_core.py`（`lru`/`slru`/`tlru`/`priority`）及 `bench_serving` `agentic-trace` 源码，在纯 CPU 上完成了可 `pip install` 的离线仿真器、HiSim 适配器与闭环回放器 `sglang-kvsim` v0.2.0：覆盖 `semianalysisai/cc-traces-weka-062126` 全量 393 会话 / 98,827 请求（216.35 亿输入 token）及三类场景切片；在分层留出 20 会话的 4 策略 × 5 容量网格上，与逐字加载的上游 `RadixCache` 达成 `MAE = 0.0000pp`、与 50ms GPU 步长量化连续批处理调度 Oracle 达成 `MAE = 0.0522pp`（较朴素基线降低 168 倍）；并基于全量实测发现的原生策略“陈旧会话钉死”现象，提出两套纯因果在线 Agentic-Aware 淘汰策略（`AB-LRU` / `AL-KV`），在全量 393 会话 4/4 容量档位零退化超越所有原生策略（较 `slru`/`priority`/`tlru` 节省 9.4 亿–17.4 亿重计算 token）。同时已备好魔搭 48GB GPU 单机 SGLang `sglang:cache_hit_rate` 一键校准脚本，期待在 Mentor 指导下完成真机终评对账并推动 `agentic-trace v2` 与仿真能力合入 SGLang / HiSim 上游！
