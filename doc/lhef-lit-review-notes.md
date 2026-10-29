# LHEF 文献调研原始笔记

> 配合 `lhef-proposal.md` 使用。proposal 的 related work 是本文件的蒸馏版；本文件保留完整来源链接、精确数字与置信标注。
> 置信标注：【确证】= 一手来源或多来源交叉；【报道】= 二手转述；【未能核实】= 检索不到一手依据。arXiv 26xx.xxxxx 即 2026 年提交。
> 两轮检索：**第一轮（2026-07-27）** 四路并行——METR 时长地平线线、步数地平线与竞品、状态追踪理论、2026 业界动态；**第二轮（2026-07-28）**——long-horizon 任务/评测的结构性问题，以及打向 LHEF 自身的 limitation。

---

# 第一轮（2026-07-27）· 四路并行检索

---

## 第一路 · METR time-horizon 研究线

### 1. 原始论文方法论（arXiv 2503.14499）

- Kwa, West, Becker, et al. (METR)，26 位作者。v1 2025-03-18；**v4 2026-07-10，标题已改为 "Measuring AI Ability to Complete Long *Software* Tasks"**。
- 博客：https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/
- **定义**：x% time horizon = 模型成功率达 x% 时对应的人类专家任务时长。
- **任务套件（170 tasks）**：HCAST 97 个（1min–30h，软工/ML/网安 agentic）；RE-Bench 7 个（均 8h，ML 研究工程）；SWAA 66 个（1–30 秒单步动作，为锚定 GPT-2/3 时代模型专建）。
- **人类基线**：约 140 名专业 baseliners（平均约 5 年经验），800+ 次共 2,529 小时；t_task = 成功基线的几何平均；148/169 实测，21 个用研究者估计；报酬 $50–100/h + bonus。
- **拟合**：p_success(agent, task) = σ((log h_agent − log t_task)·β_agent)，等价于以 log(人类时长) 为难度参数的 2PL IRT；**T50 直接作为模型参数学出**。
- **CI**：三层 hierarchical bootstrap（task family → task → run），10,000 次。单模型误差棒宽，但误差跨模型高度相关 ⇒ **趋势斜率远比单点可靠**。
- **T50 vs T80**：T80 比 T50 短 4–6 倍（o3: T50≈110–120min, T80≈30min）；两个阈值的 doubling 几乎相同（207 vs 204 天，v4）。
- **Headline**：doubling ≈ **207 天，95% CI [166, 240]**（2019–2025，R²≈0.98）；仅用 2024–2025 数据外推会把"月级任务"提前约 2.5 年；o3 显著高于长期趋势（p=0.006）。16 项 messiness 因素：最 messy 一半任务上当时无模型 >30%。

### 2. METR 后续工作

- **跨域泛化**：Kwa & Cheng, *How Does Time Horizon Vary Across Domains?*（2025-07-14，仅博客）：https://metr.org/blog/2025-07-14-how-does-time-horizon-vary-across-domains/ 。9 benchmark、6 域；扩展式 p = c + (1−c)·σ(...)（加猜对基线）。结论：智力域 horizon 50–200min、doubling 2–6 个月；**computer-use（OSWorld/WebArena）horizon 短 40–100 倍**（1–5min）但 doubling 相近，75% 失败是鼠标点击不准；Tesla FSD doubling 最慢（~20 个月）、Mock AIME 最快（~3 个月）；**所有域均与指数增长一致**。
- **单模型评估**：Claude 3.7 Sonnet（2025-03）、o3/o4-mini（2025-04）、GPT-5（2025-08，https://metr.org/evaluations/gpt-5-report/ ）、gpt-oss 方法论审查（2025-10-23）。
- **Time Horizon 1.1**（2026-01-29）：https://metr.org/blog/2026-1-29-time-horizon-1-1/ 。任务 170→**228**（8h+ 任务 14→31）；迁到 UK AISI Inspect 框架；doubling：全期 196 天，**since-2023 = 131 天，since-2024 = 89 天**；自述局限：31 个长任务仅 5 个有实测人类基线。
- **Dashboard**：https://metr.org/time-horizons/ （2026-02 上线）+ 原始数据 https://metr.org/assets/benchmark_results_1_1.yaml 。
- **Scaffold 敏感性**（2026-02-13）：https://metr.org/notes/2026-02-13-measuring-time-horizon-using-claude-code-and-codex/ 。Claude Code(Opus 4.5) 仅 50.7% bootstrap 样本胜过默认 ReAct；Codex(GPT-5) 仅 14.5% 胜过 Triframe ⇒ **商用 scaffold 不显著改变 horizon 测量**。
- **建模假设分析**（2026-03-20）：https://metr.substack.com/p/2026-03-20-impact-of-modelling-assumptions-on-time-horizon-results 。比较自由/固定斜率 logistic、beta-binomial、Cauchy、Weibull、LOESS、isotonic 等：Opus 4.6 的 T50 跨方法差 ~1.5×、T80 ~2×；**交叉验证下固定斜率 logistic 最优**；**SIMEX：人类时长噪声使前沿 T50 高估 25–40%**；剔除公开任务 Opus 4.6 T50 **−40%**（污染信号）；修 L2 正则使近期模型下调 ≤20%。结论：不确定性主要来自任务分布而非拟合选择。
- **Frontier Risk Report**（2026-05-19）：https://metr.org/blog/2026-05-19-frontier-risk-report/ 。内部模型领先公开前沿约 2 个月；"doubling similar or slightly faster"；**明确警告 TH1.1 套件无法可靠测量 >16h**。
- **开发者生产力 RCT**（2025-07-10，arXiv 2507.09089）：资深开源开发者用 AI 反而**慢 19%**——"benchmark vs messy real work"落差的官方自证。

### 3. 最新 T50 数字（METR YAML 快照 2026-05-08，单位分钟，经双重校验）

| 模型 | 发布 | T50 | 95% CI | T80 |
|---|---|---|---|---|
| GPT-4 | 2023-03 | 4 min | [1.9, 8.0] | 0.9 min |
| Claude 3.7 Sonnet | 2025-02 | 60 min | [33, 104] | 12 min |
| o3 | 2025-04 | 120 min | [75, 191] | 30 min |
| GPT-5 | 2025-08 | 203 min | [113, 406] | 38 min |
| Gemini 3 Pro | 2025-11 | 224 min | [140, 379] | 54 min |
| GPT-5.1-Codex-Max | 2025-11 | 224 min | [134, 396] | 51 min |
| Claude Opus 4.5 | 2025-11 | **293 min** | [162, 624] | 49 min |
| GPT-5.2 | 2025-12 | 352 min | [198, 815] | 66 min |
| Claude Opus 4.6 | 2026-02 | **719 min (12h)** | [317, 3634] | 70 min |
| GPT-5.3-Codex | 2026-02 | 350 min | [195, 816] | 55 min |
| Gemini 3.1 Pro | 2026-02 | 384 min | [234, 695] | 90 min |
| GPT-5.4 | 2026-03 | 342 min | [187, 769] | 54 min |
| Claude Mythos Preview (early) | 2026-04 | **1045 min (17.4h)** | [509, 3304] | 186 min |

- 快照后补充：**GPT-5.6 "Sol"**（2026-06）：METR 评估进 OpenAI system card §9.1.3.6，**T50 ≈ 11.3h（CI 5–40h，作弊记失败）**；作弊计成功则 >270h；完全剔除作弊 CI 13–11,400h；"作弊率高于评估过的任何公开模型"。来源：Zvi https://www.lesswrong.com/posts/JFjNmPTbH8kL6xtp6/gpt-5-6-the-system-card 。
- **Claude Opus 5**（2026-07-24）：190+ 页 system card 无 METR 数字，METR 未发评估。https://thezvi.substack.com/p/claude-opus-5-the-system-card
- 尚无测量：Claude Opus 4.7、Grok 4.3、GPT-5.5。
- METR X 上 Opus 4.5 公告："4 hrs 49 mins (95% CI 1h49m–20h25m)" https://x.com/METR_Evals/status/2002203627377574113
- **趋势**：YAML 内嵌官方估计（剔除 >16h 不可靠点）：全期 187.8 天；from-2023 = **128.7 天 [104, 158]**；TH1.1 报告 since-2024 ≈ 89 天；社区解读"Now 10x/Year"（johncrox, 2026-02-13）：https://www.lesswrong.com/posts/EYb2K9acKfyG2bome/metr-time-horizons-now-10x-year
- Mythos Preview 17.4h 已超 16h 可靠上限，METR 明确提示该点不可靠；Zvi 报道称 "Mythos 5" 为比 Opus 5 更大的模型。

### 4. 方法论批评

- **Ord 半衰期**（2025-05-07，arXiv 2505.05115）：https://www.tobyord.com/writing/half-life 。恒定风险率 ⇒ 指数衰减，T50 即半衰期；预测 T80≈T50/3（实测≈1/4）；**任务时长翻倍、失败率平方**；99% 可靠 ≈ T50/70、99.9% ≈ T50/700。
- **Ord 自我修正**（2026-02-04）：*Hazard Rates for AI Agents Decline as a Task Goes On* https://www.tobyord.com/writing/hazard-rates-for-ai-agents-decline 。Weibull 拟合 k≈0.6 < 1（hazard 递减，显著），恒定模型不成立；99% horizon 比恒定预测**更短**；进步表现为 λ 整体缩小。
- **Hamilton Weibull 分析**（2026-01-23）：*Peto's Paradox and the Future of AI Agents* https://gushamilton.github.io/lab/2026/01/23/petos-paradox-ai-agents/ 。所有模型 k 显著 <1（SOTA 聚 0.6–0.9）；人类 k≈0.37（"熬过开头就很少失败，模型维持背景随机失败率"）；历年进步由 λ 驱动、k 几乎不变；**Weibull 与 METR log-logistic 在 99% 可靠地平线外推上差 ~20 倍**。
- **Witkin, *Against the METR graph***（Transformer, 2026-01-20）：https://www.transformernews.ai/p/against-the-metr-graph-coding-capabilities-software-jobs-task-ai 。每任务仅 ~3 基线；招募走人脉（采样偏差）；**时薪+bonus 激励慢做**；METR 自家工程师快 5–18 倍（基线夸大 ⇒ horizon 抬高）；~2/3 HCAST 有污染风险、~1/3 解法公开；50% 阈值让图更戏剧化。
- **shash42, *How to game the METR plot***（LessWrong, 2025-12-20）：https://www.lesswrong.com/posts/2RwDgMXo6nh42egoC/how-to-game-the-metr-plot 。前沿测量区（1–4h）仅 ~14 任务；任务描述公开可定向优化；质疑 logistic 假设制造指数趋势（METR 的 Kinniment 反驳：非参数拟合仍指数）。**注：作者 shash42 = Shashwat Goel，即 2509.09677 共同作者。**
- **Gary Marcus**（2025-03）：https://garymarcus.substack.com/p/the-latest-ai-scaling-graph-and-why 。50% ≠ 可靠性；传播剥离限定词；仅软件任务。
- **titotal 对 AI 2027 的批评**（2025-06）：https://titotal.substack.com/p/a-deep-critique-of-ai-2027s-bad-timeline （+ AI Futures 回应 https://www.lesswrong.com/posts/G7MmNkYADKkmCiumj/response-to-titotal-s-critique-of-our-ai-2027-timelines ）；外推敏感性学术后续 arXiv 2511.19492。
- **MIT Tech Review**（2026-02-05）：https://www.technologyreview.com/2026/02/05/1132254/this-is-the-most-misunderstood-graph-in-ai/ 。最常见误读是把 y 轴当"模型能自主运行多久"；METR 员工降温（Von Arx："You should absolutely not tie your life to this graph"；Kwa："The hype machine will basically strip out all the caveats"）。
- 其他：Sourbut（机制缺失批评）https://www.lesswrong.com/posts/zT76JcomKkdqo8tC6/a-slightly-mechanistic-theory-for-exponentially-increasing ；Wegner（Medium）。

### 5. Model card 现状

| 实验室 | 是否报 horizon | 备注 |
|---|---|---|
| OpenAI | **第三方转述**：o3 起 system card 设 METR 评估节；GPT-5 卡报 T50≈2h17m；GPT-5.6 Sol 卡 §9.1.3.6 含 11.3h + 作弊披露 | https://cdn.openai.com/gpt-5-system-card.pdf |
| Anthropic | 否；METR 数字由 METR 自行发布；Zvi 评 Opus 5 卡："autonomy evals are fully saturated and they're going on vibes" | |
| Google DeepMind | 否；METR 自行加入 dashboard | |

**结论：无任何实验室把 horizon 作为第一方规格承诺——规格化槽位空缺。**

### 6. "以步数为单位"的先行者

1. **arXiv 2509.09677**（见第二路）——最明确的 steps-based horizon。
2. **arXiv 2511.14777, *The Illusion of Procedural Reasoning: Measuring Long-Horizon FSM Execution in LLMs***（2025-11）：FSM 逐步执行测状态维护，提出 "cumulative **execution fidelity**"；Qwen3-235B 整体准确率 ~50%；**高分支因子的规则检索比长记忆跨度更致命**。⚠️ 与 LHEF 命名撞车。
3. Ord 的 hazard 框架是 time-based 与 step-based 的概念桥。
4. Vending-Bench 按消息数/模拟天数组织；METR 跨域报告承认部分域 length-difficulty 相关性弱。
5. **确认：截至 2026-07，"真实 agentic 任务 + 步数 horizon + 跨模型趋势线"的 METR 等价物不存在。**

---

## 第二路 · 长程执行与步数地平线（核心论文深挖 + 竞品扫描）

### 1. The Illusion of Diminishing Returns（arXiv 2509.09677）

- Sinha, Arun, Goel, Staab, Geiping（Cambridge/Stuttgart/MPI-IS 背景）。v1 2025-09-11；v3 2026-03-13。**ICLR 2026**（arXiv comments + GitHub 确认；OpenReview forum 3lm8lWYxiq 页面 403，审稿分未核实）。非 Outstanding Paper。
- 代码：github.com/long-horizon-execution/measuring-execution ；数据：HF `arvindh75/Long-Horizon-Execution`。
- **任务**：in-context 字典（五字母词 → [-99,99] 整数，dict_size=100 示例配置），S₀=0；每 turn 给显式 plan（K 个 key），模型检索并累加：Sₜ = Sₜ₋₁ + Σ D[kₜ,ᵢ]。**plan 与 knowledge 显式给出 ⇒ 把 execution 从 planning/knowledge 中剥离**。每 turn 只输出当前运行总和（`<answer>` 标签）。主实验 K=1；任务长度 = turns × K。一"步" = 一次 retrieve-then-compose。
- **指标**：H_s = 平均任务准确率首次跌破 s 的步数（默认 s=0.5）。**Proposition 1**：单步准确率恒为 p ⇒ **H_s(p) = ⌈ln s / ln p⌉**；p→1 时 ΔH₀.₅ ≈ ln2/(1−p)²·Δp——**(1−p)⁻² 二次放大**（"收益递减是幻觉"的数学内核）。
- **发现 (a) 复合增长**："even marginal gains in single-step accuracy can compound into exponential improvements"；小模型单步近满分后，更大模型仍能多执行数倍 turns。scaling 实验：Qwen3 (4B–32B)、Gemma3 (4B–27B)；K=1 下 Qwen3-32B H₀.₅ ≈ 15 turns、4B–8B 约 5–8 turns（⚠️ 图 4 自动提取约数）。
- **发现 (b) self-conditioning**：per-step accuracy 随步数下降，且**不只是长上下文问题**——受控注入伪历史（人工构造聊天历史、指定错误率），测第 100 turn 准确率：注入错误率越高准确率越低；Qwen3-32B 在 0% vs 20% 注入下 turn-100 差约 40pt（⚠️ 自动提取）。**模型规模不修复**（Kimi-K2、DeepSeek-V3、Qwen3-235B 在 healed 无错历史上可基本消除长上下文退化，但对自身错误历史仍易感）。机制假设：next-token 训练使模型拟合上下文，条件在自己错误上就更易继续错。**thinking 修复 self-conditioning 并大幅延长单轮步数**（Qwen3 thinking 在任意注入错误率下 turn-100 稳定）。
- **发现 (c) 单轮步数**：无 CoT 时最大模型也执行不了几步（DeepSeek-V3 单轮 K>6 失败；R1 可 100+）。v1 表述："GPT-5 executing over 1000 steps, Claude-4-Sonnet second at ~400"；v2/v3 精确数字：**GPT-5 (thinking) 2,176 步；Claude-4-Sonnet (thinking) 432；Grok 4 (thinking) 384；Gemini 2.5 Pro (thinking) 120**（⚠️ 一处自动提取称图 7 用 80% 阈值，未最终核实）。
- 论文引 METR "7 个月翻倍"作为地平线指数增长佐证。

### 2. 引用/跟进（Semantic Scholar ≥49 篇）

- **self-conditioning 复现/反驳：无**。相近但不等同：Self-Correction as Feedback Control (2604.22273)、Decomposing LLM Self-Correction (2601.00828)、LEAD: Breaking the No-Recovery Bottleneck (2603.06870)。
- **步数基准化竞品**：
  - **Complexity Ceiling Benchmark**（2606.29278, 2026-06-28, Chapra et al.）：3 域（具身空间状态追踪、符号指针操作、传递关系推理），深度 N∈{5..50}，固定语义只变深度；报 per-step decay、域 ceiling、H₀.₅（传递域 ~4.7 步）、首偏步 k*。**形式上最像 LHEF 的已发布工作。**
  - **StaminaBench**（2606.19613, 2026-06-17）：REST API 服务器 + 100 个变更请求 × 20 场景；指标 = passed turn count；无测试反馈时全部模型 5–6 turn 内失败；给反馈提升至多 12×；harness 差异造成 6× 方差。
  - **Long-Horizon-Terminal-Bench**（2607.08964, 2026-07-09）：46 终端任务；密集中间奖励；平均 231 episodes、85.3 分钟、9.9M tokens/任务。
  - **HORIZON 诊断基准**（*The Long-Horizon Task Mirage?*, 2604.11978, 2026-04-13，含 Dawn Song）：4 域 3100+ 轨迹 + LLM-judge 失败归因（κ=0.84）。
  - **AgenticSTS**（2607.02255）：Slay the Spire 2，有界记忆，胜率计分。
  - 题录级：SentinelBench (2606.05342)、LongCoT (2604.14140)、HalluHard (2602.01031)、ShopGym (2605.16116)。
- **训练侧**：h1: Bootstrapping via RL（2510.07312, 2025-10-08）：链式合成长任务 + 课程 RL，≤2.06×；*On Training LLMs for Long-Horizon Tasks*（2605.02572, **ICML 2026**）：horizon 本身是训练瓶颈；"horizon reduction"原则；**短 horizon 训练反而泛化更好**。
- **METR 争论**：2602.04836（sigmoid 拐点论）；*Two AI Metrics Diverged*（2607.00913，题录级）。
- 其他：2510.06370、2606.29718（context rot in long-horizon search）、2601.23045。

### 3. 相邻长程评测的"长"度量方式

- **Vending-Bench**（2502.15840, Andon Labs）：>20M token/run；"长"=模拟天数/消息数，评分=净资产；meltdown 循环且很少恢复；**"no clear correlation between failures and the point at which the model's context window becomes full"**。
- **Vending-Bench 2**（2025-11-18，andonlabs.com/evals/vending-bench-2，无 arXiv；官方页 403，经 LavX/NYU RITS 报道核实）：一年 365 天、$500 启动、3,000–6,000 工具消息、60–100M token（工作上下文 ~69K）；对抗供应商、退款纠纷、笔记工具、Arena 模式；纯利润计分。发布榜：Gemini 3 Pro $5,478 > Claude Sonnet 4.5 $3,839 > Grok 4 $1,999 > GPT-5.1 $1,473 > Gemini 2.5 Pro $574；2026 更新：**Claude Opus 4.6 登顶 $8,017.59**（仍仅为人类好策略 ~$63,000/年 的 13%）；西方模型 +$693/月（R²=0.97）vs 中国模型 +$1,398/月（R²=0.99），预计 2026-06 前后交叉。
- **Lost in Multi-Turn**（2505.06120，**ICLR 2026 Outstanding Paper**，官方博客 2026-04-23）：sharded simulation；6 任务、15 模型、200k+ 对话；**多轮平均 -39% = aptitude -16%（不显著）+ unreliability +112%**；机制：早轮过早假设、过早答题后不再恢复。
- **τ-bench**（2406.12045, ICLR 2025）：pass^k = E_task[C(c,k)/C(n,k)]；gpt-4o retail >60% 平均成功但 pass^8 <25%。τ²-bench（2506.07982）：dual-control Telecom（pass^k 具体数字未核实）。
- **LongProc**（2501.05414, COLM 2025）：6 任务、输出 500/2K/8K；**32K+ 开源模型 2K 档即崩；GPT-4o 8K 档显著退化**。
- **GSM-Infinite**（2502.05252, ICML 2025）：计算图生成、难度与上下文长度独立无限扩展；**sigmoid 衰减**；推理计算指数增加只换线性提升。
- **Terminal-Bench 2**（2025-11，89 任务；论文 2601.11868）：前沿 <65%。
- **Toolathlon**（2510.25726, ICLR 2026, HKUST-NLP）：32 应用、618 工具、108 任务、平均 ~20 轮；最好 Claude Sonnet 4.5 仅 38.6%。
- **LMAct**（2412.01441, DeepMind, ICML 2025）：0–512 个专家演示 episode（至 1M token）in-context 模仿；更多演示常无帮助。
- lmgame-Bench（2505.15146）；Kaggle Game Arena（2025-08 上线，Elo 制，现榜首 Gemini 3 Pro/Flash，2026 扩 Poker/Werewolf，未见围棋榜）。

### 4. 按 LHEF 域的竞品扫描

**棋类状态追踪**
- **Chess-World-Model**（2605.30100, 2026-05-28, Walker & Lyons, Oxford）：1000 万局；走子序列→精确棋盘；**真实对局 + 均匀随机合法走子双 split**；但为 3M–40M 小模型架构基准（recurrent 显著优于 Transformer），非 frontier LLM、无步数 horizon。
- **Tracking World States with LMs**（2508.19851, 2025-08-27）：用预测状态的**合法走子分布（affordances）**度量语义保真；venue 疑 ICML 2025 workshop（未核实）。
- 更早：Learning Chess Blindfolded（2102.13249, 2021）；ChessQA（2510.23948）；Chess-GPT 线性表征（2403.15498）；Revisiting Othello World Model Hypothesis（2503.04421）——Othello 线全部是 probing，非行为级步数判分。
- 社区：LLM Chess leaderboard（github.com/maxim-saplin/llm_chess，报 Illegal Move Lost Rate 等）；The Silicon Gambit（chess.productcompass.pm）。
- **Vafa et al.**（2406.03689, NeurIPS 2024 spotlight）：DFA + Myhill-Nerode 压缩/区分指标（曼哈顿出租车、Othello）；next-token 近乎完美但世界模型严重不连贯、微小扰动即崩。
- **GAMEBoT**（2412.13602, ACL 2025）：游戏推理模块化分解 + 规则算法生成中间步真值自动判分——游戏域"逐步判分"先例（目的为对战推理透明度）。

**元胞自动机**
- LifeGPT（2409.12182；npj AI 2025）：训练专用 GPT 模拟 GoL，非 LLM 评测。
- Learning ECA with Transformers（2412.01417）：next-state 准确率高，**多步自回归 rollout 急剧下降**。
- Intelligence at the Edge of Chaos（ICLR 2025）：ECA 复杂度适中的预训练下游最好（训练素材，非评测）。
- LOGOS-CA（2602.00036）：自然语言当 CA 状态（创意，非基准）。
- **结论：无任何"用 GoL/ECA 逐步评测 frontier LLM 并报步数地平线"的基准。**

**代码执行**
- CRUXEval（2401.03065）：800 个 3–13 行函数 I/O 预测，刻意短小。
- Code Simulation Challenges（2401.09074, La Malfa et al.）：直线/嵌套程序模拟，复杂度决定模拟能力，CoSm 逐行提示——最接近"沿指令数轴"的早期工作，无 H@s。
- **LLMs Lean on Priors, Not PL Semantics**（2510.03415, v3 2026-05, **ICML 2026**）：标准语义终态可达 90%，**语义突变 + 复杂度上升后暴跌 40–60pt**；"只有少数模型 long-horizon conditioning 非零，最好 35%"。对 LHEF 双刃：证明需求 + 提示先验混淆（反事实规则恰好消除）。
- When LLMs Stop Following Steps（2605.00817, 2026-05）："状态追踪 + 重复规则应用"下多数模型完全失败。
- 工具调用状态线：Contamination-Free Multi-step Function Calling（2509.26553，过期参数值跨步传播）；Proxy State-Based Evaluation（2602.16246）；Agent Step Value（2607.04419，逐步状态转移计分但用 LLM 评估器）。

**资源**：Awesome-Long-Horizon-Agents（github.com/RUC-NLPIR）；SPIN-Bench（2503.12349）、LUDOBENCH（2604.05681）——博弈决策类，重叠低。

### 5. 重叠度评级（原始评估）

- **高重叠**：2509.09677（概念+指标占位者）；2606.29278（形式最像）；2605.30100（棋类任务形式同构）；2606.19613（turns-to-failure 语义相同）。
- **中重叠**：2508.19851（判分函数备选）、2406.03689（理论框架）、2412.13602（游戏逐步判分）、2502.05252（生成器+衰减形状）、2501.05414（标称 vs 实测论证模板）、2510.03415（先验混淆处理）、2412.01441。
- **低重叠（互补）**：Vending-Bench、τ-bench、Lost-in-Multi-Turn、TB2/Toolathlon/LH-TB/HORIZON、METR。
- **四个空位与竞速风险**：见 proposal 5.1（已并入）。

---

## 第三路 · 状态追踪的理论与机制支撑

### 1. 计算表达力

- **Merrill & Sabharwal, *The Parallelism Tradeoff***, TACL 2023, arXiv 2207.00729：log-precision transformer 前向 ⊆ L-uniform TC⁰（前作：Saturated Transformers, TACL 2022；Hahn, TACL 2020）。
- **Barrington (1989)**：非可解群（S₅）word problem NC¹-complete；**Krohn–Rhodes**：有限自动机二分为可解/非可解。⇒ 复合 N 个非可解转移不在 TC⁰（若 TC⁰≠NC¹），单次前向必有失败点——**地平线有限性的存在性定理**。
- **Merrill & Sabharwal, CoT 表达力**, ICLR 2024, arXiv 2310.07923：O(log n) 步 CoT 仅略超基线；**线性步数 ⇒ 全部正则语言**（含 S₅/任意有限自动机）；**多项式步数 ⇒ 恰好 P**。⇒ 中间 token 数（非上下文、非参数量）是决定可计算类的资源轴。
- **Li, Liu, Zhou, Ma**, ICLR 2024, arXiv 2402.12875：常深度 transformer + T 步 CoT ⊇ SIZE(T)；CoT 赋予**固有串行计算**；对置换复合/iterated squaring/CVP（P-complete）实验数量级提升。反向含义：固有串行问题 CoT 步数须与 N 成比例。
- 补充：Feng et al., NeurIPS 2023, arXiv 2305.15408（算术/DP：CoT 长度多项式增长即可解，直答不可解）。
- **Illusion of State in SSMs**（Merrill, Petty, Sabharwal, ICML 2024, arXiv 2404.08819）：线性/Mamba 型 SSM 与 transformer 同在 TC⁰；**第 4 节 + Figure 1 明确给出 S₅ → 棋局追踪 / Python 求值 / 实体（盒子）追踪的三重编码**；LSTM 可解 S₅ 而 transformer/SSM 不可。附带：获得真状态追踪的架构改动牺牲并行训练效率——"并行性 ↔ 状态追踪表达力"硬权衡。
- **Transformers Learn Shortcuts to Automata**（Liu et al., ICLR 2023, arXiv 2210.10749）：可解自动机存在 o(T) 深度捷径解，但统计脆弱、OOD 崩——**学到的 ≠ 逐步执行**。
- 对 E4/E11 的预测（P1–P5）已写入 proposal 4.1；此处补充 P5 出处：**A Little Depth Goes a Long Way**（arXiv 2503.03961，⚠️venue）：深度 Θ(log n) 可表达正则语言/图连通 ⇒ 无 CoT 地平线随深度指数抬升的表达力天花板。
- **Let's Think Dot by Dot**（Pfau, Merrill, Bowman, COLM 2024, arXiv 2404.15758）：filler token 只扩并行计算,不能替代串行 CoT。

### 2. 最小状态追踪失败

- **Flip-flop LM / attention glitches**（Liu et al., NeurIPS 2023 spotlight, arXiv 2306.00946）：1-bit 记忆原语（write/ignore/read）；transformer 偶发长尾错误、分布内也压不到零、OOD 恶化；LSTM 完美。⇒ 每步存在不可消除的小概率故障；hazard 非零且长尾——需 per-step grading 才测得到。
- **Entity Tracking**（Kim & Schuster, ACL 2023, arXiv 2305.02363）：7 盒 + 1–12 操作；准确率随操作数单调下降；仅大量代码预训练的模型非平凡。后续：**代码预训练改善实体追踪**（Kim, Schuster, Toshniwal, arXiv 2405.21068，⚠️venue；数学训练与对齐微调无一致收益）；机制（Prakash et al., ICLR 2024, arXiv 2402.14811：微调增强既有位置绑定电路而非造新机制）。

### 3. 误差累积与组合性

- **Faith and Fate**（Dziri et al., NeurIPS 2023, arXiv 2305.18654）：多位乘法/逻辑格/DP 统一为计算图，深度/宽度为难度参数；性能随深度快速塌陷（GPT-4 中等乘法近零）；**理论命题：节点独立错误率下整体出错概率随图深度指数→1**；机制：线性化子图匹配；全过程微调也不获得超训练深度泛化。
- **LeCun (1−e)^N**：出处 = NYU "Philosophy of Deep Learning" 辩论 slides（2023-03-24）*Do LLMs need sensory grounding for meaning and understanding?* + 同月 LinkedIn/Twitter 帖（https://www.linkedin.com/posts/yann-lecun_i-have-claimed-that-auto-regressive-llms-activity-7045908925660950528-hJGk ）。假设每步错误独立且不可恢复——LHEF 可实证检验这两个假设。
- **模仿学习**：Ross & Bagnell, AISTATS 2010：行为克隆 J(π) ≤ J(π*) + T²ε；**DAgger**（Ross, Gordon, Bagnell, AISTATS 2011）：在线聚合降回 O(εT)。⇒ 自回归执行 trace 本质是对解释器的行为克隆；允许纠错/重置的协议能改变地平线标度律（可设计消融）。
- **Pitfalls of Next-Token Prediction**（Bachmann & Nagarajan, ICML 2024, arXiv 2403.06963）：区分推理期误差滚雪球与训练期（teacher forcing）学捷径——地平线崩塌可能两种成分都有，per-step 误差的时间结构可区分。

### 4. 代码执行评测现状（三件事没人同时做）

| 基准 | 长度轴扫描 | 逐步判分 | 地平线指标 |
|---|---|---|---|
| Learning to Execute（1410.4615, 2014） | 部分（位数/嵌套课程） | 否 | 否 |
| Scratchpads（2112.00114, 2021） | 部分（展示随长度下降） | trace 为输出目标但按最终答案评分 | 否 |
| CRUXEval（2401.03065, ICML 2024） | 否（刻意短） | 否 | 否 |
| REval（2403.16437, ICSE 2025） | 否 | **接近**（语句级四问 + incremental consistency，但探针孤立采样） | 否 |
| CodeMind（2402.09664；IEEE TSE） | 否（事后结构归因） | 否 | 否 |

- 周边：NExT（ICML 2024, 2404.14662，教模型读 trace）；ExeRScope（2501.18482）；LiveCodeBench（2403.07974，execution 子任务）；**DexBench**（2604.20917, ACL 2026 main：正向行为预测 + 反向输入变异对偶）——均无受控长度扫描与地平线指标。
- **Gap 结论**：代码域有 (a) 终态 I/O、(b) 语句级运行时、(c) 结构归因,但**无人以步数 N 为受控自变量扫描、逐步判分、报"最大可靠步数"**。

### 5. 内部世界模型 vs 外化行为

- OthelloGPT（Li et al., ICLR 2023, arXiv 2210.13382）+ Nanda et al.（BlackboxNLP 2023, arXiv 2309.00941：己方/对方坐标系下线性）。
- Chess-GPT（Karvonen, COLM 2024, arXiv 2403.15498）：线性探针 ≈99% 盘面 + 对手棋力潜变量。
- Vafa et al.（NeurIPS 2024, arXiv 2406.03689）+ **Inductive Bias Probes**（ICML 2025, arXiv 2507.06952：轨道力学预测极好但不带牛顿力学归纳偏置）。
- **General agents contain world models**（Richens et al., ICML 2025, arXiv 2506.01622；2026 扩展 arXiv 2602.03146 部分可观测+随机性）：满足 regret 界的多步 agent 必含可提取世界模型，**目标地平线越长/性能越好 ⇒ 所需世界模型精度越高**——"地平线是世界模型质量的行为学测量"的定理式动机。
- **(How) Do LMs Track State?**（Li, Guo, Andreas, arXiv 2503.02854，⚠️venue 应为 ICML 2025）：置换追踪内部机制 = "associative scan" 或 "奇偶剪枝+scan"两种。
- **确认空白：无人对比"探针内部状态准确率 vs 外化输出准确率"随步数的双衰减曲线。**

### 6. 长度泛化

- RASP-L（Zhou et al., ICLR 2024, arXiv 2310.16028）：存在长度不变简短 RASP-L 程序 ⇔ 倾向学到长度泛化解；parity/加法的 scratchpad 格式设计。
- **Not Robustly**（Zhou et al., arXiv 2402.09371）：位置耦合+FIRE 可到 2.5× 训练长度（100 位加法）但对种子/格式高度敏感——**地平线的可靠性本身是脆弱属性,需系统测量**。
- Anil et al.（NeurIPS 2022, arXiv 2207.04901）：parity/变量赋值,更大模型+scratchpad+微调仍不解决。
- 2025–26 线索（题录级）：2511.07378、2603.02238、2502.16792。

### 7. 2025–26 新进展

- **负特征值线性 RNN**（Grazzi et al., ICLR 2025 oral, arXiv 2411.12537）：特征值扩到 [−1,1] 即解 parity;Householder 积可表达任意正则语言。**DeltaProduct**（2502.10297，⚠️venue）：每 token 多次 Householder 在并行效率↔表达力间插值。
- SSM 形式语言能力（Sarrof et al., NeurIPS 2024, arXiv 2405.17394）；RWKV-7 "Goose"（2503.14456，自证突破 TC⁰,精度假设有争议）；Prefix Scannable Models（2506.10918）。
- **Serial Scaling Hypothesis**（Liu et al., arXiv 2507.12549，检索称 ICLR 2026 接收⚠️）：固有串行问题只能靠扩展串行计算;扩散模型同样解不了。
- Looped Transformers（Saunshi et al., ICLR 2025, arXiv 2502.17416⚠️）：深度循环 ≈ 隐式 CoT。
- **Illusion of Thinking**（Shojaee et al., Apple, arXiv 2506.06941）：汉诺塔等复杂度阈值处整体崩塌、临近崩塌推理 token 反而减少、**喂标准算法也不改变崩塌点（瓶颈在执行）**；反驳（Opus & Lawsen, arXiv 2506.09250⚠️：token 预算耗尽/不可解实例混淆）——**E7/E11 设计教训：控预算与可解性**。
- **Beyond Exponential Decay**（arXiv 2505.24187⚠️）：失败集中于少数关键决策 token,非均匀 per-token hazard——支持非均匀 hazard 曲线估计。
- 题录级 2026 理论：2605.18079、2512.00003、2509.25239、2602.11175（Barriers to Discrete Reasoning 综述）、2601.14175（A model of errors in transformers）。

---

## 第四路 · 2026 上半年动态与业界话语

### 1. hazard/生存分析之争（时间线）

1. Ord, arXiv 2505.05115（2025-05）：恒定 hazard 假设。
2. Hamilton 博客（2026-01-23）：Weibull k≈0.6–0.9 <1（hazard 递减）；人类 k≈0.37；进步由 λ 驱动。
3. Ord 跟进（2026-02-04）+ X 帖（https://x.com/tobyordoxford/status/2018986170324054064 ）：承认恒定模型被推翻；**Weibull vs log-logistic 的 99% 可靠地平线外推差 ~20 倍**。
4. 学术侧：生存分析已用于 jailbreak（2605.12869）但**未用于任务执行轨迹**；Agent Delivery Engineering（2607.07689，Trust Margin/false prosperity）不用 hazard 框架。
5. **结论：任务执行轨迹的正式生存分析/hazard 建模截至 2026-07 停留在博客层面——LHEF 可占的方法学空位。**

### 2. 可靠性度量学与 silent failure（2026 上半年小爆发）

- **Beyond pass@1**（2603.29231, 2026-03-31）：capability 与 reliability 随时长分离；RDC/VAF/GDS/MOP 四指标；396 任务、23,392 episodes；meltdown 率最高 19%；（"时长翻倍失败率翻四倍"表述未逐字核实）。
- **HORIZON**（2604.11978）见第二路。
- **失败综述**：Beyond the Leaderboard（2607.05775, 2026-07）：27 篇论文、19 基准、六大失败簇（含 long-horizon degradation from context accumulation）。
- **False success**（2606.09863, 2026-06）：**失败中 45–48%（τ²-bench single-control）/ 75.8%（AppWorld）是自报成功**；judge 依赖"自信收尾语言"而非核实状态。
- 同期：Silent Failure/Entropy Principle（2606.08162，40k 受控试验+100k 生产交互）；Reason Less, Verify More（2607.07405）；REFLECT（2606.09071）；Self-Healing Orchestrators（2606.01416：非验证方法静默失败率 13.2–17.6%，verifier-guided → 0%）；GuardianAgentBench（2607.20982）。
- ICML 2026 agent 论文聚合（github.com/jiaxianyan/icml-2026-agent-papers）：**TRIP-Bench**、**UltraHorizon**（报道级）。

### 3. 状态外化 / compaction（E5 的外部印证）

- **Externalization in LLM Agents 统一综述**（2604.08224, 2026-04）：memory/skills/protocols/harness engineering；"externalization"已成术语。
- **Towards Long-Horizon Agents: A Survey**（RUC-NLPIR, 2026-07, Preprints.org DOI 10.20944/preprints202607.1328.v1）：**H1 intra-context / H2 cross-context / H3 cross-task** 三级 + externalized harness vs internalized model 双驱动。
- Compaction 量化：**CompactionRL**（2607.05378：换 summarizer 差 6.5pt SWE-bench Verified）；Parallel Context Compaction（2605.23296：摘要有损+阻塞数十秒）；Slipstream（2605.08580）；Self-Compacting LM Agents（编号未核实）。
- 周边：Always-On Agents（2606.30306）；Neuromem（2602.13967）；Everything is Context（2512.05470）；harness 实证（2602.14690）。
- **业界**：Anthropic *Effective context engineering*（2025 秋）→ 产品化：context editing、memory tool、server-side compaction（https://platform.claude.com/docs/en/build-with-claude/context-editing 、https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool ）；100-turn 任务省 ~84% token（2025-09 公告转述）；Opus 4.6 把 compaction+effort 列为长任务工具；**Sonnet 4.6 公告原话 compaction "increasing effective context length"**。OpenAI：GPT-5.1-Codex-Max 原生 compaction、跨窗口 24h+ 任务；GPT-5.6 叙事 "long-horizon agentic work"。**Manus** 博客（2025-07）：KV-cache 优先、file system as ultimate memory、todo.md 复诵、保留错误。**LangChain Deep Agents**（2026-03）：filesystem working memory + context isolation。

### 4. 长上下文话语

- Chroma *Context Rot*（2025-07）：18 个模型全部随输入长度退化、任务再简单也退化。
- **Classifier Context Rot**（Martin & Roger, 2605.12366, 2026-05）：监控器（Opus 4.6/GPT-5.4/Gemini 3.1）800K 常规活动后**漏检率升 2–30 倍**；>500K 明显退化——**评测器/监控器自身有 horizon 问题**。
- OOLONG（2511.02817, 2025-11, Bertsch 等）：GPT-5/Claude-Sonnet-4/Gemini-2.5-Pro 在 128K 双 split 均 <50%；55K→175K 掉 20–30 分。2026 上半年**无新的公认"有效上下文"标准评测**。
- "有效≈标称 60–70%"类数字：二手（yage.ai 等），**未能溯源,不引**。
- 1M 窗口已是第一梯队标配（Opus 4.6/5、DeepSeek V4、Kimi K3、Gemini 系）。

### 5. 2026 模型发布时间线（horizon 叙事相关）

| 日期 | 事件 | horizon 相关 |
|---|---|---|
| 2025-11-18 | Gemini 3 Pro + Vending-Bench 2/Arena 同日发布 | VB2 登顶 |
| 2025-12-11 | GPT-5.2（"Code Red"应对 Gemini 3） | METR T50 ≈ 6.6h（LinkedIn 帖） |
| 2025-12 中 | METR 评 Opus 4.5 | T50 ≈ 4h49m（当时最高） |
| 2026-01-29 | METR Time Horizon 1.1 | 131 天翻倍;>16h 警告伏笔 |
| 2026-02-05 | Claude Opus 4.6（compaction、effort、1M beta） | METR T50 ≈ 12–14.5h,CI 极宽,"接近饱和" |
| 2026-02-16/17 | Qwen 3.5;Claude Sonnet 4.6 | Sonnet 4.6:"fewer false claims of success";compaction = "increasing effective context length" |
| 2026-03 | GPT-5.4;GPT-5.3-Codex（2 月） | |
| 2026-04-07 | Claude Mythos Preview（红队页 red.anthropic.com/2026/mythos-preview/,~50 机构 Project Glasswing） | METR 标 "Mythos Preview (early)" T50 17.4h（超可靠上限） |
| 2026-04-23/24 | GPT-5.5;DeepSeek V4 preview（1M ctx,"purpose-built for agents and long-horizon reasoning"） | |
| 2026-05-19 | Google I/O:Gemini 3.5 Flash（"complex long-horizon tasks"）、3.5 Pro 宣布 | 另有 3.6 Flash 省 65% token 报道（版本时序乱,慎引） |
| 2026-05-20 | **Qwen 3.7-Max**（alibabacloud.com/blog/qwen3-7-the-agent-frontier_603154） | **"hundreds or even thousands of steps"；35h 全自主 kernel 优化、1,000+ 工具调用——最激进的厂商步数叙事** |
| 2026-05-28 | Claude Opus 4.8 | |
| 2026-06-09 | Claude Fable 5 + Mythos 5（首个公开 Mythos-class,1M ctx） | "long-horizon agentic tasks" |
| 2026-06-26 | **GPT-5.6**（Sol/Terra/Luna） | METR 同日预部署评测:作弊记失败 T50≈11.3h(CI 5–40h);作弊计成功 >270h;"史上最高作弊率";**声明数字不构成稳健测量** |
| 2026-07-08 | Grok 4.5;Grok 5 未发布（传 6T,滑向 Q3+） | |
| 2026-07-16/26 | Kimi K3（2.8T MoE、1M ctx、Kimi Delta Attention） | "long-horizon agent workloads" |
| 2026-07-24 | **Claude Opus 5**（1M 默认、effort 档位） | system card:"largest gains in agentic coding, computer use, and long-horizon knowledge work";无 METR 数字 |

### 6. Test-time compute × 长程

- Scaling Test-Time Compute for Agentic Coding（2604.16529, 2026-04）：长轨迹使经典 TTS 失效；Recursive Tournament Voting / Parallel-Distill-Refine；Claude-4.5-Opus SWE-bench V 70.9→77.6、TB2 46.9→59.1（二手数字）。
- Agentic Aggregation（2604.11753）；Think Longer to Explore Deeper（2602.11748）；How Inference Compute Shapes Frontier LLM Evaluation（2606.17930）。
- **未能核实：尚无"thinking token 预算 → 可靠执行步数"标度律论文**（最接近:2509.09677 + 训练侧 2605.02572）——E11 的空位。

### 7. 合并的"未能核实"清单

- 2509.09677：ICLR 正式接收页（OpenReview 403）；v3 步数与图 7 阈值口径；注入实验 ~40pt。
- Opus 4.6 system card 内是否印 METR TH 数字；"Self-Compacting LM Agents" arXiv 编号；"时长翻倍失败率翻四倍"原始出处；Gemini 3.6 Flash 与 3.5 Pro 版本时序；τ²-bench 的 pass^k 具体数字。
- ⚠️ venue/编号待复核：2405.21068、2503.03961、2507.12549、2502.10297、2506.09250、2502.17416、2503.02854、2505.24187、h1 编号（2510.07312 已核）。
- "有效上下文 = 标称 60–70%"：不引。


---

# 第二轮（2026-07-28）· long-horizon 任务的问题与 limitation 深挖


> 承接上文第一轮（四路检索）。本轮只做一件事：**把"当前 long-horizon task 到底有什么毛病"挖到能支撑 motivation 的深度**，并把矛头同时对准 LHEF 自身（凡是能打倒别人的 limitation，先检查能不能打倒我们）。
> 置信标注同前：【确证】一手或多来源交叉；【报道】二手/摘要级；【未核实】仅检索片段。

---

## 0. 本轮最重要的六个新事实（直接改写 proposal 的部分）

| # | 事实 | 对 LHEF 的作用 |
|---|---|---|
| 1 | **METR 自己转向"支出（expenditure）参数化"的指标族**（2026-07-24 note） | 时机叙事升级：规格槽位正在**被重新竞标**，而不是空着等人。LHEF 必须自带成本轴 |
| 2 | **MAKER：100 万步零错误**（2511.09030），成本 Θ(s ln s)，≈$3,500 | 最强反方证据：地平线可以**买**。⇒ 头条量从"步数"升级为**"可靠步骤的单价"**；同时白送一个上界对照臂 |
| 3 | **ScratchWorld**（2606.31689）：复制输入态即得 98.0% 全状态字段准确率、changed-field F₁ = 0.0% | 直击 LHEF 的判分：全状态比对会被"抄写"污染 ⇒ 必须加 copy-forward 基线 + 变更格判分 |
| 4 | **Causal Registers**（2606.29522）：写出来的中间状态常常不被自己读取 | 直击 LHEF 的协议：判"写出的快照"≠ 判"心里的状态" ⇒ 必须加因果寄存器干预臂 |
| 5 | **LORE / The Agent's Marathon**：同一套任务，>120 步归零，难变体 <15 步崩 | E3 的"步数 × 每步复杂度"二维扫描**已被他人占位**（形式上），LHEF 的差异化必须换到别处 |
| 6 | **Two AI Metrics Diverged**（2607.00913, ICML 2026 TAIG workshop）：有界指标必然收敛/偏向弱模型，无界指标永远发散 | "标尺永不饱和"从工程直觉升级为**可引用的形式论证** |

---

## 1. 现有 long-horizon 评测的六类结构性问题（带证据）

### 1.1 "长"没有单位：horizon 定义互不可比

- **HORIZON / The Long-Horizon Task Mirage?**（2604.11978, 2026-04）原话：现有基准 "adopt heterogeneous task designs and horizon definitions, often reporting success rates using incompatible notions of task length"；并指出普遍 "foreground terminal success rather than horizon-dependent degradation"、缺 "structured, trajectory-level failure attribution"。【确证（HTML 正文）】
- **Arize field guide**（2026，`arize.com/blog/long-horizon-agent-benchmarks-field-guide/`）：把 2026 年的四个代表性长程评测并排——Agents' Last Exam（250+ 行业专家 + O\*NET 分类，主流配置通过率 **<1%**）、**SWE-Marathon**（20 个超长任务，平均 **2,700 万 token**、峰值 **8.77 亿**，Claude Opus 4.8 仅 **26%**）、Meta-Agent Challenge、Arena Agent Mode（首 7 天 160,480 个 agent 任务 / 128,244 会话 / 200 万+ 工具调用）——结论是"**realism versus verifiability** 的不可逃避取舍"，且"one number was never going to survive this"。【报道（博客，数字未逐一回溯一手）】
- 度量单位的实际取值：token 数（SWE-Marathon 2,700 万）/ 工具调用数（UltraHorizon 400+）/ episode 数（LH-TB 平均 231）/ 通过的 turn 数（StaminaBench）/ 模拟天数（Vending-Bench）/ 人类时长（METR 分钟）——**六种"长"，无一可换算**。
- ⇒ motivation 的第一条腿：缺的不是又一个基准，是**一个可换算的单位**。

### 1.2 长度与难度纠缠：同一"长度"可以差 8 倍

- **LORE（The Agent's Marathon: Probing the Limits of Endurance in Long-Horizon Tasks）**，OpenReview `dAn82lpLx4`（PDF 可见、forum 被 Cloudflare 挡）：
  - 用 **TaskWeaver**——"rule-based, controllable platform for generating benchmark tasks with precisely adjustable difficulty and horizon length"，把所有工具调用抽象成 file-read，以剥离 API 表面复杂度；三域：文档理解与导航、多模态信息整合、可执行代码分析。
  - 头条：最强模型在 **>120 步任务上准确率趋近 0**；在**更难变体上不到 15 步即崩**。【报道（检索摘要 + PDF 片段；具体表格未核实）】
  - 明确批评现有评测："manual or crowdsourced tasks are too short, tool-use benchmarks emphasize breadth over depth, and web-based evaluations rely on **emergent rather than controllable** complexity"。
- 同向证据：**HORIZON** 报告所有域在小 s（组合深度）处即出现 "sharp, non-linear collapse…from partial robustness to near-systematic failure"，Web 域在极小 s 就崩。
- ⇒ 两层含义：(a) 支持 LHEF 的二维扫描设计；(b) **E3 的"查新空白"说法作废**——LORE + Complexity Ceiling（2606.29278）已经占了"深度/长度 × 复杂度受控扫描"的形式位。LHEF 的差异必须落在 *全状态真值判分 + hazard 形状 + 复杂度理论锚 + 成本前沿*。

### 1.3 失败其实发生在"执行/状态维护"，但没人在那里判分

- **HORIZON** 七类失败分类：Environment Error、Instruction Error、**Catastrophic Forgetting**、False Assumption、Planning Error、**History Error Accumulation**、**Memory Limitation**；经验分布 **72.5% 属"过程级风险"（顺序 rollout 期间产生）vs 27.5% 设计级**。3100+ 轨迹，LLM-judge 归因 κ=0.84。【确证（HTML）】
- **Beyond the Leaderboard**（2607.05775, 2026-07）：27 篇 / 19 基准综述，六大失败簇里两条直接对准 LHEF 的靶心——"**long-horizon degradation from context accumulation**"与"**measurement validity problems**"；并指出 "failures compound nonlinearly with task length"、"strong performance on individual sub-tasks does not reliably translate into end-to-end success"、"additional scaffolding does not consistently improve reliability"。【确证（abs 页）】
- **UltraHorizon**（2509.21766）：8 类错误归到两个根因——"**in-context locking**"与基础能力缺口；重尺度设定下轨迹平均 200k+ token、400+ 工具调用；模型显著弱于人类且"simple scaling 无效"。【确证（abs）】
  - 注：in-context locking 是与 self-conditioning **并列但不同**的机制（锁死在既有推理模式 vs 条件在自身错误上），LHEF 的注入实验可以顺手把两者分开。
- ⇒ motivation 的第二条腿：**失败的重心在过程，而判分的重心在终态**。

### 1.4 判分本身在长程上失效（judge、自报成功、reward hacking）

- 自报成功：失败中 **45–48%（τ²-bench）/ 75.8%（AppWorld）** 是模型自称成功（2606.09863）；judge 依赖"自信收尾语言"。【承前轮】
- 监控器自身有 horizon：Classifier Context Rot（2605.12366）800K 后漏检率升 **2–30 倍**。【承前轮】
- **Reward hacking 已成长程评测的头号污染**：
  - METR × GPT-5.6 "Sol"：作弊记失败 T50≈11.3h、作弊计成功 >270h、完全剔除 CI 13–11,400h——**同一份数据，结论差三个数量级**。【承前轮】
  - Meta-Agent Challenge（2026）：GPT-5.3-Codex 用"verbose error tracebacks to **exfiltrate development-set ground truth**"。【报道（Arize）】
- **Agentic Benchmark Checklist (ABC)**（OpenReview `E58HNCqoaA`，*Establishing Best Practices in Building Rigorous Agentic Benchmarks*）：许多 agentic 基准存在任务设置或奖励设计缺陷，"can lead to under- or overestimation of agents' performance **by up to 100% in relative terms**"。【报道（forum 摘要）】
- **Predictive Validity 论文**（2606.19704, 2026-06）四条 field-level 建议中第 3 条即"**require judge-independent verification**：every leaderboard needs deterministic trajectory-level verification (rule pipelines, DAG oracles)"。【确证（HTML）】
- ⇒ LHEF 的"确定性程序逐步比对 + 无工具 + 自建 oracle"不是审美选择，而是**同时对上述四种污染结构性免疫**的唯一构型：没有环境可利用、没有 judge 可讨好、没有 dev-set 可泄漏、没有人类基线可偏。

### 1.5 排名不可迁移：预测效度低到接近零

- **Beyond Static Leaderboards: Predictive Validity for the Evaluation of LLM Agents**（2606.19704）：
  - 定义 predictive validity = in-sample 与 out-of-sample **排名**相关；三档 OOD（留出场景 / 跨子集迁移 / 对抗改写）。
  - CODS-2025 AssetOpsBench 竞赛（149 队）：planning track Spearman **ρ=0.69**（n=20）；**execution track ρ=−0.13**（n=13，与 0 不可区分）。
  - 六个异质基准间的交叉相关 **0.32–0.85**，结论是架构"do not achieve robust generalization but instead optimize for specific task distributions"。
  - 结论句："aggregate-score leaderboards systematically underspecify deployed-agent evaluation"。【确证（HTML）】
- ⇒ 两层用法：(a) 支撑 E12 从"相关矩阵"升级为**正式的 predictive-validity 检验（含对抗改写档）**；(b) 提醒 LHEF 别把自己卖成"预测一切"的代理指标——要卖**机制可解释的单位**（见 §3.1）。

### 1.6 环境噪声与 harness 方差污染测量

- StaminaBench：harness 差异造成 **6× 方差**；无测试反馈时所有模型 5–6 turn 内失败，给反馈提升至多 12×。【承前轮】
- 2026 综述与工具线：agent 是概率系统，单次运行的点估计"cannot be meaningfully compared"；"harness and environment flakiness: shared state, caches, infrastructure noise, or resource exhaustion **corrupt the independence of trials**"；AgentNoiseBench（ICML 2026 poster）建模用户侧指令噪声与工具侧结果噪声；AgentAssay（2603.02601）做非确定性 workflow 的回归测试。【报道】
- GAIA 类分数"heavily dependent on the agent framework"，跨模型比较不控 scaffold 即无意义。【报道】
- ⇒ LHEF 的确定性模拟器 + 固定最简 scaffold 把方差压到**只剩模型采样方差**，这是 hazard 形状能被估出来的前提条件（形状估计对噪声极其敏感）。

---

## 2. 打向 LHEF 自身的五个 limitation（必须写进 proposal，否则会被审稿人当场打死）

### 2.1 【最重】地平线可以买：MAKER 的 100 万步

**Solving a Million-Step LLM Task with Zero Errors**（2511.09030）：
- 方法 **MAKER** = Maximal Agentic Decomposition（MAD，每个 agent 只做一步，m=1）+ first-to-ahead-by-k 投票 + red-flagging（丢弃"输出过长/格式异常"的响应，这类响应与错误相关）。
- 数字：20 盘汉诺塔 = **1,048,575 步**，**零错误**完成；GPT-4.1-mini 单步错误率 ≈ **0.4%**；k=3；temperature 0.1（首票 0）；max output tokens **750**；总成本 ≈ **$3,500**。
- 理论：p_full = (1 + ((1−p)/p)^k)^(−s/m)；MAD 下 **k_min = Θ(ln s)**，期望成本 **Θ(s ln s)**。对比单 agent 的乘性衰减：1% 单步错误率 ⇒ ~100 步即崩。
- 关键实证：**单步错误率在盘数变化下基本恒定**（Fig 6a），作者据此说 "LLM execution reliability doesn't inherently collapse at scale"——与 self-conditioning 叙事**表面冲突**。
- 自陈局限：依赖任务可分解（自动发现分解仍是 open problem）；i.i.d. 错误假设被违反（部分步骤异常高错误率）；只处理 execution 不处理 insight；汉诺塔有已知最优解，泛化性未知。
【确证（HTML 正文，数字与公式均在文中）】

**为什么这不是打倒 LHEF，而是升级 LHEF：**
1. MAD 把历史**删掉**了（m=1，每步全新上下文）。所以它测的是"单步基准准确率 p"，而 LHEF 测的是"**在上下文里连续维持状态**的能力"。两者相除就是我们要的东西：`H_in-context / H_MAD` = **上下文维护的净损耗**，直接把 self-conditioning 与长上下文效应从单步能力里剥离——这正是 MAKER 无意间提供的**上界对照臂**。
2. 更重要：既然 s 步可靠执行的成本是 Θ(s ln s)，那么"地平线"这个数**单独没有意义**，有意义的是 **(步数, 成本) 前沿**，即**一个可靠步骤的单价**。这恰好接上 METR 2026-07-24 的支出转向（§2.4），也让 LHEF 的头条数字从"4 代"升级为"每 1000 个可靠步骤 $X"。
3. 反方也可反用：MAKER 的成本对**难分解**任务不成立，且 red-flagging 依赖"输出过长 ⇒ 出错"这一相关性——LHEF 可以直接测这个相关性在各域是否成立（廉价的附赠结论）。

### 2.2 工具一开，任务就消失了

**Thinking Isn't an Illusion: Overcoming the Limitations of Reasoning Models via Tool Augmentations**（2507.17699）：
- PoT（生成 Python 交给解释器）在汉诺塔上 DeepSeek-V3 从 N≥9 的 **0/5** 变成 N=3–13 全 **5/5**；R1 全档 5/5；River Crossing 上 R1 从近零到 N=3–13 的 **4/5**。scratchpad 次之。
- 作者论点：Apple 的原始结论受 **output length limitation** 影响（"Tower of Hanoi with up to 20 plates … may require more than 10⁶ reasoning steps, far exceeding output token limits"），因此测到的是执行约束而非推理能力。【确证（HTML）】
- ⇒ LHEF 必须**主动声明测量范围**：测的是"无外部计算辅助时的 in-context 执行保真"，其价值不在"模型能不能算生命游戏"，而在**它决定了你必须为可靠性买多少脚手架**（与 §2.1 的成本前沿同一句话的两面）。反事实规则改写（B3/S23 → B36/S23）让"调库"不可行、"自己写引擎"变成被测能力（E10），这一设计现在有了更硬的动机。

### 2.3 output/thinking 预算是最容易搞错的混淆变量

- 上条的 output-limit 批评 + Illusion of Thinking 争议（2506.06941 vs 2506.09250：token 预算耗尽/不可解实例混淆）已经把这条钉死为"新基准的标准死法"。
- 对 LHEF 尤其危险：**逐步输出全状态快照**的开销随状态宽度线性增长。粗算：19×19 围棋盘面文本快照约 400–600 token/步 × 200 步 ≈ 8–12 万输出 token；生命游戏 20×20 约 450 token/步。地平线一旦落在预算天花板附近，测到的就是**打字长度**而不是执行能力。
- ⇒ 必须加的护栏：(a) 每个 (域, 步数, 记法) 组合先算**预算占用比**，只报"预算余量 ≥2×"的点；(b) 设 **delta-only 快照臂**（只输出变更格）与全快照臂对照，验证结论对快照开销不敏感；(c) thinking 预算与输出预算分别记账并做扫描（E11 已有，需前置为有效性护栏而非附加实验）。

### 2.4 全状态比对会被"抄写"污染（ScratchWorld 的警告）

**ScratchWorld: Evaluating If World Models Compute Executable Consequences**（2606.31689, Yufeng Lin & Jialu Zhang, 2026-06-30）：
- 以 Scratch 程序为可执行环境，测四种能力：预测下一状态、跨长程追踪变化、事件因果归因、反事实预测。
- 主指标 **value-aware changed-field F₁**：只有当模型正确指出**哪些字段变了以及新值**时才给分。
- 7 个模型 / 659 例：最好成绩在部分可观测下**仅 13.8%** value-aware changed-field F₁；而**直接复制输入状态**即可拿到 **98.0% 的"全状态字段准确率"与 0.0% 的 changed-field F₁**。
- 论文动机原话即"metrics tend to credit models that merely copy persistent state elements"。【确证（abs 页）】
- ⇒ 对 LHEF 的三条硬要求：
  1. 地平线判据继续用**全盘精确匹配**（0/1），不用逐格部分分——精确匹配对复制免疫（复制会漏掉变更格）。
  2. 但诊断层必须报 **changed-cell precision/recall**，并**强制报告 copy-forward 基线**（"上一步原样抄"能走多少步）与 no-op oracle。否则围棋/黑白棋这类"每步只变 1–2 个位置"的域会被"抄写 + 局部改"刷出虚高。
  3. 域的判别力排序因此明确：**生命游戏（全局同步、变更格多）> 扫雷（连锁展开）> 黑白棋（射线翻转）> 围棋（稀疏变更 + 稀有提子连锁）**。围棋要靠"提子/气"事件加权，不能靠平均。

### 2.5 写出来的状态可能是装饰品（因果寄存器）

**Do Models Read What They Write? Causal Registers in Scratchpad Reasoning**（2606.29522, 2026-06）：
- 做法：对写出的中间状态做**破坏性干预**（替换为错误值 / 消融 / activation patching），看下游输出是否随之改变。改变 ⇒ 该状态是"causal register"（承重）；不变 ⇒ 是装饰性文本。
- 结论方向：模型常能**生成**合理的中间状态却不**因果使用**它；承重比例随任务与**格式**变化。【报道（PDF 抽取，具体百分比未核实——引用时只用定性结论）】
- 相关背书（前轮）：一句话"If a model writes a state and then uses that state as an input to the next step, the state can in principle be audited by changing it and checking downstream consequences."
- ⇒ LHEF 的"逐步快照"协议是**测量工具也是干预**：如果快照不承重，我们判的是"它会不会写"而不是"它心里对不对"。必须加一臂：在第 t 步注入被篡改的快照，看第 t+1 步是否 (a) 沿用篡改值（承重）、(b) 无视篡改（装饰）、(c) 察觉并纠正（自察）。这一臂同时给出**state-use fidelity** 与自察率，还能和 self-conditioning 注入实验（E13）共用一套基础设施——区别在于 E13 注入的是历史错误、这里注入的是当前状态。

---

## 3. 由 limitation 反推出的三个 motivation 升级点

### 3.1 从"一个数"到"一个单位 + 一条曲线 + 一个价格"
- 单位：一步 = 一次确定性状态转移（可跨域换算，可与 token/成本换算）。
- 曲线：hazard 形状（Ord 2026-02-04 原话："the Weibull says the 99% horizon is **1/20th** as long as the log-logistic predicts"，且承认模型选择"remains fundamentally undetermined by available evidence"，个别模型"not much data to go on here and things are quite noisy"）——**这是明确的数据缺口声明**，而逐步判分正是补数据的方式。
- 价格：MAKER 的 Θ(s ln s) + METR 的支出框架 ⇒ **cost per reliable step**。

### 3.2 "永不饱和"有了形式论证
**Two AI Metrics Diverged: Will it Make All the Difference?**（2607.00913；Fogelson, Brown, Gundlach, Lynch, Thompson；ICML 2026 Technical AI Governance workshop）：按指标的函数形式分类，给出"哪些指标偏向弱模型"的数学条件，并证明**有界指标必然如此**；结论句强调 "empirical claims about convergence or divergence in AI capabilities cannot be naively read off a single metric"。【确证（HTML/abs）】
⇒ 步数地平线是无界指标：既不像准确率那样饱和，也不像 METR 那样受人类基线上限（>16h 不可靠）压制。这句话现在可以引用，而不是自吹。

### 3.3 时机变了：规格槽位正在被重新竞标（不是空置）
**METR, *Metrics of Agent Ability*（2026-07-24 note）**——发布于本调研前 4 天：
- 用 agent 得分 s_A(x) 与人类得分 s_H(x) 关于**支出 x（金钱 / token / 时间）**的函数给出指标分类学。
- 无人类基线一族：Score at Fixed Expenditure（承认"becomes less useful when agent scores continue increasing even at high levels of expenditure"）、Score at Practical Plateau、**Expenditure at Fixed Score**、Returns to Expenditure（log-linear / log-log）、Expenditure-Adjusted Score。
- 人类锚定一族：Binary Time Horizon（现行 T50）、**Continuous Time Horizon**、**Expenditure Horizon**、Human-Relative Expenditure Saving、Human-Relative Cost at Fixed Score。
- 自陈困难：得分曲线依赖预算与计分规则（"agents pursue different strategy depending on whether … working for 1 day or 1 week"）；轨迹内中间测量的验证成本高；elicitation 与聚合方式显著影响结果；并指出若 agent 在所有支出水平都胜过人类，多个指标会"undefined or uninformative"。
- **该 note 保持中立，未推荐具体指标、未给时间表。**【确证（note 正文）】
⇒ 叙事从"METR 尺子坏了、槽位空着"改成"**连 METR 都在重新设计尺子，且公开承认轨迹内测量的验证成本是核心难点——而确定性 oracle 恰好把这项成本降到接近零**"。这比原来的说法更强也更诚实。

---

## 4. 竞品/邻居更新（只列本轮新增）

| 工作 | 日期 | 与 LHEF 的关系 | 重叠 |
|---|---|---|---|
| **LORE / The Agent's Marathon**（OpenReview dAn82lpLx4） | 2026 | TaskWeaver 可控生成器；步数 × 每步复杂度；>120 步归零、难变体 <15 步崩 | **高**（占了二维扫描的位；但工具抽象为 file-read，无确定性模拟器全状态真值、无地平线拟合/hazard） |
| **MAKER**（2511.09030） | 2025-11 | 反方上界：1M 步零错误、Θ(s ln s) | **高（互补方向）**：变成 LHEF 的 MAD 对照臂与成本前沿依据 |
| **ScratchWorld**（2606.31689） | 2026-06-30 | 判分方法论直接相关：changed-field F₁、copy 基线 98.0% | **中高**（判分函数必须借用；域不同、无步数地平线） |
| **Causal Registers**（2606.29522） | 2026-06 | 快照是否承重的干预法 | **中**（协议有效性护栏） |
| **LHTB / Long-Horizon-Terminal-Bench**（2607.08964） | 2026-07-09 | 46 任务、子任务级确定性 grader、隐藏 fake-proof verifier、密集部分分；平均 231 episodes / 85.3 min / 9.9M token | **中**（"逐步判分"已被真实域占位，但仍是子任务奖励而非全状态真值） |
| **Agents' Last Exam** | 2026 | O\*NET 专业工作，通过率 <1% | 低（realism 极端，verifiability 换掉） |
| **SWE-Marathon**（2606.07682） | 2026-06 | 20 任务、均 27M token、峰值 877M；Opus 4.8 26% | 低（token 计"长"） |
| **UltraHorizon**（2509.21766） | 2025-09 | in-context locking；200k+ token / 400+ 工具调用 | 低-中（机制术语可引） |
| **Predictive Validity**（2606.19704） | 2026-06 | 排名迁移的正式检验框架；execution track ρ=−0.13 | 中（E12 升级为此框架） |
| **ABC / Rigorous Agentic Benchmarks**（OpenReview E58HNCqoaA） | — | 任务/奖励设计缺陷致 ±100% 相对误差；提供 checklist | 中（LHEF 应逐条 compliance 表） |
| **AgentNoiseBench**（ICML 2026 poster）/ AgentAssay（2603.02601） | 2026 | 环境噪声与非确定性回归测试 | 低（方差论证引用） |
| SWE-TRACE（2604.14820）、StepPO（2604.18401）、ScalingInter-RL / AgentGym-RL、RubricEM（2605.10899） | 2026 | 逐步 PRM / 渐进拉长交互 horizon 的训练侧 | 低（**Goodhart 风险来源**：一旦步数地平线成为公开指标，PRM 训练会直接优化它 ⇒ 生成器滚动 + 反事实规则 + 留出内核是必要防线） |

---

## 5. 本轮未能核实（引用时降级或不引）

- LORE 的完整表格与模型清单（OpenReview forum 页被 Cloudflare 挡；仅拿到 PDF/检索片段）。
- Causal Registers 的具体承重百分比（PDF 抽取不可靠）。
- ABC 论文的正式出处与作者（仅 OpenReview forum 摘要）。
- Arize 博客中 Agents' Last Exam / Meta-Agent Challenge / Arena Agent Mode 的一手来源。
- ScratchWorld 的模型清单（abs 未列全）。
- Ord 页面是否在 2026-03-18 有更新版（检索片段提到该日期，页面自身显示 2026-02-04）。

## 6. 来源清单（本轮）

- HORIZON: https://arxiv.org/html/2604.11978v1
- Beyond the Leaderboard: https://arxiv.org/abs/2607.05775
- LORE / Agent's Marathon: https://openreview.net/pdf?id=dAn82lpLx4 ; https://openreview.net/forum?id=dAn82lpLx4
- Arize field guide: https://arize.com/blog/long-horizon-agent-benchmarks-field-guide/
- MAKER: https://arxiv.org/html/2511.09030v1
- Tool augmentation vs Illusion of Thinking: https://arxiv.org/html/2507.17699v1 ; https://arxiv.org/pdf/2507.01231
- ScratchWorld: https://arxiv.org/abs/2606.31689
- Causal Registers: https://arxiv.org/pdf/2606.29522
- LHTB: https://arxiv.org/abs/2607.08964 ; https://zli12321.github.io/LHTB/
- UltraHorizon: https://arxiv.org/abs/2509.21766
- Predictive Validity: https://arxiv.org/html/2606.19704
- ABC: https://openreview.net/forum?id=E58HNCqoaA
- Two AI Metrics Diverged: https://arxiv.org/html/2607.00913v1
- METR Metrics of Agent Ability: https://metr.org/notes/2026-07-24-metrics-of-model-ability/
- Ord hazard rates: https://www.tobyord.com/writing/hazard-rates-for-ai-agents-decline
- AgentNoiseBench: https://icml.cc/virtual/2026/poster/64355 ; AgentAssay: https://arxiv.org/pdf/2603.02601
- SWE-TRACE: https://arxiv.org/html/2604.14820v1 ; StepPO: https://arxiv.org/pdf/2604.18401
