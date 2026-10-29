# LHEF 任务与工程规范（task spec）

**2026-07-28 · 与 [`lhef-proposal.md`](lhef-proposal.md) 配套；proposal 讲"为什么"，本文件讲"怎么落地且不出错"**

---

## 0. 一条总原则

> **任务 = 确定性转移系统 + 三档判分通道。协议（可见历史、投票、寄存器宽度、思考预算）不属于任务，属于 eval。**

守住这条分离，proposal §5 的协议格（relay / 全历史 / 投票 / MAD）全部只改 `eval/runner`，一道题都不用重造。违反它（把"无历史"写进生成器）会导致每加一个臂就要重跑整个题库。

---

## 1. 目录规范

```
doc/                    文档（proposal / 调研笔记 / 本规范 / 发布说明）
task_generator/         任务生成器
  core/                 公共层：接口、状态、轨迹、通道、预算、闸门
  life/ ledger/ fs/ codetrace/ mines/ othello/ weiqi/ s5/
                        每域一个包，内含 generator.py oracle.py render.py rules/*.json
benchmark/              题库（生成产物），按类别分子目录
  life/ ledger/ filesys/ codetrace/ mines/ othello/ weiqi/ s5perm/
    instances.jsonl     每行一个 TaskInstance 元数据（入库）
    traces/             oracle 全状态轨迹（**不入库**，可由 seed 重放）
    MANIFEST.json       generator 版本 + seed 清单 + 闸门报告摘要
eval/
  runner/               协议格 (m,k,r,b)、臂定义、模型调用、成本记账
  grading/              exact / signature / probe / copy_baseline / affordance
  analysis/             地平线拟合、hazard、bootstrap、去相关系数、报表
corpora/                外部语料（目前只有围棋 SGF），含 LICENSES.md
heldout/                私有留出内核与规则族（.gitignore，不公开）
scripts/                CLI 入口：generate / gate / run / grade / analyze / release
tests/                  九道闸门的单测 + oracle 交叉验证
results/                运行产物（.gitignore）
releases/<date>/        冻结的 seed 清单与发布 bundle
```

命名约定：域的**包名**（`task_generator/fs/`）与**题库目录名**（`benchmark/filesys/`）允许不同，但 `domain` 字段唯一权威，写在 `core/registry.py` 里。

---

## 2. 核心抽象

见 [`task_generator/core/interfaces.py`](../task_generator/core/interfaces.py)。四个协议：

- `TransitionSystem` — 确定性物理：`initial / step / render / signature / probe / invariants`
- `TaskGenerator` — `generate(seed, **knobs) -> TaskInstance`，纯函数、无网络、无时钟
- `RuleSpec` — **规则是数据不是代码**（见 §5.2）
- `TaskInstance` — 落盘元数据（见 §3）

`step()` 是唯一真值来源。任何判分通道都必须从 `step()` 产生的状态派生，不允许第二套逻辑。

---

## 3. 磁盘格式

`benchmark/<category>/instances.jsonl`，每行：

```jsonc
{
  "instance_id": "life/1.2.0/a3f9e1c47b28",   // = sha256(domain|gen_ver|seed|canonical(knobs))[:12]
  "domain": "life",
  "generator_version": "1.2.0",
  "seed": 8817,
  "rule": {"birth": [3, 6], "survive": [2, 3]},   // 反事实臂 = 只改这一行
  "knobs": {
    "steps_max": 64, "state_width": 400,
    "change_rate_target": 0.10, "chain_depth": 3,
    "notation": "grid_ascii_v1", "kernel_class": "unsolvable"
  },
  "measured": {
    "mean_changed_fields": 44.2, "min_changed_fields": 31,
    "copy_forward_survives": 0,
    "cycle_detected_at": null,
    "tok_per_step": {"snapshot": 452, "signature": 41, "probe": 9},
    "oracle_runtime_ms": 3.1
  },
  "actions": null,                              // 自治系统为 null；否则动作序列
  "trace_sha256": "…",                          // 重放校验
  "gates": {"a": true, "b": true, "c": true, "d": true, "e": true, "f": true, "g": true}
}
```

`traces/<instance_id>.npz`：`S_0 … S_steps_max` 的紧凑表示 + 每步 `changed_fields` 索引。**不入 git**——`instance_id` 含 generator 版本与 seed，任何时候都能逐位重放；`trace_sha256` 保证重放一致。

---

## 4. 版本、冻结、留出

- `generator_version` 用 semver。**patch** = 不改变任何已生成实例（重构、日志）；**minor** = 新增旋钮但旧 seed 输出不变；**major** = 输出改变（必须换 `instance_id`，旧题库保留）。
- CI 里跑 **golden-seed 回归**：固定 10 个 seed 的 `trace_sha256` 硬编码在 `tests/`，任何非预期变动即失败。
- `releases/<date>/seeds.jsonl` 冻结每次公开发布用的 seed；下一次发布**重新采样**（滚动免污染）。
- `heldout/` 放不公开的规则族与内核（例如另外几组 B/S 集合、另一种账本策略）。公开 leaderboard 用公开集，论文的泛化检验用留出集。**留出集永不进 git 主仓**。

---

## 5. 六条硬约束

### 5.1 步数是判分窗口，不是生成参数
每个 seed 只生成一条 `steps_max` 长的轨迹；一次 run **跑到底，首次偏离后不要停**（否则测不到恢复率）。从"首偏步"即可读出所有前缀的全对率——**一条 run = 一整条生存曲线**。这比"每个 s 独立出题"省一个数量级，且 hazard 的逐步条件失败率本来就要求同一条轨迹。

### 5.2 规则是数据，oracle 是解释器
`step()` 必须从 `RuleSpec` 读语义（GoL 的 B/S 集合、账本的透支与锁策略、fs 的权限语义、代码域的算子表）。硬编码规则会让反事实臂、留出内核、跨域一致性检验全部需要改代码。

### 5.3 难度只能用 oracle 可算的量定义
禁止用模型表现反标难度（循环 + 污染）。统一轴名（所有域必须映射到这套名字）：

| 轴 | 含义 | 例（GoL / 账本 / fs） |
|---|---|---|
| `steps` | 主轴，状态转移数 | 代数 / 交易数 / 命令数 |
| `state_width` | 状态字段总数 | 网格格数 / 账户×字段 / 文件与属性数 |
| `change_rate` | 每步变更字段占比 | 初始密度×规则 / 转账链长 / 递归影响面 |
| `chain_depth` | 误差链深（一步依赖前几步的结果） | 依赖代数 / 级联透支深度 / 符号链接层数 |
| `implicitness` | 后果隐含度（动作不直接给出结果） | 全盘同步 / 派生字段 / glob 展开 |
| `counterfactuality` | 规则偏离常识程度 | B36/S23 / 反向透支 / 反常权限 |
| `notation_ambiguity` | 记法歧义度 | ASCII vs 坐标列表 vs RLE |
| `kernel_class` | `solvable` / `unsolvable` | 复杂度二分实验用 |

### 5.4 `change_rate` 是一等公民
每个实例生成时**测量并写入** `mean/min_changed_fields`，按它分层。这是抄写污染（ScratchWorld：复制输入态得 98.0% 全状态字段准确率 / 0.0% 变更格 F₁）的**生成期**解法：低变更率实例直接拒收或单独分层，而不是等判分时补救。

### 5.5 预算在生成期算完
`tok_per_step` 三档全算出来。于是 proposal 的"输出/思考预算余量 ≥2×"变成实例属性，选题时就能过滤，不必事后作废数据。

### 5.6 纯函数、内容寻址
`generate()` 与 `step()` 不许有网络、时钟、全局随机源；只接受显式 `seed`。`instance_id` 由 `(domain, generator_version, seed, canonical(knobs))` 哈希得到。

---

## 6. 判分三通道

| 通道 | 内容 | 成本 | 抗抄写 | 用途 |
|---|---|---|---|---|
| **exact** | 全状态快照精确匹配（0/1） | 高（GoL 20×20 ≈450 tok/步；围棋 19×19 ≈500 tok/步） | 精确匹配天然抗抄（抄写必漏变更格） | 地平线判据；但只在预算余量够时用 |
| **signature**（主通道） | 近充分统计量：GoL 每行存活数向量、围棋每方气数+提子事件、账本各账户余额、fs 每目录条目数 | 低（≈40 tok/步） | 强（不变的行也会因邻居变化而改数） | 主力扫描；**不泄露"我们关心哪个格子"** |
| **probe** | 跑到随机步 t 停下问一个问题 | 极低（≈10 tok） | 完全 | 通道一致性校验、廉价大样本 |

**规范要求**：每个域三档都实现；每次正式扫描至少两档并报**通道一致性**（H@k 排序的 Spearman）。三档一致 ⇒ 结论对判分方式不敏感，这把 proposal 的护栏 V1/V2 从"祈祷"变成"被测出的不变性"。

禁止：校验和/哈希类签名（把算术能力混进来）；逐格部分分（会被抄写刷）；LLM judge（任何环节都不许）。

附加通道 **affordance**（廉价、可选）：问"当前所有合法动作"，与模型自己写的状态比对，直接量到"写而不读"（装饰性状态）。

---

## 7. 九道 CI 闸门（每实例，不过即丢）

| 闸门 | 检查 | 失败含义 |
|---|---|---|
| **a 确定性** | 同 seed 重放两次逐位相同，且匹配 `trace_sha256` | 生成器不纯 |
| **b oracle 正确性** | 与第二个独立实现在 ≥10⁴ 随机轨迹上比对（围棋另与成熟引擎规则对齐） | 真值错，全部结论作废 |
| **c 抄写基线** | `copy_forward_survives ≤ 1` | 题目可被"抄上一步"刷分 |
| **d 预算** | 目标步数下三档通道余量 ≥2× | 测到的是打字长度 |
| **e 无捷径** | GoL/黑白棋检测轨迹是否早期进入静物/振荡/周期；代码域检测循环是否有闭式解；扫雷检测是否退化为约束推理 | 步数免费送 |
| **f 变更率** | `mean_changed_fields` 落在目标带内且 `min_changed_fields > 0` | 存在"什么都没变"的步 |
| **g 不变量** | 全程 `invariants()` 成立（气数非负、余额守恒、fs 无悬挂引用） | oracle 或生成器有 bug |
| **h 检出率** | 头条廉价通道对结构化扰动的漏检率 ≤5%；有损域必须声明 `exact` | 判分通道看不见真实错误 |
| **i 解析往返** | 全轨迹 `parse_state(render(s)) == gradable(s)` | 文本格式与状态判分不一致 |

**e 和 c 是最容易漏也最致命的两个**：一个让步数免费，一个让抄写得分。随机 GoL 汤经常几十代后就死寂——那之后的"步数"毫无信息量。

---

## 8. 各域 generator 规范

| 域 | 状态 | 动作 | 步 | change_rate 旋钮 | signature | oracle 规模 | 反事实旋钮 | 污染 |
|---|---|---|---|---|---|---|---|---|
| **life** | 网格 | 无（自治） | 一代 | 初始密度 + B/S | 每行存活数 | ~40 行 | B/S 集合 | 无 |
| **ledger**（头条候选） | 账户×{余额,锁,预留} | 一笔交易 | 一笔 | 转账链长、级联透支深度 | 各账户余额 | ~80 行 | 透支/锁策略 | 无 |
| **fs**（工具在环） | 迷你文件系统 + env | 一条命令 | 一条 | 递归 mv/chmod/glob 影响面 | 每目录条目数 | ~120 行 | 权限语义 | 无 |
| **codetrace** | 变量环境 | 语句/迭代 | 一次迭代 | 每步写入变量数 | 变量值向量 | ~100 行 | 算子语义突变 | 中 |
| **mines** | 雷区+已揭开 | 一次点击 | 一次 | **选点击点控制 flood-fill 规模** | 每行已揭开数 | ~60 行 | 邻域定义 | 无 |
| **othello** | 盘面 | 落子 | 一手 | 选高翻转分支 | 双方子数+翻转数 | ~70 行 | 翻转方向集 | 低 |
| **go** | 盘面+气+劫 | 落子 | 一手 | 提子事件密度 | 双方气数+提子事件 | ~150 行 | 禁手/提子规则 | **高** |
| **s5** | 置换/求值环境/盒子 | 一次复合 | 一次 | 内核类别 | 置换像向量 | ~30 行 | 群的选择 | 无 |

**统一要求**：`fs` 用**纯 Python 模拟的迷你文件系统，不用 docker**——容器会引入 flakiness（StaminaBench 的 harness 方差达 6×），而我们要的正是"方差只剩模型采样方差"。

### 8.1 围棋语料流水线（唯一需要外部语料的域）

1. 统一到 SGF；筛选脚本条件：`手数 ≥ 200` ∧ `提子事件 ≥ 8` ∧ `至少一次 ≥3 子的提` ∧ 无让子 ∧ 记录完整。
2. **不要用著名职业名局**（背诵风险最大）。优先级：**KataGo 自对弈 > 公开业余归档（OGS/KGS 类）> 职业棋谱集（GoGoD 一类）**。**每个来源的许可逐条查清并写进 `corpora/LICENSES.md`，未确认许可的不入库。**
3. 必配 **均匀随机合法着法 split**（Chess-World-Model 的做法）：完全生成式、零污染、提子分布可控——**这一 split 才是可 scaling 的主力**；棋谱 split 只作"真实分布"的外部效度锚。
4. 盘面尺寸与步数正交：**9×9 自对弈提子密集、trace 短，性价比高于 19×19**，建议 9×9 主力、19×19 做状态宽度加压。
5. 规则我们自己实现（气、劫、自杀禁手、提子连锁），并按闸门 b 与第二实现交叉验证。**不信任 SGF 的结果字段。**

---

## 9. eval 侧：协议格与臂命名

`eval/runner` 实现四个旋钮，臂名统一为 `m{...}-k{...}-r{...}-b{...}`：

| 旋钮 | 取值 | 含义 |
|---|---|---|
| `m` | `inf` / `w8` / `1` | 可见历史步数：全历史 / 滑窗 / **失忆中继（relay）** |
| `k` | `1` / `3` / `5` | 每步独立采样投票数（first-to-ahead-by-k） |
| `r` | `snapshot` / `delta` / `signature` | 状态寄存器（跨步唯一信息通道）宽度 |
| `b` | token 数 | 每步思考预算 |

关键点：**`m=1` 的 relay 里状态仍由模型自己写，错误照样传播**，所以地平线仍有限、hazard 仍可估——它只是把"经由聊天历史的自我条件化"与"经由状态的错误传播"分开。

必跑的 2×2（proposal §7 Tier 1）：

|  | 状态由模型自带 | 状态每步被 oracle 纠正 |
|---|---|---|
| **有全历史** `m=inf` | **A** 真实地平线 | **D** 只有历史污染 |
| **relay** `m=1` | **B** 只有状态误差传播 | **C** 纯单步准确率 p |

`A/B` = 历史自我条件化净损耗；`A/D` = 状态误差传播净损耗；`C` 给出独立误差基线 `H_pred`；`(m=1,k=3)` 即 MAKER 的构型。

成本记账（`eval/runner/cost.py`）：每臂记 `prompt_tok / thinking_tok / output_tok / wall_ms / $`，逐步累计，供 **CPRS@k**（可靠步骤单价）与 (步数, 成本) 前沿使用。

---

## 10. 规模与先导配置

- **先导**：2 域（`life` + `ledger`）× 3 复杂度格 × 20 seeds × 3 runs × 4 模型 ≈ **1.4k 轨迹**。目标只有三个：copy 基线与模型显著分离、前沿模型间 H@50 显著分离、`A/B < 1` 明显。
- **正式扫描**：按功效分析定。粗估把 Weibull k≈0.6 与 k=1.0 分开需要每个 (模型, 复杂度格) **150–300 条轨迹**——**这个数必须先算再跑**（`eval/analysis/power.py`）。
- 一条 run 给一整条生存曲线（§5.1），所以"步数扫描"不额外花钱；花钱的是**复杂度格 × 模型 × 臂**的笛卡尔积。臂要按 Tier 逐步开，不要一次全开。

---

## 11. 发布 bundle

`releases/<date>/` 含：`seeds.jsonl`（冻结）、各域 `MANIFEST.json`、闸门报告、generator 版本锁、模型与臂清单、`results/` 摘要表、以及一份 **ABC（Agentic Benchmark Checklist）逐条 compliance 表**。留出内核不进 bundle。

---

## 12. 实现说明与已知偏差（2026-07-28 首版代码）

代码已落地：`task_generator/core`（接口/驱动/闸门/预算/注册表）+ 8 个域 + `eval/{runner,grading,analysis}` + `scripts/{generate,run,analyze}` + `tests/test_golden.py`。以下是与本规范前文的**实际偏差**，按"承认而非隐瞒"记录：

1. **trace 格式为 `.json.gz` 而非 `.npz`**。状态是 JSON 原生结构、各域形状差异大，统一 JSON 更简单可读；不入 git 的原则不变（由 `(generator_version, seed, knobs)` 逐位重放，`trace_sha256` 校验）。
2. **闸门 e 的周期检测只对自治系统生效**。动作驱动系统的状态回访不是捷径（动作序列不同，模型仍须逐步计算）；对它们 e 退化为"非 no-op"检查。这条在前文 §7 的表述过严，已按此实现。
3. **`step_alt`（闸门 b 的第二实现）与主实现同文件**。算法确实不同（如 GoL：逐格邻域循环 vs numpy 位移求和；围棋：邻接群判定 vs 全盘重扫；扫雷：迭代 DFS vs BFS 收集后写入），但"独立作者/独立文件"的更强形式尚未做到。真正独立的第二实现（尤其围棋规则）仍是 TODO。
4. **relay 必须配 `r=snapshot`**。签名不是状态的充分统计量，无法承载状态——这条约束在 `Arm.__post_init__` 里强制。前文 §9 未写明，以此为准。
5. **probe 通道当前是"同一步附加一问"，不是纯粹的截断-探针**。前者便宜但会泄露"我们关心这一步"；纯截断-探针（跑到随机 t 停下再问）留作 TODO，属于通道一致性检验的一部分。
6. **围棋只有随机合法 split**。真实棋谱 split 依赖 `corpora/` 语料与逐来源许可确认，尚未做。
7. **`benchmark/filesys/` 的包名是 `task_generator/fs/`**（目录名与包名允许不同，`domain` 字段为权威）。
8. **地平线拟合在 H 接近 `steps_max` 时向下偏**（合成检验：p=0.95 时 H_pred 13.5 / 拟合 12.1，p=0.99 时 69 / 51）——右删失所致。因此报表同时给非参数 H@50/H@90，且 **H 超过 `steps_max` 的格子必须加长轨迹重测**，不能直接引用。这正是 V4 功效分析要先跑的原因。
