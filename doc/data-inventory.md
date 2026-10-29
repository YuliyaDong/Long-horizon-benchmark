# 数据清册与有效性水位线（2026-07-30）

> `results/` 不入 git（体积与可重放性），因此这份清册是它的**索引与有效性判定**。
> 规则：**任何被后续修正推翻的测量都不删除，只归档并标注推翻原因**。

---

## 1. 两条水位线

判断一份历史数据还能不能用，只需要看它产生于哪两个提交之前：

| 水位线 | 提交 | 影响 |
|---|---|---|
| **判分加固** | `4fb35a5`（签名加固 + 闸门 h）、`74bb485`（状态精确 + 闸门 i） | 之前 `life / mines / othello / go / filesys` 的签名对**行内换位 100% 漏检**，fs 连 `chmod` 都判不到 ⇒ 这五个域的 p̂ **全部只是上界**。`ledger / codetrace / s5perm` 签名本来无损，不受影响 |
| **提示英文化** | `b1704d7` | 之前模型看到的规则/动作/签名格式是**中文**。语言是未受控变量，跨水位线的数字不可直接并池 |

另有两个局部污染，只影响特定文件（见下表）：**厂商默认思考档位**（`runs-tuzi.jsonl`）与**账本 undo 的「一笔/一腿」歧义**（`runs-dyn.jsonl`）。

## 2. 现役数据（`results/`）

| 文件 | 内容 | 有效性 |
|---|---|---|
| `runs-dyn2.jsonl` | 机制对比第二版（纯顺序 / 延迟 / 回退 / 循环），`gpt-5-mini` 与 `gpt-5.6-sol`，修正「一笔=一条指令」歧义后 | **可用**（ledger 签名无损）。⚠️ 中文提示，跨水位线不可与新数据并池 |
| `runs-tuzi-derive.jsonl` | 显式推导臂的跨厂商扫描（7 模型 × ledger/gol/codetrace） | `ledger`、`codetrace` 部分**可用**；`life` 部分为**上界** |
| `runs-mock.jsonl` | 合成模型的流水线自检（已知单步 p） | **可用**，且与模型能力无关：用于验证 p̂ 复现、耦合度≈1、独立误差下 ρ≈0 |
| `glm52-breakage.jsonl` | GLM-5.2 在同一批 48 步发布格上（ledger/codetrace/weiqi），15 条 run、**0 报错** | **可用**：与 GPT 那批同格同臂，可直接并池出跨厂商图。⚠️ weiqi 那行 86.2% 格式失败——但两种判分口径下 B50 都是 1，断裂由执行错误决定 |
| `breakage-combined.jsonl` + `doc/figures/breakage-combined.png` | 上面两批合并（6 模型 × 6 格），论文那张图的当前版本 | **可用**。33 组里只有 3 组在两种判分口径下 B50 不同 |
| `breakage-gpt-v2.jsonl` + `doc/figures/breakage-long200.png` | 200 步长轨迹（codetrace/ledger/s5perm × 3 个 5.x 模型） | **可用**。结论：ledger/s5perm 上三个模型 200 步零错误 ⇒ 步数加不动 frontier |
| `breakage-gpt-v1.jsonl` + `doc/figures/breakage-gpt-v1.png` | 断裂曲线首轮：5 模型（gpt-5.6-sol/5.5/5.4/4.1/4o）× 6 个 48 步发布格 × 5 实例，`hist` 臂，内部免 key 端点 | **可用**：加固后、英文提示、0 预算耗尽，且两种判分口径下 B50 一致。⚠️ 每格 n=5×1；25 条 run 撞端点 HTTP 404（基础设施失败，按观测步右删失）；`life` 的 5.x 只有 1–2 条。见[断裂日志](experiment-log-breakage-2026-08-02.md) |

| `breakage-all.jsonl` + `breakage-gpt-v4.jsonl` | 断裂扫描全量（221 条）+ n=20 扩样轮（180 条，3 个 5.x × `life/w2s48`、`weiqi/w4s48`、`life/w2s48+event@r10`），单一臂 `minf-k1-rsnapshot` | **可用**：去重后 323 条，零报错、格式失败率 ≤0.9%。两份并池是 `scripts/invariants.py` 的默认输入，见[跨任务不变量](cross-task-invariants-2026-08-04.md)。⚠️ 45 个「模型 × 格」组合里 20 个贴在地板或天花板，不进结论 |

## 3. 归档数据（`results/archive/`）

| 文件 | 内容 | 归档原因 |
|---|---|---|
| `runs-glm-5.2.jsonl` | GLM-5.2 非 thinking，8 域 tiny | 加固前 + 中文提示；5 个域为上界 |
| `runs-glm-5.2-think.jsonl` | GLM-5.2 thinking | 同上 |
| `runs-glm-5.2-fs2.jsonl` | fs 复跑 | fs 签名当时**完全不含权限**，chmod 错误判不出来 |
| `runs-glm-4.6.jsonl` | 第二个 GLM 模型全域 | 加固前 + 中文提示 |
| `runs-tuzi.jsonl` | 跨模型**默认模式** | **预算混淆**：厂商默认思考档位不同（`gpt-5.4` 每步 0 reasoning token 秒答，`gpt-5-nano` 164）。测的是默认档位差异而非能力 |
| `runs-dyn.jsonl` | 机制对比第一版 | **规则歧义**：undo 的「一笔」未写明是一条指令还是一个分腿；模型余额全对只错 log 计数，该错误随后传播。已被 `runs-dyn2.jsonl` 取代 |
| `runs-long.jsonl` | life 12×12 × 64 步 | 加固前；且每格 n=1，`gpt-5-mini` 那条 46/64 步是格式崩塌被当噪声剔除后的虚高 |
| `runs-width.jsonl` | life 宽度对照（6×6 / 8×8） | 加固前，为上界 |
| `runs-stable.jsonl` | 6 模型 × 3 共享实例 × A/C 两臂 | 加固前（life）；A/C 的**方法**仍成立，数值需重测 |
| `runs-overnight*.jsonl` | 过夜编排器产出 | 编排器因 `measure()` 的 `KeyError` 在 22 分钟后死亡，只剩 2 条真实结果 |
| `runs-diag.jsonl` | 定性诊断跑 | 诊断用途，非统计样本 |
| `compare_all.txt` / `report-mock.*` | 旧报表 | 由上述数据生成，随之失效 |
| `logs/` | 过夜编排器日志与断点状态 | 保留用于审计 |

## 3.5 旧名 → 新名（读归档数据时用）

归档文件里的域名与格名是改名前的。别名层（`registry.resolve_domain / resolve_cell`）接受旧名，
所以 `compare.py` / `analyze_position.py` 读归档数据不需要改动。

| 旧域名 | 新域名 |  | 旧格名 | 新格名 |
|---|---|---|---|---|
| `gol` | `life` |  | `easy` | `w1s{规范步数}` |
| `minesweeper` | `mines` |  | `medium` / `mid` | `w2s{规范步数}` |
| `go` | `weiqi` |  | `hard` | `w3s{规范步数}` |
| `fs_terminal` / `fs` | `filesys` |  | `xhard` / `ultra` | `w4s…` / `w5s…` |
| `code_exec` | `codetrace` |  | `medium_defer` | `w2s24+defer` |
| `s5_kernel` / `s5` | `s5perm` |  | `medium_repeat` | `w2s24+loop` |
| `othello` / `ledger` | 不变 |  | `accum_defer` | `w2s24+defer@accum` |

规范步数（三级阶梯固定步数）：`mines` / `othello` 为 20，其余为 24。机制名 `repeat` → `loop`、`ooo` → `reorder`。

## 4. 缺失数据（重要）

`doc/experiment-log-2026-07-30.md` 引用的 `results/selection/*` 已在当前工作区恢复，逐文件
SHA-256 与日志一致；对应的 9 份完整轨迹 transcript 也在 `results/transcripts/`。由于
`results/` 被 `.gitignore` 排除，仓库内另保存
`doc/result-manifests/pre-gpt56-scaling-2026-07-30.json` 作为本轮大规模扫描前的不可变索引。

`results/archive/` 当前不存在；历史失效数据不再恢复。现役原始数据只追加，不与新批次混写。

## 5. 对那 99 个不可解析状态的判定

日志报告：完整轨迹 9 条 × 24 步 = 216 步中有 **99 个不合规/不可解析的状态报告**，且明确记为模型失败。原始文件不可得，但**截断可以排除**，理由有二：

1. **日志自己的记账**：同批次「无 API/基础设施错误、**无预算耗尽**、**无空回复**」。截断必然伴随预算耗尽或空/半截回复，三项都为零。
2. **本仓同类失败的形态**：我自己的 250 个 `parse_fail` 步中，只有 1/83 条 run 出现过 `budget_exhausted`、3/83 出现过空回复；transcript 里错误步的形态是 **219 个「格式完整但算错」对 2 个空回复**。截断不是这一类失败的机制。

因此这 99 个最可能是**成功的 tool call 里写出了非完整状态**（省略、局部状态、散文），而不是被预算切断。structured tool calling 只保证 `state` 字段存在，不保证其内容可解析——日志本身也这么写了。

**但这带来一个必须处理的后果**：99/216 = **46% 的步骤不可解析**。按本仓既有口径（≥3 连续或 >25% 的步 ⇒ **格式崩塌**，在崩塌处截断并计一次失败），这 9 条轨迹应被判为格式崩塌，而不是逐步执行错误。于是：

- **位置实验（216 次调用，解析失败 0）**：位置 13–24 的 0/108 是**干净的执行结果**，不受影响。
- **完整轨迹（99 个不可解析）**：`7/9`（N=12）与 `0/9`（N=24）的全对率**混入了格式崩塌**，因而 drift-gap 检验的分子不可靠——尤其 N=24 那一行本已无功效，现在还叠加了这一层。

建议：重跑轨迹侧时把格式崩塌单列（`step_diag` 已经记录 `parse_fail` 与字段级 diff），并在 drift-gap 的分子里**只统计格式合规步**，否则测到的是"模型愿不愿意把整个状态重写一遍"而不是"它能不能维持状态"。

---

## 6. `step-scaling-law` 分支的处置（2026-08-03，结论：作废不合并）

分支 `step-scaling-law`（`5e83336`，从 `c8b0090` 切出）保留在 origin 上**只作记录**，不合并。
逐项核对之后每一块都有去处：

| 分支上的内容 | 处置 | 理由 |
|---|---|---|
| `cell_of` 的 canon 比较修复、`--cells ladder` 简写 | ✅ **已移植到 main** | 都是真 bug 修复，与命名无关 |
| 命名改动（`s24`→`step24`、机制分隔符 `,`→`+`） | ❌ 放弃 | 命名对齐 main。main 用「先整名解析、失败再按逗号切」修了多机制格的 CLI 问题，且已有 300 条正式 run 按旧名落盘 |
| 每步工作向量（`core/work.py` + 8 域 `step_work`） | ❌ 不移植 | 与 main 的 `difficulty.step_workload`（`ops_total`/`serial_depth`/`fanout`/`changed_fields`/`implicit_ops`）功能重叠。移植会造成两套并行的难度描述系统，比缺一套更糟 |
| `life` 的配比旋钮（邻域 8/4 + 规则活跃度） | ⏸ 暂不移植 | 它把**单域**设计矩阵的条件数从 3.6×10¹⁶ 降到 3.6，价值只在「步强度常量」那条路线上（拟合 `logit p = θ − Σβ·n`）。当前焦点是 step × 机制的 scaling，用不到。若将来重启那条路线，从分支上取这一块即可 |

**一处更正**：先前把「合成注入器的偏差修复」列为分支独有——错了。那个修复在 `c8b0090`，
是两个分支的共同基线，main 一直有（`eval/runner/client.py` 里的 `FAMILIES` 结构扰动）。
所以 main 上的 mock 自检**没有**那个偏差问题。
