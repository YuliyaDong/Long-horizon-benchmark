# 命名重规划（2026-07-30，**已执行**）

> 四个命名空间都有真实的混淆源，其中三处已经在本仓造成过误读。本文件给出目标命名、
> 迁移方式与代价。**执行会改动 `instance_id`，需与并行 session 协调后再动。**

---

## 1. 域名

现状问题：

| 问题 | 具体 |
|---|---|
| **与编程语言撞名** | `go` —— 文档、命令行、grep 全都会撞上 Go 语言与英文动词 |
| **一字之差且相邻排序** | `go` / `gol` —— 列表里永远挨在一起，实测多次误读 |
| **不透明缩写** | `gol` 看着像 `go` 的错拼 |
| **目录名 ≠ 包名** | `fs_terminal` → 包 `fs`；`s5_kernel` → 包 `s5`（我当初写进规范说"允许不同"，事后看是给自己挖坑） |
| **风格不统一** | 有裸名词（`ledger`）、有带限定的蛇形（`code_exec`） |

目标命名（**目录名 = 包名 = `domain` 字段**，前两字符互不相同）：

| 现在 | 改为 | 理由 |
|---|---|---|
| `gol` | **`life`** | 可读，无撞名 |
| `minesweeper` | **`mines`** | 短且无歧义 |
| `othello` | `othello` | 保持 |
| `go` | **`weiqi`** | 同时解决撞 Go 语言与 `go`/`gol` 相邻两个问题 |
| `ledger` | `ledger` | 保持 |
| `fs_terminal` / 包 `fs` | **`filesys`** | 目录与包统一 |
| `code_exec` | **`codetrace`** | 它测的是解释器执行轨迹，不是"执行代码" |
| `s5_kernel` / 包 `s5` | **`s5perm`** | 保留 S₅ 的理论身份（NC¹-complete），统一目录与包 |

前两字符：`li mi ot we le fi co s5` —— 无冲突，可安全用作前缀简写。

## 2. 格名（改动最大、收益最大）

现状问题：

- **同参数两个名字**：`gol` 的 `mid` 与 `medium` 参数完全相同（24 步 × 宽 144）。
- **序数轴用了 7 个词**：`tiny/easy/mid/medium/hard/xhard/ultra`，而且早期这些词**与实测难度相反**（6×6 的每步变更率最高却叫 tiny）。
- **两条轴被塞进一个名字**：`medium_defer` = （工作量=medium）×（机制=defer）；`hard_mix`、`accum_defer` 是一次性命名。
- **长度轴不可见**：`mid_long` / `tiny_long` 是临时拼的。

目标：**格名显式编码两条正交轴 + 机制叠加**

```
<work><length>[+mech,mech][@variant]

w1..w5     每步工作量档位（按实测变更字段数单调排序）
s24 s64    轨迹长度（步数）
+defer     机制叠加层，多个用逗号
@accum     同参数下的具名变体（如"前半只入队、后半才结算"）
```

对照表：

| 现在 | 改为 |
|---|---|
| `easy` | `w1s24` |
| `medium` / `mid` | `w2s24` |
| `hard` | `w3s24` |
| `xhard` | `w4s24` |
| `ultra` | `w5s24` |
| `mid_long` | `w2s64` |
| `tiny_long` | `w1s64` |
| `medium_defer` | `w2s24+defer` |
| `medium_undo` | `w2s24+undo` |
| `medium_repeat` | `w2s24+loop` |
| `medium_mix` | `w2s24+defer,undo,loop` |
| `hard_defer` | `w3s24+defer` |
| `hard_mix` | `w3s24+defer,undo,loop` |
| `accum_defer` | `w2s24+defer@accum` |
| `tiny` | 删除（与 `w1` 重叠，且历史上语义颠倒过） |

这条改动把"**工作量与长度是两条独立轴**"从文档里的一句话变成命名里的事实——早先那次"排名反转"就是因为把不可比的格当成同一条阶梯。

## 3. 臂名

现状：两套并存的命名，且已出现重复（`A` 与 `A_snap` 现在是同一个臂）。`D` 对读者毫无信息。

目标：**规范 id 由格点决定，别名说明语义**

| 现在 | 别名 | 规范 id | 含义 |
|---|---|---|---|
| `A` / `A_snap` | **`hist`** | `m=inf,k=1,r=snap` | 全历史、自带状态 = 真实地平线 |
| `A_sig` | **`hist.sig`** | `m=inf,k=1,r=sig` | 廉价筛查通道，不作头条 |
| `B` | **`relay`** | `m=1,k=1,r=snap` | 失忆中继：只有状态误差传播 |
| `C` | **`oneshot`** | `m=1,k=1,r=snap,oracle` | 全新上下文 + oracle 真前态 = 纯单步 p |
| `D` | **`hist.oracle`** | `m=inf,k=1,r=snap,oracle` | 只有历史污染 |
| `B_k3` | **`relay.vote3`** | `m=1,k=3,r=snap` | MAKER 构型（估 ρ） |
| `A_w8` | **`win8`** | `m=w8,k=1,r=snap` | 滑窗 8 |

`oneshot` 这个名字尤其值得换：它正是 07-30 位置实验在做的事，而叫 `C` 完全看不出来。

## 4. 机制名

| 现在 | 改为 | 理由 |
|---|---|---|
| `repeat` | **`loop`** | 与文档里的"循环"一致 |
| `ooo` | **`reorder`** | `ooo` 完全不可读 |
| `defer` `undo` `amend` `event` | 保持 | 已经清楚 |

## 5. 迁移方式与代价

**代价的核心**：`instance_id = hash(domain, version, seed, knobs)`，域名进了哈希，所以**改名会让全部 id 变化**。题库是生成物，重新生成即可；但**已有结果文件里引用的是旧 id 与旧名**。

因此迁移必须带**别名层**，而不是全局替换：

1. `registry.ALIASES = {"gol": "life", "go": "weiqi", ...}`，`get()` / `--category` / `--cell` 接受旧名并打一次弃用提示 ⇒ 并行 session 的命令不会当场断。
2. 旧格名同样进别名表（`medium` → `w2s24`），让归档数据仍可被 `compare.py` / `analyze_position.py` 读出。
3. `doc/data-inventory.md` 增一列"旧名 → 新名"，归档数据不改文件、只在清册里映射。
4. 生成器版本按语义化升 **major**（输出 id 改变），题库重新生成，golden 基线重固化。
5. 需要同步改的引用点：`registry`、8 个包的 `domain` 字段与目录名、`scripts/{run,run_position,analyze,analyze_position,compare,generate,overnight,make_figures,make_examples}`、`tests/*`、`doc/*`、三张图的标签。

估计工作量：机械改动约 1 小时 + 重新生成题库 + 重跑三套测试。**风险点是并行 session**：若对方正在跑实验，改名期间它的 `--category gol` 仍可用（别名层保证），但新生成的 id 与它手上的结果对不上。

## 6. 建议

- 域名与机制名（§1、§4）**低风险，随时可做**。
- 格名（§2）收益最大但触及 `SCALING_CELLS` 与 07-30 实验用的 `accum_defer`，**建议等对方那轮实验收尾**。
- 臂名（§3）只影响 `scripts/run.py` 的别名字典，可与 §1 一起做。

## 7. 执行记录（2026-07-30）

全仓已改完，三套测试全绿（11 项回归 + 判分自测 + golden-seed）。

| 命名空间 | 落地情况 |
|---|---|
| 域 | 目录、包、`domain` 字段三者统一：`life ledger filesys codetrace mines othello weiqi s5perm`。生成器版本升 major（域名进 `instance_id` 哈希 ⇒ 全部 id 变化），题库已重新生成 |
| 格 | `w{0..5}s{步数}[+机制][@变体]`。`mid`/`medium` 的同义重复消除；长度轴进了名字 |
| 臂 | `hist / hist.sig / relay / oneshot / hist.oracle / relay.vote3 / win8` |
| 机制 | `repeat` → `loop`，`ooo` → `reorder` |

**别名层生效**：`registry.resolve_domain / resolve_cell / cell_knobs` 接受全部旧名并只提示一次，
`ARM_ALIASES` 覆盖 `A/B/C/D/B_k3/A_w8/A_sig/A_snap`。所以并行 session 的 `--category gol --cell medium --arms A`
仍然可用，归档结果也仍可解析。

执行中踩到并修掉的三处：

1. **别名表被自己的字面量替换改坏**：先写入 `"gol": "life"`，随后又全局把 `"gol"` 替换成 `"life"`，别名变成 `"life": "life"`。顺序错误，已修。
2. **别名指向长度变体**：`gol/medium` 一度解析到 `w2s64`（按字典序取了第一个）。改为按每域的**规范步数** `CANONICAL_STEPS` 映射。
3. **filesys 的 w2/w3 撞预算**：它声明 `headline_channel="exact"`，快照随递归树增长（max 885 / 1612 token/步），24 步 × 2× 余量超过默认 32768。用**声明 `output_budget=131072` + 运行期强制**解决，与 `fs xhard` 同一处理。

## 8. 旗标命名（2026-07-30，与 §1–§4 同批执行）

四个命名空间之外还有第五个：**命令行旗标**。它有三处真冲突：

| 类型 | 具体 | 处置 |
|---|---|---|
| **同名反义** | `--runs` 在 `run.py` 是"重复次数"，在 `compare.py`/`analyze.py`/`analyze_position.py` 是"输入结果文件" | 拆成 `--reps` 与 `--results` |
| **同概念两名** | `--limit`（run）＝`--instances`（run_position）；`--repeats`＝`--runs` | 统一 `--instances` / `--reps` |
| **一旋钮两旗标** | `run_position.py` 同时有 `--thinking`（整数）与 `--reasoning-effort`（档位名） | 统一 `--effort`，两种写法都收 |

其余对齐代码词汇：`--category` → `--domain`（代码里从来只说 domain）、`--cell` → `--cells`（可逗号分隔，
`run.py` 现在会按格循环）、`--n` → `--per-cell`、`--seed0` → `--seed-start`、`--p` → `--mock-p`、
`analyze_position.py` 的 `--seed`（置换检验 RNG）→ `--perm-seed`，与生成用的 seed 明确区分。

全表见 `scripts/README.md`。**旧旗标一律保留为 argparse 别名**，并行 session 的命令不会断；
`run_position.py` 的 `--domain` 去掉了 `choices`，改走 `resolve_domain`，所以 `--category s5_kernel` 也仍可用。

执行中修掉的四处：`--seed0` 那行已被另一 session 加过 help 文本导致替换未命中；
`args.p` / `args.seed` 有未覆盖的引用形态（`args.seed + gi`）；`args.cell` → `args.cells` 的替换二次命中生成 `args.cellss`；
`run_position.py` 的 `--effort` 若直接沿用 `--reasoning-effort` 的默认 `high`，会把整数档位传给 GLM/OAI 客户端而**改变默认行为**——
改为默认 `None`＝厂商默认预算，仅 azure 记为 `high`，与改名前逐位一致。
