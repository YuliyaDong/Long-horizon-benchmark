# 位置准确率与漂移 gap 实验日志（2026-07-30）

## 目的

本轮验证两件事：

1. 用每个位置的 oracle 真前态，在全新上下文中测单步准确率 `p_i`；
2. 在模型、provider、预算和输出协议完全相同的条件下，将 `∏p_i` 与完整 A 臂轨迹的全对率比较，寻找额外的 long-history drift。

本日志只报告初步信号和未检出结果，不把小样本结果写成“证明”。原始结果位于被 `.gitignore` 排除的 `results/selection/`；文末给出文件哈希。

## 本轮代码基线

- `ac9dded`：加入 `ledger/accum_defer`，预算闸门改看轨迹最大快照，明确 deferred clock 公式。
- `a075081`：加入固定本机 `http://127.0.0.1:4242/v1` 的 keyless `local_chat` provider。
- `a5c6f53`：drift-gap 匹配额外核对 `thinking` 与 `temperature`，防止不同采样配置混池。
- 标准回归测试：`11 passed`。

此前污染过测量的时钟歧义已消除。正式规则为：输入状态 `clock=c` 时，先推进到 `c+1`、结算到期项，再把 `schedule d` 放入 `due=(c+1)+d`。例如从 `clock=0` 执行 `schedule 12` 后得到 `clock=1, due@13`。

## 实验格

`ledger/accum_defer` 固定为：

- 24 步，动作全部为 `schedule`；
- 12 个账户，每个动作 8 条 legs；
- delay 固定为 12；
- 前 12 步只累积 pending，后 12 步每步结算一项并加入一项；
- 最大快照约 321–323 tokens，通过 2× 输出预算闸门。

这个构型固定了动作标签，但没有固定单步机械工作量：位置 1–12 只入队，位置 13–24 同时结算 8 legs。这个差异是解释结果时的关键限制。

## 配置

| 项 | 位置实验与完整轨迹 |
|---|---|
| provider | `local_chat` |
| model | `claude-sonnet-4.6` |
| temperature / thinking | `0.0` / `None` |
| channel | exact snapshot |
| structured | `true` |
| max tokens | 16,384 |
| probe | `false` |
| format retries | `0` |
| instances | seeds 1000, 1001, 1002 |

位置实验的配置指纹为 `7245bb6b988a`。完整轨迹使用 A 臂 `minf-k1-rsnapshot`；匹配器逐项核对上述配置。

## 选格侦察

修正时钟规则后，GPT-5.6-SOL 在 1 个实例的 6 个关键位置（1、11、12、13、18、24）各重复 2 次：

| effort | 正确 / 调用 | 基础设施错误 | 结论 |
|---|---:|---:|---|
| high | 12 / 12 | 0 | 天花板，不扩样 |
| low | 12 / 12 | 0 | 天花板，不扩样 |

规则修订前的旧文件保留用于审计，但不参与任何正式统计。`local_chat` 烟测中，GPT-5 mini 与 Gemini 3.5 Flash 在早/中/晚三个位置均答对；Claude Sonnet 4.6 为 2/3，晚位置漏结算到期队列，因此选择 Claude 做区分度扫描。烟测不并入正式样本。

## 正式位置结果

设计为 3 instances × 24 positions × 3 repeats，共 216 次独立调用。

- 有效调用：216；基础设施错误：0；解析失败：0。
- 位置 1–12：108/108 正确。
- 位置 13–24：0/108 正确。
- 三个实例均复现同一断点。

位置 13 恰好是第一批 deferred legs 开始结算的位置。位置 1–12 的 `changed_fields=1`；位置 13–24 平均约 7–12 个 changed fields。因而这不是干净的“位置变晚导致准确率下降”，而是位置与单步结算负荷完全共线。

未调整固定效应 logistic slope 为 `β=-326.10`，单侧条件置换 `p=0.0002`；加入状态 token、truth token、changed fields、pending 项数/legs 数等机械协变量后为 `β=-4.03`，`p=0.0002`。由于结果完全分离，且阶段变化无法被观测协变量与位置真正拆开，系数只描述该实验格中的阶跃，不支持纯位置因果解释。

## 正式完整轨迹结果

3 instances × 3 repeats，共 9 条完整 A 臂轨迹；无 API/基础设施错误、无预算耗尽、无空回复。

| 指标 | 结果 |
|---|---:|
| 前 11 步全对 | 9 / 9 |
| 前 12 步全对 | 7 / 9 |
| 24 步全对 | 0 / 9 |
| 首次偏离在第 12 步 | 2 / 9 |
| 首次偏离在第 13 步 | 6 / 9 |
| 首次偏离在第 14 步 | 1 / 9 |

完整轨迹共有 99 个不合规/不可解析的状态报告；它们发生在模型调用成功之后，按预注册口径属于模型失败而非基础设施失败。structured tool calling 只保证返回 `state` 字段，不能保证字段中确实是完整、可解析的状态。

## Drift-gap 检验

| N | 完整轨迹全对率 | `∏p_i` Jeffreys 后验均值 | lower-tail p | 解读 |
|---:|---:|---:|---:|---|
| 12 | 7/9 = 0.778 | 0.201（95% 区间 0.080–0.365） | 0.9998 | 未检出轨迹低于独立预测 |
| 24 | 0/9 = 0 | `1.92e-12` | 1.0000 | 单步位置准确率已在地板，无 gap 功效 |

N=12 的每个 instance-position 只有 3 次重复，且全对。原始点估计乘积因此是 1.0，但 Jeffreys 后验均值每步约为 `3.5/4=0.875`，连续乘 12 步后约为 0.20。这是合理的不确定性传播，也说明当前位置重复数不足以精确估计接近 1 的乘积。不能把完整轨迹的 0.778 高于 0.201 解读为“长历史有帮助”；这里只能得出：**本轮没有检出额外的负向 long-history drift**。

## 阶段结论

1. 新时钟文案消除了旧侦察中的 off-by-one 测量污染；GPT-5.6 的旧失败没有复现。
2. `accum_defer` 对 Claude 4.6 稳定测到了“开始结算 pending 队列”时的机械难度断点。
3. 该 cell 不适合作为 drift-gap 主实验：前半段天花板、后半段地板，而且结算负荷与位置共线。
4. 当前样本不能支持“准确率随纯位置下降”或“存在 long-history drift”的结论。

下一版应加入 steady-state deferred cell：在被评测的初始状态中预热固定长度 pending 队列，使每个位置都执行“一项结算 + 一项入队”，并保持 pending 数、legs 数、状态 token 与 changed fields 尽量恒定。先筛到单步准确率约 0.8–0.98 的动态区间，再按功效分析增加位置重复与完整轨迹数。

## 原始文件与 SHA-256

| 文件（均在 `results/selection/`） | SHA-256 |
|---|---|
| `gpt56-ledger-accum-defer-high-v2.jsonl` | `0ab68ce3a1d0ad6fc373413b0324356df495a83988db816144cceb7e538b51d6` |
| `gpt56-ledger-accum-defer-low-v2.jsonl` | `6e2b418fba4b83d77e26a574534a933635e4ffa4f223d667ae5878e3653282c8` |
| `claude46-ledger-accum-defer-positions.jsonl` | `ce8c99faddf8d313b544a1e6bfb94e2e14b8ca764b6244b8e13e1c3d895b2045` |
| `claude46-ledger-accum-defer-trajectories-seed1000.jsonl` | `6618691751987f63d0bba408b4f7dc46b2340548d8b6f3ea4f615568af95b118` |
| `claude46-ledger-accum-defer-trajectories-seed1001.jsonl` | `5423e6fb4a43abbefd28e2cdc1409ad03be5b82aceb34352ace72a76683af8b0` |
| `claude46-ledger-accum-defer-trajectories-seed1002.jsonl` | `77fcc2e830a0b3d557ad843eacff7355172ba6790c30aa2a923c2e84b9d1d430` |
| `claude46-ledger-accum-defer-analysis.md` | `24a4ff54ab47c08bdbd6ebca945470b36fdece24e9fc6aab2fcc088daf29716b` |
| `claude46-ledger-accum-defer-analysis.json` | `821229fc9d34f878a04ef028255f2c72b61a0c601bb301a9ede38ee8f9edbfa6` |

