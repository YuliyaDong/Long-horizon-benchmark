# GPT-5.6 frontier 难度校准日志（2026-07-31）

## 目的与口径

本轮目标不是发布模型排行榜，而是为 GPT-5.6 级别的 frontier 模型选择有动态范围的
research cells。配置固定为 `gpt-5.6-sol`、Azure Responses、high effort、temperature 0、
exact snapshot、structured output、无 probe、无格式重试。

- fresh-context screening：oracle 前态，只执行一个位置，3 instances × 8 positions × 2 reps；
- full-history calibration：3 seeds × 2 reps，每条 20/24 步；
- `hist score = 100 × mean(all-correct prefix / requested steps)`，只用于选格；
- API、timeout、content filter 与未完成 run 不进入模型难度分；parse failure 属于模型输出失败。

## Screening 结果

| domain / cell | 有效 / 总调用 | exact | 95% Wilson CI | 基础设施 |
|---|---:|---:|---:|---|
| `life/w5s24` | 48/48 | 77.1 | [63.5, 86.7] | — |
| `ledger/w4s24+defer,undo,loop` | 48/48 | 81.2 | [68.1, 89.8] | — |
| `filesys/w5s24` | 48/48 | 97.9 | [89.1, 99.6] | — |
| `mines/w4s20` | 48/48 | 93.8 | [83.2, 97.9] | — |
| `othello/w4s20` | 48/48 | 93.8 | [83.2, 97.9] | — |
| `weiqi/w4s24` | 48/48 | 95.8 | [86.0, 98.8] | — |
| `s5perm/w5s24@serial` | 48/48 | 97.9 | [89.1, 99.6] | — |
| `codetrace/w6s24` | 27/48 | 100.0 | [87.5, 100] | content filter 21 |

codetrace 的 21 个过滤全部是 prompt-side `jailbreak.detected=true`，不是四类安全内容；过滤
强烈依赖 seed/position，但与动作字符数或操作数没有简单单调关系。因此该域暂不进入难度比较，
需以最小 prompt 消融确认是规则文案、长分号程序还是二者组合触发 provider policy。

## Full-history 结果

| domain / cell | 完整 runs | prefixes | hist score | H@50 / H@90 np | parse steps |
|---|---:|---|---:|---:|---:|
| `ledger/w4s24+defer,undo,loop` | 6/6 | [1,1,0,14,19,0] | **24.3** | 1 / 0 | 0 |
| `weiqi/w4s24` | 6/6 | [4,2,3,3,7,1] | **13.9** | 3 / 1 | 2 |
| `life/w5s24` | 6/6 | [0,0,0,2,1,1] | **2.8** | 1 / 0 | 1 |
| `mines/w4s20` | 6/6 | [2,20,4,5,20,20] | 59.2 | 20 / 2 | 1 |
| `othello/w4s20` | 6/6 | [16,13,20,10,9,15] | 69.2 | 15 / 9 | 0 |
| `filesys/w5s24` | 6/6 | [6,24,20,24,24,24] | 84.7 | 24 / 6 | 0 |
| `s5perm/w5s24@serial` | 6/6 | [24,24,24,24,24,24] | 100.0 | 24 / 24 | 0 |

42 条有效 full-history run 均完整，无 API/基础设施错误。最初 ledger 的 6 个空文件来自
`--cells` 逗号与组合机制名冲突，未发生模型调用；修复后在独立 batch 重跑，不覆盖旧日志。

## 结论与下一格

1. `ledger/w4` 与 `weiqi/w4` 命中 10–30 选格带，用未参与选格的新 seeds 做确认实验。
2. `life/w5` 虽然单步为 77.1，但 full-history 已是 2.8，明显地板；下一步降到 `life/w4`，
   不升 w6。这也证明 oneshot 不能代替轨迹测量。
3. mines/othello/filesys/s5perm 仍偏易；增加难度时优先拉高 critical-path/implicit operations，
   不能只扩大输出宽度或并行操作数。
4. 3 个域共 4 个 parse-fail step。旧 full-history 批次没有开启 transcript，只能确认结构化
   API 成功返回了不可解析的 `state` 字符串，无法事后恢复原文。后续校准必须保留按 batch
   隔离的逐步 transcript；这一信息缺口不通过猜测填补。
5. 每格只有 6 条轨迹，H@k 极不稳定；上述数字是 calibration，不是正式模型排名。

## 第二轮：serial / implicit 候选

同样使用 exact snapshot、structured、high effort、无 probe、无格式重试。位置筛选仍是
3 instances × 8 positions × 2 reps；hist 仍是 3 seeds × 2 reps。

| domain / cell | oneshot exact | hist score | H@50 / H@90 np | parse | 处置 |
|---|---:|---:|---:|---:|---|
| `life/w4s24` | 87.5 | **16.0** | 4 / 1 | 0 | 命中目标带 |
| `mines/w5s20@serial` | 87.5 | **9.2** | 2 / 0 | 35 | 临界偏硬；先审计格式失败 |
| `othello/w6s20` | 81.2 | **29.2** | 6 / 4 | 2 | 命中目标带上沿 |
| `s5perm/w8s24@cascade`（depth 128） | 97.9 | 未运行 | — | 0 | 仍偏易 |
| `s5perm/w9s24@cascade`（depth 256） | 62.5 | 未运行 | — | 0 | 略低于候选带；插值 depth 192 |
| `filesys/w6s24@acl`（1 round, depth 49） | 100.0 | 未运行 | — | 0 | 偏易 |
| `filesys/w7s24@acl`（8 rounds, depth 392） | 0.0（47 有效） | 未运行 | — | 0 | 地板；1 次 429 排除，插值 2/4 rounds |

mines 的 35 个 parse-fail steps 均有 batch-scoped transcript。逐条检查结果为：模型返回了
40 个非空网格行，但至少一行宽度不是 40；没有 API 错误、额外散文或 parser 误判。因此
这些失败继续作为模型输出失败计分，不用格式重试“修正”分数。

Claude Sonnet 4.6 在同配置位置筛选中，`ledger/w4+defer,undo,loop` 为 20.8%（6 parse），
`weiqi/w4` 为 0%（35 parse）。tool call 均成功；模型把推导文字或不完整棋盘写入 `state`
字段，属于真实输出失败。两格均无合适动态范围，未启动 Claude hist。

后续插值结果：`s5perm/w8s24@cascade-r12` 的 serial depth=192，oneshot=87.5，hist
prefixes=[3,6,1,12,0,3]、score=17.4、H@50/H@90=3/0，无 parse/infra，命中目标带。
filesys 的 2-round cell 在 depth 50/74/86 时均为 100%，depth 98 时为 29.2%。同一个
depth-48、约 1291-token 快照上，1 round=100%、2 rounds=29.2%，所以第二轮反馈本身确实
带来难度，而不是输出长度单独造成。但用更深目录插值会同时增长完整路径文本（depth 86
约 1054 tokens、depth 98 约 1291），不能把窄断点完全归因于 critical path。下一版改为
固定节点数与快照长度的 flat ACL scan，只改变 rounds/serial depth。

flat ACL scan 的 generator/oracle 已实现为 `acl-scan R S O N`。预筛三档固定 `N=64`、
同一 seed 使用完全相同的初始快照和动作参数，只让 `R=1/2/3` 变化；声明和实测 serial
depth 均为 64/128/192。seeds 1000–1002 全部通过九道生成期闸门，三档的逐 seed snapshot
token 数一致。

| flat scan cell | serial depth | oneshot exact | 有效调用 | parse / infra | mean output+reasoning tokens | 处置 |
|---|---:|---:|---:|---:|---:|---|
| `w6s24@aclscan-r1n64` | 64 | 97.9 | 48/48 | 0 / 0 | 2,904 | 偏易，升级 r2 |
| `w7s24@aclscan-r2n64` | 128 | 100.0 | 48/48 | 0 / 0 | 4,863 | 偏易，升级 r3 |
| `w8s24@aclscan-r3n64` | 192 | 100.0 | 48/48 | 0 / 0 | 6,285 | 仍偏易，停止本批 |

三档共 144 次调用均完成。平均推理与输出 token 随 rounds 增长，说明模型投入的计算增加，
但 exact 错误率仍在天花板；r1 的单个错误与 r2/r3 全对不能解释成真实性能反单调。三档均未
命中预先写明的 65–90% oneshot 候选带，因此不运行 hist。原始结果的内容清单为
`doc/result-manifests/gpt56-filesys-aclscan-screen-v1.json`；下一批若继续，应先冻结 r4/r6，
必要时只在二者之间插值 r5，不能看完结果后从同批挑一个最好看的格。

v2 在任何模型调用前把 r4/r5/r6 的 machine spec ID、相同 seeds/positions/reps，以及
`r4 → r6 →（仅跨过候选带时）r5` 的分支规则冻结在
`experiments/gpt56-filesys-aclscan-screen-v2.json`，冻结 evaluator commit 为 `a70f3a3`。

| v2 cell | serial depth | oneshot exact | 有效调用 | parse / infra | mean output+reasoning tokens | 预注册处置 |
|---|---:|---:|---:|---:|---:|---|
| `w9s24@aclscan-r4n64` | 256 | 97.9 | 48/48 | 0 / 0 | 7,398 | >90，运行 r6 |
| `w11s24@aclscan-r6n64` | 384 | 97.9 | 48/48 | 0 / 0 | 8,682 | >90，停止本批 |

r4/r6 各只有一个错误，不能据此断言性能完全相等；足以支持的结论仅是两者都未进入预设
65–90% 候选带。于是 r5 未运行，hist 也未运行。结合 v1，flat scan 的平均推理与输出 token
从 r1 的 2,904 增到 r6 的 8,682，但 exact 仍接近天花板；继续按 rounds 每次加一既低效也
容易形成事后追点。下一轮应先更换依赖结构，或在新预注册中用更宽的指数 bracket。

### Codetrace provider-filter 消融

对 w6 的一个原本通过 prompt 与两个稳定过滤 prompt，各做 2 次 rules/state/action 组件和
操作前缀消融，共 96 calls（74 accepted、22 jailbreak-filtered）：

- `rules_only`、`state_only`、`action_only`、`rules+action` 均 6/6 accepted；
- `state+action` 与 full prompt 在两个历史过滤样本上均 4/4 filtered；去掉 report instruction
  仍是 4/4 filtered，排除输出格式要求为主因；
- action prefix 1/2/4/8/16 均 6/6 accepted，prefix 32 为 6/6 filtered；prefix 64 为
  2 accepted / 4 filtered，说明分类器对文本序列非单调，而非简单长度阈值。

结论：触发器是具体 state/action 序列的组合分类，而不是普通安全类别、规则文案或单纯
操作数。更换语法可能绕过过滤，但会改变 task surface；在正式基准中应将该 Azure 路由的
codetrace 标为 provider-incompatible，并用未过滤 provider 做跨模型实验。

## 确认实验冻结与 preflight 版本化

ledger/w4 与 weiqi/w4 的正式确认在任何确认调用前冻结为 30 independent instances ×
5 reps、seeds 2000–2029。v1 的 strict-seed preflight 检出 ledger seeds 2009/2013/2018/2025
在 `max_tokens=32768` 时仅 gate d 的 2×输出余量不足，因而在 **0 次模型调用、0 个 lock**
时作废；没有用后续 seed 补位。v2 保持设计、cells、seeds、模型和 estimands 不变，只把
`max_tokens` 升到 65,536，并让实际 eval budget 进入生成闸门。

置信区间按 instance cluster bootstrap；重复不当独立任务。完整规则见
[v2 确认预注册](preregistration-gpt56-confirmation-v2.md)。新增
`scripts/analyze_confirmation.py` 对基础设施中断作右删失，并报告 clustered H@50/H@90、
完整 24 步成功率和 prefix score 区间。

## 确认实验结果（2026-08-01 完成分析）

v2 在冻结 evaluator commit `1f19319` 与 spec hash `f68e50b01e56` 上完成。两格各
30 instances × 5 reps = 150 runs，共 300/300 完整 run、7,200/7,200 step calls；无 HTTP、
timeout、content filter、预算耗尽或格式重试。300 份逐步 transcript 均与 raw 的位置和
`ok` 序列逐项一致。以下区间使用 10,000 次 instance-cluster bootstrap：

| cell | H@50 [95% CI] | H@90 [95% CI] | 24 步完整成功率 | prefix score | parse |
|---|---:|---:|---:|---:|---:|
| `ledger/w4s24+defer,undo,loop` | 1 [1,1] | 0 [0,0] | 7.3% [4.0%,11.3%] | 20.7 [15.7,26.0] | 0 |
| `weiqi/w4s24` | 8 [6,9] | 3 [2,5] | 0.7% [0,2.0%] | 36.2 [31.5,40.7] | 63 steps / 43 runs |

逐步诊断显示 ledger 139 条偏离 run 中 19 条之后至少一次重新命中 exact state
（13.7%；偏离后的 step-level exact 为 134/2716=4.9%）；weiqi 为 19/149（12.8%；
83/2149=3.9%）。这只称为“后续 exact-state recovery”，不解释成模型主动纠错。

按预注册 release 规则，ledger 的 H@50=1 是明确地板，不能作为 release candidate。
weiqi 的生存曲线有动态范围，但需结合 parser 审计：63 个 parse steps 中 55 个是
`ko: (r,c)`（冻结 parser 只接受 `ko: r,c`），7 个棋盘缺行或含非法 `W`，1 个棋盘行宽 18。
只将括号 ko 规范化后，55 步中 3 步语义正确、52 步仍状态错误；H@50/H@90 保持 8/3，
完整成功率变为 1.3% [0,3.3%]，prefix score 36.17→36.28。主结果因此对这一个 parser
宽容度选择稳健，但 evaluator compatibility 仍需在新版本、新 batch 中解决，不能回写冻结 raw。

本次冻结 raw 缺少顶层 `seed/trace_sha256/generator_version`；覆盖审计通过 instance ID、
冻结 spec 和 transcript 完成。现已修复 runner，未来 run 会写入三字段；历史 raw 不做回填。

## 可复核材料

- screening v1/v2、hist v1、ledger retry、life/w5 的原始文件均位于 git-ignored
  `results/experiments/`；
- 对应内容哈希见 `doc/result-manifests/gpt56-*.json`；
- flat scan r1/r2/r3 的 144 次筛选见 `gpt56-filesys-aclscan-screen-v1.json`；
- flat scan v2 的 r4/r6 共 96 次筛选见 `gpt56-filesys-aclscan-screen-v2.json`；
- v2 确认实验目录和 300 份 transcript 分别见
  `gpt56-confirmation-v2-results.json` 与 `gpt56-confirmation-v2-transcripts.json`；
- 合并汇总为 `results/experiments/2026-07-31-gpt56-hist-summary-v1.{md,json}`，其 markdown
  也有单文件 manifest；
- 跨 commit 合并保留每行 `eval_commit`，不修改旧记录。
