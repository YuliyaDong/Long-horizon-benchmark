# scripts — CLI 入口

| 脚本 | 作用 |
|---|---|
| `generate.py` | 按 (域, seed 范围, knobs, rule) 生成实例；`--replay` 只重放 traces |
| `gate.py` | 规划中：独立重跑九道闸门并输出报告（当前闸门随 `generate.py` 执行） |
| `run.py` | 在指定臂 `m{..}-k{..}-r{..}-b{..}` 上跑模型，落 trace 与成本记账 |
| `run_position.py` | 用 oracle 前态+全新上下文测每个位置/动作类型的单步 `p_i` |
| `grade.py` | 规划中：离线重判（当前由 `run.py` 调用确定性 grader 实时判分） |
| `analyze.py` | 地平线拟合、hazard、bootstrap、投票去相关系数、通道一致性、报表 |
| `analyze_confirmation.py` | 正式确认：离散右删失生存曲线 + instance-cluster bootstrap H@50/H@90/完整成功率 |
| `audit_weiqi_parse.py` | 围棋 parse failure taxonomy + 仅放宽 `ko: (r,c)` 的敏感性分析（不改主结果） |
| `analyze_position.py` | 位置趋势检验 + `∏_i p_i` 独立累积预测 + 实测 N 步成功率的漂移 gap |
| `power.py` | 含 instance frailty 与重复采样聚类的 H@50 / hazard 功效模拟 |
| `run_confirmation.py` | 按预注册 JSON 规划/执行可恢复 shards，并锁定 spec hash 与 evaluator commit |
| `diagnose_codetrace_filter.py` | 对 codetrace prompt 做 rules/state/action 组件与操作前缀消融；仅诊断 provider policy |

正式漂移 gap 实验的完整轨迹必须用精确快照、关闭附加 probe 与格式重试，并与
位置实验使用相同 provider / reasoning effort / token budget / structured 设置：

```bash
python scripts/run.py --domain life --cells w3s24 --provider azure56 --model gpt-5.6-sol \
  --arms hist --no-probe --format-retries 0 --structured --effort high \
  --max-tokens 32768 --instances 3 --reps 5
```

冻结 seed 范围的确认实验使用 `run_confirmation.py`；它会给底层 runner 加
`--strict-seeds`，逐个生成声明的连续 seeds，并用实际 `--max-tokens` 跑生成闸门。任一
seed 失败会终止 shard，绝不自动用后续 seed 补位。普通探索性筛选仍保留原有跳过失败 seed
的兼容行为。

本机 `http://127.0.0.1:4242/v1` 的 Chat Completions 兼容模型使用
`--provider local_chat`；该 provider 使用固定本机路由和 dummy key，不读取外部 API key。
| `release.py` | 规划中：冻结 seed、打 bundle、生成 ABC compliance 表 |

## 旗标命名规范

一个概念一个名字。**旧名全部保留为别名**（argparse 多选项串），并行 session 的命令不会断。

| 概念 | 规范旗标 | 旧别名 | 出现在 |
|---|---|---|---|
| 域 | `--domain` | `--category` | run, run_position, generate |
| 格（逗号分隔） | `--cells` | `--cell` | run, run_position, generate, compare |
| 每格取几个实例 | `--instances` | `--limit` | run, run_position |
| 每实例重复几次 | `--reps` | `--runs`, `--repeats` | run, run_position |
| **输入结果文件** | `--results` | `--runs` | compare, analyze, analyze_position |
| 每格生成几个 seed | `--per-cell` | `--n` | generate |
| 起始 seed | `--seed-start` | `--seed0` | run, run_position, generate |
| 置换检验 RNG seed | `--perm-seed` | `--seed` | analyze_position |
| 推理预算 | `--effort` | `--thinking`, `--reasoning-effort` | run, run_position |
| mock 单步准确率 | `--mock-p` | `--p` | run, run_position |

三处原先是真冲突，值得单独记下：

1. **`--runs` 同名反义**：在 `run.py` 里是"重复次数"，在 `compare.py`/`analyze.py` 里是"输入结果文件"。
   现在分成 `--reps` 与 `--results`。
2. **同概念两个名字**：`--limit`（run）与 `--instances`（run_position）指同一件事；`--repeats` 与 `--runs` 同理。
3. **一个旋钮两个旗标**：`run_position.py` 同时有 `--thinking`（整数档）与 `--reasoning-effort`（档位名）。
   现在只有 `--effort`，两种写法都收（`--effort high` 或 `--effort 3`），内部同时保留整数档与档位名，
   因为客户端要整数、Responses API 要档位名。

`--effort` 不给值时沿用厂商默认预算（azure 记为 `high`），与改名前的行为一致。
