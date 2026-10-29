# eval — 评测

```
runner/     协议格 (m, k, r, b)、臂定义、模型调用、成本记账
grading/    exact / signature / probe / copy_baseline / affordance
analysis/   地平线拟合、hazard、bootstrap、投票去相关系数、功效分析、报表
```

## 协议格（臂名 `m{..}-k{..}-r{..}-b{..}`）

| 旋钮 | 取值 | 含义 |
|---|---|---|
| `m` | `inf` / `w8` / `1` | 可见历史步数：全历史 / 滑窗 / 失忆中继（relay） |
| `k` | `1` / `3` / `5` | 每步独立采样投票数（first-to-ahead-by-k） |
| `r` | `snapshot` / `signature` | 跨步唯一信息通道的宽度（`delta` 尚未实现） |
| `b` | token 数 | 每步思考预算 |

`(m=inf, k=1)` = 朴素 in-context 执行；`(m=1, k=3)` = MAKER 构型。协议全部在这里实现——
**加臂不许改任何一道题**。

必跑 2×2：`hist` = `m=inf,r=snapshot`+自带状态（状态精确的真实地平线）、`relay` = `m=1`+自带状态
（只有状态误差传播）、`oneshot` = `m=1`+oracle 前态（纯单步 p）、`hist.oracle` = `m=inf`+oracle 纠正
（只有历史污染）。另有 `relay.vote3`（MAKER 构型，估 ρ）与 `win8`（滑窗 8）。
旧臂名 `A/B/C/D/B_k3/A_w8/A_sig` 仍作别名可用。

`hist.sig` 仅用于廉价侦察。由于签名是状态的投影，正式 H@k/漂移 gap 一律用
`snapshot` 解析回状态后精确比对。

## 判分

确定性程序比对，**任何环节不许用 LLM judge**。每次正式扫描至少两档通道并报通道一致性
（H@k 排序 Spearman）；`copy_baseline` 与 `no-op oracle` 每域强制报告。

## 记账

每臂逐步记 `prompt_tok / thinking_tok / output_tok / wall_ms / $`，供 CPRS@k（可靠步骤单价）
与 (步数, 成本) 前沿使用。
