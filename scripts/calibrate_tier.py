#!/usr/bin/env python3
"""档位标定：用 `oneshot` 臂的单步准确率，预测断裂点落在哪，再决定跑哪一档。

  python scripts/calibrate_tier.py --domain life --model gpt-5.5 --provider azure56 \
      --tiers w1s48,w2s48,w3s48 --effort high

**这不是一条难度轴，是拍照前设曝光。** 每步工作量不需要进发布网格去扫（那会让成本 ×3），
但必须先给每个「域 × 模型档次」定一个值，否则后面研究步数规律与机制影响时拿到的全是平线。

实测依据（2026-08-02 首轮断裂扫描，6 模型 × 6 格 = 33 个组合）：

    有信息（窗口内断裂）   8   24%
    地板（≤2 步就断）    13   39%
    天花板（窗口内不断）  12   36%

`ledger/w2s48` 与 `codetrace/w2s48` 对**全部 6 个模型**都是 0/6。76% 的算力产出平线。

## 为什么用 oneshot 而不是直接扫

`oneshot` 是失忆 + oracle 真前态，测的是**纯单步准确率** p（不含误差传播）。恒定 hazard 下
`B50 = ln0.5 / ln p`，所以一次短 oneshot 就能预测断裂点：

| 做法 | 每个候选档的成本 |
|---|---|
| 全扫看断裂 | 5 实例 × 48 步 = 240 次调用 |
| oneshot 标定 | 1 实例 × 24 步 = 24 次调用 |

⚠️ 这个预测有已知偏差：真实 hazard 未必恒定，所以预测的 B50 只用来排除天花板/地板，
不替代测量。

## 为什么必须报区间而不是点值（2026-08-04 的实测教训）

首轮把 `ledger` 的 `w3` 档标为「p̂=0.979，有信息，预测 33 步」，据此开了 150 步的正式测量。
真实结果：`ledger/w3s150` 上单步失败率 **0.0021 [0.0013, 0.0033]**（7,779 个观测步、16 次
首错），恒定 hazard 下 B50 ≈ **337 步**。预测 33、实际 337，差一个数量级。

原因不是 oneshot 臂有偏（1/48 与 16/7779 的 Fisher 检验 p=0.10，不显著），而是**48 个样本
在 q≈0.002 的量级上期望只有 0.1 次失败**——那一个失败几乎全是噪声。1/48 的 Wilson 区间是
失败率 [0.004, 0.109]，换算成 B50 是 **[6, 188] 步**：从地板一直跨到窗口外。这个区间的正确
读法是「不知道」，而工具当时把它读成了「33 步，有信息」。

所以现在：判定用**区间**而不是点值，区间跨越边界就报「样本不足」并给出所需样本量。
要把失败率定到 2 倍以内需要约 16 次失败事件，即 n ≈ 16/q̂ 个观测步。
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 有信息区间：断裂点要落在窗口内、又不能第 1-2 步就断。
INFORMATIVE = (3, 0.8)  # (最小 B50, 最大 B50 占窗口的比例)


def predict_q(eps: float, ops: float, mech_factor: float = 1.0) -> float:
    """从「每单位工作错误率」推一个格的单步失败率：`q = 1 - (1-eps*f)^ops`。

    这是 [跨任务不变量](../doc/cross-task-invariants-2026-08-04.md) §1「档位轴被工作量吸收」
    的用法——测一个档的 eps，其余档用工作量推，不必每档实测。但 2026-08-05 我用它连错两次，
    两个坑都必须写在这里：

    **坑一：`w` 要用 `ops_total`，不是 `changed_fields`。** 定律比较两个格的 eps，所以
    `changed/ops` 这个比例只要在两格相同就会约掉——life 是 0.26→0.27、weiqi 是 1.00→1.00，
    都约掉了；而 codetrace 是 **0.95→0.53**（赋值互相覆盖，加大 chain_depth 后最终 diff
    看不见中间操作），不约掉，于是预测偏低一个数量级。

    **坑二：带机制的格必须再乘机制因子。** §2 的结论是机制**不被吸收**（实测 eps 涨
    1.9–9.6x）。我曾只算工作量项就去预测一个带 `defer` 的格，差了 27 倍。

    改正两处后实测吻合：codetrace 从 `w2s200`（ops=4, q=0.0028）反解 eps=0.00070，
    推 ops=12 带 defer 的格得 q ∈ [0.016, 0.078]，实测 [0.016, 0.13]，重叠。

    ⚠️ `mech_factor` 目前只在 `life` 的 `event` 上实测过（1.9–9.6x），其余机制未测。
    没实测过就别当点值用——传一个区间的两端各推一次。
    """
    e = min(max(eps * mech_factor, 0.0), 1.0)
    return 1.0 - (1.0 - e) ** ops


def rate_bounds(rows: list[dict], launched: int) -> tuple[float, float, float]:
    """`(只看已完成的 q, 下界, 上界)`——批次没跑完时**必须**用这个，不能只看已完成的。

    ## 为什么（2026-08-05 连着被骗两次）

    `--stop-at-first-dev` 让一条 run 在首偏处停止，于是**完成时间与结果强相关**：
    第 2 步就断的 run 几秒就写盘，活到第 150 步的还在跑。所以在批次跑完之前统计，
    样本里挤满了早断的 run，q 被系统性**高估**。

    ⚠️ 跑满整窗的批次**没有**这个问题：所有 run 耗时相近，与何时断裂无关。
    这是早停开关独有的代价，用它就必须配这个读法。

    ## 边界怎么算（第一版算错了，这里是改正后的）

    分片是**串行**跑自己那几条 run 的：一个分片有 10 条时，同一时刻只有 1 条在飞，
    其余 9 条**还没开始**。所以：

    - **下界**成立且有用：假设所有未完成的 run 都跑满窗口 ⇒ `events / (risk + 未完成 × 窗口)`。
    - **上界只能取朴素值**：未开始的 run 可能第 1 步就断，它们对分母的贡献可以接近 0，
      所以已完成样本算出的 q 本身就是上界。

    第一版把上界写成 `events / (risk + 未完成 × 已完成里最长的那条)`，那**默认所有未完成的
    run 都已经在飞、且都至少活过那么久**——分片串行时完全不成立。实测被这个错误骗过：
    GLM 在 `ledger/w1s48` 上 24/100 完成时被算出「q ≤ 0.0084」，而同一档此前实测是 0.1125，
    差 13 倍。
    """
    if not rows:
        return (float("nan"),) * 3
    events = sum(1 for r in rows if r.get("first_dev") is not None)
    risk = sum(r["first_dev"] if r.get("first_dev") is not None else len(r["step_ok"])
               for r in rows)
    naive = events / max(risk, 1)
    pending = max(0, launched - len(rows))
    if not pending:
        return naive, naive, naive
    horizon = max(r.get("steps") or len(r["step_ok"]) for r in rows)
    return naive, events / (risk + pending * horizon), naive


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """失败率的 Wilson 95% 区间。事件数为 0 或极小时正态近似会给出负下界，Wilson 不会。"""
    if n <= 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def needed_steps(q: float, events: int = 16) -> float:
    """把失败率定到 2 倍以内所需的观测步数（≈ events / q）。"""
    return math.inf if q <= 0 else events / q


def predicted_b50(p: float) -> float:
    """恒定 hazard 下的断裂点。p>=1 时无穷大（天花板），p<=0 时 1（地板）。"""
    if p >= 1.0:
        return math.inf
    if p <= 0.0:
        return 1.0
    return math.log(0.5) / math.log(p)


def verdict(b_lo: float, b_hi: float, horizon: int) -> str:
    """按 B50 的**区间**判定。跨越边界一律「样本不足」——点值落在带内不代表知道它在带内。

    `b_lo`/`b_hi` 是 B50 区间的两端（由失败率区间反过来映射：失败率越高 B50 越小）。
    """
    lo, frac = INFORMATIVE
    ceil = frac * horizon
    if b_hi < lo:
        return "地板"
    if b_lo > ceil:
        return "天花板"
    if b_lo >= lo and b_hi <= ceil:
        return "有信息"
    return "样本不足"


def run_oneshot(domain: str, cell: str, args) -> dict:
    """跑一小段 oneshot，返回单步 p̂ 与预测断裂点。"""
    with tempfile.NamedTemporaryFile("r", suffix=".jsonl", delete=False) as fh:
        out = Path(fh.name)
    cmd = [
        sys.executable, str(Path(__file__).with_name("run.py")),
        "--domain", domain, "--cells", cell,
        "--model", args.model, "--provider", args.provider,
        "--instances", str(args.instances), "--reps", "1",
        "--arms", "oneshot", "--max-tokens", str(args.max_tokens),
        "--no-probe", "--out", str(out),
    ]
    if args.effort:
        cmd += ["--effort", args.effort]
    subprocess.run(cmd, check=False, capture_output=True, timeout=args.timeout)

    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    out.unlink(missing_ok=True)
    steps = [ok for r in rows for ok in r["step_ok"]]
    infra = sum(1 for r in rows if r.get("error"))
    pf = sum(len(r.get("parse_fail") or []) for r in rows)
    if not steps:
        return {"cell": cell, "p": float("nan"), "n": 0, "events": 0,
                "infra": infra, "parse_fail": pf}
    events = sum(1 for x in steps if not x)
    return {"cell": cell, "p": 1 - events / len(steps), "n": len(steps), "events": events,
            "infra": infra, "parse_fail": pf}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--tiers", required=True, help="候选档位，逗号分隔（如 w1s48,w2s48,w3s48）")
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", default="azure56")
    ap.add_argument("--effort", default=None, help="推理档位；`none` = 该部署不支持该参数")
    ap.add_argument("--instances", type=int, default=1, help="每档用几个实例（默认 1，够排除两端）")
    ap.add_argument("--horizon", type=int, default=48, help="正式测量打算用的步数窗口")
    ap.add_argument("--max-tokens", type=int, default=262144)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    print(f"标定 {a.model} × {a.domain}（oneshot 臂，窗口 {a.horizon} 步）\n")
    print(f"{'档位':16s} {'单步 p̂':>8s} {'步数':>5s} {'首错':>4s} {'预测 B50':>9s} "
          f"{'B50 95%CI':>16s} {'判定':>8s} {'还需步数':>9s} {'基础设施':>8s} {'格式失败':>8s}")
    results = []
    for cell in [c.strip() for c in a.tiers.split(",") if c.strip()]:
        r = run_oneshot(a.domain, cell, a)

        def fmt_b(v):
            return "∞" if v == math.inf else f"{v:.0f}"

        if not r["n"]:
            r.update(pred_b50=None, b50_ci=None, verdict="无数据", need=None)
            print(f"{cell:16s} {'-':>8s} {0:5d} {0:4d} {'-':>9s} {'-':>16s} "
                  f"{r['verdict']:>8s} {'-':>9s} {r['infra']:8d} {r['parse_fail']:8d}")
            results.append(r)
            continue

        b = predicted_b50(r["p"])
        # 失败率区间 -> B50 区间：失败率越高 B50 越小，所以两端交换。
        q_lo, q_hi = wilson(r["events"], r["n"])
        b_lo, b_hi = predicted_b50(1 - q_hi), predicted_b50(1 - q_lo)
        r["pred_b50"] = None if b == math.inf else round(b, 1)
        r["b50_ci"] = [round(b_lo, 1), None if b_hi == math.inf else round(b_hi, 1)]
        r["verdict"] = verdict(b_lo, b_hi, a.horizon)
        # 「还需步数」按 16 次首错事件算；已经够了就不提。
        need = needed_steps(1 - r["p"])
        r["need"] = None if r["events"] >= 16 else (None if need == math.inf else round(need))
        results.append(r)
        print(f"{cell:16s} {r['p']:8.4f} {r['n']:5d} {r['events']:4d} {fmt_b(b):>9s} "
              f"{'[' + fmt_b(b_lo) + ', ' + fmt_b(b_hi) + ']':>16s} {r['verdict']:>8s} "
              f"{('-' if r['need'] is None else str(r['need'])):>9s} "
              f"{r['infra']:8d} {r['parse_fail']:8d}")

    good = [r for r in results if r["verdict"] == "有信息"]
    thin = [r for r in results if r["verdict"] == "样本不足"]
    print()
    if good:
        best = min(good, key=lambda r: abs(math.log(max(r["p"], 1e-9)) - math.log(0.97)))
        print(f"建议档位：**{best['cell']}**（单步 p̂={best['p']:.4f}，预测断裂点 "
              f"{best['pred_b50']} 步，区间 {best['b50_ci']}）")
    elif thin:
        print("没有档能判定，但也没有档被排除——以下几档只是**样本不足**，加样本还有救：")
        for r in thin:
            print(f"  {r['cell']}: 现在 {r['events']} 次首错 / {r['n']} 步，"
                  f"B50 区间 {r['b50_ci']}；要判定还需约 {r['need']} 步")
        print("不要照点值开正式测量——实测过一次，预测 33 步、真实 337 步。")
    else:
        print("所有候选档都被**确信地**排除在有信息区间之外（地板或天花板）。")
        print("要么再插一档（当前候选之间跨度太大），要么该域对这个模型整体过易/过难。")
    print("\n注：判定按 B50 的**区间**，不按点值。q≈0.002 的格上 48 步期望只有 0.1 次失败，"
          "\n    那个量级的点值是噪声——见模块文档里 2026-08-04 的实测教训。")

    if a.json_out:
        Path(a.json_out).write_text(
            json.dumps({"model": a.model, "domain": a.domain, "horizon": a.horizon,
                        "tiers": results}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
