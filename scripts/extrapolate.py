#!/usr/bin/env python3
r"""从短程数据能不能外推长程地平线？——一条有实用价值的 step 规律，样本外检验。

  python scripts/extrapolate.py --results results/breakage-gpt-v7.jsonl

## 为什么这是要问的问题

跑 150 步的 run 很贵（v7 一轮 36,000 次调用）。若能用前 K 步的数据预测 `S(150)`，
基准的成本就塌下来一个量级。但「能不能外推」取决于 hazard 的形状：

- **恒定 hazard**（几何模型）：`S(k) = p^k`，测出 p 就外推得了，这是
  2509.09677 的 Proposition 1 的立论基础。
- **递增 hazard**：常数 q 是深度平均，对浅处太高、对深处太低。

所以这个脚本不是在拟合曲线，是在检验**哪个模型能外推**，以及外推能省多少。

## 实测结论：偏差方向随阈值翻转，两个模型各有胜场

| 目标 | `geom` 的 预测/实测 中位 | `geom` \|log\| | `weib` \|log\| | 谁更准 |
|---|---:|---:|---:|---|
| `B90`（何时开始见到失败） | **0.65**（低估 1.5x） | 0.426 | **0.156** | Weibull，压倒性 |
| `B50` | 1.08 | 0.175 | **0.140** | Weibull，略胜 |
| `B10`（何时基本全废） | 1.05 | **0.170** | 0.258 | **geom 反而更准** |

机制是同一个：把恒定 hazard 拟到递增样本上，q 是**深度平均**——对浅处太高、对深处太低，
于是它把早期阈值推早、晚期阈值推晚。而 Weibull 抓住了早期行为，但它的幂律尾在深处
外推过头（B10 上最坏 0.38x）。

**所以选模型要看你关心哪个阈值**：问「什么时候开始出错」用形状拟合；
问「什么时候基本全废」简单的几何模型反而更稳。

## 做法

对每个「模型 × 格 × 臂」组，只用**前 K 步**的观测（K < 窗口）拟合两个模型：

1. `geom`：常数 hazard，`q̂ = 前 K 步的首错数 / 前 K 步的在险步数`
2. `weib`：Weibull，只用前 K 步的事件与删失（K 步时仍存活的按右删失处理）

再各自预测窗口末端的 `S(H)`，与**实测的 KM 值**比。误差按绝对差报。

⚠️ 两个必须小心的地方：

- **前 K 步的删失必须当删失**。把「活过 K 步」当成「活到 K 步就没了」会把两个模型都
  搞坏，而且方向不同——那样比出来的胜负没有意义。
- **只用有足够事件的组**。前 K 步事件太少时两个模型都在拟合噪声；实测 K=25 时
  `ledger/w3s150` 只有 1–2 个事件，那种组报出来的差异全是抖动，所以默认要求 ≥8 个。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.breakage import group, load, observed, survival
from scripts.hazard import M_GRID_HI, M_GRID_LO, weibull_nll

MIN_EVENTS = 8


def truncate(records: list[tuple[int, int, bool]], k: int) -> list[tuple[int, int, bool]]:
    """把观测截到前 k 步：k 步内没断的一律按**右删失于 k**处理。

    这一步是整个检验的关键。若把存活者当成「在第 k 步失败」，`geom` 的 q 会暴涨、
    Weibull 的 λ 会塌掉，两个模型都被同一个错误污染，比较就没有意义了。
    """
    out = []
    for pre, seen, broke in records:
        if broke and pre + 1 <= k:
            out.append((pre, min(seen, k), True))
        else:
            out.append((min(pre, k), min(seen, k), False))
    return out


def fit_geom(records: list[tuple[int, int, bool]]) -> float:
    """常数 hazard 的每步失败率：首错数 / 在险步数（在险步 = 每条 run 数到它的终点）。"""
    events = sum(1 for _p, _s, b in records if b)
    risk = sum(pre + (1 if broke else 0) for pre, _s, broke in records)
    return events / max(risk, 1)


def fit_weibull(records: list[tuple[int, int, bool]], horizon: int) -> tuple[float, float]:
    grid_m = np.linspace(M_GRID_LO, M_GRID_HI, 120)
    grid_l = np.linspace(1.0, horizon * 8, 320)
    best = (1e18, 1.0, 1.0)
    for m in grid_m:
        for lam in grid_l:
            v = weibull_nll(m, lam, records)
            if v < best[0]:
                best = (v, m, lam)
    return best[1], best[2]


def surv(kind: str, params, h: float) -> float:
    if kind == "geom":
        return (1.0 - params) ** h
    m, lam = params
    return math.exp(-((h / lam) ** m))


def predicted_bp(kind: str, params, cap: int, level: float = 0.5) -> float:
    """预测的 `B_level`：曲线跌破 level 的步。超过 cap 报 cap+0.5（与 breakage 口径一致）。

    `B90`（早期阈值）比 `B50` 早，所以同一个 K 相当于看穿了它更多倍——按规律一
    （误差由 `K / B_target` 决定），B90 应当更好外推、B10 更差。这个函数让那条预测可检验。
    """
    if kind == "geom":
        q = params
        if q <= 0:
            return cap + 0.5
        b = math.log(level) / math.log(1.0 - q)
    else:
        m, lam = params
        b = lam * ((-math.log(level)) ** (1.0 / m))
    return min(b, cap + 0.5)


def predicted_b50(kind: str, params, cap: int) -> float:
    """向后兼容的别名（回归测试用）。"""
    return predicted_bp(kind, params, cap, 0.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--fit-at", default="25,50",
                    help="用前多少步拟合（逗号分隔）；预测目标是各组自己的窗口末端")
    ap.add_argument("--min-events", type=int, default=MIN_EVENTS)
    ap.add_argument("--target", type=float, default=0.5,
                    help="外推哪个阈值：0.9=B90（早期）/ 0.5=B50 / 0.1=B10（晚期）")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    rows = load(a.results)
    ks = [int(x) for x in a.fit_at.split(",") if x.strip()]
    out = []
    # 预测目标是 **B50**，不是 S(窗口末端)。后者在这批数据上被地板压平——多数组的实测
    # S(150)=0.000，于是任何正的预测都算「高估」，两个模型的差别被压掉。B50 是步数、
    # 不贴边界，而且正是「这个模型能撑多少步」这个实用问题本身。
    print(f"{'model':12s}{'臂':19s}{'域/格':22s}{'K':>4s}{'K内事件':>7s}"
          f"{'实测B*':>8s}{'geom':>7s}{'倍数':>7s}{'weib':>7s}{'倍数':>7s}{'m̂':>6s}")
    for (model, task, arm), runs in sorted(group(rows).items()):
        horizon = max(r["steps"] for r in runs)
        recs = [observed(r, format_aware=False) for r in runs]
        curve = survival(recs, horizon)
        below = np.nonzero(curve < a.target)[0]
        actual = float(below[0] + 1) if below.size else horizon + 0.5
        for k in ks:
            if k >= horizon:
                continue
            tr = truncate(recs, k)
            ev = sum(1 for _p, _s, b in tr if b)
            if ev < a.min_events:
                continue
            q = fit_geom(tr)
            m, lam = fit_weibull(tr, horizon)
            bg = predicted_bp("geom", q, horizon, a.target)
            bw = predicted_bp("weib", (m, lam), horizon, a.target)
            out.append({"model": model, "arm": arm, "task": task, "K": k, "events_in_K": ev,
                        "horizon": horizon, "actual_b50": actual, "geom_b50": bg,
                        "weib_b50": bw, "q": q, "m": m, "lam": lam,
                        "actual_surv_end": float(curve[-1])})
            print(f"{model:12s}{arm:19s}{task:22s}{k:4d}{ev:7d}"
                  f"{actual:8.0f}{bg:7.0f}{bg/actual:7.2f}{bw:7.0f}{bw/actual:7.2f}{m:6.2f}")

    if out:
        # 误差按**倍数**看（B50 是步数，绝对差在不同量级上不可比）
        gr = np.array([r["geom_b50"] / r["actual_b50"] for r in out])
        wr = np.array([r["weib_b50"] / r["actual_b50"] for r in out])
        print(f"\n=== 汇总（{len(out)} 个组×K 组合）===")
        print(f"  geom  预测/实测 倍数：中位 {np.median(gr):.2f}，范围 [{gr.min():.2f}, {gr.max():.2f}]")
        print(f"  weib  预测/实测 倍数：中位 {np.median(wr):.2f}，范围 [{wr.min():.2f}, {wr.max():.2f}]")
        gl = np.abs(np.log(gr)); wl = np.abs(np.log(wr))
        print(f"  |log 倍数| 平均：geom {gl.mean():.3f}  weib {wl.mean():.3f}"
              f"   → Weibull 更准的组合 {int((wl < gl).sum())}/{len(out)}")
        rising = np.array([r["m"] > 1.15 for r in out])
        # ⚠️ 偏差的**方向随阈值翻转**，所以这里不能写「递增 hazard 下应当高估」。
        # 把恒定 hazard 拟到递增样本上，得到的 q 是深度平均：对浅处太高、对深处太低，
        # 于是它把**早期阈值推早**（B90 实测倍数中位 0.65）、把**晚期阈值推晚**（B10 是 1.05）。
        if rising.any():
            print(f"  m̂>1.15 的组合上 geom 的倍数中位 {np.median(gr[rising]):.2f}"
                  f"（>1 = 高估、<1 = 低估；方向随阈值翻转，见模块文档）")
        if (~rising).any():
            print(f"  m̂≤1.15 的组合上 geom 的倍数中位 {np.median(gr[~rising]):.2f}")

        # 外推误差该按 **K / 实测 B50** 来看，不是按 K 的绝对值：同样看 50 步，
        # 对 B50=13 的格是看完了 3.8 倍，对 B50=118 的格只看了 0.42 倍，两者不可比。
        # 归一化必须用**这次的目标阈值**，不是恒定的 B50：目标换成 B90 时同一个 K
        # 相当于看穿了更多倍，而规律一说的正是「误差由这个比例决定」。
        frac = np.array([r["K"] / r["actual_b50"] for r in out])
        tgt = f"B{int(round(a.target*100))}"
        print(f"\n=== 外推误差 vs 「看到了 {tgt} 的几成」===")
        print(f"{'K/'+tgt+' 区间':16s}{'组合数':>6s}{'geom |log|':>12s}{'weib |log|':>12s}")
        for lo, hi, lbl in ((0.0, 0.75, "<0.75（外推）"), (0.75, 1.5, "0.75–1.5"),
                            (1.5, 1e9, ">1.5（已看穿）")):
            sel = (frac >= lo) & (frac < hi)
            if sel.any():
                print(f"{lbl:16s}{int(sel.sum()):6d}{gl[sel].mean():12.3f}{wl[sel].mean():12.3f}")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
        print(f"-> {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
