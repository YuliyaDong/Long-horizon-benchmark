#!/usr/bin/env python3
"""Hazard 形状：长程执行的失败率随步数**恒定**还是**递增**？

  python scripts/hazard.py --results results/breakage-all.jsonl --out doc/figures/hazard.png

这是「step scaling 规律」本身的问题，也是整条路线的理论分叉点：

- **恒定 hazard** ⇒ 生存曲线是几何分布 `S(k) = p^k`，地平线完全由单步准确率决定
  （2509.09677 的 Proposition 1 就建立在这个假设上，`H_s = ln s / ln p`）。
- **递增 hazard** ⇒ 走得越久越容易错。self-conditioning 预测的正是这个方向：
  模型条件在自己的历史上，历史里的错误让后续更容易错。

判据用 Weibull：`S(t) = exp(−(t/λ)^m)`，**m=1 恒定、m>1 递增、m<1 递减**。
对 m=1 做似然比检验（1 个自由度）。

## 两个必须处理的东西

**删失有两种。** 「跑满窗口没断」与「基础设施中途死掉」都是右删失，但后者的观测窗口更短。
把它们当成「在最后一步失败」会把 hazard 系统性抬高；`eval/analysis/horizon.fit_weibull`
只处理了前一种，所以这里自己算。

**异质性会把 hazard 往下压，不是往上。** 实例难度不同时，容易的实例更可能存活到后期，
于是**总体** hazard 随步数下降（frailty 效应）。所以如果在异质样本里仍然观测到
hazard 递增，那是**保守**的证据——真实的递增只会更强。

**但要小心「后期步骤本身更难」这个混淆**：某些域的单步工作量随轨迹增长（ledger 的
pending 队列会累积），那种递增来自任务而不是模型。`life` 每步都重扫全盘、单步工作量
基本恒定，是做这个检验最干净的域。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.breakage import group, load, observed


def empirical_hazard(records: list[tuple[int, int, bool]], horizon: int) -> np.ndarray:
    """h(k) = 在第 k 步失败 / 第 k 步仍在风险集中。

    风险集只含「前 k−1 步全对**且**第 k 步被观测到」的 run——被基础设施截断的 run
    在它消失之后不再进入分母。
    """
    out = np.full(horizon, np.nan)
    for i, k in enumerate(range(1, horizon + 1)):
        at_risk = sum(1 for pre, seen, _ in records if pre >= k - 1 and seen >= k)
        if not at_risk:
            continue
        died = sum(1 for pre, seen, broke in records if broke and pre == k - 1 and seen >= k)
        out[i] = died / at_risk
    return out


def weibull_nll(m: float, lam: float, records: list[tuple[int, int, bool]]) -> float:
    """离散 Weibull 的负对数似然，两种右删失都按各自的观测窗口计入。"""
    if m <= 0 or lam <= 0:
        return 1e18
    tot = 0.0
    for pre, seen, broke in records:
        if broke:                                   # 在第 pre+1 步失败
            t = pre + 1
            s_prev = math.exp(-(((t - 1) / lam) ** m)) if t > 1 else 1.0
            s_now = math.exp(-((t / lam) ** m))
            tot -= math.log(max(s_prev - s_now, 1e-12))
        else:                                       # 活到 seen 步仍未失败（含被截断）
            tot -= -((max(seen, 1) / lam) ** m)
    return tot


def fit_shape(records: list[tuple[int, int, bool]], horizon: int) -> dict:
    """网格 + 局部细化拟合 (m, λ)，并对 m=1 做似然比检验。"""
    events = sum(1 for _p, _s, b in records if b)
    if events < 3:
        return {"m": float("nan"), "lam": float("nan"), "events": events,
                "lr": float("nan"), "p": float("nan"), "verdict": "事件太少"}
    best = (1e18, 1.0, 1.0)
    for m in np.linspace(M_GRID_LO, M_GRID_HI, 155):
        for lam in np.linspace(0.5, horizon * 3, 120):
            v = weibull_nll(m, lam, records)
            if v < best[0]:
                best = (v, m, lam)
    _, m0, lam0 = best
    for _ in range(3):                              # 在最优点附近细化
        span_m, span_l = 0.15, max(1.0, lam0 * 0.15)
        for m in np.linspace(max(0.05, m0 - span_m), m0 + span_m, 25):
            for lam in np.linspace(max(0.1, lam0 - span_l), lam0 + span_l, 25):
                v = weibull_nll(m, lam, records)
                if v < best[0]:
                    best = (v, m, lam)
        _, m0, lam0 = best

    # m=1（恒定 hazard）下的最优 λ
    null = min((weibull_nll(1.0, lam, records), lam)
               for lam in np.linspace(0.5, horizon * 6, 600))
    lr = 2.0 * (null[0] - best[0])                  # >0 表示 Weibull 拟合更好
    # 卡方(1) 的上尾概率
    p = math.erfc(math.sqrt(max(lr, 0.0) / 2.0))
    if p >= 0.05:
        verdict = "恒定 hazard 不可拒绝"
    else:
        verdict = "hazard 递增" if m0 > 1 else "hazard 递减"
    if _at_boundary(m0):
        verdict = f"⚠️ m 落在搜索网格边界（{M_GRID_LO}–{M_GRID_HI}），估计不可信"
    return {"m": m0, "lam": lam0, "events": events, "lr": lr, "p": p, "verdict": verdict}


# m 的搜索网格。上界必须**宽到装得下真实的 m**，否则区间会被网格边界截断而看不出来：
# 实测 codetrace/w2b8s200 上 gpt-5.4 的 m̂≈3.5，而原先 `fit_pooled`/`shape_homogeneity`
# 的网格是 linspace(0.4, 3.0)，于是它的 95%CI 上界被印成正好 3.00 —— 那不是数据说的，
# 是网格的边。凡是最优点落在边界上都必须显式报告，见 `_at_boundary`。
M_GRID_LO, M_GRID_HI = 0.25, 8.0


def _at_boundary(m: float, tol: float = 1e-6) -> bool:
    """最优 m 落在网格边界上——说明网格太窄，估计值不可信。"""
    return abs(m - M_GRID_LO) < tol or abs(m - M_GRID_HI) < tol


# 平坦度自己要多少实例才稳？实测（codetrace/w3s200+defer 与 w4s200+defer，2026-08-05）：
# 6 个实例读出队列 1.72x / 1.99x，16 个实例是 1.19x / 1.51x —— 6 个实例把一个合格的格
# **误判成不合格**。反方向同样可能（把不平的读成平的），所以默认值必须够大。
FLATNESS_INSTANCES = 16


def _quartile_ratio(arr: np.ndarray) -> float:
    """按深度四分位的最大/最小比。`depth_flatness` 与 `mechanism_flatness` 共用。

    抽出来是为了能**直接单测**：给它一个前半密集、后半稀疏的序列，它必须报出 >1.25。
    一个只会在真实数据上报 1.0x 的检查，没法证明它拦得住该拦的东西（见
    `doc/eval-hardening-plan.md` §13 阳性对照那一节）。
    """
    n = arr.shape[1]
    if n < 8:
        return float("nan")
    quarters = [(0, n // 4 - 1), (n // 4, n // 2 - 1),
                (n // 2, 3 * n // 4 - 1), (3 * n // 4, n - 1)]
    vals = [arr[:, lo:hi + 1].mean() for lo, hi in quarters]
    lo_v, hi_v = min(vals), max(vals)
    if lo_v > 0:
        return float(hi_v / lo_v)
    # 某个四分位整段为 0 而别处不为 0 = **无穷不平**，不是「算不出来」。
    # 这两件事以前都返回 nan，而 nan 在本仓的别处表示生成失败。调用方写 `< 1.25`
    # 时两者碰巧都会被拒，但语义混着，早晚有个 `if not isnan(...)` 会把它放行。
    return float("inf") if hi_v > 0 else float("nan")


def depth_flatness(domain: str, cell: str, n_inst: int = FLATNESS_INSTANCES) -> float:
    """该格的**单步工作量随深度**的最大/最小比（按四分位）。

    hazard 形状只有在这个比值接近 1 时才可解释。否则测到的「递增」可能纯粹来自任务：
    实测 `weiqi/w4s48` 的每步变更字段数随深度 10.5 → 16.9（1.61x，盘面填满），
    而 `life/w2s48` 是 36.8 → 19.5（0.53x，盘面衰减）——两个方向相反的混淆。
    在这两个域上合并拟合会得到一个毫无意义的混合形状（实测 m=1.14）。

    平的格（实测）：`ledger/w3s150` 1.05x、`codetrace/w2s48` 1.06x、`s5perm/w2s48` 1.23x。
    不平的格：`life/w4s150` 2.75x、`weiqi/w4s48` 1.61x。
    """
    from eval.runner.cases import cases_for_cell

    try:
        per = [tr.changed for _r, _s, tr in cases_for_cell(domain, cell, n_inst)]
    except Exception:
        return float("nan")
    return _quartile_ratio(np.array(per, dtype=float))


def _is_mech_action(a: dict) -> bool:
    """这一步是不是**机制步**（而非普通动作）。各域的标记不同，所以按标记找，不按域名。

    - `codetrace`：普通步的键是 `('ops',)`，机制步（repeat/undo）没有 `ops`
    - `weiqi`/`othello`/`mines`/`life`：机制步带 `env` 键（环境自己动的那一手）

    认不出来时由调用方判断——`mechanism_flatness` 会在「全是」或「全不是」时区别处理，
    因为「每一步都是机制步」几乎总是判据用错了域，而不是真的每步都有机制。
    """
    if "env" in a:
        return True
    if "ops" in a:
        return False
    return not {"r", "c"} <= set(a)      # 纯坐标动作是普通步，不是机制步


def mechanism_flatness(domain: str, cell: str, n_inst: int = FLATNESS_INSTANCES) -> float:
    """**机制步密度**随深度的最大/最小比（按四分位）。含机制的格必须另外查这一项。

    `depth_flatness` 量的是每步改动字段数，它**看不见机制步的分布**。实测
    `codetrace/w2b8s200+loop`：改动字段的平坦度 1.01x（完全平），而它的失败几乎全部落在
    repeat 步上（24 次里 23 次，repeat 只占 30.3% 的步）。如果某个格的机制步密度随深度漂移，
    那么每步失败率也会随深度漂移，而字段平坦度会**放行**——形状就被污染了。

    该格上实测的机制密度是 0.287 / 0.313 / 0.315 / 0.304（1.10x，均匀），所以那次的递减
    hazard 不是这个原因造成的；但下一个含机制的格不会有人记得手查，所以变成代码。

    没有机制步的格返回 1.0（没有可漂移的东西）。
    """
    from eval.runner.cases import cases_for_cell

    try:
        traces = [tr for _r, _s, tr in cases_for_cell(domain, cell, n_inst)]
    except Exception:
        return float("nan")
    mech = np.array([[1.0 if _is_mech_action(a) else 0.0 for a in tr.actions] for tr in traces])
    if mech.size == 0:
        return float("nan")
    frac = float(mech.mean())
    if frac == 0.0:
        return 1.0                                # 没有机制步 = 没有可漂移的东西
    if frac >= 0.999:
        # 每一步都被判成机制步 ⇒ **判据不适用于这个域**，不是「密度完美均匀」。
        # 先前 `"ops" not in a` 是 codetrace 专用的：weiqi/othello 的动作键是
        # ('c','r') / ('c','env','r')，于是 100% 被判成机制，比值恒为 1.00x，
        # 读起来像「完美平坦、没问题」。返回 nan，让调用方知道这里没测到东西。
        return float("nan")
    return _quartile_ratio(mech)


FLAT_LIMIT = 1.25


def binned_hazard(
    records: list[tuple[int, int, bool]], bins: tuple[tuple[int, int], ...]
) -> list[dict]:
    """按深度分箱的失败率，**不假设任何函数形式**。

    Weibull 的 m 是一个形状参数，要读懂它得先接受 Weibull 这个模型。分箱直接回答
    「第 1–25 步的每步失败率 vs 第 101–150 步的」，这是「幅度」这个问题的字面答案，
    也是唯一不依赖模型形式的读法。

    每箱的分母是**该箱内的风险步数**（run 在该步仍未失败且被观测到），分子是该箱内的失败数。
    这样删失与不同深度的样本量差异都被正确处理——直接对 run 计数会把活得久的 run 重复计入。

    ⚠️ **只能在组内用，不能把不同组合并**。合并会犯组成偏差：hazard 高的组在浅处主导风险集、
    hazard 低的组在深处主导，于是**合并**失败率随深度下降，即使每一组内部都在上升。
    实测过这个陷阱：把 9 组合并分箱得到 0.081 → 0.037 → 0.041（看着像递减），
    而组内拟合是 m=1.14（递增）。两者不矛盾，是同一个异质性效应的两面。
    """
    out = []
    for lo, hi in bins:
        risk = 0
        died = 0
        for pre, seen, broke in records:
            for k in range(lo, hi + 1):
                if pre >= k - 1 and seen >= k:      # 第 k 步仍在风险中
                    risk += 1
                    if broke and pre == k - 1:
                        died += 1
        rate = died / risk if risk else float("nan")
        out.append({"lo": lo, "hi": hi, "risk_steps": risk, "events": died, "rate": rate})
    return out


DEPTH_BINS = ((1, 12), (13, 24), (25, 48), (49, 100), (101, 150))


def shape_homogeneity(groups_recs: dict, horizons: dict) -> dict:
    """各组的 m 是不是同一个？**这是合并的前提，必须先检验。**

    「共享 m」只有在形状真的共享时才有意义。若各组形状不同，合并出来的那个 m 描述的是
    加权平均，不描述任何一组——2026-08-03 就这样把 `weiqi`(m≈1.9) 与 `life`(m≈0.7) 搅成
    1.14 并当成结论发出去过。深度平坦度筛掉了那次的**成因**（任务侧的深度趋势），
    但没有筛掉**症状**：即使所有组都平坦，形状仍可能因模型而异。2026-08-04 的 v7 正是
    这种情形——同一个格、同样平坦，`gpt-5.4` 是 1.86 [1.60,2.12]、`gpt-5.5` 是
    1.10 [0.92,1.30]，合并给出 1.43，而那个数两个模型都不符合。

    检验：2 × (共享 m 的 NLL − 各组自由 m 的 NLL) ~ 卡方(组数−1)。
    """
    keys = list(groups_recs)
    if len(keys) < 2:
        return {"lr": float("nan"), "p": float("nan"), "homogeneous": True, "per_group": {}}
    grid = np.linspace(M_GRID_LO, M_GRID_HI, 156)

    def nll_group(k: str, m: float) -> float:
        recs, h = groups_recs[k], horizons[k]
        return min(weibull_nll(m, lam, recs) for lam in np.linspace(0.5, h * 6, 240))

    per, free = {}, 0.0
    for k in keys:
        vals = np.array([nll_group(k, m) for m in grid])
        i = int(vals.argmin())
        inside = grid[vals <= vals[i] + 1.92]
        per[k] = {"m": float(grid[i]), "ci": (float(inside.min()), float(inside.max())),
                  "at_boundary": _at_boundary(float(grid[i]))
                  or _at_boundary(float(inside.max())) or _at_boundary(float(inside.min()))}
        free += float(vals[i])
    shared = min(sum(nll_group(k, m) for k in keys) for m in grid)
    lr = 2.0 * (shared - free)
    # 卡方(df) 上尾；df=1 用 erfc 精确，df>1 用 Wilson–Hilferty 近似
    df = len(keys) - 1
    if df == 1:
        p = math.erfc(math.sqrt(max(lr, 0.0) / 2.0))
    else:
        z = ((lr / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
        p = 0.5 * math.erfc(z / math.sqrt(2))
    return {"lr": lr, "p": p, "homogeneous": p >= 0.05, "per_group": per, "df": df}


def separability(groups_recs: dict, horizons: dict) -> dict | None:
    """`m` 能不能写成「模型因子 × 域因子」？——「step 强度是不是一个每模型的常数」的检验。

    这是本项目最初的研究问题：若每个模型有一个刻画「step 强度」的常数，那么把它乘上一个
    域的难度系数就该复现出各格的 hazard 形状。这里检验的正是这个乘性结构：

        满模型：   每个「模型 × 域」各自一个 m（`n_model × n_dom` 个参数）
        乘性模型： `m_ij = c · a_i · b_j`（`1 + (n_model-1) + (n_dom-1)` 个参数）

    似然比检验，`df = 满 − 乘性`。每组的 λ 一律当作 nuisance 参数各自最优化（与
    `fit_pooled` 一致——尺度不同不影响形状是否可分解）。

    只在网格是**完整**的（每个模型 × 每个域都有组）时做，否则乘性模型不可辨识。
    """
    keys = list(groups_recs)
    models = sorted({k[0] for k in keys})
    doms = sorted({k[1].split("/")[0] for k in keys})
    if len(models) < 2 or len(doms) < 2:
        return None
    cell = {(k[0], k[1].split("/")[0]): k for k in keys}
    if len(cell) != len(models) * len(doms):
        return None                        # 网格不全

    grid = np.linspace(M_GRID_LO, min(M_GRID_HI, 6.0), 221)
    prof = {}
    for c, k in cell.items():
        lams = np.linspace(1.0, horizons[k] * 8, 300)
        prof[c] = np.array([min(weibull_nll(m, lam, groups_recs[k]) for lam in lams)
                            for m in grid])

    full, mhat = 0.0, {}
    for c in cell:
        i = int(prof[c].argmin())
        full += float(prof[c][i]); mhat[c] = float(grid[i])

    def nll_at(c, m):
        return float(np.interp(m, grid, prof[c]))

    best = (float("inf"), None)
    for base in np.linspace(0.6, 3.0, 121):
        for am in np.linspace(0.3, 5.0, 191):
            for bd in np.linspace(0.3, 5.0, 191):
                tot, ok = 0.0, True
                for c in cell:
                    m = base * (am if c[0] == models[-1] else 1.0) \
                             * (bd if c[1] == doms[-1] else 1.0)
                    if not (grid[0] <= m <= grid[-1]):
                        ok = False
                        break
                    tot += nll_at(c, m)
                if ok and tot < best[0]:
                    best = (tot, (float(base), float(am), float(bd)))
    df = len(cell) - (1 + (len(models) - 1) + (len(doms) - 1))
    lr = 2.0 * (best[0] - full)
    if df <= 0:
        return None
    p = (math.erfc(math.sqrt(max(lr, 0.0) / 2.0)) if df == 1 else
         0.5 * math.erfc((((lr / df) ** (1 / 3) - (1 - 2 / (9 * df)))
                          / math.sqrt(2 / (9 * df))) / math.sqrt(2)))
    return {"m": {f"{c[0]}|{c[1]}": v for c, v in mhat.items()}, "lr": lr, "df": df, "p": p,
            "params": best[1], "separable": p >= 0.05, "models": models, "domains": doms}


def fit_pooled(groups_recs: dict, horizons: dict) -> dict:
    """**共享形状、分层尺度**：所有组共用一个 m，每组各自的 λ。

    单组只有 3–9 个失败事件，对 m=1 的检验几乎没有功效——27/30 组「不可拒绝」主要说明
    样本小，不说明 hazard 真的恒定。把事件合并、但允许每组难度不同（各自的 λ），
    才是能回答「hazard 形状」这个问题的估计量。

    ⚠️ 只在 `shape_homogeneity` 判定同质时才该读这个数。
    """
    keys = list(groups_recs)
    total_events = sum(1 for k in keys for _p, _s, b in groups_recs[k] if b)

    def nll_at(m: float) -> float:
        tot = 0.0
        for k in keys:
            recs, h = groups_recs[k], horizons[k]
            best = min(weibull_nll(m, lam, recs)
                       for lam in np.linspace(0.5, h * 6, 240))
            tot += best
        return tot

    grid = np.linspace(M_GRID_LO, M_GRID_HI, 63)
    vals = [nll_at(m) for m in grid]
    i = int(np.argmin(vals))
    lo_m = max(0.05, grid[max(0, i - 1)]); hi_m = grid[min(len(grid) - 1, i + 1)]
    fine = np.linspace(lo_m, hi_m, 41)
    fvals = [nll_at(m) for m in fine]
    j = int(np.argmin(fvals))
    m_hat, nll_hat = float(fine[j]), float(fvals[j])
    nll_one = nll_at(1.0)
    lr = 2.0 * (nll_one - nll_hat)
    p = math.erfc(math.sqrt(max(lr, 0.0) / 2.0))
    # 剖面似然 95% 区间：nll 上升 1.92 的两侧
    prof = sorted(zip(list(grid) + list(fine), vals + fvals))
    inside = [m for m, v in prof if v <= nll_hat + 1.92]
    return {"m": m_hat, "ci": (min(inside), max(inside)) if inside else (float("nan"),) * 2,
            "lr": lr, "p": p, "events": total_events, "groups": len(keys)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="doc/figures/hazard.png")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--min-events", type=int, default=3)
    ap.add_argument("--format-aware", action="store_true")
    a = ap.parse_args()

    rows = load(a.results)
    groups = group(rows)
    data = {}
    for key, runs in groups.items():
        horizon = max(r["steps"] for r in runs)
        recs = [observed(r, format_aware=a.format_aware) for r in runs]
        fit = fit_shape(recs, horizon)
        fit["horizon"] = horizon
        fit["n_runs"] = len(runs)
        fit["hazard"] = empirical_hazard(recs, horizon).tolist()
        data[key] = fit

    usable = {k: v for k, v in data.items() if v["events"] >= a.min_events}
    print(f"{len(groups)} 个「模型 × 格」组，其中 {len(usable)} 组的失败事件数 ≥ {a.min_events}\n")
    # 臂必须进表：换臂是**同格同模型**的对照（`hist` 对 `win8` 对 `relay`），
    # 不印出来的话两行看起来一模一样——2026-08-05 的 win8 对照里就是这样，
    # 两个 gpt-5.4 行只差一个不可见的臂。
    print(f"{'model':14s} {'臂':20s} {'域/格':24s} {'runs':>5s} {'事件':>4s} {'Weibull m':>10s} "
          f"{'LR':>7s} {'p':>7s} {'判定':>18s}")
    for (model, task, arm), d in sorted(usable.items()):
        print(f"{model:14s} {arm:20s} {task:24s} {d['n_runs']:5d} {d['events']:4d} {d['m']:10.2f} "
              f"{d['lr']:7.2f} {d['p']:7.3f} {d['verdict']:>18s}")

    if usable:
        ms = [d["m"] for d in usable.values()]
        inc = sum(1 for d in usable.values() if d["verdict"] == "hazard 递增")
        flat = sum(1 for d in usable.values() if d["verdict"].startswith("恒定"))
        dec = sum(1 for d in usable.values() if d["verdict"] == "hazard 递减")
        print(f"\n形状参数 m：中位 {np.median(ms):.2f}，范围 [{min(ms):.2f}, {max(ms):.2f}]")
        print(f"判定：递增 {inc} / 恒定不可拒绝 {flat} / 递减 {dec}")
        print("\n注：异质性（实例难度不同）会把总体 hazard 往**下**压，"
              "所以观测到递增是保守证据；\n"
              "    而某些域的单步工作量随轨迹增长（ledger 的 pending 队列），"
              "那种递增来自任务而非模型。")

    # 平坦度筛查：单步工作量随深度有趋势的格，hazard 形状不可解释
    print("\n=== 单步工作量随深度的平坦度（hazard 形状可解释性的前置条件）===")
    flat_ok = {}
    for (model, task, arm) in sorted(usable):
        dom, _, cell = task.partition("/")
        if task in flat_ok:
            continue
        r = depth_flatness(dom, cell)
        flat_ok[task] = r
    for task, r in sorted(flat_ok.items()):
        ok = r == r and r < FLAT_LIMIT
        print(f"  {task:24s} {r:5.2f}x  {'✓ 可解释' if ok else '✗ 任务本身随深度变难/变易，形状不可解释'}")
    clean = {k: v for k, v in usable.items()
             if flat_ok.get(k[1], float('nan')) < FLAT_LIMIT}
    if len(clean) < len(usable):
        print(f"\n  ⇒ 合并检验只用 {len(clean)}/{len(usable)} 个通过平坦度的组。"
              "把不平的格并进去会得到一个混合形状（实测 m=1.14 就是这么来的）。")

    # 合并检验：共享形状、分层尺度。**只在通过平坦度的格上做**——
    # 一个格都没通过时必须**不做**，而不是回落到全集：回落就等于把那个混合形状
    # （实测 m=1.14）当结论印出去，这正是 2026-08-03 那次错误结论的来源。
    if not clean:
        print("\n=== 合并检验：跳过 ===")
        print("  没有任何格通过平坦度筛查。在单步工作量随深度变化的格上估 hazard 形状，"
              "测到的是任务的深度趋势而不是模型的 self-conditioning。")
        print("  可用的平格（实测）：ledger/w3s150 1.05x、codetrace/w2s48 1.06x、s5perm/w2s48 1.23x。")
        usable = {}
    else:
        usable = clean
    if usable:
        recs_by = {}
        hz = {}
        for key, runs in groups.items():
            if key not in usable:
                continue
            recs_by[key] = [observed(r, format_aware=a.format_aware) for r in runs]
            hz[key] = max(r["steps"] for r in runs)
        # 合并之前先问「形状是不是同一个」。平坦度筛掉的是**任务侧**的深度趋势，
        # 但即使所有格都平坦，形状仍可能因模型而异——那时合并出来的 m 谁都不符合。
        homo = shape_homogeneity(recs_by, hz)
        pooled = fit_pooled(recs_by, hz)
        if not homo["homogeneous"]:
            print(f"\n=== 合并检验：拒绝合并（形状同质性 LR = {homo['lr']:.2f}, "
                  f"df = {homo['df']}, p = {homo['p']:.4f}）===")
            print("  各组的 m 不是同一个，所以「共享 m」描述的是加权平均、不描述任何一组。"
                  "\n  逐组报（这才是结论）：")
            for k, v in sorted(homo["per_group"].items()):
                verdict = ("hazard 递增" if v["ci"][0] > 1 else
                           "hazard 递减" if v["ci"][1] < 1 else "恒定不可拒绝")
                edge = "  ⚠️ 触网格边界，估计不可信" if v.get("at_boundary") else ""
                print(f"    {k[0]:13s}{k[2]:19s}{k[1]:24s} m = {v['m']:.2f} "
                      f"[{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]   {verdict}{edge}")
            print(f"  （若硬要合并会得到 m = {pooled['m']:.2f}——**不要报这个数**。）")
            pooled["homogeneous"] = False
        else:
            print(f"\n=== 合并检验（{pooled['groups']} 组、{pooled['events']} 个失败事件，"
                  f"共享 m、每组各自 λ；同质性 p = {homo['p']:.3f}）===")
            print(f"  m = {pooled['m']:.2f}  95%CI [{pooled['ci'][0]:.2f}, {pooled['ci'][1]:.2f}]"
                  f"   LR(m=1) = {pooled['lr']:.2f}   p = {pooled['p']:.4f}")
            if pooled["p"] < 0.05:
                print(f"  ⇒ {'hazard 递增' if pooled['m'] > 1 else 'hazard 递减'}"
                      f"（m={pooled['m']:.2f} 显著偏离 1）")
            else:
                print("  ⇒ 恒定 hazard 不可拒绝；区间宽度即当前样本能分辨的效应量")
            pooled["homogeneous"] = True
        # 可分解性：m = 模型因子 × 域因子？只在网格完整时做。
        sep = separability(recs_by, hz)
        if sep:
            print(f"\n=== `m` 是否可分解为「模型 × 域」（{len(sep['models'])}×"
                  f"{len(sep['domains'])} 网格，df = {sep['df']}）===")
            for mo in sep["models"]:
                vals = [(d, sep["m"].get(f"{mo}|{d}")) for d in sep["domains"]]
                txt = "  ".join(f"{d}={v:.2f}" for d, v in vals if v is not None)
                if len(vals) == 2 and all(v for _d, v in vals):
                    txt += f"   域间比值 {vals[-1][1]/vals[0][1]:.2f}x"
                print(f"  {mo:14s}{txt}")
            print(f"  LR(满 vs 乘性) = {sep['lr']:.2f}, p = {sep['p']:.4f}")
            print("  ⇒ " + ("交互不显著：m 可视为「模型因子 × 域因子」"
                            if sep["separable"] else
                            "**交互显著：m 不能写成「模型因子 × 域因子」** —— "
                            "「step 强度是一个每模型常数」这个说法不成立"))
            if sep["df"] == 1:
                print("  ⚠️ df=1：这个检验只有一个残差自由度，结论对单个格的 m 极敏感，"
                      "\n     要稳固需要 3x3 以上的网格。")
            pooled["separability"] = sep
        pooled["homogeneity"] = {k: v for k, v in homo.items() if k != "per_group"}
        pooled["per_group"] = {f"{k[0]}|{k[1]}": v for k, v in homo["per_group"].items()}
        data["__pooled__"] = pooled

    # 深度分箱，**分层**（组内算比值，再合并比值）——不依赖 Weibull 的幅度读法
    if usable:
        bins = tuple(b for b in DEPTH_BINS if b[0] <= max(hz.values() if hz else [48]))
        per_group = {}
        for key, runs in groups.items():
            if key not in usable:
                continue
            recs = [observed(x, format_aware=a.format_aware) for x in runs]
            per_group[key] = binned_hazard(recs, bins)
        print("\n=== 按深度分箱的每步失败率（分层：组内算，再合并比值）===")
        print("组内比值 = 该深度段的每步失败率 ÷ 该组首个有事件的深度段的失败率")
        print(f"{'深度段':>12s} {'有效组数':>8s} {'比值中位':>9s} {'比值范围':>16s} {'合并(有偏)':>11s}")
        # 合并列只作对照，说明组成偏差有多大
        allrecs = [r for key, runs in groups.items() if key in usable
                   for r in (observed(x, format_aware=a.format_aware) for x in runs)]
        pooled = binned_hazard(allrecs, bins)
        summary = []
        for i, (lo, hi) in enumerate(bins):
            ratios = []
            for key, rows_b in per_group.items():
                first = next((r for r in rows_b if r["events"]), None)
                cur = rows_b[i]
                if first and cur["risk_steps"] >= 20 and first["rate"] > 0:
                    ratios.append(cur["rate"] / first["rate"])
            if not ratios or not pooled[i]["risk_steps"]:
                continue
            med = float(np.median(ratios))
            summary.append({"lo": lo, "hi": hi, "n_groups": len(ratios), "median_ratio": med,
                            "pooled_rate": pooled[i]["rate"]})
            print(f"{f'{lo}–{hi}':>12s} {len(ratios):8d} {med:9.2f}x "
                  f"{f'[{min(ratios):.2f}, {max(ratios):.2f}]':>16s} {pooled[i]['rate']:11.3f}")
        print("\n注：「合并」那列是**有偏**的对照——hazard 高的组在浅处主导风险集、低的组在深处主导，")
        print("    所以合并失败率会随深度下降，即使组内在上升。要看幅度只能看分层的比值列。")
        data["__binned__"] = {"per_group_summary": summary, "pooled_biased": pooled}

    if a.json_out:
        Path(a.json_out).write_text(
            json.dumps({"|".join(k): v for k, v in data.items()}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"-> {a.json_out}")
    render(usable, Path(a.out))
    return 0


def render(data: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    if not data:
        print("没有可画的组")
        return
    tasks = sorted({k[1] for k in data})
    models = sorted({k[0] for k in data})
    cols = min(3, max(1, len(tasks)))
    rows_n = max(1, (len(tasks) + cols - 1) // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.2 * cols, 3.0 * rows_n), squeeze=False)
    palette = plt.get_cmap("tab10")
    color = {m: palette(i % 10) for i, m in enumerate(models)}

    for idx, task in enumerate(tasks):
        ax = axes[idx // cols][idx % cols]
        for (model, tk, _arm), d in sorted(data.items()):
            if tk != task:
                continue
            h = np.array(d["hazard"], dtype=float)
            x = np.arange(1, len(h) + 1)
            ok = ~np.isnan(h)
            # 逐步 hazard 很噪，画 5 步滑动平均看趋势；原始点用淡散点
            ax.plot(x[ok], h[ok], ".", ms=3, alpha=0.35, color=color[model])
            if ok.sum() >= 5:
                sm = np.convolve(np.nan_to_num(h[ok]), np.ones(5) / 5, mode="valid")
                ax.plot(x[ok][4:], sm, lw=1.6, color=color[model],
                        label=f"{model} (m={d['m']:.2f})")
        ax.set_title(task, fontsize=9)
        ax.set_xlabel("step", fontsize=8)
        ax.set_ylabel("hazard h(k)", fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=6, frameon=False)
    for j in range(len(tasks), rows_n * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Hazard shape: is per-step failure rate constant, or does it rise?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    print(f"-> {out_path}")


if __name__ == "__main__":
    raise SystemExit(main())
