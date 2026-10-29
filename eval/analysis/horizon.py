"""地平线拟合、生存/hazard 分析、投票去相关系数、bootstrap。

一条 run 给一整条生存曲线（spec §5.1）：从"全对前缀长度"即可读出所有前缀的全对率，
因此步数扫描不额外花钱。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def allcorrect_curve(prefixes: list[int], steps: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (s 数组, 在 s 步全对的比例)。prefixes = 每条 run 的全对前缀长度。"""
    s = np.arange(1, steps + 1)
    p = np.array([np.mean([1.0 if x >= si else 0.0 for x in prefixes]) for si in s])
    return s, p


def fit_horizon(
    prefixes: list[int], steps: int, k: float = 0.5, beta: float | None = None
) -> float:
    """固定/自由斜率 logistic：P(全对 s 步) = σ(β·(logH − log s))，H 作为参数学出。

    beta=None 时联合拟合斜率（β 网格 × logH 三分搜索）；给定 beta 则固定斜率
    （METR 的做法：交叉验证下固定斜率 logistic 最优，斜率跨模型共享）。
    返回 H@k：使 P = k 的步数。
    """
    if not prefixes:
        return float("nan")
    ss = np.repeat(np.arange(1, steps + 1, dtype=float), len(prefixes))
    pf = np.tile(np.array(prefixes, dtype=float), steps)
    yy = (pf >= ss).astype(float)
    logs = np.log(ss)

    def nll(logH: float, b: float) -> float:
        p = 1.0 / (1.0 + np.exp(-b * (logH - logs)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return float(-np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p)))

    def best_logH(b: float) -> tuple[float, float]:
        lo, hi = math.log(0.3), math.log(steps * 30)
        for _ in range(60):  # 三分搜索（对 logH 凸）
            a1, a2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if nll(a1, b) < nll(a2, b):
                hi = a2
            else:
                lo = a1
        m = (lo + hi) / 2
        return nll(m, b), m

    if beta is None:
        cands = [(best_logH(b), b) for b in np.linspace(0.4, 5.0, 24)]
        (_, logH), beta = min(cands, key=lambda x: x[0][0])
    else:
        _, logH = best_logH(beta)
    return float(np.exp(logH - math.log(k / (1 - k)) / beta))


def fit_slope(prefixes: list[int], steps: int) -> float:
    """返回联合拟合出的斜率 β（用于跨模型共享斜率时的先行估计）。"""
    ss = np.repeat(np.arange(1, steps + 1, dtype=float), len(prefixes))
    pf = np.tile(np.array(prefixes, dtype=float), steps)
    yy = (pf >= ss).astype(float)
    logs = np.log(ss)

    def nll_at(b):
        lo, hi = math.log(0.3), math.log(steps * 30)
        for _ in range(50):
            a1, a2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            f = lambda x: -np.sum(  # noqa: E731
                yy * np.log(np.clip(1 / (1 + np.exp(-b * (x - logs))), 1e-9, 1 - 1e-9))
                + (1 - yy) * np.log(np.clip(1 - 1 / (1 + np.exp(-b * (x - logs))), 1e-9, 1 - 1e-9))
            )
            if f(a1) < f(a2):
                hi = a2
            else:
                lo = a1
        b_lo = (lo + hi) / 2
        p = np.clip(1 / (1 + np.exp(-b * (b_lo - logs))), 1e-9, 1 - 1e-9)
        return float(-np.sum(yy * np.log(p) + (1 - yy) * np.log(1 - p)))

    return float(min(np.linspace(0.4, 5.0, 24), key=nll_at))


def horizon_nonparam(prefixes: list[int], steps: int, k: float = 0.5) -> int:
    """非参数 H@k：全对率仍 ≥ k 的最大步数（0 表示第一步就低于阈值）。"""
    s, p = allcorrect_curve(prefixes, steps)
    ok = [int(si) for si, pi in zip(s, p) if pi >= k]
    return max(ok) if ok else 0


def hazard(prefixes: list[int], steps: int) -> np.ndarray:
    """逐步条件失败率 h(t) = P(第 t 步错 | 前 t−1 步全对)。"""
    out = np.full(steps, np.nan)
    for t in range(1, steps + 1):
        at_risk = [x for x in prefixes if x >= t - 1]
        if not at_risk:
            continue
        fail = sum(1 for x in at_risk if x == t - 1)
        out[t - 1] = fail / len(at_risk)
    return out


@dataclass
class WeibullFit:
    k: float
    lam: float
    ll: float
    ll_exp: float

    @property
    def verdict(self) -> str:
        d = 2 * (self.ll - self.ll_exp)  # 似然比（1 自由度）
        if d < 3.84:
            return "恒定 hazard 不可拒绝"
        return "hazard 递减（k<1）" if self.k < 1 else "hazard 递增（k>1）"


def fit_weibull(prefixes: list[int], steps: int) -> WeibullFit:
    """离散生存数据的 Weibull 拟合（右删失：全对到底的 run 视为删失）。

    S(t) = exp(−(t/λ)^k)；k<1 递减、k>1 递增（self-conditioning 的预测方向）。
    """
    ev = [(x + 1, True) for x in prefixes if x < steps]  # 第 x+1 步失败
    ce = [(steps, False) for x in prefixes if x >= steps]
    data = ev + ce
    if not ev:
        return WeibullFit(float("nan"), float("nan"), 0.0, 0.0)

    def nll(k: float, lam: float) -> float:
        if k <= 0 or lam <= 0:
            return 1e18
        tot = 0.0
        for t, is_ev in data:
            if is_ev:
                s_prev = math.exp(-(((t - 1) / lam) ** k)) if t > 1 else 1.0
                s_now = math.exp(-((t / lam) ** k))
                tot -= math.log(max(s_prev - s_now, 1e-12))
            else:
                tot -= -((t / lam) ** k)
        return tot

    best = (1e18, 1.0, 1.0)
    for k in np.linspace(0.3, 3.0, 55):
        for lam in np.linspace(0.5, steps * 4, 90):
            v = nll(k, lam)
            if v < best[0]:
                best = (v, k, lam)
    _, k, lam = best
    best_exp = min(((nll(1.0, lam), lam) for lam in np.linspace(0.5, steps * 4, 200)))
    return WeibullFit(k, lam, -best[0], -best_exp[0])


def rho_vote(sample_ok: list[list[bool]]) -> float:
    """投票去相关系数 ρ：同一步内两次独立采样"同时出错"的相关性。

    ρ = (P(两次都错) − q²) / (q(1−q))，q = 单次错误率。
    ρ≈0 ⇒ 投票有效、地平线可按 Θ(s ln s) 买；ρ 大 ⇒ 冗余无效、地平线是硬上限。
    """
    pairs_both, pairs_tot, err, tot = 0, 0, 0, 0
    for oks in sample_ok:
        n = len(oks)
        errs = [not o for o in oks]
        err += sum(errs)
        tot += n
        for i in range(n):
            for j in range(i + 1, n):
                pairs_tot += 1
                if errs[i] and errs[j]:
                    pairs_both += 1
    if not tot or not pairs_tot:
        return float("nan")
    q = err / tot
    if q in (0.0, 1.0):
        return float("nan")
    return (pairs_both / pairs_tot - q * q) / (q * (1 - q))


def bootstrap_ci(
    prefixes: list[int], steps: int, k: float = 0.5, n: int = 300, seed: int = 0, beta: float | None = None
):
    rng = np.random.default_rng(seed)
    arr = np.array(prefixes)
    beta = beta if beta is not None else fit_slope(prefixes, steps)
    vals = [
        fit_horizon(list(rng.choice(arr, size=len(arr), replace=True)), steps, k, beta=beta)
        for _ in range(n)
    ]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def h_pred(p_step: float, k: float = 0.5) -> float:
    """独立误差基线 H_pred@k = ln k / ln p（Sinha et al. Proposition 1）。"""
    if not 0 < p_step < 1:
        return float("inf") if p_step >= 1 else 0.0
    return math.log(k) / math.log(p_step)
