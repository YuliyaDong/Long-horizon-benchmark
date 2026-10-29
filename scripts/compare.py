#!/usr/bin/env python3
"""稳定的模型比较：以「每步准确率」为主量，配对比较 + 置信区间 + 拒绝在删失格排名。

为什么不用「全对前缀」直接排名：前缀近似几何分布，SD ≈ 均值，**CV≈1 是这个统计量的
固有性质**，不是模型不稳定。实测（gol 6×6/20，各 5 次）：

    gpt-5.6-sol  前缀 [20,10,20,5,20]  CV=0.42   每步准确率 0.92±0.14  CV=0.15
    gpt-5-mini   前缀 [5,0,18,12,5]    CV=0.79   每步准确率 0.66±0.34  CV=0.51

前缀区间完全重叠、无法排名；准确率把 CV 压低 3 倍且排序清晰。所以：
**p̂ 是测量量，H 是派生量**（H_pred@k = ln k / ln p̂），而实测 H 与 H_pred 的比值才是
self-conditioning 的强度。

  python scripts/compare.py --results results/runs-*.jsonl --cells life/w2s24
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 区间：小样本下比正态近似可靠。"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def load(patterns: list[str]) -> list[dict]:
    out = []
    for pat in patterns:
        for f in glob.glob(pat):
            if "mock" in f:
                continue
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                cfg = r.get("config")
                if not cfg or cfg.get("model") == "mock":
                    continue
                obs = len(r["step_ok"])
                if obs == 0:
                    continue
                pf = sorted(set(r.get("parse_fail") or []))
                # 关键：只有**孤立**的格式失败才算测量噪声可以剔除。
                # 持续性的格式崩塌（>=3 连续，或超过 25% 的步）是模型在该长度上的
                # 真实失效模式——把它当噪声剔除会把崩塌洗成 p̂=1.000。
                collapse_at = None
                run_len = 0
                for i in range(1, obs + 1):
                    if i in pf:
                        run_len += 1
                        if run_len >= 3:
                            collapse_at = i - run_len + 1
                            break
                    else:
                        run_len = 0
                if collapse_at is None and len(pf) > 0.25 * obs:
                    collapse_at = pf[0]
                if collapse_at is not None:
                    graded = [ok for i, ok in enumerate(r["step_ok"], 1) if i < collapse_at]
                    graded.append(False)  # 崩塌那一步计为失败
                else:
                    graded = [ok for i, ok in enumerate(r["step_ok"], 1) if i not in pf]
                out.append(
                    {
                        "model": cfg["model"],
                        "cfg": r.get("config_id", "?"),
                        "derive": bool(cfg.get("derive")),
                        "thinking": cfg.get("thinking"),
                        # 关键：必须用**格名**，不能用步数。三级阶梯刻意固定步数、
                        # 只变每步工作量，用 category/steps 做键会把 w1/w2/w3 以及
                        # 全部机制格（medium / medium_defer / ...）合并成一行。
                        "cell": f"{r['category']}/{r.get('cell') or r['steps']}",
                        "inst": r["instance_id"],
                        "incomplete": obs < r["steps"],
                        "fmt_collapse": collapse_at,
                        "steps_obs": obs,
                        "k_ok": sum(graded),
                        "n": len(graded),
                        "prefix": (r["first_dev"] - 1) if r["first_dev"] is not None else obs,
                        "tok": (r["usage"].get("completion_tok", 0) + r["usage"].get("reasoning_tok", 0)) / obs,
                    }
                )
    return out


def paired_ci(d: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float]:
    """配对差值的自助 95% 区间，抽样单位是**实例**（确定性 seed，可复现）。"""
    if not d:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = np.asarray(d)[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def h_pred(p: float, k: float = 0.5) -> float:
    if p <= 0:
        return 0.0
    if p >= 1:
        return float("inf")
    return math.log(k) / math.log(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", "--runs", dest="results", nargs="+",
                    default=["results/runs-*.jsonl"], help="输入结果文件（可 glob）")
    ap.add_argument("--cells", "--cell", dest="cells", default=None,
                    help="只看某些格，逗号分隔，例 life/w2s24")
    ap.add_argument("--derive", action="store_true", help="只看显式推导臂")
    a = ap.parse_args()

    rows = load(a.results)
    if a.cells:
        want = {c for c in a.cells.split(",") if c}
        rows = [r for r in rows if r["cell"] in want]
    if a.derive:
        rows = [r for r in rows if r["derive"]]

    # ---- 每模型每格：p̂ + Wilson CI；H 派生 ----
    g: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        g[(r["cell"], r["model"], r["derive"], str(r["thinking"]))].append(r)

    print("## 每步准确率（主量）与派生地平线\n")
    print(f"{'格':24} {'model':16} {'derive':6} runs 步数  p̂     95%CI          H_pred@50  前缀(观测)      tok/步")
    stats = {}
    for k, v in sorted(g.items()):
        K = sum(x["k_ok"] for x in v)
        N = sum(x["n"] for x in v)
        p = K / N if N else float("nan")
        lo, hi = wilson(K, N)
        prefs = [x["prefix"] for x in v]
        inc = sum(x["incomplete"] for x in v)
        col = sum(1 for x in v if x["fmt_collapse"])
        stats[k] = dict(p=p, lo=lo, hi=hi, n=N, runs=len(v), prefs=prefs)
        mark = "†" if inc else ("✖" if col else " ")
        print(
            f"{k[0]:24} {k[1]:16} {str(k[2]):6} {len(v):4}{mark}{N:4}  {p:.3f} [{lo:.2f},{hi:.2f}]  "
            f"{h_pred(p):9.1f}  {str(sorted(prefs)):15} {np.mean([x['tok'] for x in v]):.0f}"
        )

    # ---- 配对比较：同一实例上比，去掉实例难度异质性 ----
    print("\n## 配对比较（同实例、同格；只在动态区间内排名）\n")
    for cell in sorted({k[0] for k in stats}):
        models = sorted({k[1] for k in stats if k[0] == cell})
        if len(models) < 2:
            continue
        per: dict[str, dict[str, tuple[int, int]]] = defaultdict(dict)
        for r in rows:
            if r["cell"] != cell:
                continue
            kk, nn = per[r["model"]].get(r["inst"], (0, 0))
            per[r["model"]][r["inst"]] = (kk + r["k_ok"], nn + r["n"])
        print(f"### {cell}")
        for i, m1 in enumerate(models):
            for m2 in models[i + 1 :]:
                shared = set(per[m1]) & set(per[m2])
                if not shared:
                    continue
                d = [per[m1][s][0] / per[m1][s][1] - per[m2][s][0] / per[m2][s][1] for s in shared]
                wins = sum(1 for x in d if x > 0)
                ties = sum(1 for x in d if x == 0)
                # 判定必须看区间，不能看点估计：裸 |Δp̂|>0.05 阈值在 3 个共享实例上
                # 也会喊"更强"。按**实例**重采样（配对设计里实例才是抽样单位）。
                lo_d, hi_d = paired_ci(d)
                if len(shared) < 3 or not (lo_d > 0 or hi_d < 0):
                    verdict = "无法区分"
                else:
                    verdict = f"{m1} 更强" if np.mean(d) > 0 else f"{m2} 更强"
                print(
                    f"  {m1:16} vs {m2:16} 共享实例={len(shared)} "
                    f"Δp̂={np.mean(d):+.3f} [{lo_d:+.3f},{hi_d:+.3f}] 胜/平={wins}/{ties}  ⇒ {verdict}"
                )
        # 删失警告
        for m in models:
            key = [k for k in stats if k[0] == cell and k[1] == m]
            for k in key:
                s = stats[k]
                if s["p"] > 0.98 or s["p"] < 0.02:
                    print(f"  ⚠ {m} 在此格已{'触顶' if s['p']>0.9 else '触底'}（p̂={s['p']:.2f}）——该格不产生有效排名")
        print()


if __name__ == "__main__":
    main()
