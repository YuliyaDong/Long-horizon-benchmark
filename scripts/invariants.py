#!/usr/bin/env python3
"""跨任务不变量：把每步失败率按「每步工作量」归一，看什么东西跨域不动。

  python scripts/invariants.py --results results/breakage-all.jsonl results/breakage-gpt-v4.jsonl

断裂曲线只告诉我们「断在第几步」，而步是个跨域不可比的单位：`life` 一步重扫全盘改 30–40
个字段，`weiqi` 一步改 2 个。所以「A 域比 B 域难」这句话在步的单位下没有内容。这个脚本换一个
单位问同样的问题。

## 模型

一步全对，当且仅当该步要改的每个字段都对。若字段级错误近似独立、每个字段错的概率是 `eps`：

    p(一步全对) = (1 - eps)^w        w = 该步的变更字段数

`eps` 就是**每单位工作的错误率**。它把「每步多难」从「模型多可靠」里除掉了，于是不同域、
不同档位的数才可比。geometric MLE 处理右删失：断裂的 run 在第 `pre+1` 步贡献一个事件、
之前每步贡献一份存活；删失的 run 只在观测窗口内贡献存活。区间按**实例**聚类 bootstrap。

## 三个必须小心的地方

**w 要取在险窗口内的均值，不是整条 run 的。** 单步工作量随深度变化的域（`weiqi` 盘面填满
10.5 → 16.9、`life` 盘面衰减 36.8 → 19.5）上，失败多发生在早期，用全程均值会把 `life` 的
`eps` 抬高、把 `weiqi` 的压低。所以按 `cases_for_cell` 重放出该格的深度曲线，每条 run 只取
它实际活过的那一段。这正是 `hazard.depth_flatness` 那个混淆的同一个根，只是这里能修而不必回避
——形状估计需要深度平坦，水平估计只需要把 w 对齐到正确的窗口。

**地板与天花板给不出 eps。** 0 个事件只给上界；`q > 0.5`（第 1–2 步就断）时 `eps` 被推到 1
附近，不可辨识。两类都排除出结论，只在附录里列。

**eps 的绝对值依赖「独立」这个假设。** 真实的错误有相关性（一次误算会连带几个字段），所以
`eps` 不该被读成「字段级真实错误率」，只该被读成一个**归一后的可比刻度**。跨组比较（比值）
比绝对值稳健得多，结论都写成比值。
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

FLOOR_Q = 0.5          # 每步失败率超过这个 ⇒ 贴地板，eps 不可辨识
BOOT = 1200


def is_baseline(cell: str) -> bool:
    """无机制叠加的基线格。机制格的名字里带 `+`（`w2s48+event`）。"""
    return "+" not in cell


def tier_of(cell: str) -> str:
    """格名里的工作量档 + 步数部分，去掉机制。"""
    return cell.split("+", 1)[0]


def depth_curve(domain: str, cell: str, n_inst: int = 6) -> np.ndarray | None:
    """该格每步变更字段数的按深度均值向量（重放生成，与 run 无关）。"""
    try:
        from eval.runner.cases import cases_for_cell

        per = [tr.changed for _r, _s, tr in cases_for_cell(domain, cell, n_inst)]
        return np.array(per, dtype=float).mean(axis=0)
    except Exception:
        return None


def to_record(run: dict, curve: np.ndarray | None, *, format_aware: bool) -> dict | None:
    """(在险步数, 是否事件, 在险窗口内的 w, 实例)。"""
    pre, seen, broke = observed(run, format_aware=format_aware)
    at_risk, event = (pre + 1, 1) if broke else (seen, 0)
    if at_risk <= 0:
        return None
    run_mean = float(run["workload_profile"]["changed_fields"]["mean"])
    w = float(curve[:at_risk].mean()) if curve is not None and len(curve) >= at_risk else run_mean
    return {"A": at_risk, "E": event, "w": max(1e-9, w), "w_run": run_mean,
            "inst": f"{run.get('cell')}::{run['instance_id']}", "depth_fixed": curve is not None}


def fit_eps(recs: list[dict]) -> float:
    """几何 MLE：logL = Σ[(A-E)·w·ln(1-e) + E·ln(1-(1-e)^w)]，一维黄金分割。"""
    if not any(r["E"] for r in recs):
        return float("nan")           # 天花板：只有上界

    def nll(e: float) -> float:
        s = 0.0
        for r in recs:
            s -= (r["A"] - r["E"]) * r["w"] * math.log1p(-e)
            if r["E"]:
                s -= math.log(max(1e-300, 1.0 - (1.0 - e) ** r["w"]))
        return s

    lo, hi = 1e-9, 1.0 - 1e-12
    for _ in range(160):
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        lo, hi = (lo, b) if nll(a) < nll(b) else (a, hi)
    return (lo + hi) / 2


def _resample(recs: list[dict], rng: np.random.Generator) -> list[dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by[r["inst"]].append(r)
    keys = list(by)
    return [x for i in rng.choice(len(keys), len(keys), replace=True) for x in by[keys[i]]]


def eps_ci(recs: list[dict], rng: np.random.Generator, n: int = BOOT) -> tuple[float, float]:
    vals = [v for v in (fit_eps(_resample(recs, rng)) for _ in range(n)) if v == v]
    if not vals:
        return (float("nan"), float("nan"))
    return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))


def ratio_ci(a: list[dict], b: list[dict], rng: np.random.Generator,
             n: int = BOOT) -> tuple[float, float]:
    vals = []
    for _ in range(n):
        va, vb = fit_eps(_resample(a, rng)), fit_eps(_resample(b, rng))
        if va == va and vb == vb and vb > 0:
            vals.append(va / vb)
    if not vals:
        return (float("nan"), float("nan"))
    return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))


def first_error_size(runs: list[dict], curve: np.ndarray | None) -> list[tuple[int, float]]:
    """首错那一步错了几个字段，以及它占该步应改字段数的比例。"""
    out = []
    for r in runs:
        t = r.get("first_dev")
        if t is None:
            continue
        diag = {d["t"]: d for d in r.get("step_diag") or []}.get(t)
        if not diag or diag.get("parse_fail") or not diag.get("diff"):
            continue
        n_wrong = diag["diff"].get("n_wrong")
        if n_wrong is None:
            continue
        w_here = float(curve[t - 1]) if curve is not None and len(curve) >= t else float("nan")
        out.append((int(n_wrong), n_wrong / w_here if w_here else float("nan")))
    return out


def after_first_error(runs: list[dict]) -> tuple[int, int, list[bool]]:
    """首错之后的步数、其中还全对的步数、以及每条 run 是否再也没对过。

    注意 `step_ok` 判的是与 oracle 的**绝对状态**是否一致，所以偏离之后自然难以回来 ——
    这个量测的是「域是否允许分歧被抹掉」（`weiqi` 提子会），不是「模型是否会自我纠错」。
    """
    n, ok, never = 0, 0, []
    for r in runs:
        t = r.get("first_dev")
        if t is None:
            continue
        tail = r["step_ok"][t:]
        if not tail:
            continue
        n += len(tail)
        ok += sum(1 for x in tail if x)
        never.append(not any(tail))
    return n, ok, never


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--format-aware", action="store_true")
    ap.add_argument("--cells", nargs="+", default=None,
                    help="只保留这些「域/格」，用来复核单格结论（如 life/w2s48 weiqi/w4s48）")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--boot", type=int, default=BOOT)
    a = ap.parse_args()

    rows = load(a.results)
    if a.cells:
        keep = set(a.cells)
        rows = [r for r in rows if f"{r['domain']}/{r.get('cell')}" in keep]
        print(f"只保留 {sorted(keep)}")
    seen: set[tuple] = set()
    uniq = []
    for r in rows:                     # 多份结果文件之间按 (模型,格,实例,rep) 去重
        key = (r["model"], r["domain"], r.get("cell"), r["instance_id"], r["rep"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    print(f"{len(rows)} 条 run，去重后 {len(uniq)} 条")

    groups = group(uniq)
    curves: dict[tuple[str, str], np.ndarray | None] = {}
    cells = {(r["domain"], r.get("cell")) for r in uniq}
    for dom, cell in sorted(cells, key=str):
        curves[(dom, cell)] = depth_curve(dom, cell)
    missing = [k for k, v in curves.items() if v is None]
    if missing:
        print(f"! {len(missing)} 个格无法重放深度曲线，退回整条 run 的 w 均值：{missing}")

    rng = np.random.default_rng(17)
    table: dict[tuple[str, str, str], dict] = {}
    for (model, task, arm), runs in sorted(groups.items()):
        dom, _, cell = task.partition("/")
        curve = curves.get((dom, cell))
        recs = [x for x in (to_record(r, curve, format_aware=a.format_aware) for r in runs) if x]
        if not recs:
            continue
        events = sum(r["E"] for r in recs)
        at_risk = sum(r["A"] for r in recs)
        eps = fit_eps(recs)
        usable = events > 0 and events / at_risk <= FLOOR_Q
        table[(model, dom, cell)] = {
            "arm": arm, "n": len(recs), "n_inst": len({r["inst"] for r in recs}),
            "events": events, "at_risk": at_risk, "q": events / at_risk,
            "w": float(np.mean([r["w"] for r in recs])),
            "w_run": float(np.mean([r["w_run"] for r in recs])),
            "eps": eps, "ci": eps_ci(recs, rng, a.boot) if usable else (float("nan"),) * 2,
            "usable": usable, "recs": recs, "runs": runs,
        }

    # ---- 1. 每组的 eps ----
    print(f"\n=== 每字段错误率 eps（w 已按在险窗口修正；地板判据 q > {FLOOR_Q}）===")
    print(f"{'model':<12s} {'域/格':<24s} {'n':>3s} {'事件':>4s} {'q':>7s} {'w':>6s} "
          f"{'w_run':>6s} {'eps':>8s} {'95% CI':>20s}")
    for (model, dom, cell), d in sorted(table.items()):
        flag = "" if d["usable"] else ("  ← 天花板(仅上界)" if d["events"] == 0 else "  ← 地板")
        ci = f"[{d['ci'][0]:.5f}, {d['ci'][1]:.5f}]" if d["usable"] else "—"
        print(f"{model:<12s} {dom+'/'+cell:<24s} {d['n']:>3d} {d['events']:>4d} {d['q']:>7.4f} "
              f"{d['w']:>6.1f} {d['w_run']:>6.1f} {d['eps']:>8.5f} {ci:>20s}{flag}")

    # ---- 2. 档位轴：同域、同机制设定、不同工作量档 ----
    print("\n=== 档位轴：eps 在难度档之间是否不变（即 q 是否与 w 成正比）===")
    print("只比基线格之间、或同一机制设定之间；机制轴单独在下一节比。")
    by_dom: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (model, dom, cell), d in table.items():
        if d["usable"]:
            by_dom[(model, dom)].append(cell)
    for (model, dom), cs in sorted(by_dom.items()):
        cs = sorted(cs)
        for i, c1 in enumerate(cs):
            for c2 in cs[i + 1:]:
                if tier_of(c1) == tier_of(c2):
                    continue                       # 同档不同机制 ⇒ 归机制轴
                if c1.partition("+")[2] != c2.partition("+")[2]:
                    continue                       # 机制设定不同 ⇒ 不可比
                d1, d2 = table[(model, dom, c1)], table[(model, dom, c2)]
                lo, hi = ratio_ci(d2["recs"], d1["recs"], rng, a.boot)
                same = lo <= 1.0 <= hi
                print(f"  {model:<12s} {dom:<8s} {c1} → {c2}: eps 比 {d2['eps']/d1['eps']:.2f}× "
                      f"CI [{lo:.2f}, {hi:.2f}] {'一致' if same else '不一致'}"
                      f"   （原始 q 变 {d2['q']/d1['q']:.2f}×，w 变 {d2['w']/d1['w']:.2f}×）")

    # ---- 3. 机制轴：同域同档，加机制 vs 不加 ----
    print("\n=== 机制轴：机制的代价能被工作量归一吸收掉吗？===")
    print("若 eps 比值的 CI 含 1，机制只是「让每步更多活」；不含 1，则它让**每单位活更容易错**。")
    for (model, dom), cs in sorted(by_dom.items()):
        for c1 in sorted(c for c in cs if is_baseline(c)):
            for c2 in sorted(c for c in cs if not is_baseline(c) and tier_of(c) == c1):
                d1, d2 = table[(model, dom, c1)], table[(model, dom, c2)]
                lo, hi = ratio_ci(d2["recs"], d1["recs"], rng, a.boot)
                same = lo <= 1.0 <= hi
                print(f"  {model:<12s} {dom:<8s} {c1} → {c2}: eps 比 {d2['eps']/d1['eps']:.2f}× "
                      f"CI [{lo:.2f}, {hi:.2f}] "
                      f"{'被吸收（仅工作量变多）' if same else '未被吸收（每单位活更易错）'}"
                      f"   （w 只变 {d2['w']/d1['w']:.2f}×）")

    # ---- 4. 跨域：可分离性（只用基线格）----
    print("\n=== 跨域：eps 是否 ≈ a(模型) × b(域)（只用基线格）===")
    agg: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (model, dom, cell), d in table.items():
        if d["usable"] and is_baseline(cell):
            agg[(model, dom)].append(d["eps"])
    M = {k: float(np.exp(np.mean(np.log(v)))) for k, v in agg.items()}
    models = sorted({k[0] for k in M})
    doms = sorted({k[1] for k in M})
    print(f"  {'model':<12s} " + " ".join(f"{d:>10s}" for d in doms))
    for m in models:
        print(f"  {m:<12s} " + " ".join(
            f"{M[(m,d)]:>10.5f}" if (m, d) in M else f"{'—':>10s}" for d in doms))

    obs = [(m, d, math.log(v)) for (m, d), v in sorted(M.items())]
    mm = sorted({o[0] for o in obs})
    dd = sorted({o[1] for o in obs})
    dof = len(obs) - (len(mm) + len(dd) - 1)
    if dof >= 1:
        X = np.zeros((len(obs), len(mm) + len(dd) - 1))
        y = np.array([o[2] for o in obs])
        for i, (m, d, _) in enumerate(obs):
            X[i, mm.index(m)] = 1.0
            if dd.index(d) > 0:
                X[i, len(mm) + dd.index(d) - 1] = 1.0
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        rms = math.exp(float(np.sqrt((res ** 2).mean())))
        print(f"  可分离拟合：{len(obs)} 观测 / {X.shape[1]} 参数，残差自由度 {dof}")
        print(f"  残差 RMS {rms:.2f}×，而 eps 的总跨度 {max(M.values())/min(M.values()):.0f}×")
        print(f"  域系数（相对 {dd[0]}）：" + "  ".join(
            f"{d}={math.exp(beta[len(mm)+i-1]):.2f}×" for i, d in enumerate(dd) if i > 0))
    else:
        print(f"  可分离拟合跳过：{len(obs)} 个观测撑不起 {len(mm)+len(dd)-1} 个参数")

    # 可分离性的真正检验：同一对域的 eps 比值，在不同模型之间是否相同。
    # 上面那个最小二乘只要观测数接近参数数就没有自由度，残差 RMS 会假性地小。
    print("\n=== 交互检验：同一对域的 eps 比值在模型之间是否相同 ===")
    print("可分离（无交互）⇒ 每个模型给出同一个比值。比值区间两端重叠才算「交互未成立」。")
    base_recs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for (model, dom, cell), t in table.items():
        if t["usable"] and is_baseline(cell):
            base_recs[(model, dom)] += t["recs"]
    for d1, d2 in [(x, y) for i, x in enumerate(dd) for y in dd[i + 1:]]:
        ms = [m for m in mm if (m, d1) in base_recs and (m, d2) in base_recs]
        if len(ms) < 2:
            continue
        got = {}
        for m in ms:
            lo, hi = ratio_ci(base_recs[(m, d1)], base_recs[(m, d2)], rng, a.boot)
            pt = fit_eps(base_recs[(m, d1)]) / fit_eps(base_recs[(m, d2)])
            got[m] = (pt, lo, hi)
            print(f"  {m:<12s} eps({d1})/eps({d2}) = {pt:5.2f}×  CI [{lo:.2f}, {hi:.2f}]")
        top = max(got, key=lambda m: got[m][0])
        bot = min(got, key=lambda m: got[m][0])
        overlap = not (got[top][1] > got[bot][2] or got[bot][1] > got[top][2])
        print(f"  交互幅度 {got[top][0]/got[bot][0]:.1f}×（{top} vs {bot}）→ "
              f"{'两端区间重叠，交互未成立' if overlap else '两端区间不重叠，交互是真的'}")

    # ---- 5. 同域内的模型两两比较（只用基线格）----
    print("\n=== 同域内两两比较（只用基线格；eps 比值 CI 不含 1 才算分得开）===")
    orders: dict[str, list[str]] = {}
    for dom in doms:
        ms = [m for m in models if (m, dom) in M]
        if len(ms) < 2:
            continue
        print(f"  {dom}")
        for i, m1 in enumerate(ms):
            for m2 in ms[i + 1:]:
                r1 = [x for (mm_, d_, c_), t in table.items() if mm_ == m1 and d_ == dom
                      and t["usable"] and is_baseline(c_) for x in t["recs"]]
                r2 = [x for (mm_, d_, c_), t in table.items() if mm_ == m2 and d_ == dom
                      and t["usable"] and is_baseline(c_) for x in t["recs"]]
                lo, hi = ratio_ci(r1, r2, rng, a.boot)
                pt = M[(m1, dom)] / M[(m2, dom)]
                sep = not (lo <= 1.0 <= hi)
                print(f"    eps({m1}) / eps({m2}) = {pt:5.2f}×  CI [{lo:.2f}, {hi:.2f}]  "
                      f"{'分得开' if sep else '不可分辨'}")
        orders[dom] = sorted(ms, key=lambda m: M[(m, dom)])
    for dom, o in orders.items():
        print(f"  {dom:<10s} 按 eps 从好到差：{' < '.join(o)}")

    # ---- 6. 失败形态：首错的规模 ----
    print("\n=== 首错的规模（错几个字段 / 占该步应改字段数）===")
    print("基线格与机制格分开列 —— 前者是局部小滑，后者不是。")
    cellsets = {(m, d, is_baseline(c)) for (m, d, c) in table}
    print(f"{'model':<12s} {'域':<10s} {'格':<6s} {'n':>3s} {'中位错字段':>10s} "
          f"{'中位占比':>9s} {'仅 1 字段':>9s}")
    for model, dom, base in sorted(cellsets, key=lambda x: (x[0], x[1], not x[2])):
        sizes = []
        for (m, d, cell), t in table.items():
            if m == model and d == dom and is_baseline(cell) == base:
                sizes += first_error_size(t["runs"], curves.get((d, cell)))
        if not sizes:
            continue
        nw = [x[0] for x in sizes]
        fr = [x[1] for x in sizes if x[1] == x[1]]
        print(f"{model:<12s} {dom:<10s} {'基线' if base else '带机制':<6s} {len(sizes):>3d} "
              f"{np.median(nw):>10.1f} {(np.median(fr) if fr else float('nan')):>9.3f} "
              f"{np.mean([x == 1 for x in nw]):>9.2f}")

    # ---- 7. 首错之后 ----
    print("\n=== 首错之后（step_ok 判的是绝对状态，所以这测的是「域是否抹掉分歧」）===")
    print(f"{'model':<12s} {'域':<10s} {'格':<6s} {'错后步数':>8s} {'错后全对率':>10s} {'再也没对过':>10s}")
    for model, dom, base in sorted(cellsets, key=lambda x: (x[0], x[1], not x[2])):
        runs = [r for (m, d, c), t in table.items()
                if m == model and d == dom and is_baseline(c) == base for r in t["runs"]]
        n, ok, never = after_first_error(runs)
        if n:
            print(f"{model:<12s} {dom:<10s} {'基线' if base else '带机制':<6s} {n:>8d} "
                  f"{ok/n:>10.3f} {np.mean(never):>10.2f}")

    if a.json_out:
        dump = {f"{m}|{d}/{c}": {k: v for k, v in t.items() if k not in ("recs", "runs")}
                for (m, d, c), t in table.items()}
        Path(a.json_out).write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n写出 {a.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
