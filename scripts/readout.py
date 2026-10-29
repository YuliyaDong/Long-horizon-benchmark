#!/usr/bin/env python3
"""同一上下文深度上，**读得出来**对**算得对**。

  python scripts/readout.py --results "results/breakage/v45/*.jsonl"

## 这个对照补的是什么

核心命题是「宣传的窗口换不成可执行的步数」。已有三条测量支持它，但没有一条能分开
**它为真的两种方式**：

- 模型**装不住**这么长的上下文（那瓶颈确实在窗口）；
- 模型装得住、也读得出来，只是**算不动每一步**（那瓶颈在执行，与窗口无关）。

`probe` 正好能分开：它在某一步的消息里附加一个**单字段读取**问题（「第 3 行第 7 格
揭开了吗」），与执行共享同一个上下文深度，负载却几乎为零。用的是 §III 那个已经测过
长度效应的格与臂（oracle 订正，误差不可能传播），把 probe 钉在多个深度上。

若**读取在深处仍接近满分，而整状态执行已经掉下去**，那么模型手里的上下文是完好可读的，
掉的是「用它算出下一个整状态」这件事。⇒ 瓶颈不在窗口装得下多少。

## 两个必须一起报的限制

1. **probe 问的是「这一步之后的真状态」**，所以它并非纯读取：若恰好问到这一步**改变**
   的字段，答对就要求这一步也算对。ledger 每步 49 个字段里约 4 个变 ⇒ 大多数 probe
   落在未变字段上，但**不是全部**，因此读取正确率是执行能力的**下界偏严**估计。
   ⇒ 表里因此**并排报「该步执行对时的读取」**：只统计这一步整状态判对的 probe。
   这是在**后处理变量**上做条件（被选中的步系统性更容易），所以它的含义是
   「在模型这一步算对了的情况下，它读不读得出一个字段」，不是无条件的读取能力。
   两个数都要看：无条件那个会把执行的错算到读取头上，有条件那个只覆盖较容易的步。

2. **probe 会占用这一步的输出**（模型要同时给整状态和 `ANS:`）。所以带 probe 的 run
   与不带的不能混着比每步准确率；本脚本只在**同一批**内部比读取与执行。

## 功效：读取在天花板上时，斜率**不可能**收窄

读取若接近满分，`log(深度)` 斜率的区间会非常宽（合成检查里 72 次观测给出
`+0.87 [0.32, 11.59]`）。这不是拟合的毛病，是**在天花板附近斜率不可辨识** ——
所以本脚本对读取只会说「**没测出衰减**」，绝不说「是平的」。

要下结论应当看**最深那一点的下界**而不是斜率：24 次全对时 Wilson 下界 0.86，
48 次全对是 0.93 —— 拿它去比执行侧的 0.79。⇒ **probe 要往深处堆，不要摊在六个深度上。**

**实测所需样本**（2026-08-13，`ledger/w4s150+defer` 全上下文臂）：深处读取约 0.86、
执行约 0.67。要让读取的 Wilson 下界越过执行的上界，需要该深度约 **60–80 次**观测。
v45 摊在 6 个深度上，每臂每深度只有 24 次 —— **刚好在边界上，多半不够**。
v48 因此把 probe 打在 `5,130,140,150`：一条 run 贡献 **3 个**深处观测而不是 2 个。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SLOPE_BOUND = 8.0   # |log(深度) 斜率| 超过它就是拟合分离，不是测量结果
MIN_OBS = 6         # 某个 (臂, 深度) 上少于这么多次观测就不报
EXEC_BAND = 10      # 执行率在 probe 深度 ±这么多步内池化 —— 单步只有 N 条观测，太浪费


def load(patterns: list[str]) -> list[dict]:
    seen = {}
    for pat in patterns:
        for f in sorted(glob.glob(pat, recursive=True)):
            for line in open(f):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("probes"):
                    seen[r.get("run_key") or f"{r.get('instance_id')}|{r.get('rep')}"
                        f"|{r.get('arm')}|{r.get('model')}"] = r
    return list(seen.values())


def wilson(k: int, n: int) -> tuple[float, float, float]:
    """Wilson 区间：小样本、比例接近 0/1 时正态近似会给出越界区间。"""
    if not n:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def point_str(rows: list) -> str:
    """只给点估计的字符串（区间不可辨识时用）。"""
    b, _lo, _hi = logit_slope(rows, n_boot=1)
    return f"{b:.2f}" if b == b else "—"


def logit_slope(rows: list, n_boot: int = 2000, seed: int = 11) -> tuple[float, float, float]:
    """`是否正确 ~ a + b·log(深度)` 的 logit 斜率，**按 run 聚类**重采样取区间。

    聚类是必须的：同一条 run 的多个深度不独立（一条整体更差的 run 会同时拉低所有深度），
    按观测重采样会把区间做窄。
    """
    def fit(rs):
        x = np.log(np.array([r[1] for r in rs], dtype=float))
        y = np.array([1.0 if r[2] else 0.0 for r in rs])
        if len(set(y)) < 2:      # 全对或全错：斜率不可辨识
            return float("nan")
        b = np.array([0.0, 0.0])
        X = np.column_stack([np.ones_like(x), x])
        for _ in range(500):
            p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
            w = np.clip(p * (1 - p), 1e-6, None)
            g = X.T @ (y - p)
            H = X.T @ (X * w[:, None]) + 1e-6 * np.eye(2)
            step = np.linalg.solve(H, g)
            # 步长封顶：近乎分离的数据上无阻尼牛顿法会一步冲出去，
            # 于是「拟合发散」被打印成 `−28.89 [−226.15, −15.10]`——
            # 一个荒谬的斜率配一个看起来很确定的区间。
            step = np.clip(step, -4.0, 4.0)
            b = b + step
            if np.max(np.abs(step)) < 1e-9:
                break
        # 深度范围只有 log(5)→log(150)（约 3.4）。真实斜率不可能到两位数：
        # |b| 撞到界说明数据接近完全分离，**斜率不可辨识**，该看逐深度的表。
        return float(b[1]) if abs(b[1]) < SLOPE_BOUND else float("nan")

    point = fit(rows)
    byrun: dict = collections.defaultdict(list)
    for r in rows:
        byrun[r[3]].append(r)
    keys = list(byrun)
    # ⚠️ 少于 3 条 run 时**不报区间**。按 run 聚类重采样只有一个簇时每次抽到同一条，
    # 于是区间宽度是 0 —— 2026-08-13 实测打印出 `−4.62 [−4.62, −4.62]`，
    # 那是「一条 run」而不是「测得极准」。零宽区间是最误导的一种输出。
    if len(keys) < 3:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws, dropped = [], 0
    for _ in range(n_boot):
        pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        v = fit([r for k in pick for r in byrun[k]])
        if v == v:
            draws.append(v)
        else:
            dropped += 1
    # ⚠️ 丢掉「全对 ⇒ 斜率不可辨识」的抽样会让区间**假性变窄**：只剩含那一两个失败的
    # 抽样，于是 12 条 run、1 次失败给出 `+11.6 [10.87, 11.59]` —— 荒谬的值配一个窄区间。
    # 这和从全删失的 run 上读 `q=0` 是同一类错：把没信息的观测当成没发生。
    # 超过一成抽样不可辨识就**拒绝报区间**。
    if not draws or dropped > 0.10 * n_boot:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--by-model", action="store_true", help="逐模型报，而不是合并面板")
    a = ap.parse_args()

    runs = load(a.results)
    if not runs:
        raise SystemExit("没有带 probes 字段的 run —— 需要用 --probe-at 跑。")

    # (键, 深度) -> [读取是否正确]；同时收该深度上的每步执行是否正确
    read: dict = collections.defaultdict(list)
    read_ok: dict = collections.defaultdict(list)   # 只算这一步执行正确的 probe
    exec_: dict = collections.defaultdict(list)
    slope_rows: list = []          # (键, 深度, 读取是否正确, run 标识) —— 给斜率拟合用
    exec_rows: list = []           # (键, 步, 该步是否正确, run 标识)
    for r in runs:
        key = (r.get("model"), r.get("arm")) if a.by_model else (r.get("arm"),)
        ok = r.get("step_ok") or []
        for t, hit in r["probes"]:
            t = int(t)
            read[(key, t)].append(bool(hit))
            # **执行对了的那一步上**的读取：把「读不出来」与「这一步本来就算错了」分开。
            # 限制 1 在深处不是脚注 —— 第 145 步执行率只有 0.68，
            # 那里三分之一的 probe 失败可能是**继承**的，不是读取失败。
            if 1 <= t <= len(ok) and ok[t - 1]:
                read_ok[(key, t)].append(bool(hit))
            # 执行率按 ±EXEC_BAND 步池化：单步只有「run 数」条观测，而带内有几十条。
            # 这也与 §III 的口径一致（那里报的是「第 111–150 步」这样的区间）。
            lo, hi = max(1, t - EXEC_BAND), min(len(ok), t + EXEC_BAND)
            exec_[(key, t)].extend(bool(x) for x in ok[lo - 1:hi])
            slope_rows.append((key, t, bool(hit), r.get("run_key") or id(r)))
        for i, x in enumerate(ok, start=1):
            exec_rows.append((key, i, bool(x), r.get("run_key") or id(r)))

    depths = sorted({d for _k, d in read})
    keys = sorted({k for k, _d in read})
    print(f"读取 {len(runs)} 条 run，深度 {depths}\n")
    for key in keys:
        label = " / ".join(key)
        rows = []
        for d in depths:
            rk = read.get((key, d), [])
            ek = exec_.get((key, d), [])
            if len(rk) < MIN_OBS:
                continue
            rp, rlo, rhi = wilson(sum(rk), len(rk))
            ep, elo, ehi = wilson(sum(ek), len(ek)) if ek else (float("nan"),) * 3
            ck = read_ok.get((key, d), [])
            cp, clo, chi = wilson(sum(ck), len(ck)) if ck else (float("nan"),) * 3
            rows.append((d, len(rk), rp, rlo, rhi, ep, elo, ehi, cp, clo, chi, len(ck)))
        if not rows:
            print(f"=== {label} === 观测不足\n")
            continue
        print(f"=== {label} ===")
        print(f"{'深度':>6s}{'次':>5s}{'单字段读取':>22s}{'整状态执行':>22s}"
              f"{'该步执行对时的读取':>26s}")
        for d, n, rp, rlo, rhi, ep, elo, ehi, cp, clo, chi, nc in rows:
            cond = (f"   {cp:.2f} [{clo:.2f},{chi:.2f}] n={nc}"
                    if cp == cp else f"{'—':>18s}")
            print(f"{d:6d}{n:5d}   {rp:.2f} [{rlo:.2f},{rhi:.2f}]   "
                  f"{ep:.2f} [{elo:.2f},{ehi:.2f}]{cond}")
        # 浅处对深处：读取掉了没有？
        shallow, deep = rows[0], rows[-1]
        drop_r = shallow[2] - deep[2]
        drop_e = shallow[5] - deep[5]
        print(f"  深度 {shallow[0]} → {deep[0]}：读取掉 {drop_r:+.2f}，执行掉 {drop_e:+.2f}")
        if deep[3] > shallow[4] or shallow[3] > deep[4]:
            print("  ⇒ 读取本身随深度**显著变化**，不能只归因于执行。")
        else:
            print("  ⇒ 读取在这段深度上**区间重叠**（没测出衰减）。")
        print()

    # === 与 §III 同口径的 log(深度) 系数 ===
    # §III 报的是执行率对 log(深度) 的系数（全上下文 −1.92 / −2.18，8 步窗口 ≈ 0）。
    # 把**读取**放进同一个尺度，两个数才可直接并列。
    print("=== log(深度) 系数（logit 斜率，按 run 聚类 bootstrap）===")
    print("  与结论 §III 同口径：那里执行侧全上下文是 −1.92 / −2.18，8 步窗口约 0。\n")
    print(f"{'键':34s}{'量':>10s}{'条':>6s}{'斜率':>8s}{'95% 区间':>20s}")
    for key in keys:
        for name, rows_ in (("单字段读取", [r for r in slope_rows if r[0] == key]),
                            ("整状态执行", [r for r in exec_rows if r[0] == key])):
            if len(rows_) < 20:
                continue
            b, lo, hi = logit_slope(rows_)
            if lo != lo:
                # 两种情形都不报区间：贴天花板（斜率不可辨识），或 run 数少于 3
                # （聚类 bootstrap 只有一个簇 ⇒ 零宽区间，看起来像测得极准）。
                n_runs = len({r[3] for r in rows_})
                why = ("run 数不足 3" if n_runs < 3 else
                       "拟合分离" if point_str(rows_) == "—" else "接近天花板")
                print(f"{' / '.join(key)[:33]:34s}{name:>10s}{len(rows_):6d}"
                      f"{point_str(rows_):>8s}   不可辨识（{why}，{n_runs} 条 run）")
                continue
            flat = "  ← 区间含 0（没测出衰减）" if lo <= 0 <= hi else ""
            print(f"{' / '.join(key)[:33]:34s}{name:>10s}{len(rows_):6d}"
                  f"{b:8.2f}   [{lo:6.2f}, {hi:6.2f}]{flat}")
    print()

    print("⚠️ 两个限制见本文件头部：probe 问的是这一步之后的真状态（问到刚变的字段时"
          "并非纯读取），且 probe 占用这一步的输出（不要拿它的执行率去比不带 probe 的批次）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
