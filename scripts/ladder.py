#!/usr/bin/env python3
"""难度阶梯的**分辨率**：一个旋钮每档把风险乘几倍，以及那决定了什么。

  python scripts/ladder.py --results "results/*.jsonl" --model gpt-5.5

## 这个脚本回答的问题

「这个域该分几档难度」不是审美问题，有一个可以先算的量：**每拧一档，q 乘以多少倍**
（记作 `r`）。两件事同时由它决定，而且方向相反：

1. **能不能分辨。** 事件数 `E` 下 `log q` 的标准误约 `1/√E`，两档 95% 区间不重叠要求
   `ln r > 1.96 × 2/√E`，即**每档需要 `E > (3.92 / ln r)²` 个事件**。
2. **装得下几档。** 可用带是 `B50 ∈ [10, 窗口]`（低于 10 步看不出形状，高于窗口大多数
   run 不断裂、B50 只能外推）。带宽 `W = 窗口/10`，于是**最多 `log_r W + 1` 档**。

`r` 小 ⇒ 装得下很多档但分辨不开；`r` 大 ⇒ 每档一眼看出差别但一步跨出可用带。
**设计目标是 `r ≈ 2–4`**：约 30 个事件即可分辨，且 150 步窗口能装 3–4 档。

## 实测（`gpt-5.5`，2026-08-13；数字按**同臂**口径于 2026-08-24 重算）

| 阶梯 | 每档 r | 等事件数下每档要几个事件 | B50 阶梯 | 结果 |
|---|---:|---:|---|---|
| `s5perm` 级联深度 | **8.1 – 10.4** | **3 – 4** | 343 / 42 / 4 | 每档都分离，但**只有 1 档落在带内** |
| `life` 工作档 | 1.96 – 3.29 | 11 – 34 | 63 / 27 / 8 / 4 | 4 档里只有 1 档在带内 |
| `codetrace` ops | 1.19 – 1.99 | 32 – **500** | 80 / 40 / 34 / 28 | 4 档全在带内，但 b8 之后**分不开** |

⚠️ 上表先前是**并臂**算的（`codetrace` 1.19–1.76、B50 46；`s5perm` 7.4–11.4、B50 47）。
`w2b8s200` 混进了 32 条 oracle 臂与 52 条 `win8`，`w8s150@cascade` 混进了 18 条 `win8`。
形状与结论不变，数字换了 —— 见 `load()` 的说明。

判据对 **8 个相邻对里的 7 个**预测正确。唯一不符的是 `life` 的 `w3→w4`：
`ln 1.96 = 0.673` 对阈值 `0.654`，差 **3%**，判据说刚好能分而实测重叠 ——
因为判据按 Poisson 算，而实际区间是**按实例聚类**重采样的，聚类让标准误更大。
⇒ `events_needed()` 是**下限**，贴着它排的设计会不够。

`codetrace` 的 `b10`/`b16` 各跑了 36–48 条，而按 `r≈1.19` 它们需要约 500 个事件
才可能分开 —— 那两档的算力是**在旋钮细过测量分辨率的情况下花掉的**。

## 同一个公式也回答「这两个模型能不能分开」

`events_needed(r)` 不关心 `r` 是「拧一档」还是「换一个模型」得到的比值。所以
`--pairs` 用它扫发布网格上的每一对模型：**给出把它们分开所需的事件数，以及现有数据够不够**。

2026-08-13 的例子：前沿档 `codetrace/w4b24s200@nv16` 上 `gpt-5.1` 与 `gpt-5.6-sol`
的 q 差 **1.09 倍** ⇒ 每个模型需要约 **2,078 个事件**。那一档每条 run 最多贡献 1 个事件，
即约 2,000 条 run —— **这个比较在这一格上问不出答案**，不是「还没跑够」。

## 三个限制

1. `r` 由**该模型**的 q 估出，不同模型可以不同（`s5perm` 上 sol 的 q 是 5.5 的 6.6 倍，
   同一档对它已经在带外）。⇒ 阶梯要按面板里最弱的那个模型排。
2. 「可用带 `[10, 窗口]`」的下界 10 是个约定：低于 10 步的 B50 意味着大多数 run 在能
   看出 hazard 形状之前就断了。它不是从数据里推出来的。
3. 这是**三条阶梯上的事后规律**，不是从机制推导的定律。7 个相邻对里对了 6 个，
   但这 7 个对来自 3 个域 —— 独立样本是「域」而不是「对」，n=3。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MIN_EVENTS_FOR_RATIO = 5   # 少于这么多事件时 q 比值不是估计，是噪声
BAND_LOW = 10.0     # B50 低于此：断裂太早，看不出形状（约定值，见文件头限制 2）


def events_needed(r: float) -> float:
    """**等事件数**设计下，两档相差 `r` 倍时每档需要多少事件才能让 95% 区间不重叠。

    `log q` 的标准误约 `1/√E`；两个区间不重叠要求间距超过 `1.96 × (SE₁ + SE₂)`，
    等事件数时即 `ln r > 3.92/√E`。r 越接近 1，需要的事件数按 **平方** 涨。

    ⚠️ 这是**规划用**的数字（「两档各跑多少」）。判断两档**已有**数据能否分开不能用
    `min(E₁, E₂)` 代入它 —— 事件数悬殊时那个近似太保守，见 `separable()`。
    而且它按 Poisson 算，忽略实例聚类，真实标准误更大，所以它是**下限**。
    """
    lr = abs(math.log(r))
    return float("inf") if lr < 1e-9 else (3.92 / lr) ** 2


def separable(r: float, e1: int, e2: int) -> bool:
    """已有 `e1`/`e2` 个事件、相差 `r` 倍时，95% 区间是否应当不重叠。

    用两侧各自的标准误 `1/√E`，而不是把小的那个代进等事件数公式：
    `codetrace` 的 b6(32 事件) 对 b8(144 事件，同臂口径；并臂时曾记为 213) 就是反例 ——
    等事件数公式要 32 个，按 `min` 判定为不可分，实际分离，因为 b8 那侧的标准误小得多。
    """
    if not (e1 and e2):
        return False
    return abs(math.log(r)) > 1.96 * (1 / math.sqrt(e1) + 1 / math.sqrt(e2))


def tiers_that_fit(r: float, window: float) -> float:
    """可用带 `[BAND_LOW, window]` 里最多能放几档（含端点那档）。"""
    lr = abs(math.log(r))
    return float("inf") if lr < 1e-9 else math.log(window / BAND_LOW) / lr + 1.0


def load(patterns: list[str], model: str, *, pool_arms: bool = False) -> dict:
    """按 (域, 格, 臂) 收 run，再按实例分组；顺手按 run_key 去重。

    ⚠️ **臂必须进分组键。** 早先只按 (域, 格) 分组，于是 `hist`、`win8` 与 `*-oracle`
    被并进同一个 q。这三种臂的 q 按构造就不该相等 —— oracle 臂没有误差传播、win8 只看
    最近 8 步 —— 「可见上下文长度改变断裂点」本身就是本仓的结论之一。并臂等于把这个
    已知效应当成模型差异。

    实测后果（2026-08-24，`results/breakage*.jsonl`）：`ledger/w4s150+defer` 上
    `gpt-5.4 vs gpt-5.5` 的 r 从 **1.63**（并臂，288 事件，判「已可分」）变成
    **1.02**（仅 `minf-k1-rsnapshot`，122 事件，判「问不出答案，需 50,805 事件」）。
    55 个模型对里 **5 对**的判定因此改变，方向两边都有。

    `pool_arms=True` 复现旧行为（并臂），只为对账历史数字用，会打一行警告。
    """
    seen = {}
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            for line in open(f):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("model") != model or not (r.get("step_ok") or []):
                    continue
                seen[r.get("run_key")
                     or f"{r.get('instance_id')}|{r.get('rep')}|{r.get('cell')}"] = r
    g: dict[tuple[str, str, str], dict[str, list]] = collections.defaultdict(
        lambda: collections.defaultdict(list))
    for r in seen.values():
        arm = "所有臂(并)" if pool_arms else str(r.get("arm"))
        g[(str(r.get("domain")), str(r.get("cell")), arm)][str(r.get("instance_id"))].append(r)
    return g


def q_ci(by_inst: dict, n: int = 4000, seed: int = 3) -> tuple[float, float, float, int]:
    """按**实例**聚类重采样的 q 区间；同时返回事件数。"""
    def _agg(rs):
        ev = sum(1 for r in rs if r.get("first_dev") is not None)
        risk = sum((r["first_dev"] if r.get("first_dev") is not None else len(r["step_ok"]))
                   for r in rs)
        return ev, risk

    rng = np.random.default_rng(seed)
    keys = list(by_inst)
    draws = []
    for _ in range(n):
        pick = [keys[j] for j in rng.integers(0, len(keys), len(keys))]
        ev, risk = _agg([r for k in pick for r in by_inst[k]])
        draws.append(ev / risk if risk else np.nan)
    ev, risk = _agg([r for k in by_inst for r in by_inst[k]])
    if not risk:
        return float("nan"), float("nan"), float("nan"), ev
    return (ev / risk, float(np.nanpercentile(draws, 2.5)),
            float(np.nanpercentile(draws, 97.5)), ev)


# 已记录的阶梯：名字 -> (窗口, [(域, 格), ...] 按难度升序)
LADDERS: dict[str, tuple[int, list[tuple[str, str]]]] = {
    "codetrace(每步 ops)": (200, [("codetrace", "w2b6s200"), ("codetrace", "w2b8s200"),
                                  ("codetrace", "w2b10s200"), ("codetrace", "w2b16s200")]),
    "life(工作档)": (48, [("life", "w1s48"), ("life", "w2s48"),
                          ("life", "w3s48"), ("life", "w4s48")]),
    "s5perm(级联深度)": (150, [("s5perm", "w7s150@cascade"), ("s5perm", "w8s150@cascade"),
                               ("s5perm", "w9s150@cascade")]),
}


def pairs_mode(patterns: list[str], models: list[str], *, pool_arms: bool = False) -> int:
    """扫每一对模型：把它们分开需要多少事件，现有数据够不够。

    这不是「再跑一批就能有结论」的清单，而是**哪些比较根本问不出答案**的清单：
    需要的事件数按 `(3.92/ln r)²` 涨，两个模型差 10% 就要两千个事件。

    ⚠️ 比较**只在同一个臂内**进行（见 `load` 的说明）：跨臂的 q 差是设计出来的，
    不是模型差。两个模型在某格上没有共同的臂 ⇒ 那一格上这一对**没有可比数据**，
    而不是「差很多」。
    """
    rows: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for m in models:
        for key, byinst in load(patterns, m, pool_arms=pool_arms).items():
            rows[key][m] = byinst

    if pool_arms:
        print("⚠️ --pool-arms：把不同臂并成一个 q。仅用于对账历史数字，结论不可用。")
    print(f"{'域/格':34s}{'臂':26s}{'模型对':30s}{'r':>6s}{'现有事件':>9s}{'需要':>9s}  结论")
    for key in sorted(rows):
        have = rows[key]
        for i, m1 in enumerate(models):
            for m2 in models[i + 1:]:
                if m1 not in have or m2 not in have:
                    continue
                q1, _l1, _h1, e1 = q_ci(have[m1], n=1)
                q2, _l2, _h2, e2 = q_ci(have[m2], n=1)
                if not (q1 and q2 and e1 and e2):
                    continue
                r = max(q1, q2) / min(q1, q2)
                if min(e1, e2) < MIN_EVENTS_FOR_RATIO:
                    # ⚠️ `r` 本身是从事件数估出来的。两三个事件给出的 `r=33` 不是
                    # 「差 33 倍」，是**没有估计**。此时连「需要多少事件」都算不了，
                    # 因为那个公式吃的就是 r。⇒ 只报事件数，不报比值和结论。
                    print(f"{key[0] + '/' + key[1]:34s}{key[2]:26s}{m1 + ' vs ' + m2:30s}"
                          f"{'—':>6s}{min(e1, e2):9d}{'—':>9s}  "
                          f"事件太少（<{MIN_EVENTS_FOR_RATIO}），比值本身不可信")
                    continue
                need = events_needed(r)
                ok = separable(r, e1, e2)
                verdict = ("✓ 已可分" if ok else
                           "✗ 问不出答案（需要的 run 数不现实）" if need > 500 else
                           f"○ 需补到每边约 {need:.0f} 个事件")
                print(f"{key[0] + '/' + key[1]:34s}{key[2]:26s}{m1 + ' vs ' + m2:30s}"
                      f"{r:6.2f}{min(e1, e2):9d}{need:9.0f}  {verdict}")
    print("\n⚠️ `需要` 是**等事件数**设计下的下限（Poisson，忽略实例聚类）。"
          "\n⚠️ 比值 r 用点估计算，本身有不确定度；r 接近 1 时 `需要` 极不稳定。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results/*.jsonl"])
    ap.add_argument("--model", default="gpt-5.5",
                    help="⚠️ r 是「模型 × 阶梯」的属性，换模型会变（见文件头限制 1）")
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="改为扫模型两两比较：哪些能分开、哪些问不出答案")
    ap.add_argument("--pool-arms", action="store_true",
                    help="把不同臂并成一个 q（旧行为）。⚠️ 只为对账历史数字，"
                         "跨臂的 q 差是设计出来的，不是模型差")
    a = ap.parse_args()

    if a.pairs is not None:
        return pairs_mode(a.results,
                          a.pairs or ["gpt-5.4", "gpt-5.5", "gpt-5.6-sol"],
                          pool_arms=a.pool_arms)

    g = load(a.results, a.model, pool_arms=a.pool_arms)
    for name, (window, steps) in LADDERS.items():
        # 一条阶梯必须整条落在**同一个臂**里，否则 r 里混进了「可见上下文长度」的效应。
        # 取覆盖这条阶梯最全的臂（并列时取条数多的），并把丢掉的臂打出来 —— 不静默丢。
        runs_by_arm: dict[str, int] = collections.Counter()
        for (dom, cell, arm), byinst in g.items():
            if (dom, cell) in steps:
                runs_by_arm[arm] += sum(len(v) for v in byinst.values())
        if not runs_by_arm:
            print(f"\n=== {name} === 数据不足\n")
            continue
        cover = {arm: sum(1 for key in steps if (key[0], key[1], arm) in g)
                 for arm in runs_by_arm}
        arm = max(runs_by_arm, key=lambda x: (cover[x], runs_by_arm[x]))
        dropped = {k: v for k, v in runs_by_arm.items() if k != arm}

        rows = []
        for key in steps:
            b = g.get((key[0], key[1], arm))
            if b:
                q, lo, hi, ev = q_ci(b)
                rows.append((key[1], sum(len(v) for v in b.values()), q, lo, hi, ev))
        if len(rows) < 2:
            print(f"\n=== {name} === 臂 {arm} 上只有 {len(rows)} 档，数据不足\n")
            continue

        print(f"\n=== {name}（窗口 {window} 步，可用带 B50 ∈ [{BAND_LOW:.0f}, {window}]）===")
        note = ("，丢掉 " + "、".join(f"{k}:{v} 条" for k, v in sorted(dropped.items()))
                if dropped else "")
        print(f"  臂 = {arm}（覆盖 {cover[arm]}/{len(steps)} 档{note}）")
        print(f"{'格':22s}{'条':>5s}{'事件':>5s}{'q':>9s}{'B50':>7s}  {'带内':>4s}"
              f"  {'r':>6s}{'需要事件':>9s}  判定")
        prev = None
        for cell, nrun, q, lo, hi, ev in rows:
            b50 = math.log(2) / q if q else float("inf")
            inband = "✓" if BAND_LOW <= b50 <= window else "✗"
            tail = ""
            if prev:
                r = q / prev[0]
                need = events_needed(r)
                sep = lo > prev[2]
                ok = separable(r, ev, prev[3])
                # 公式说「够/不够」，数据说「分离/重叠」——两者应当一致
                mark = "✓一致" if sep == ok else "✗与公式不符"
                tail = (f"{r:6.2f}{need:9.0f}  "
                        f"{'✓分离' if sep else '✗重叠'} {mark}")
            print(f"{cell:22s}{nrun:5d}{ev:5d}{q:9.4f}{b50:7.0f}  {inband:>4s}  {tail}")
            prev = (q, lo, hi, ev)

        rs = [rows[i + 1][2] / rows[i][2] for i in range(len(rows) - 1)]
        gm = math.exp(sum(math.log(x) for x in rs) / len(rs))
        n_in = sum(1 for _c, _n, q, _l, _h, _e in rows
                   if BAND_LOW <= math.log(2) / q <= window)
        print(f"  几何平均 r = {gm:.2f} ⇒ 每档需约 {events_needed(gm):.0f} 个事件，"
              f"可用带最多装 {tiers_that_fit(gm, window):.1f} 档；实测带内 {n_in} 档")

    print(f"\n设计目标 r ≈ 2–4：约 30 个事件即可分辨，150 步窗口能装 3–4 档。"
          f"\n⚠️ 三个限制见本文件头部（r 随模型变、带下界 10 是约定、这是三条阶梯上的事后规律）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
