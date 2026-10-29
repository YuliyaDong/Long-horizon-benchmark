#!/usr/bin/env python3
"""签名判分通道**漏检**多少真实的错误状态？

  python scripts/channel_loss.py --domains mines life weiqi othello

## 为什么这个数比「签名是不是单射」重要

`test_no_new_domain_ships_a_lossy_headline_channel` 判的是 `len(signature) < n_fields`，
那只说明签名**可能**把两个状态映到一起。四个域的签名是二值盘面的**行/列边际**，
数学上当然不单射（2×2 交换保持所有边际）。但基准关心的不是存在性，而是：

    **模型实际会犯的那些错，有多大比例签名看不见？**

看不见的错会被判成对、run 继续跑 ⇒ 不只是「p̂ 是上界」，而是**整条生存曲线偏乐观**、
B50/B90 被系统性抬高。所以这个漏检率直接是发布网格上那些数字的偏差上界。

## 怎么测

错误的现实模型是「模型执行了**另一个合法动作**」——它读错了指令、点错了格子、
下错了位置。所以对轨迹上的每个状态 `s`、正确动作 `a`，取若干替代动作 `a'`，比较

    signature(step(s, a))  ==  signature(step(s, a'))

相等就是一次漏检。这与「随机翻转几个 bit」不同：随机扰动多半会改变边际，
会把漏检率报得过于乐观；而合法动作产生的状态是模型真正可能写出来的那些。

自治域（`life` 没有动作）用另一种错误模型：**演化一步的邻域扰动**——
取正确后继与「把某个活细胞挪到同一行的另一列」的对照，这正是行边际看不见的那类错。

第二个错误模型是**随机 k 格翻转**（模型"重新想象"了盘面而不是执行错一个动作），
第三个是**刻意构造的 2×2 交换**——保持所有行列边际的最小结构。第三个按定义 100% 漏检，
它在这里的作用是**阳性对照**：证明这套测量能看见漏检，那 0.0000 才有意义。

⚠️ 结论的边界：这三类之外还可能有别的错误结构。能说的是「这三类里只有刻意构造的会漏」，
不能说「签名单射」——它不是。
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task_generator.core import registry

# 每域取多少个状态、每个状态试多少个替代动作
STATES_PER_DOMAIN = 40
ALTS_PER_STATE = 12


def sig_key(sysm, s) -> tuple:
    return tuple(sysm.signature(s))


def full_key(sysm, s) -> str:
    """状态的无损键。用 render 的默认记法——它按定义能被 parse_state 还原（闸门 i）。"""
    return sysm.render(s)


def legal_alts(sysm, s, rng: random.Random, n: int) -> list:
    """从当前状态的合法动作里采样。域的动作集合没有统一接口，按域取。"""
    dom = sysm.domain
    if dom == "mines":
        hidden = [(r, c) for r in range(sysm.h) for c in range(sysm.w)
                  if not s["rev"][r][c]]
        rng.shuffle(hidden)
        return [{"r": r, "c": c} for r, c in hidden[:n]]
    if dom in ("weiqi", "othello"):
        empty = [(r, c) for r in range(sysm.n) for c in range(sysm.n)
                 if s["b"][r][c] == 0]
        rng.shuffle(empty)
        out = []
        for r, c in empty:
            a = {"r": r, "c": c}
            try:                                  # 非法落子（自杀/无翻转）跳过
                if sysm.step(s, a) != s:
                    out.append(a)
            except Exception:
                continue
            if len(out) >= n:
                break
        return out
    return []


AUTONOMOUS = {"life"}          # 没有动作的域；其余域动作接口没覆盖就报「没造出对照」


def perturb_autonomous(sysm, s, rng: random.Random, n: int) -> list:
    """自治域的错误模型：把后继状态里一个活细胞挪到**同一行**的另一列。

    这是行边际完全看不见的那类错；列边际能看见它，所以这个测试直接量的是
    「行+列一起够不够」——而不是一个稻草人。
    """
    nxt = sysm.step(s, None)
    h, w = sysm.h, sysm.w
    out = []
    for _ in range(n * 6):
        r = rng.randrange(h)
        live = [c for c in range(w) if nxt[r][c]]
        dead = [c for c in range(w) if not nxt[r][c]]
        if not live or not dead:
            continue
        g = [row[:] for row in nxt]
        g[r][rng.choice(live)] = 0
        g[r][rng.choice(dead)] = 1
        out.append(g)
        if len(out) >= n:
            break
    return out


def board(sysm, s):
    """取出盘面这一层。三个域把它放在不同的键下。"""
    return s if sysm.domain == "life" else s["rev" if sysm.domain == "mines" else "b"]


def with_board(sysm, s, g):
    import copy
    if sysm.domain == "life":
        return g
    t = copy.deepcopy(s)
    t["rev" if sysm.domain == "mines" else "b"] = g
    return t


def measure_random(sysm, s, rng: random.Random, k: int, n: int = 2000) -> tuple[int, int]:
    """随机翻 k 格：模型「重新想象盘面」而不是执行错一个动作。"""
    g0 = board(sysm, s)
    H, W = len(g0), len(g0[0])
    sig0 = sig_key(sysm, s)
    tot = mis = 0
    for _ in range(n):
        g = [r[:] for r in g0]
        for _ in range(k):
            r, c = rng.randrange(H), rng.randrange(W)
            g[r][c] = 0 if g[r][c] else 1
        if g == g0:
            continue
        tot += 1
        mis += sig_key(sysm, with_board(sysm, s, g)) == sig0
    return tot, mis


def measure_switch(sysm, s, rng: random.Random, n: int = 20000) -> tuple[int, int]:
    """保边际的 2×2 交换 —— **阳性对照**：这类按定义必须 100% 漏检。

    在 `a b / c d` 四格上把 `1 0 / 0 1` 换成 `0 1 / 1 0`，行和与列和都不变。
    非二值的域（weiqi/othello 有黑/白/空）按**每种颜色**的边际算，所以同一种颜色的
    交换同样保边际。mines 的 `rev` 是布尔，要按真值比而不是按 `== 1` 比 ——
    先前那版就栽在这里，把「没采到样」印成了 0 个对照。
    """
    g0 = board(sysm, s)
    H, W = len(g0), len(g0[0])
    sig0 = sig_key(sysm, s)
    tot = mis = 0
    for _ in range(n):
        r1, r2 = rng.randrange(H), rng.randrange(H)
        c1, c2 = rng.randrange(W), rng.randrange(W)
        if r1 == r2 or c1 == c2:
            continue
        v = g0[r1][c1]
        if not v or g0[r2][c2] != v or g0[r1][c2] or g0[r2][c1]:
            continue                              # 需要 v 0 / 0 v 这个花样
        g = [r[:] for r in g0]
        z = type(v)(0) if not isinstance(v, bool) else False
        g[r1][c1] = g[r2][c2] = z
        g[r1][c2] = g[r2][c1] = v
        tot += 1
        mis += sig_key(sysm, with_board(sysm, s, g)) == sig0
    return tot, mis


def real_trace(dom: str, cell: str, seed: int):
    """生成器给的**真实**动作序列。走这条线才是基准实际经过的状态。

    先前用自己拼的推进逻辑，othello 上一走就断（合法着法少，启发式采不到），
    结果一直在 4 子的初始盘上量 —— 量出来的 0.0000 只是「盘太空」。
    """
    gen = registry.get(dom)
    knobs = registry.CELLS[dom][cell]
    sysm = gen.build(seed, knobs, gen.default_rule)
    return sysm, gen.actions(sysm, seed, knobs)


def measure(dom: str, cell: str, seed: int = 1000) -> dict:
    sysm, acts = real_trace(dom, cell, seed)
    rng = random.Random(seed)
    s = sysm.initial()
    total = missed = 0
    for i in range(min(STATES_PER_DOMAIN, len(acts) if acts else STATES_PER_DOMAIN)):
        a_true = acts[i] if acts else None
        good = sysm.step(s, a_true)
        gk, gs = full_key(sysm, good), sig_key(sysm, good)
        if acts:
            for a in legal_alts(sysm, s, rng, ALTS_PER_STATE):
                bad = sysm.step(s, a)
                if full_key(sysm, bad) == gk:
                    continue                      # 真的是同一个状态，不算漏检
                total += 1
                missed += sig_key(sysm, bad) == gs
        else:                                     # 自治域：没有动作，用邻域扰动
            for bad in perturb_autonomous(sysm, s, rng, ALTS_PER_STATE):
                total += 1
                missed += tuple(sig_key(sysm, bad)) == gs
        s = good
    return {"domain": dom, "cell": cell, "pairs": total, "missed": missed,
            "rate": missed / total if total else float("nan")}


def deep_state(dom: str, cell: str, n: int = 40):
    """走 n 步之后的状态。空盘上量不出 2x2 交换，阳性对照就没有着落。"""
    sysm, acts = real_trace(dom, cell, 1000)
    s = sysm.initial()
    for i in range(n):
        s = sysm.step(s, acts[i] if acts else None)
    return sysm, s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", required=True,
                    help="形如 mines/w2s150@20x20")
    a = ap.parse_args()

    print(f"{'格':30s}{'错误模型':22s}{'对照':>7s}{'漏检':>6s}{'漏检率':>9s}")
    verdicts = []
    for spec in a.cells:
        dom, cell = spec.split("/", 1)
        r = measure(dom, cell)
        note = "没造出对照" if r["pairs"] == 0 else ("✓ 全部可见" if r["rate"] == 0 else "✗ 有漏检")
        print(f"{spec:30s}{'执行错一个合法动作':18s}{r['pairs']:7d}{r['missed']:6d}"
              f"{r['rate']:9.4f}  {note}")
        sysm, s = deep_state(dom, cell)
        rng = random.Random(7)
        for k in (2, 6, 12):
            t, m = measure_random(sysm, s, rng, k)
            print(f"{'':30s}{'随机翻 ' + str(k) + ' 格':18s}{t:7d}{m:6d}{m / t if t else float('nan'):9.4f}")
        t, m = measure_switch(sysm, s, rng)
        ok = t > 0 and m == t
        print(f"{'':30s}{'2x2 交换（阳性对照）':16s}{t:7d}{m:6d}"
              f"{m / t if t else float('nan'):9.4f}  "
              f"{'✓ 仪器能看见漏检' if ok else '⚠ 没采到样，本域的 0.0000 无阳性对照背书'}")
        verdicts.append((spec, r["rate"], ok))
        print()

    print("=== 读法 ===")
    unbacked = [v[0] for v in verdicts if not v[2]]
    if unbacked:
        print(f"⚠️ 这些域没采到阳性对照样本，它们的 0.0000 只是「没测出」而非「测过没有」：{unbacked}")
    print("\n漏检率 ≈ 每步错误被判成对的概率 p_miss。一条 run 的观测断裂点会被推后约")
    print("1/(1-p_miss) 倍 —— 所以 p_miss=0.10 意味着 B50 被抬高约 11%。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
