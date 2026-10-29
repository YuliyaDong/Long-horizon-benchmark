"""第二种任务形式：**给起点与终点，问怎么走**（可达性 / 找计划）。

现在的 LHEF 只有一种形式：给 `S₀` 和动作流 `a₁..aₙ`，问每一步之后的状态 ——
测的是**执行**。这里加的是同一个底座上的另一种：给 `S₀` 与 `S*`，问一串动作。
测的是**搜索**。

## 为什么判分仍然可以精确（不需要 LLM judge）

不给每个域写动作解析器，而是**每步把 `affordances(s)` 全渲染一遍，拿模型那一行去匹配**。
`render_action` 已在接口契约里（提示词就是用它渲染动作的），所以模型看到的写法与
我们匹配的写法是同一个函数。判定 = 把匹配到的动作依次喂给 `step`，
比对 `gradable(终态)` 与 `gradable(S*)` —— 精确，且与前向任务共用同一个可判分投影。

## ⚠️ 这个技巧只在 `affordances` **完备**的域上成立

`affordances()` 的本职是给轨迹生成器**采样**动作，不是枚举合法动作空间。在采样型的域上
拿它当合法集会**把规则明确允许的命令判成非法**：实测 `filesys` 的 `affordances` 只返回
`mkdir`/`write` 各 4 个，而 `rules_prompt` 里白纸黑字写着 `cp`/`mv`/`rm`/`chmod` ——
模型写出 `cp -r /b/g1 /g1` 被判「非法动作」，**错的是判分器不是模型**。
这种缺陷会直接产出「模型不会规划」这个假结论。

| 域 | `affordances` 完备? | 能不能用这个形式 |
|---|---|---|
| `s5perm` | ✓ 全部 block × `ops_pool` | **可以** |
| `mines` / `othello` / `weiqi` | ✓ 全部合法落子/点击 | 可以 |
| `filesys` | ✗ 只有 `mkdir`/`write` 各 4 个 | **不可以** |
| `codetrace` | ✗ 只有 1 个硬编码占位动作 | **不可以** |
| `ledger` | ✗ 采样 | **不可以** |
| `life` | ✗ 空（自主演化，没有动作） | 不适用 |

⇒ 想覆盖其余四个域，必须给它们写**动作解析器**（`text → Action`），
让判分执行模型真正写下的东西，而不是在一个采样菜单里找匹配。那是这个形式的下一步工作。

## 这个形式在哪些域上成立，哪些不成立

**目标一律由 `S₀` 前向走 `k` 步生成**，所以每道题**保证有解**。这不是偷懒 ——
「`S*` 不可达」这件事只有穷举才能证，而这些域的状态空间根本不允许穷举。
于是问的是「找一条路」，不是「有没有路」。

| 域 | 可逆? | 概念上适合? | 机械上可用?（见上表） |
|---|---|---|---|
| `s5perm` | **群** | **最好**：任何目标都可达，本质是最短字问题，有理论可对照 | **✓** |
| `filesys` | 大体可逆 | 好：`mkdir`/`rm` 可撤销，计划短 | ✗ |
| `codetrace` | 赋值覆盖 | 中：可达但变量无界 | ✗ |
| `ledger` | 部分（费用已固化） | 中：部分状态不可达 | ✗ |
| `weiqi` / `othello` | 单向落子 | 差：每步只加一子，计划长度≈距离，搜索退化成模拟 | ✓ |
| `mines` | **不可逆** | 差：单调消耗格子（守恒关系） | ✓ |
| `life` | **不可逆** | —— | ✗（没有动作） |

⇒ **只有 `s5perm` 同时满足两边**。这不是巧合：可逆性让「任何目标可达」成立，
而一个能被完整枚举的动作空间正是群生成元集合。其余三个机械可用的域都是不可逆的，
在那里「找计划」会退化成「照着距离走一遍」。

## 统计口径：换了货币，机器不变

前向任务的整套机器（`S(k)`、hazard、B50、`events_needed`）建在**每步一个伯努利观测**上。
找计划任务**一个实例只给一个比特**，信息量差约两个数量级。

解决办法是换轴：令 `k` = **目标距离**（生成 `S*` 时走的步数），
`S(k)` = 「目标在 `k` 步之外时仍能找到有效计划的比例」。于是
**B50 = 一半实例仍能解出的计划长度**，`events_needed` 原样可用。
⇒ 同一套统计，测的是**搜索地平线**而不是**执行地平线**。

⚠️ 两者不可直接比较：执行的 `k` 是「走对了多少步」，搜索的 `k` 是「目标有多远」。
同一个模型两个数不同是正常的，那正是这个形式值得加的原因。
"""

from __future__ import annotations

from typing import Any

# `affordances()` 确实枚举了完整合法动作空间的域。其余域上本模块的匹配式判分**不成立**
# （会把规则允许的命令判成非法），所以 `require_complete_affordances` 直接拒绝。
AFFORDANCE_COMPLETE = frozenset({"s5perm", "mines", "othello", "weiqi"})


def require_complete_affordances(domain: str) -> None:
    """不在白名单里就拒绝，而不是给出一个偏低的分数。

    这条守卫是实测出来的：`filesys` 上模型写出 `cp -r /b/g1 /g1`（`rules_prompt` 里
    明确文档化的命令）被判「非法动作」，因为 `affordances` 只采样 `mkdir`/`write`。
    静默跑下去会得到「模型不会规划」这个**由判分器制造的**结论。
    """
    if domain not in AFFORDANCE_COMPLETE:
        raise ValueError(
            f"{domain} 的 affordances 是采样菜单而非完整动作空间，"
            f"匹配式判分会把合法命令判成非法。可用的域：{sorted(AFFORDANCE_COMPLETE)}。"
            f"要支持 {domain} 需要先给它写 text→Action 解析器。")


def target_spread(system, s0: Any, ks: list[int], rng, reps: int = 6) -> dict:
    """每个 `k` 上，目标与起点**实际差多少个可判分字段**。

    这是 §X 那条判据搬到新形式上：**旋钮涨 N 倍，实际难度是否也涨 N 倍**。
    实测 `s5perm` 上 `k` 从 16 涨到 128（8 倍），真实最少交换数只从 15.3 到 21.0（1.37 倍）——
    因为 8 个 block × 每 block 最多 4 次交换，**距离上限就是 32**。
    `k` 在那之后是**虚旋钮**：随机游走早已混合，再走多少步都落在同一圈。

    ⇒ 加新形式时先跑这个预检，别在饱和了的档上花 run。
    """
    from task_generator.core.util import gradable_of

    def fields(a, b):
        fa, fb = gradable_of(system, a), gradable_of(system, b)
        return sum(1 for x, y in zip(_leaves(fa), _leaves(fb)) if x != y)

    out = {}
    for k in ks:
        vals = []
        for i in range(reps):
            tgt, path = make_target(system, s0, k, rng)
            if len(path) == k:
                vals.append(fields(s0, tgt))
        out[k] = (sum(vals) / len(vals)) if vals else float("nan")
    return out


def _leaves(node, acc=None):
    """按确定顺序摊平成标量序列，供逐字段比较。"""
    acc = [] if acc is None else acc
    if isinstance(node, dict):
        for key in sorted(node):
            _leaves(node[key], acc)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _leaves(v, acc)
    else:
        acc.append(node)
    return acc


def make_target(system, s0: Any, k: int, rng) -> tuple[Any, list]:
    """从 `s0` 前向随机走 `k` 步，返回 (目标状态, 走过的动作)。

    走过的路只作**存在性证明**（保证有解）与长度参照，**不作标准答案** ——
    任何能到达同一个可判分投影的路都算对。
    """
    s, path = s0, []
    for _ in range(k):
        acts = system.affordances(s)
        if not acts:
            break
        a = acts[rng.randrange(len(acts))]
        path.append(a)
        s = system.step(s, a)
    return s, path


def replay(system, s0: Any, lines: list[str], max_steps: int = 512):
    """把模型给的动作行依次匹配并执行。返回 `(终态, 走了几步, 错误原因或 None)`。

    匹配靠 `render_action`：模型在提示词里看到的动作写法与这里匹配的是同一个函数，
    所以不需要为每个域另写解析器，也不存在「解析器与提示词不一致」这条常见裂缝。
    """
    s = s0
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        if i >= max_steps:
            return s, i, f"超过 {max_steps} 步上限"
        table = {system.render_action(a): a for a in system.affordances(s)}
        if line not in table:
            # 不做模糊匹配：容错会把「说了个不合法的动作」悄悄变成「走了个别的动作」。
            return s, i, f"第 {i+1} 行不是当前状态下的合法动作：{line[:60]!r}"
        s = system.step(s, table[line])
    return s, len(lines), None


def grade_plan(system, s0: Any, target: Any, lines: list[str]) -> dict:
    """判定一条计划：重放 → 比对可判分投影。

    `reached` 是唯一的正确性判据；`steps` 只用来看它是否绕路
    （比参照路径长不算错 —— 我们问的是「能不能到」，不是「最短」）。
    """
    from task_generator.core.util import gradable_of

    end, used, err = replay(system, s0, lines)
    if err:
        return {"reached": False, "steps": used, "error": err}
    ok = gradable_of(system, end) == gradable_of(system, target)
    return {"reached": bool(ok), "steps": used, "error": None}


def action_menu(system, s0: Any, cap: int = 240) -> tuple[str, bool]:
    """把可用动作的**准确写法**列出来，并说明这个集合是否随状态变。

    必须列：前向任务里模型只需要**读**动作，从不需要**写**，所以那套句式
    从来没进过提示词。实测 `s5perm` 的合法写法是整句
    `group 1: swap the pieces at positions 1 and 2.`，而模型写的是 `swap 1 2 5` ——
    **不列出来的话，这个形式测的是「能不能猜中我们的句式」，不是搜索。**
    """
    a0 = [system.render_action(a) for a in system.affordances(s0)]
    s1 = system.step(s0, system.affordances(s0)[0]) if a0 else s0
    fixed = a0 == [system.render_action(a) for a in system.affordances(s1)]
    shown = a0 if len(a0) <= cap else a0[:cap]
    head = ("The action set is the same at every state. "
            if fixed else
            "⚠️ The action set changes with the state; the list below is for START only. ")
    if len(a0) > cap:
        head += f"Showing {cap} of {len(a0)}. "
    return head + "Write actions exactly as written here:\n" + "\n".join(shown), fixed


def prompt(system, s0: Any, target: Any, k: int) -> str:
    """任务提示：规则 + **动作写法清单** + 起点 + 终点。

    **给出参照距离 `k`**，因为不给的话模型无法判断该找多长的计划，
    而我们要测的是「能不能到」而不是「能不能猜出该走多远」。
    """
    menu, _fixed = action_menu(system, s0)
    return (
        system.rules_prompt()
        + "\n\nYou are given a START state and a TARGET state.\n"
        + "Output a sequence of actions that transforms START into TARGET.\n"
        + f"A solution of exactly {k} actions exists; longer valid ones also count.\n"
        + "Write ONE action per line, with no numbering and no commentary.\n\n"
        + "AVAILABLE ACTIONS — " + menu
        + "\n\nSTART:\n" + system.render(s0)
        + "\n\nTARGET:\n" + system.render(target) + "\n"
    )
