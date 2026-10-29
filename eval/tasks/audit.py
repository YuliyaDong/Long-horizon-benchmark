"""第三种任务形式：**给一条走错了的轨迹，问从哪一步开始错**。

前向任务问「你能不能**产生**正确状态」，这一种问「你能不能**发现**别人的状态错了」。
两者的算力形状不同：产生要求写出整个状态，发现只要求读与核对。
如果核对确实便宜得多，模型在这里应当明显更好 —— 而这是可测的。

## 轨迹怎么造：错误必须**往后传**

在第 `t` 步注入一个扰动（复用 `task_generator/core/perturb.py` 的四个结构族，
它们已经过闸门 h 验证「在判分通道里可见」），然后**从被扰动的状态继续按规则演化**。

这一点是关键：若只改第 `t` 步而后面保持真值，第 `t` 与 `t+1` 步会互相矛盾，
读者**只要两两比对相邻步**就能找到，测的是局部一致性检查。
往后传之后，`t` 之后的每一步都与它（错误的）前驱自洽 ——
要找出首个偏离，**必须按规则自己算一遍**。那才是「审计一条长轨迹」的真实难度。

## 判分：精确的整数比较，外加一个必需的对照

答案是一个步号。⚠️ 必须掺入**未被污染**的轨迹（答案 = `none`），否则一个
「总是报个数字」的模型也能拿分 —— 分不出「找到了错误」与「猜了一个位置」。

## 统计口径

一个实例一个比特。两条轴都有意义，且都能套用前向任务的机器：

- 按**轨迹长度** `n`：`S(n)` = 长度 `n` 时仍能定位的比例 ⇒ 审计地平线；
- 按**错误深度** `t`：深处的错误是不是更难发现 —— 这一条直接延伸结论 §XXV
  （单字段读取随任务深度退化），因为「在 150 步轨迹里找出错处」是更强的读取任务。
"""

from __future__ import annotations

import copy
from typing import Any

from task_generator.core.perturb import FAMILIES


def _clean(trace) -> list:
    return [copy.deepcopy(s) for s in trace.states]


def build_transcript(system, trace, t: int | None, rng, family: str | None = None):
    """造一条轨迹：`t` 为 `None` 时是干净的对照，否则从第 `t` 步起注入并**往后传**。

    返回 `(状态列表, 实际注入步或 None, 用的扰动族或 None)`。
    注入失败（该族在这个状态上无从下手）时返回干净轨迹并把注入步置 `None` ——
    **不静默改用别的族**，否则「这条为什么是干净的」会说不清楚。
    """
    states = [copy.deepcopy(s) for s in trace.states]
    if t is None:
        return states, None, None

    fam = family or sorted(FAMILIES)[rng.randrange(len(FAMILIES))]
    hurt = FAMILIES[fam](copy.deepcopy(states[t]), rng)
    if hurt is None:
        return states, None, None

    # ⚠️ 注入必须在**模型看得见的渲染里**真的不一样。扰动族只保证「签名通道能检出」，
    # 不保证它落在 `render` 呈现的字段上；若渲染一模一样，这道题**无解而我们还标了答案** ——
    # 那会把「模型没找到」记成能力问题。渲染相同就退回干净轨迹。
    if system.render(hurt) == system.render(states[t]):
        return _clean(trace), None, None

    # ⚠️ 扰动是在 JSON 叶子上做的结构操作，能造出**域外的非法状态**。
    # 实测 `weiqi` 上从这种状态重演会直接崩（`cap[p-1]` 越界）。
    # 用接口里的 `invariants` 拦住：我们要呈现的是**模型可能真的写出来的错误状态**，
    # 而不是一个规则下不存在的状态 —— 后者上「下一步是什么」根本没有定义。
    try:
        system.invariants(hurt)
    except Exception:
        return _clean(trace), None, None

    states[t] = hurt
    # 从被扰动的状态继续按规则演化：`t` 之后每一步都与其（错误的）前驱自洽，
    # 所以两两比对相邻步找不出来，必须自己按规则重算。
    try:
        for i in range(t + 1, len(states)):
            a = None if trace.actions is None else trace.actions[i - 1]
            states[i] = system.step(states[i - 1], a)
    except Exception:
        # 通过了不变量却仍然崩：这条实例作废（返回干净轨迹），但**不掩盖** ——
        # 频繁出现说明该域的 `invariants` 没覆盖住 `step` 的前置条件。
        return _clean(trace), None, None
    return states, t, fam


def prompt(system, trace, states: list) -> str:
    """任务提示：规则 + 逐步的（动作，状态）+ 输出格式**在首尾各说一次**。

    ⚠️ 只在开头说会引入一个混淆项：格式说明被一条 48 步的轨迹隔开之后，
    「没按格式作答」既可能是没找到错步，也可能是没记住格式 —— 而我们要测的是前者。
    实测第一条干净对照就是 `no_answer`（329 秒、没有 `ANS:` 行）。
    这与找计划任务里「必须列出动作的准确写法」是同一条道理：
    **把不想测的东西从任务里拿掉，而不是让它混进分数。**
    """
    lines = [system.rules_prompt(),
             "\nBelow is a transcript of one run: the initial state, then for each step "
             "the action taken and the state that was reported afterwards.",
             "AT MOST ONE step is the first place where the reported state does not follow "
             "from the rules; every later state was then computed from that wrong state, so "
             "later steps look self-consistent.",
             "Answer with exactly one line: `ANS: <step number>` for the FIRST wrong step, "
             "or `ANS: none` if every step follows the rules.",
             "\nSTEP 0 (initial state):", system.render(states[0])]
    for i in range(1, len(states)):
        a = None if trace.actions is None else trace.actions[i - 1]
        lines.append(f"\nSTEP {i} — action: {system.render_action(a) if a is not None else '(none)'}")
        lines.append(system.render(states[i]))
    lines.append("\nNow answer. Exactly one line, nothing else: "
                 "`ANS: <step number>` for the FIRST step whose state does not follow "
                 "from the rules, or `ANS: none` if every step follows them.")
    return "\n".join(lines)


def grade(reply: str, truth: int | None) -> dict:
    """判定：抽出 `ANS:` 后的答案，与真值精确比较。

    `none` 与数字必须分开处理 —— 把「说没有错」和「答错了位置」混成一个错误率，
    就看不出模型是漏检还是误报，而这两者对「能不能审计」的含义完全不同。
    """
    import re

    m = re.findall(r"ANS:\s*([A-Za-z0-9_]+)", reply or "")
    if not m:
        return {"ok": False, "said": None, "kind": "no_answer"}
    said = m[-1].strip().lower()
    if said in ("none", "no", "0", "null"):
        return {"ok": truth is None, "said": None,
                "kind": "true_negative" if truth is None else "miss"}
    try:
        got = int(said)
    except ValueError:
        return {"ok": False, "said": said, "kind": "unparseable"}
    if truth is None:
        return {"ok": False, "said": got, "kind": "false_alarm"}
    return {"ok": got == truth, "said": got,
            "kind": "hit" if got == truth else "wrong_step"}
