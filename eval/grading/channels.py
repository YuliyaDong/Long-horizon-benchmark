"""三档判分通道的解析与比对。全部是确定性程序比对——任何环节不许 LLM judge。

设计要点：relay 臂把模型输出的**快照文本原样**传回下一步，因此不需要每域写解析器；
exact 通道用规范化文本相等来判分（对"抄写"天然免疫：抄写必漏变更格）。
"""

from __future__ import annotations

import re

MARK_SIG = "SIG:"
MARK_STATE = "STATE:"
MARK_ANS = "ANS:"

# 跨域的判分规则版本，写进结果行和 config 的 grading_rules 字段（scripts/run.py）；没有该字段的旧记录按 g1。
# g1：取最后一个 STATE 块判分。
# g2（2026-11-02）：回复必须恰好有一个 STATE 块；多于一个即判该步失败，原因记为多状态输出
#     （multi_state），不触发格式重问——与 g1 下已有记录的处理一致（当时多块回复能解析，没有重问）。
#     诊断里另记第一个、最后一个块是否与参考一致，只作分析，不改判。
GRADING_RULES = "g2"


def norm_block(text: str) -> str:
    """规范化多行状态文本：去首尾空白、丢空行、压缩行内多余空格。"""
    lines = []
    for ln in text.strip().splitlines():
        ln = re.sub(r"[ \t]+", " ", ln.strip())
        if ln:
            lines.append(ln)
    return "\n".join(lines)


def extract_state(text: str) -> str:
    """取 STATE: 之后的块（若无标记则取全文）。"""
    i = text.rfind(MARK_STATE)
    body = text[i + len(MARK_STATE) :] if i >= 0 else text
    body = re.split(r"\n\s*(?:SIG:|ANS:)", body)[0]
    return norm_block(body)


def extract_ints(text: str, marker: str = MARK_SIG) -> list[int] | None:
    """取 SIG: 之后那一段里的整数序列。"""
    i = text.rfind(marker)
    seg = text[i + len(marker) :] if i >= 0 else text
    seg = seg.split("\n\n")[0]
    nums = re.findall(r"-?\d+", seg)
    return [int(x) for x in nums] if nums else None


def extract_answer(text: str) -> str:
    i = text.rfind(MARK_ANS)
    seg = text[i + len(MARK_ANS) :] if i >= 0 else text
    return seg.strip().split("\n")[0].strip().strip(".。")


def grade_signature(reply: str, truth: list[int]) -> bool:
    got = extract_ints(reply)
    return got is not None and got == list(truth)


def parsed_signature(reply: str, n_expected: int) -> bool:
    """能否解析出**长度正确**的整数序列。用于把格式失败与执行错误分开计数。"""
    got = extract_ints(reply)
    return got is not None and len(got) == n_expected


def parsed_state(reply: str, truth_render: str) -> bool:
    """行数启发式的可解析性判据。

    **不要用它做格式合规判据**：行数对但内容是散文会被判为合规，正确答案多一行说明
    反被判为不合规。快照通道请用 `grade_state(...)[1]["parse_fail"]`（走域自己的
    `parse_state`）。此函数只保留给旧结果的兼容读取与判分自测。
    """
    got = extract_state(reply)
    return bool(got) and len(got.splitlines()) == len(norm_block(truth_render).splitlines())


def grade_exact(reply: str, truth_render: str) -> bool:
    return extract_state(reply) == norm_block(truth_render)


def grade_probe(reply: str, truth: str) -> bool:
    got = extract_answer(reply).lower()
    t = truth.strip().lower()
    if got == t:
        return True
    m = re.findall(r"-?\d+", got)  # 容许 "答案是 12" 这类包裹
    return bool(m) and m[-1] == t


# --------------------------------------------------------------------------- #
# 状态精确判分（头条）：解析回状态 → 规范序列化字节比对 → 跑不变量 → 字段级 diff
# --------------------------------------------------------------------------- #
def _sort_key(v):
    """跨类型可排序：叶子现在可能是 None / bool / int / str，不能直接比较。"""
    return (v is None, type(v).__name__, str(v))


def _walk_all(node, path=()) -> list[tuple]:
    """收集**所有**标量叶子（含字符串与 None）。

    诊断不能只看整数：filesys 的节点类型 `t` ∈ {"d","f"} 是字符串，一条 mkdir/touch
    混淆在旧实现里报成 `n_wrong=0, kind="none"`——判错了却说没有字段不同。
    扰动族（闸门 h）仍只动 int/bool 叶子，那里"翻转"才有语义。
    """
    if isinstance(node, dict):
        out = []
        for k in sorted(node, key=str):
            out += _walk_all(node[k], path + (k,))
        return out
    if isinstance(node, list):
        out = []
        for i, v in enumerate(node):
            out += _walk_all(v, path + (i,))
        return out
    return [(path, node)]


def field_diff(got, truth, prev=None) -> dict:
    """字段级差异。只作诊断，**绝不进地平线判据**（部分分会被抄写刷）。

    给了 `prev`（上一步的真实状态）就能把错误拆成三类，而这个区分在某些域上是关键：
    `mines` 每步只该改 **1.0** 个字段，而 `gpt-5.6-sol` 出错时改了 **6.1** 个
    （结论 XXI）。光看 `n_wrong` 分不出它是「多碰了不该碰的格子」还是「该改的算错了」，
    而在 mines 上那正是「连锁范围算错」与「某格取值算错」的区别。

    - `spurious`：**不该变的字段被改了**（`prev == truth` 而 `got != truth`）
    - `botched`：该变的字段变错了（`prev != truth` 且 `got != truth` 且 `got != prev`）
    - `missed`：该变的字段没动（`prev != truth` 而 `got == prev`）

    三者之和等于 `n_wrong`。`prev` 缺省时这三个键不出现，老数据的读法不变。
    """
    a = dict(_walk_all(got))
    b = dict(_walk_all(truth))
    keys = set(a) | set(b)
    wrong = [k for k in keys if a.get(k) != b.get(k)]
    kind = "none"
    if wrong:
        if len(wrong) == 1:
            kind = "single_field"
        elif len(wrong) == 2 and sorted(
            (a.get(k) for k in wrong), key=_sort_key
        ) == sorted((b.get(k) for k in wrong), key=_sort_key):
            kind = "transpose"  # 两处值互换：按行聚合的通道对此天然盲
        elif len(wrong) <= 0.1 * max(1, len(keys)):
            kind = "local"
        else:
            kind = "diffuse"
    out = {
        "n_fields": len(keys),
        "n_wrong": len(wrong),
        "kind": kind,
        "fields": [list(k) if isinstance(k, tuple) else k for k in sorted(wrong, key=str)[:6]],
    }
    if prev is not None:
        c = dict(_walk_all(prev))
        spurious = botched = missed = 0
        for k in wrong:
            changed_by_truth = c.get(k) != b.get(k)
            if not changed_by_truth:
                spurious += 1                      # 不该变的被改了
            elif a.get(k) == c.get(k):
                missed += 1                        # 该变的没动
            else:
                botched += 1                       # 该变的变错了
        out.update(spurious=spurious, botched=botched, missed=missed,
                   n_should_change=sum(1 for k in keys if c.get(k) != b.get(k)))
    return out


def state_blocks(text: str) -> list[str]:
    """按行首的 STATE: 切出的各个状态块（规范化后）。"""
    parts = re.split(r"(?m)^[ \t]*" + re.escape(MARK_STATE), text)
    return [norm_block(re.split(r"\n\s*(?:SIG:|ANS:)", p)[0]) for p in parts[1:]]


def _block_ok(body: str, system, truth) -> bool | None:
    from task_generator.core.util import canon, gradable_of

    try:
        parsed = system.parse_state(body)
    except Exception:  # noqa: BLE001
        return None
    return None if parsed is None else canon(parsed) == canon(gradable_of(system, truth))


def grade_state(reply: str, system, truth, prev=None) -> tuple[bool, dict]:
    """头条判分。返回 (是否正确, 诊断信息)。"""
    from task_generator.core.util import canon, gradable_of

    blocks = state_blocks(reply)
    if len(blocks) > 1:  # 规则 g2，见 GRADING_RULES
        return False, {
            "parse_fail": False,
            "multi_state": len(blocks),
            "first_block_ok": _block_ok(blocks[0], system, truth),
            "last_block_ok": _block_ok(blocks[-1], system, truth),
            "reason": f"{len(blocks)} STATE blocks",
        }
    body = extract_state(reply)
    if not body:
        return False, {"parse_fail": True, "reason": "no STATE block"}
    try:
        parsed = system.parse_state(body)
    except Exception as e:  # noqa: BLE001
        return False, {"parse_fail": True, "reason": f"{type(e).__name__}: {e}"[:120]}
    if parsed is None:
        return False, {"parse_fail": True, "reason": "unparseable"}
    target = gradable_of(system, truth)
    ok = canon(parsed) == canon(target)
    inv_ok = True
    try:
        system.invariants(parsed)
    except Exception:  # noqa: BLE001
        inv_ok = False  # 结构非法：与"算错但合法"是不同的失败类别
    info = {"parse_fail": False, "invariant_ok": inv_ok}
    if not ok:
        info["diff"] = field_diff(parsed, target, gradable_of(system, prev) if prev is not None else None)
    return ok, info
