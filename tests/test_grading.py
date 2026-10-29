#!/usr/bin/env python3
"""判分器自测集：判分器一旦漂移，这里必须失败。

用真实实例构造对抗回复，走**完整判分路径**（文本 → 解析 → 规范序列化比对）：
- 正确答案的格式变体（多余空格、前后说明文字）→ 必判对
- 抄写上一步 → 必判错
- 文本上改一个字符（等价于单点/换位错误）→ 必判错
- 空回复 / 无状态块 → 必判错（记为解析失败）
- 签名通道：单点扰动必须被检出（这是闸门 h 的回归测试）

  python tests/test_grading.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.grading.channels import grade_signature, grade_state  # noqa: E402
from task_generator.core import registry  # noqa: E402
from task_generator.core.driver import load_instances, rollout  # noqa: E402
from task_generator.core.interfaces import Knobs, RuleSpec  # noqa: E402
from task_generator.core.perturb import flip_one  # noqa: E402

# 每个域在渲染文本里可安全替换的字符对（构造"单点错误"）
FLIPS = {
    "life": [("#", "."), (".", "#")],
    "mines": [("?", "0")],
    "othello": [("X", "O"), ("O", "X")],
    "weiqi": [("X", "O"), ("O", "X")],
    "ledger": [("0", "1"), ("1", "2")],
    "filesys": [("644", "755"), ("755", "644")],
    "codetrace": [("0", "1"), ("1", "2")],
    "s5perm": [("A", "B"), ("B", "A")],
}


def mutate_text(text: str, cat: str) -> str | None:
    """在渲染文本里替换一个字符/片段，得到一个"算错但格式合法"的回复。"""
    for a, b in FLIPS[cat]:
        i = text.find(a)
        if i >= 0:
            return text[:i] + b + text[i + len(a) :]
    return None


def main() -> int:
    fails: list[str] = []
    for cat in registry.DOMAINS:
        ins = load_instances(cat)
        if not ins:
            continue
        d = ins[0]
        gen = registry.get(cat)
        system = gen.build(d["seed"], Knobs(**d["knobs"]), RuleSpec(**d["rule"]))
        st, _, _ = rollout(system, d.get("actions"), min(8, d["steps"]))
        truth, prev = st[-1], st[-2]
        good = system.render(truth)

        checks: list[tuple[str, str, bool]] = [
            ("exact-correct", f"STATE:\n{good}", True),
            ("whitespace-noise",
             "STATE:\n" + "\n".join("  " + ln + "  " for ln in good.splitlines()) + "\n\n", True),
            ("leading-commentary", f"Working through it now.\nSTATE:\n{good}", True),
            ("empty", "", False),
            ("no-state-block", "I cannot compute this.", False),
        ]
        if system.render(prev) != good:
            checks.append(("copy-forward", f"STATE:\n{system.render(prev)}", False))
        mut = mutate_text(good, cat)
        if mut and mut != good:
            checks.append(("one-char-wrong", f"STATE:\n{mut}", False))

        for name, reply, want in checks:
            got, info = grade_state(reply, system, truth)
            if got != want:
                fails.append(f"{cat}/{name}: 期望 {want} 实得 {got} {info}")

        # 签名通道回归：单点扰动必须被检出
        rng = random.Random(2)
        bad = flip_one(truth, rng)
        if bad is not None and system.signature(bad) != system.signature(truth):
            pass  # 检出，符合预期
        elif bad is not None:
            fails.append(f"{cat}/signature-flip: 单点扰动未被签名检出")
        if bad is not None:
            reply = "SIG: " + " ".join(map(str, system.signature(bad)))
            if grade_signature(reply, system.signature(truth)):
                fails.append(f"{cat}/signature-grade: 错误签名被判为正确")

    if fails:
        print(f"{len(fails)} 项失败：")
        for f in fails[:20]:
            print("  " + f)
        return 1
    print("判分器自测集全绿（8 域 × 6–7 个对抗用例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
