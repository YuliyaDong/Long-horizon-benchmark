#!/usr/bin/env python3
r"""跑测试套件，只有**确实全绿**才返回 0 —— 提交前的门。

  python scripts/verify.py            # 跑全套
  python scripts/verify.py -k hazard  # 传给 pytest 的额外参数

## 为什么需要它

2026-08-05 我用的门是 `grep -c "FAILED|ERROR"`，为 0 就提交。这个判据在**套件没跑完**时
也成立：我 `pkill` 掉那次 pytest 之后，输出里既没有 FAILED 也没有 ERROR，于是门放行，
一个**没跑过测试的提交**被推了出去（日志里留着 `测试 0 个, 失败 0` / `pushed`）。

「没有失败」和「通过了」不是一回事。缺失的信号不能当成好消息 —— 所以这里要求一个
**肯定的**证据：pytest 的 `N passed` 汇总行、N 不低于下限、且退出码为 0。

## 用法：**先 `git add`，再跑门**

    git add <要提交的文件>
    python scripts/verify.py && git commit -F <消息文件> -- <同样那些文件>

顺序很要紧。门要跑好几分钟，如果 `git add` 排在门**之后**，那几分钟里改的任何东西
都会被一起 stage 进去，于是提交信息描述的是 A，落地的是 A+B。
2026-08-14 这样发生了五次（结论文档的整节内容进了一个讲脚本修复的提交）。

`git commit -- <路径>` 取的是**工作区**内容而不是索引，所以「先 add 再改」也拦不住 ——
唯一可靠的做法是**门跑着的时候不动那几个文件**。
被 kill、超时、collection error、导入失败，全都拿不到那行，一律判失败。

`MIN_TESTS` 是防「测试被意外过滤掉」的下限：`-k` 打错字会让套件只跑 0–2 个用例然后
「通过」，那同样不该算过关。传了 `-k` / `-m` 这类筛选参数时自动放宽（那时本来就是子集）。
"""

from __future__ import annotations

import re
import subprocess
import sys

MIN_TESTS = 60          # 全套的下限；见模块文档
FILTER_FLAGS = ("-k", "-m", "--deselect", "--lf", "--ff")

# pyproject 里已经有 `addopts = "-q"`，所以这里**不能**再传 `-q`：那会变成 `-qq`，
# 把 `N passed` 汇总行整个吞掉——我第一版正是这样把自己的判据打空的。
# 于是判据改用 pytest 的**退出码**，它才是权威信号：
#   0 = 跑完且全通过 / 1 = 有失败 / 2 = 被中断 / 5 = 一个都没收集到 / 143 = 被 kill
PYTEST_OK = 0


def progress_count(out: str) -> int:
    """从进度行数出用例数（`....s..F..` 那一行）。汇总行不可靠时的兜底计数。"""
    best = 0
    for line in out.splitlines():
        body = line.split("[")[0].strip()
        if body and set(body) <= set(".sxEFX"):
            best = max(best, len(body))
    return best


def main(argv: list[str]) -> int:
    filtered = any(a.split("=")[0] in FILTER_FLAGS for a in argv)
    cmd = [sys.executable, "-m", "pytest", "tests", *argv]
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    sys.stdout.write(out[-4000:] if len(out) > 4000 else out)

    n = progress_count(out)
    passed = re.search(r"(\d+) passed", out)
    if passed:
        n = max(n, int(passed.group(1)))

    if proc.returncode != PYTEST_OK:
        why = {1: "有用例失败", 2: "被中断", 3: "pytest 内部错误",
               4: "用法错误", 5: "没有收集到任何用例"}.get(proc.returncode, "异常退出/被 kill")
        print(f"\n✗ pytest 退出码 {proc.returncode}（{why}）—— 未通过")
        print("  注：**「没有打印失败」不等于「通过了」**。被 kill / 超时 / 收集失败都不会"
              "\n  打印 FAILED，所以判据必须要退出码，不能只 grep 失败行。")
        return 1
    if not filtered and n < MIN_TESTS:
        print(f"\n✗ 只跑了 {n} 个用例（下限 {MIN_TESTS}）—— 疑似被意外过滤掉")
        return 1
    print(f"\n✓ {n} 个用例通过（退出码 0）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
