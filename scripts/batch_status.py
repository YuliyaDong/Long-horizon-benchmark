#!/usr/bin/env python3
"""批次体检：一个批次跑到哪了、有多少条**不能用**，以及那些条为什么不能用。

  python scripts/batch_status.py results/breakage/v40

## 为什么这不是一个 one-liner 就够的东西

2026-08-13 的 v40 批次里，`gpt-5.4-pro` 的 6 条 run **全部**在第 1 步 `ReadTimeout`，
一步都没观测到。临时写的统计脚本把它读成：

    gpt-5.4-pro   6 条  0 事件  q=0.0000  B50=inf

`q=0` 是因为分母是 0，不是因为它没出错。这行输出的字面意思是「pro 在全套里最难的格上
一步都没错」—— 而真相是它**一步都没跑**。共享分析路径（`breakage.py` 的 KM、
`cprs.py` 的 `if not (risk and steps and ev)`）都正确排除了这种 run，出问题的是
**进度检查**：它每天被临时重写十几次，每次都可能少一个判断。

所以进度检查也要有一个固定实现。这个脚本的规则是：**可用观测不足就不报数，报原因。**

## 三种「不能用」要分开数

- `infra` —— 超时、部署错误等基础设施失败，与模型能力无关
- `safety` —— 提示词安全分类器打掉的（口径见 `breakage.py:censor_reason`），
  它**专门削薄深处**，所以必须单独可见，否则会被误读成模型性质
- `0 步` —— 记录存在但一步都没观测到，对任何估计都不贡献信息

`可用` 够但**一次事件都没有**的格同样不报点估计：`q=0` 会被读成「永不断裂」，
实际能说的只有三倍法则给的上界 `q < 3/风险步数`（于是 B50 是下界）。

⚠️ `infra`/`safety` 与「可用」**不互斥**：一条 run 可以跑了 40 步再被打掉，那 40 步是
真观测，按右删失照常入账。所以 `infra=5、可用=4` 是正常的，意思是 5 条以基础设施失败
告终、其中 4 条在失败前观测到了步。只有 `0 步` 那一列才是完全没有信息的。
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.breakage import censor_reason  # noqa: E402

MIN_USABLE = 8      # 少于这么多条可用观测就不报 q/B50，只报进度


def load(paths: list[str]) -> list[dict]:
    """接受目录、文件或 glob。

    ⚠️ 目录分支**不能**把目录本身也当模式：原来是 `[f"{p}/**/*.jsonl", p]`，
    第二项 glob 回目录自己，然后 `open()` 抛 `IsADirectoryError`。
    ⚠️ 同时跳过 `.runstore`：那是断点续跑的内部状态，不是结果。
    """
    rows = []
    for p in paths:
        pats = [f"{p}/**/*.jsonl"] if Path(p).is_dir() else [p]
        for pat in pats:
            for f in sorted(glob.glob(pat, recursive=True)):
                if ".runstore" in Path(f).parts:
                    continue
                for line in open(f):
                    if line.strip():
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
    return rows


def dedup(rows: list[dict]) -> list[dict]:
    """按 run_key 去重 —— 同一条 run 可能同时落在批次目录与汇总文件里。"""
    seen = {}
    for r in rows:
        seen[r.get("run_key") or f"{r.get('instance_id')}|{r.get('rep')}|{r.get('model')}"] = r
    return list(seen.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="批次目录或 jsonl 文件")
    ap.add_argument("--min-usable", type=int, default=MIN_USABLE)
    a = ap.parse_args()

    rows = dedup(load(a.paths))
    if not rows:
        raise SystemExit("没有读到任何 run。")

    g: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    for r in rows:
        # ⚠️ **臂必须进分组键**。`hist` 与 `hist.oracle` 的 q 含义不同（后者每步订正、
        # 误差不传播），混在一起平均出来的数既不是前者也不是后者。
        # 2026-08-14 实测：mines 上两个臂混报，20 条 run 给出一个谁都不对应的 q。
        g[(r.get("domain", "?"), r.get("cell", "?"), str(r.get("arm", "?")),
           r.get("model", "?"))].append(r)

    print(f"{'域':9s}{'格':22s}{'臂':26s}{'模型':13s}{'条':>4s}{'可用':>5s}"
          f"{'infra':>6s}{'safety':>7s}{'0步':>5s}{'事件':>5s}{'q':>9s}{'B50':>7s}")
    suspect = []
    for key in sorted(g):
        v = g[key]
        infra = sum(1 for r in v if censor_reason(r) == "infra")
        safety = sum(1 for r in v if censor_reason(r) == "safety")
        zero = sum(1 for r in v if not len(r.get("step_ok") or []))
        usable = [r for r in v if len(r.get("step_ok") or [])]
        ev = sum(1 for r in usable if r.get("first_dev") is not None)
        risk = sum((r["first_dev"] if r.get("first_dev") is not None else len(r["step_ok"]))
                   for r in usable)
        line = (f"{key[0]:9s}{key[1]:22s}{key[2][:25]:26s}{key[3]:13s}"
                f"{len(v):4d}{len(usable):5d}{infra:6d}{safety:7d}{zero:5d}{ev:5d}")
        if len(usable) < a.min_usable or not risk:
            # ⚠️ 不报 q。分母不足时 q=0 的意思是「没观测到」，不是「没出错」。
            print(line + f"{'—':>9s}{'—':>7s}   ← 可用观测不足，不估计")
            suspect.append((key, len(v), len(usable), infra, safety, zero))
            continue
        if not ev:
            # 0 事件不是「q=0」。三倍法则：在 `risk` 个步风险上一次没观测到事件，
            # q 的 95% 上界是 3/risk，于是 B50 只有**下界**。打 inf 会被读成「永不断裂」。
            print(line + f"{'<' + format(3 / risk, '.4f'):>9s}"
                       + f"{'>' + format(math.log(2) * risk / 3, '.0f'):>7s}"
                         "   ← 0 事件，三倍法则上界")
            continue
        q = ev / risk
        print(line + f"{q:9.4f}{math.log(2) / q:7.0f}")

    if suspect:
        print("\n=== 这些 (格, 模型) 还不能读 ===")
        for key, n, us, infra, safety, zero in suspect:
            why = []
            if infra:
                why.append(f"{infra} 条 infra 失败")
            if safety:
                why.append(f"{safety} 条被安全分类器打掉")
            if zero:
                why.append(f"{zero} 条 0 步")
            if not why:
                why.append("只是还没跑够")
            print(f"  {key[1]:22s}{key[2][:22]:23s}{key[3]:13s} {us}/{n} 可用 —— {'、'.join(why)}")
        print("  ⚠️ infra 失败与模型能力无关；safety 删失专门削薄深处，"
              "两者都不能当成「没出错」。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
