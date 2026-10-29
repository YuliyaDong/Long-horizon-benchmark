#!/usr/bin/env python3
"""无人值守的过夜编排器：难度阶梯定位 → 跨模型对比 → 难度 scaling 曲线 → 出报告。

设计原则（全部来自本轮踩过的坑）：
- **从不可变快照跑**：调用方负责把代码 rsync 到快照目录，编排器只用相对路径。
- **截止时间硬约束**：每次启动新 run 前检查剩余时间，不够就跳过而不是跑一半。
- **配额熔断**：某 provider 连续 N 次失败（403 额度 / 持续 429）即停用该 provider，
  其余 provider 继续。
- **断点续跑**：结果 append-only 落 jsonl；状态写 results/overnight_state.json；
  重启后已完成的 (模型,域,格,臂) 组合自动跳过。
- **不静默失败**：每个 run 的 stdout/stderr 全量落 logs/，退出码记进状态文件。

用法（由 launch 脚本调用）：
    python scripts/overnight.py --hours 7 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("/home/ubuntu/zyf/lhef/results")
LOGS = RESULTS / "overnight_logs"
STATE = RESULTS / "overnight_state.json"
OUT = RESULTS / "runs-overnight.jsonl"
LOCK = RESULTS / "overnight.lock"

# 难度阶梯：按「总工作量」（状态宽度）从易到难排序。
# 注意：标签顺序曾与实测难度相反（6×6 的每步变更率最高但总格数最少），
# 所以阶梯只作搜索用，真实难度由 Phase 4 的 scaling 曲线实测。
LADDER = {
    "life": ["tiny", "easy", "mid", "hard"],
    "ledger": ["tiny", "easy", "mid", "hard"],
    "filesys": ["tiny", "easy", "mid", "hard"],
    "codetrace": ["tiny", "easy", "mid", "hard"],
    "mines": ["tiny", "easy", "mid", "hard"],
    "othello": ["tiny", "easy", "mid", "hard"],
    "weiqi": ["tiny", "easy", "mid", "hard"],
    "s5perm": ["tiny", "easy", "mid", "hard"],
}
TARGET_LO, TARGET_HI = 0.2, 0.8  # 动态区间：p̂ 落在此范围才有分辨率

STRONG = "gpt-5.6-sol"
MID = "gpt-5-mini"
CROSS = [STRONG, MID, "claude-opus-4-7", "grok-4.5", "kimi-k3", "deepseek-v3.2"]


class Orchestrator:
    def __init__(self, hours: float, workers: int):
        self.deadline = time.time() + hours * 3600
        self.workers = workers
        self.state = json.loads(STATE.read_text()) if STATE.exists() else {}
        self.state.setdefault("done", {})  # key -> {"exit":int,"p":float,"n":int}
        self.state.setdefault("provider_fail", {})
        self.state.setdefault("phases", {})
        LOGS.mkdir(parents=True, exist_ok=True)

    # ---------- 基础设施 ----------
    def save(self) -> None:
        STATE.write_text(json.dumps(self.state, ensure_ascii=False, indent=1))

    def left(self) -> float:
        return self.deadline - time.time()

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with (LOGS / "orchestrator.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def dead(self, provider: str) -> bool:
        return self.state["provider_fail"].get(provider, 0) >= 3

    def key(self, provider, model, cat, cell, arms, limit) -> str:
        return f"{provider}|{model}|{cat}|{cell}|{arms}|{limit}"

    # ---------- 单次 run ----------
    def run(self, provider, model, cat, cell, arms="A", limit=1, thinking=None,
            need_seconds=900) -> dict | None:
        k = self.key(provider, model, cat, cell, arms, limit)
        if k in self.state["done"]:
            return self.state["done"][k]
        if self.dead(provider):
            self.log(f"跳过（{provider} 已熔断）{k}")
            return None
        if self.left() < need_seconds:
            self.log(f"跳过（剩余 {self.left()/60:.0f} 分钟不足）{k}")
            return None

        cmd = [
            sys.executable, "scripts/run.py", "--provider", provider, "--model", model,
            "--domain", cat, "--cells", cell, "--instances", str(limit), "--arms", arms,
            "--derive", "--max-tokens", "32768", "--timeout", "300",
            "--out", str(OUT),
        ]
        if thinking is not None:
            cmd += ["--effort", str(thinking)]
        logf = LOGS / f"{model}_{cat}_{cell}_{arms}_{limit}.log".replace("/", "-")
        t0 = time.time()
        try:
            with logf.open("w", encoding="utf-8") as fh:
                pr = subprocess.run(
                    cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                    timeout=min(need_seconds * 4, max(600, self.left() - 60)),
                )
            code = pr.returncode
        except subprocess.TimeoutExpired:
            code = -9
        except Exception as e:  # noqa: BLE001
            self.log(f"启动失败 {k}: {e!r}")
            code = -1

        try:
            res = self.measure(model, cat, cell, arms)
        except Exception as e:  # noqa: BLE001
            # 记账失败绝不能杀掉整条流水线——昨夜就是一个 KeyError 让四个阶段全部作废
            self.log(f"measure 失败（不影响继续）{k}: {e!r}")
            res = {"p": float("nan"), "n": 0}
        txt = logf.read_text(errors="replace")[-3000:] if logf.exists() else ""
        credit = "额度不足" in txt or "Insufficient" in txt or "403" in txt
        if credit or (code != 0 and res["n"] == 0):
            self.state["provider_fail"][provider] = self.state["provider_fail"].get(provider, 0) + 1
            self.log(f"失败计数 {provider}={self.state['provider_fail'][provider]}（{'额度' if credit else f'退出码 {code}'}）")
        elif res["n"] > 0:
            self.state["provider_fail"][provider] = 0

        rec = {"exit": code, "secs": round(time.time() - t0), **res}
        self.state["done"][k] = rec
        self.save()
        self.log(f"{model:16} {cat}/{cell:9} {arms:4} n={res['n']:3} p̂={res['p']:.3f} 用时={rec['secs']}s 退出={code}")
        return rec

    def measure(self, model, cat, cell, arms) -> dict:
        """算该 (模型, 域, 格, 臂) 的 p̂。

        必须按格与臂过滤：阶梯定位依赖的是**这一格**的 p̂，跨格汇总会让上下调难度
        的判断失效（也会把 arm C 的独立试验和 arm A 的相关试验混在一起）。
        """
        if not OUT.exists():
            return {"p": float("nan"), "n": 0}
        from task_generator.core import registry

        want = registry.cell_knobs(cat, cell)
        want_steps = want.steps_max
        arm_set = set(arms.split(","))
        K = N = 0
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            cfg = r.get("config") or {}
            if cfg.get("model") != model or r["category"] != cat:
                continue
            # run 行里没有 knobs；权威字段是 cell（新）/ cell_steps（旧数据回退）
            row_cell = r.get("cell")
            if row_cell is not None:
                if row_cell != cell:
                    continue
            elif r.get("cell_steps", r["steps"]) != want_steps:
                continue
            armname = r["arm"]
            hit = ("A" in arm_set and armname.startswith("minf") and "oracle" not in armname) or \
                  ("C" in arm_set and "oracle" in armname) or \
                  ("B" in arm_set and armname.startswith("m1") and "oracle" not in armname)
            if not hit:
                continue
            obs = len(r["step_ok"])
            if obs == 0:
                continue
            pf = sorted(set(r.get("parse_fail") or []))
            col, runlen = None, 0
            for i in range(1, obs + 1):
                if i in pf:
                    runlen += 1
                    if runlen >= 3:
                        col = i - runlen + 1
                        break
                else:
                    runlen = 0
            if col is None and len(pf) > 0.25 * obs:
                col = pf[0]
            graded = ([ok for i, ok in enumerate(r["step_ok"], 1) if i < col] + [False]) if col \
                else [ok for i, ok in enumerate(r["step_ok"], 1) if i not in pf]
            K += sum(graded)
            N += len(graded)
        return {"p": (K / N) if N else float("nan"), "n": N}

    # ---------- 阶段 ----------
    def phase1_recon(self) -> dict:
        """侦察：两个代表模型 × 四个未测域，各 1 题，找动态区间起点。"""
        self.log("=== Phase 1 侦察：未测域 × 2 模型 ===")
        jobs = [(m, c, "easy") for c in ("othello", "mines", "filesys", "weiqi")
                for m in (STRONG, MID)]
        with ThreadPoolExecutor(self.workers) as ex:
            futs = [ex.submit(self.run, "tuzi", j[0], j[1], j[2], "A", 1, None, 900) for j in jobs]
            for f in futs:
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    self.log(f"侦察任务异常（已跳过）：{e!r}")
        return {}

    def phase2_staircase(self) -> dict:
        """阶梯定位：按 p̂ 上下调难度，最多 2 次调整，把每个 (模型,域) 送进 0.2–0.8。"""
        self.log("=== Phase 2 难度阶梯定位 ===")
        chosen: dict[str, str] = {}
        for cat in ("othello", "mines", "filesys", "weiqi", "life", "ledger"):
            ladder = LADDER[cat]
            idx = ladder.index("easy")
            for _ in range(3):
                if self.left() < 900:
                    break
                r = self.run("tuzi", STRONG, cat, ladder[idx], need_seconds=900)
                if not r or r["n"] == 0:
                    break
                p = r["p"]
                if p > TARGET_HI and idx < len(ladder) - 1:
                    idx += 1
                elif p < TARGET_LO and idx > 0:
                    idx -= 1
                else:
                    break
            chosen[cat] = ladder[idx]
            self.log(f"  {cat} 选定格 = {ladder[idx]}")
        self.state["phases"]["chosen_cells"] = chosen
        self.save()
        return chosen

    def phase3_cross(self, chosen: dict) -> None:
        """跨模型对比：在选定格上 6 模型 × 3 共享实例（arm A）。"""
        self.log("=== Phase 3 跨模型对比（3 共享实例）===")
        # 优先域：已知有分辨率的 gol 打头，其余按侦察结果
        cats = ["life"] + [c for c in chosen if c != "life"]
        for cat in cats:
            cell = chosen.get(cat, "easy")
            jobs = [(m, cat, cell) for m in CROSS]
            with ThreadPoolExecutor(self.workers) as ex:
                futs = [ex.submit(self.run, "tuzi", j[0], j[1], j[2], "A", 3, None, 1800) for j in jobs]
                for f in futs:
                    try:
                        f.result()
                    except Exception as e:  # noqa: BLE001
                        self.log(f"跨模型任务异常（已跳过）：{e!r}")
            if self.left() < 2400:
                self.log("剩余时间不足，Phase 3 提前收尾")
                return

    def phase4_scaling(self, chosen: dict) -> None:
        """难度 scaling：强模型沿整条阶梯扫，得到 p̂ vs 难度曲线；两格加 arm C。"""
        self.log("=== Phase 4 难度 scaling 曲线 ===")
        for cat in ("life", "ledger"):
            for cell in LADDER[cat]:
                self.run("tuzi", STRONG, cat, cell, limit=3, need_seconds=1800)
                if self.left() < 1800:
                    return
        for cat in ("life", "ledger"):
            cell = chosen.get(cat, "easy")
            self.run("tuzi", STRONG, cat, cell, arms="C", limit=3, need_seconds=1800)
            self.run("tuzi", MID, cat, cell, arms="C", limit=3, need_seconds=1800)

    def phase5_report(self) -> None:
        self.log("=== Phase 5 出报告 ===")
        for name, cmd in [
            ("compare_all", [sys.executable, "scripts/compare.py", "--results", str(OUT),
                             "/home/ubuntu/zyf/lhef/results/runs-stable.jsonl"]),
        ]:
            try:
                pr = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1200)
                (RESULTS / f"{name}.txt").write_text(pr.stdout + "\n" + pr.stderr[-2000:])
                self.log(f"{name} 完成（{len(pr.stdout)} 字节）")
            except Exception as e:  # noqa: BLE001
                self.log(f"{name} 失败 {e!r}")

    def go(self) -> None:
        self.log(f"启动，截止 {time.strftime('%H:%M', time.localtime(self.deadline))}")
        chosen: dict = {}
        for name, fn in (
            ("Phase 1", lambda: self.phase1_recon()),
            ("Phase 2", lambda: chosen.update(self.phase2_staircase() or {})),
            ("Phase 3", lambda: self.phase3_cross(chosen)),
            ("Phase 4", lambda: self.phase4_scaling(chosen)),
        ):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                import traceback

                self.log(f"{name} 异常，跳到下一阶段：{e!r}")
                (LOGS / "phase_errors.log").write_text(traceback.format_exc())
        if True:
            self.phase5_report()
            self.log(f"结束，剩余 {self.left()/60:.0f} 分钟；共完成 {len(self.state['done'])} 个组合")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    # 单实例锁：两个编排器同时读改写同一个 state 文件会互相覆盖，还会重复烧配额
    if LOCK.exists():
        try:
            old = int(LOCK.read_text().strip())
            if Path(f"/proc/{old}").exists():
                print(f"已有编排器在运行（pid {old}），退出")
                raise SystemExit(0)
        except (ValueError, OSError):
            pass
    LOCK.write_text(str(os.getpid()))
    try:
        Orchestrator(a.hours, a.workers).go()
    finally:
        LOCK.unlink(missing_ok=True)
