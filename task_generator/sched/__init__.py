"""Resource & Dependency Workflow Scheduler domain (`sched`).

Tests finite shared-resource allocation (CPU, RAM, exclusive locks), priority-ordered
greedy dispatch, DAG prerequisite unblocking on job completion, and transitive failure/
cancellation propagation.  Pure Python, 100% deterministic, dual-oracle verified.
"""

from __future__ import annotations

import copy
import re
from collections import deque
from typing import Any

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

LOCKS = ("none", "L0", "L1", "L2")
STATUSES = ("WAIT", "RUN", "DONE", "CANC")


class SchedSystem:
    domain = "sched"
    autonomous = False
    headline_channel = "exact"

    def __init__(self, rule: RuleSpec, seed: int, ops_per_step: int = 3, max_jobs: int = 16):
        self.rule = rule
        self.seed = seed
        self.ops_per_step = max(1, int(ops_per_step))
        self.max_jobs = max(8, int(max_jobs))
        self.prio_order = str(rule.params.get("prio_order", "high_first"))  # "high_first" | "low_first"

    def initial(self) -> dict[str, Any]:
        rng = rng_for(self.seed, "sched_init")
        cap_cpu, cap_mem = 12, 24
        jobs: dict[str, dict[str, Any]] = {}
        # Build 10 initial jobs with a clean DAG
        for i in range(1, 11):
            jid = f"J{i:02d}"
            deps = []
            if i >= 4 and rng.random() < 0.7:
                k = 1 if i < 6 else rng.choice([1, 2])
                pool = [f"J{x:02d}" for x in range(1, i)]
                deps = sorted(rng.sample(pool, min(k, len(pool))))
            jobs[jid] = {
                "status": "WAIT",
                "prio": rng.randrange(1, 6),
                "cpu": rng.randrange(2, 6),
                "mem": rng.randrange(4, 11),
                "lock": rng.choice(LOCKS),
                "rem": rng.randrange(2, 5),
                "deps": deps,
            }
        st = {
            "tick": 0,
            "next_job": 11,
            "cap_cpu": cap_cpu,
            "cap_mem": cap_mem,
            "jobs": jobs,
        }
        self._dispatch(st)
        return st

    def _prio_key(self, jid: str, j: dict[str, Any]) -> tuple[int, int]:
        p = -j["prio"] if self.prio_order == "high_first" else j["prio"]
        return (p, int(jid[1:]))

    def _avail(self, st: dict[str, Any]) -> tuple[int, int, set[str]]:
        used_cpu = sum(j["cpu"] for j in st["jobs"].values() if j["status"] == "RUN")
        used_mem = sum(j["mem"] for j in st["jobs"].values() if j["status"] == "RUN")
        held = {j["lock"] for j in st["jobs"].values() if j["status"] == "RUN" and j["lock"] != "none"}
        return st["cap_cpu"] - used_cpu, st["cap_mem"] - used_mem, held

    def _dispatch(self, st: dict[str, Any]) -> None:
        avail_cpu, avail_mem, held = self._avail(st)
        jobs = st["jobs"]
        # First cancel any WAIT job depending on a CANC job (transitive BFS)
        self._propagate_cancel(st)
        # Eligible WAIT jobs: all deps are DONE (or already pruned DONE)
        cands = []
        for jid, j in jobs.items():
            if j["status"] != "WAIT":
                continue
            if all(jobs[d]["status"] == "DONE" for d in j["deps"] if d in jobs):
                cands.append((self._prio_key(jid, j), jid))
        cands.sort()
        for _, jid in cands:
            j = jobs[jid]
            if j["cpu"] <= avail_cpu and j["mem"] <= avail_mem and (j["lock"] == "none" or j["lock"] not in held):
                j["status"] = "RUN"
                avail_cpu -= j["cpu"]
                avail_mem -= j["mem"]
                if j["lock"] != "none":
                    held.add(j["lock"])

    def _propagate_cancel(self, st: dict[str, Any]) -> None:
        jobs = st["jobs"]
        q = deque(jid for jid, j in jobs.items() if j["status"] == "CANC")
        seen = set(q)
        while q:
            cur = q.popleft()
            for jid, j in jobs.items():
                if j["status"] == "WAIT" and cur in j["deps"] and jid not in seen:
                    j["status"] = "CANC"
                    seen.add(jid)
                    q.append(jid)

    def _prune(self, st: dict[str, Any]) -> None:
        jobs = st["jobs"]
        if len(jobs) <= self.max_jobs:
            return
        # Referenced by any active (WAIT/RUN) job
        referenced = {
            d for j in jobs.values() if j["status"] in ("WAIT", "RUN") for d in j["deps"]
        }
        removable = [
            jid
            for jid in sorted(jobs, key=lambda x: int(x[1:]))
            if jobs[jid]["status"] in ("DONE", "CANC") and jid not in referenced
        ]
        for jid in removable:
            if len(jobs) <= self.max_jobs:
                break
            del jobs[jid]

    def _apply_one(self, st: dict[str, Any], cmd: dict[str, Any]) -> None:
        op = cmd["op"]
        jobs = st["jobs"]
        if op == "tick":
            n = int(cmd.get("n", 1))
            for _ in range(n):
                st["tick"] += 1
                for j in jobs.values():
                    if j["status"] == "RUN":
                        j["rem"] -= 1
                        if j["rem"] <= 0:
                            j["rem"] = 0
                            j["status"] = "DONE"
                self._dispatch(st)
                self._prune(st)
        elif op == "submit":
            jid = f"J{st['next_job']:02d}"
            st["next_job"] += 1
            deps = sorted(d for d in cmd["deps"] if d in jobs)
            jobs[jid] = {
                "status": "WAIT",
                "prio": int(cmd["prio"]),
                "cpu": int(cmd["cpu"]),
                "mem": int(cmd["mem"]),
                "lock": cmd["lock"],
                "rem": int(cmd["rem"]),
                "deps": deps,
            }
            self._dispatch(st)
            self._prune(st)
        elif op == "cancel":
            jid = cmd["jid"]
            if jid in jobs and jobs[jid]["status"] in ("WAIT", "RUN"):
                jobs[jid]["status"] = "CANC"
                self._propagate_cancel(st)
                self._dispatch(st)
                self._prune(st)
        elif op == "set_prio":
            jid = cmd["jid"]
            if jid in jobs and jobs[jid]["status"] == "WAIT":
                jobs[jid]["prio"] = int(cmd["prio"])
        elif op == "scale":
            st["cap_cpu"] = max(4, int(cmd["cpu"]))
            st["cap_mem"] = max(8, int(cmd["mem"]))
            self._dispatch(st)
        else:
            raise ValueError(f"Unknown sched op {op!r}")

    def step(self, s: dict[str, Any], a: dict[str, Any] | None) -> dict[str, Any]:
        st = copy.deepcopy(s)
        if a is None:
            return st
        cmds = a["cmds"] if a.get("op") == "batch" else [a]
        for cmd in cmds:
            self._apply_one(st, cmd)
        return st

    def step_alt(self, s: dict[str, Any], a: dict[str, Any] | None) -> dict[str, Any]:
        """Independent fixed-point scheduler recomputing resources from scratch on every dispatch."""
        if a is None:
            return copy.deepcopy(s)
        cmds = a["cmds"] if a.get("op") == "batch" else [a]
        tick = int(s["tick"])
        next_job = int(s["next_job"])
        cap_cpu = int(s["cap_cpu"])
        cap_mem = int(s["cap_mem"])
        jobs = {jid: {**j, "deps": list(j["deps"])} for jid, j in s["jobs"].items()}

        def cancel_fp():
            changed = True
            while changed:
                changed = False
                for jid, j in jobs.items():
                    if j["status"] == "WAIT" and any(d in jobs and jobs[d]["status"] == "CANC" for d in j["deps"]):
                        j["status"] = "CANC"
                        changed = True

        def dispatch_alt():
            cancel_fp()
            order = sorted(
                [jid for jid, j in jobs.items() if j["status"] == "WAIT"],
                key=lambda x: (-jobs[x]["prio"] if self.prio_order == "high_first" else jobs[x]["prio"], int(x[1:])),
            )
            for jid in order:
                j = jobs[jid]
                if not all(jobs[d]["status"] == "DONE" for d in j["deps"] if d in jobs):
                    continue
                u_cpu = sum(x["cpu"] for x in jobs.values() if x["status"] == "RUN")
                u_mem = sum(x["mem"] for x in jobs.values() if x["status"] == "RUN")
                u_lks = {x["lock"] for x in jobs.values() if x["status"] == "RUN" and x["lock"] != "none"}
                if u_cpu + j["cpu"] <= cap_cpu and u_mem + j["mem"] <= cap_mem and (j["lock"] == "none" or j["lock"] not in u_lks):
                    j["status"] = "RUN"

        def prune_alt():
            while len(jobs) > self.max_jobs:
                refs = {d for x in jobs.values() if x["status"] in ("WAIT", "RUN") for d in x["deps"]}
                cands = [
                    jid for jid in sorted(jobs, key=lambda x: int(x[1:]))
                    if jobs[jid]["status"] in ("DONE", "CANC") and jid not in refs
                ]
                if not cands:
                    break
                del jobs[cands[0]]

        for cmd in cmds:
            op = cmd["op"]
            if op == "tick":
                for _ in range(int(cmd.get("n", 1))):
                    tick += 1
                    for j in jobs.values():
                        if j["status"] == "RUN":
                            j["rem"] = max(0, j["rem"] - 1)
                            if j["rem"] == 0:
                                j["status"] = "DONE"
                    dispatch_alt()
                    prune_alt()
            elif op == "submit":
                jid = f"J{next_job:02d}"
                next_job += 1
                jobs[jid] = {
                    "status": "WAIT",
                    "prio": int(cmd["prio"]),
                    "cpu": int(cmd["cpu"]),
                    "mem": int(cmd["mem"]),
                    "lock": cmd["lock"],
                    "rem": int(cmd["rem"]),
                    "deps": sorted(d for d in cmd["deps"] if d in jobs),
                }
                dispatch_alt()
                prune_alt()
            elif op == "cancel":
                jid = cmd["jid"]
                if jid in jobs and jobs[jid]["status"] in ("WAIT", "RUN"):
                    jobs[jid]["status"] = "CANC"
                    dispatch_alt()
                    prune_alt()
            elif op == "set_prio":
                jid = cmd["jid"]
                if jid in jobs and jobs[jid]["status"] == "WAIT":
                    jobs[jid]["prio"] = int(cmd["prio"])
            elif op == "scale":
                cap_cpu = max(4, int(cmd["cpu"]))
                cap_mem = max(8, int(cmd["mem"]))
                dispatch_alt()

        return {"tick": tick, "next_job": next_job, "cap_cpu": cap_cpu, "cap_mem": cap_mem, "jobs": jobs}

    def rules_prompt(self) -> str:
        pdesc = "highest prio first" if self.prio_order == "high_first" else "lowest prio first"
        return (
            "You are simulating a deterministic workflow & resource scheduler.\n\n"
            "State components:\n"
            "- Header: `tick=<t> next_job=<n> cap=cpu:<C>,mem:<M>`.\n"
            "- Job lines sorted by job ID: `J<id> <STATUS> prio=<p> cpu=<c> mem=<m> lock=<none|L0|L1|L2> rem=<r> deps=<J..,J..|->`.\n"
            "  Statuses: `WAIT`, `RUN`, `DONE`, `CANC`.\n\n"
            "Dispatch rule (applied automatically after every TICK, SUBMIT, CANCEL, or SCALE):\n"
            "1. Transitive cancellation: any `WAIT` job that has a `CANC` job in its `deps` becomes `CANC` (repeat until fixed point).\n"
            "2. Eligible jobs: all `WAIT` jobs whose existing `deps` are all `DONE`.\n"
            f"3. Sort eligible jobs by ({pdesc}, then numeric job ID ascending, e.g. J65 before J110). Greedily start each job (`WAIT` -> `RUN`) "
            "if its `cpu` and `mem` fit in remaining capacity (`cap - sum(RUN)`) and its `lock` is `none` or not currently held by any `RUN` job.\n"
            f"4. Pruning: if total jobs > {self.max_jobs}, delete oldest `DONE`/`CANC` jobs (smallest numeric ID) not listed in `deps` of any `WAIT`/`RUN` job until <= {self.max_jobs}.\n\n"
            "Commands (executed strictly left-to-right when separated by `;`):\n"
            "1. `TICK <n>`: repeat `n` times: increment `tick += 1`, decrement `rem -= 1` for all `RUN` jobs (any reaching `rem == 0` becomes `DONE`), then run Dispatch & Pruning.\n"
            "2. `SUBMIT prio=<p> cpu=<c> mem=<m> lock=<L> rem=<r> deps=<...|->`: add `J<next_job:02d>` as `WAIT` (ignoring any dep not in current table), increment `next_job += 1`, then run Dispatch & Pruning.\n"
            "3. `CANCEL <Jxx>`: if `Jxx` is `WAIT` or `RUN`, set it to `CANC` (releasing its resources if `RUN`), then run Dispatch & Pruning.\n"
            "4. `SET_PRIO <Jxx> <p>`: if `Jxx` is `WAIT`, update its `prio` to `<p>`.\n"
            "5. `SCALE cpu=<C> mem=<M>`: update capacity to `<C>,<M>`, then run Dispatch."
        )

    def render(self, s: dict[str, Any], notation: str = "default") -> str:
        lines = [f"tick={s['tick']} next_job={s['next_job']} cap=cpu:{s['cap_cpu']},mem:{s['cap_mem']}"]
        for jid in sorted(s["jobs"], key=lambda x: int(x[1:])):
            j = s["jobs"][jid]
            d_str = ",".join(j["deps"]) if j["deps"] else "-"
            lines.append(
                f"{jid} {j['status']} prio={j['prio']} cpu={j['cpu']} mem={j['mem']} "
                f"lock={j['lock']} rem={j['rem']} deps={d_str}"
            )
        return "\n".join(lines)

    def _render_cmd(self, cmd: dict[str, Any]) -> str:
        op = cmd["op"]
        if op == "tick":
            return f"TICK {cmd.get('n', 1)}"
        if op == "submit":
            d_str = ",".join(cmd["deps"]) if cmd["deps"] else "-"
            return (
                f"SUBMIT prio={cmd['prio']} cpu={cmd['cpu']} mem={cmd['mem']} "
                f"lock={cmd['lock']} rem={cmd['rem']} deps={d_str}"
            )
        if op == "cancel":
            return f"CANCEL {cmd['jid']}"
        if op == "set_prio":
            return f"SET_PRIO {cmd['jid']} {cmd['prio']}"
        if op == "scale":
            return f"SCALE cpu={cmd['cpu']} mem={cmd['mem']}"
        return str(cmd)

    def render_action(self, a: dict[str, Any]) -> str:
        if a.get("op") == "batch":
            return " ; ".join(self._render_cmd(c) for c in a["cmds"])
        return self._render_cmd(a)

    def parse_state(self, text: str, notation: str = "default") -> dict[str, Any] | None:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        mh = re.match(r"^tick=(\d+)\s+next_job=(\d+)\s+cap=cpu:(\d+),mem:(\d+)$", lines[0])
        if not mh:
            return None
        tick, next_job, cap_cpu, cap_mem = map(int, mh.groups())
        jobs = {}
        for ln in lines[1:]:
            mj = re.match(
                r"^(J\d+)\s+(WAIT|RUN|DONE|CANC)\s+prio=(\d+)\s+cpu=(\d+)\s+mem=(\d+)\s+"
                r"lock=(none|L\d+)\s+rem=(\d+)\s+deps=([J\d,-]+)$",
                ln,
            )
            if not mj:
                return None
            jid, status, prio, cpu, mem, lock, rem, deps_raw = mj.groups()
            deps = [] if deps_raw == "-" else sorted(d.strip() for d in deps_raw.split(",") if d.strip())
            jobs[jid] = {
                "status": status,
                "prio": int(prio),
                "cpu": int(cpu),
                "mem": int(mem),
                "lock": lock,
                "rem": int(rem),
                "deps": deps,
            }
        return {"tick": tick, "next_job": next_job, "cap_cpu": cap_cpu, "cap_mem": cap_mem, "jobs": jobs}

    def gradable(self, s: dict[str, Any]) -> dict[str, Any]:
        return s

    def signature(self, s: dict[str, Any]) -> list[int]:
        counts = [sum(1 for j in s["jobs"].values() if j["status"] == st) for st in STATUSES]
        u_cpu = sum(j["cpu"] for j in s["jobs"].values() if j["status"] == "RUN")
        u_mem = sum(j["mem"] for j in s["jobs"].values() if j["status"] == "RUN")
        rem_sum = sum(j["rem"] for j in s["jobs"].values() if j["status"] in ("WAIT", "RUN"))
        return [s["tick"], s["next_job"], s["cap_cpu"], s["cap_mem"], u_cpu, u_mem, rem_sum] + counts

    def signature_prompt(self) -> str:
        return "11 space-separated integers: tick next_job cap_cpu cap_mem used_cpu used_mem rem_sum n_WAIT n_RUN n_DONE n_CANC"

    def probe(self, s: dict[str, Any], rng) -> tuple[str, str]:
        run_ids = sorted(jid for jid, j in s["jobs"].items() if j["status"] == "RUN")
        return "How many CPU units are currently used by RUN jobs?", str(
            sum(s["jobs"][j]["cpu"] for j in run_ids)
        )

    def affordances(self, s: dict[str, Any]) -> list[dict[str, Any]]:
        acts: list[dict[str, Any]] = [{"op": "tick", "n": 1}]
        acts.append({"op": "submit", "prio": 3, "cpu": 3, "mem": 6, "lock": "none", "rem": 2, "deps": []})
        waits = sorted(jid for jid, j in s["jobs"].items() if j["status"] == "WAIT")
        if waits:
            acts.append({"op": "set_prio", "jid": waits[0], "prio": 5})
            acts.append({"op": "cancel", "jid": waits[0]})
        return acts

    def invariants(self, s: dict[str, Any]) -> None:
        u_cpu = sum(j["cpu"] for j in s["jobs"].values() if j["status"] == "RUN")
        u_mem = sum(j["mem"] for j in s["jobs"].values() if j["status"] == "RUN")
        assert u_cpu <= s["cap_cpu"], f"CPU oversubscribed: {u_cpu} > {s['cap_cpu']}"
        assert u_mem <= s["cap_mem"], f"MEM oversubscribed: {u_mem} > {s['cap_mem']}"
        lks = [j["lock"] for j in s["jobs"].values() if j["status"] == "RUN" and j["lock"] != "none"]
        assert len(lks) == len(set(lks)), f"Duplicate held lock: {lks}"
        for jid, j in s["jobs"].items():
            assert j["status"] in STATUSES
            assert int(jid[1:]) < s["next_job"]
            if j["status"] == "DONE":
                assert j["rem"] == 0
            if j["status"] == "RUN":
                assert j["rem"] > 0
                for d in j["deps"]:
                    if d in s["jobs"]:
                        assert s["jobs"][d]["status"] == "DONE", f"RUN job {jid} has non-DONE dep {d}"

    def changed_fields(self, a: dict[str, Any], b: dict[str, Any]) -> int:
        n = (
            int(a["tick"] != b["tick"])
            + int(a["next_job"] != b["next_job"])
            + int(a["cap_cpu"] != b["cap_cpu"])
            + int(a["cap_mem"] != b["cap_mem"])
        )
        all_j = set(a["jobs"]) | set(b["jobs"])
        n += sum(a["jobs"].get(j) != b["jobs"].get(j) for j in all_j)
        return n

    def n_fields(self, s: dict[str, Any]) -> int:
        return 4 + len(s["jobs"])


class SchedGenerator:
    domain = "sched"
    version = "sched-v1"
    default_rule = RuleSpec("sched_high_first", {"prio_order": "high_first"})
    counterfactual_rule = RuleSpec("sched_low_first", {"prio_order": "low_first"}, counterfactual=True)

    def build(self, seed: int, knobs: Knobs, rule: RuleSpec) -> SchedSystem:
        ex = knobs.extra or {}
        return SchedSystem(
            rule=rule,
            seed=seed,
            ops_per_step=int(ex.get("ops_per_step", 3)),
            max_jobs=int(ex.get("max_jobs", 16)),
        )

    def actions(self, system: SchedSystem, seed: int, knobs: Knobs) -> list[dict[str, Any]]:
        rng = rng_for(seed, "sched_actions", str(knobs.steps_max), str(system.ops_per_step))
        s = system.initial()
        out: list[dict[str, Any]] = []
        for t in range(knobs.steps_max):
            cmds: list[dict[str, Any]] = []
            cur = copy.deepcopy(s)
            for j in range(system.ops_per_step):
                active_ids = sorted(
                    [jid for jid, jb in cur["jobs"].items() if jb["status"] in ("WAIT", "RUN")],
                    key=lambda x: int(x[1:]),
                )
                wait_ids = [jid for jid in active_ids if cur["jobs"][jid]["status"] == "WAIT"]
                if j == system.ops_per_step - 1:
                    # Always finish each step with a TICK so time & resource release cascade
                    cmd = {"op": "tick", "n": rng.choice([1, 1, 2])}
                else:
                    r = rng.random()
                    if len(active_ids) < 6 or r < 0.55:
                        # Submit a new job (often depending on 1-2 active jobs!)
                        deps = []
                        if active_ids and rng.random() < 0.7:
                            k = rng.choice([1, 1, 2])
                            deps = sorted(rng.sample(active_ids, min(k, len(active_ids))))
                        cmd = {
                            "op": "submit",
                            "prio": rng.randrange(1, 6),
                            "cpu": rng.randrange(2, min(7, cur["cap_cpu"])),
                            "mem": rng.randrange(4, min(13, cur["cap_mem"])),
                            "lock": rng.choice(LOCKS),
                            "rem": rng.randrange(2, 5),
                            "deps": deps,
                        }
                    elif r < 0.75 and wait_ids:
                        jid = rng.choice(wait_ids)
                        new_p = rng.choice([p for p in range(1, 6) if p != cur["jobs"][jid]["prio"]])
                        cmd = {"op": "set_prio", "jid": jid, "prio": new_p}
                    elif r < 0.90 and len(active_ids) >= 5:
                        # Cancel an active job (may cascade to downstream WAIT jobs!)
                        cmd = {"op": "cancel", "jid": rng.choice(active_ids)}
                    else:
                        # Scale capacity (never below currently running usage!)
                        u_cpu = sum(jb["cpu"] for jb in cur["jobs"].values() if jb["status"] == "RUN")
                        u_mem = sum(jb["mem"] for jb in cur["jobs"].values() if jb["status"] == "RUN")
                        cmd = {
                            "op": "scale",
                            "cpu": max(u_cpu, rng.choice([10, 12, 14, 16])),
                            "mem": max(u_mem, rng.choice([20, 24, 28, 32])),
                        }
                cmds.append(cmd)
                cur = system.step(cur, cmd)
            act = {"op": "batch", "cmds": cmds} if system.ops_per_step > 1 else cmds[0]
            out.append(act)
            s = cur
        return out


GEN = SchedGenerator()
