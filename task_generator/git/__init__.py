"""Mini Git DAG & Branch Merge domain (`git`).

Tests non-linear version-control state tracking: commit DAG pointers, branches,
working-tree edits, 3-way merges via Lowest Common Ancestor (LCA), cherry-pick,
revert, and hard reset.  Pure Python, 100% deterministic, dual-oracle verified.
"""

from __future__ import annotations

import copy
import re
from collections import deque
from typing import Any

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

FILES = ("a", "b", "c", "d", "e", "f")
BRANCHES = ("main", "dev", "rel", "hot")


def _ancestors_bfs(commits: dict[str, dict], start: str) -> dict[str, int]:
    """Return {commit_id: shortest_distance_from_start} via BFS."""
    dist: dict[str, int] = {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        d = dist[cur]
        for p in commits[cur]["p"]:
            if p not in dist:
                dist[p] = d + 1
                q.append(p)
    return dist


def _lca_bfs(commits: dict[str, dict], c1: str, c2: str) -> str:
    """True DAG LCA (like `git merge-base`): filter out strict ancestors of other common ancestors."""
    d1 = _ancestors_bfs(commits, c1)
    d2 = _ancestors_bfs(commits, c2)
    if c1 in d2:
        return c1
    if c2 in d1:
        return c2
    common = set(d1) & set(d2)
    assert common, f"No common ancestor between {c1} and {c2}"
    # Keep only maximal (lowest) common ancestors: drop any x that is a strict ancestor of some y in common
    dominated: set[str] = set()
    for y in common:
        anc_y = _ancestors_bfs(commits, y)
        dominated.update(x for x in anc_y if x != y)
    lcas = common - dominated
    return min(lcas, key=lambda cid: (d1[cid] + d2[cid], max(d1[cid], d2[cid]), -int(cid[1:])))


def _lca_alt(commits: dict[str, dict], c1: str, c2: str) -> str:
    """Independent DFS/fixed-point true DAG LCA implementation for dual-oracle verification."""
    def all_dists(root: str) -> dict[str, int]:
        best: dict[str, int] = {root: 0}
        changed = True
        while changed:
            changed = False
            for cid, d in list(best.items()):
                for p in commits[cid]["p"]:
                    if p not in best or d + 1 < best[p]:
                        best[p] = d + 1
                        changed = True
        return best

    m1 = all_dists(c1)
    m2 = all_dists(c2)
    if c1 in m2:
        return c1
    if c2 in m1:
        return c2
    common = [cid for cid in m1 if cid in m2]
    # Keep only nodes not strictly reachable from another common ancestor
    anc_map = {y: set(all_dists(y)) - {y} for y in common}
    cands = [x for x in common if not any(x in anc_map[y] for y in common)]
    cands.sort(key=lambda cid: (m1[cid] + m2[cid], max(m1[cid], m2[cid]), -int(cid[1:])))
    return cands[0]


def _gc_commits(state: dict[str, Any], max_commits: int) -> None:
    """Keep state bounded: prune unreachable commits when count exceeds max_commits."""
    commits = state["commits"]
    if len(commits) <= max_commits:
        return
    # Collect all commits reachable from any branch tip
    reach: set[str] = set()
    stack = list(state["branches"].values())
    while stack:
        c = stack.pop()
        if c not in reach and c in commits:
            reach.add(c)
            stack.extend(commits[c]["p"])
    for cid in list(commits):
        if cid not in reach:
            del commits[cid]


class GitSystem:
    domain = "git"
    autonomous = False
    headline_channel = "exact"

    def __init__(self, rule: RuleSpec, seed: int, ops_per_step: int = 4, max_commits: int = 24):
        self.rule = rule
        self.seed = seed
        self.ops_per_step = max(1, int(ops_per_step))
        self.max_commits = max(8, int(max_commits))
        self.conflict_rule = str(rule.params.get("conflict", "max"))  # "max" | "min"

    def initial(self) -> dict[str, Any]:
        rng = rng_for(self.seed, "git_init")
        f0 = {k: rng.randrange(10, 60) for k in FILES}
        f1 = dict(f0)
        f1["a"] = (f1["a"] + rng.randrange(5, 20)) % 100
        f1["b"] = (f1["b"] + rng.randrange(5, 20)) % 100
        f2 = dict(f0)
        f2["c"] = (f2["c"] + rng.randrange(5, 20)) % 100
        f2["d"] = (f2["d"] + rng.randrange(5, 20)) % 100
        f3 = dict(f1)
        f3["e"] = (f3["e"] + rng.randrange(5, 20)) % 100
        commits = {
            "c0": {"p": [], "f": f0},
            "c1": {"p": ["c0"], "f": f1},
            "c2": {"p": ["c0"], "f": f2},
            "c3": {"p": ["c1"], "f": f3},
        }
        return {
            "head": "main",
            "next_id": 4,
            "branches": {"main": "c3", "dev": "c2", "rel": "c1", "hot": "c0"},
            "work": dict(f3),
            "commits": commits,
        }

    def _resolve_conflict(self, ours: int, theirs: int) -> int:
        return max(ours, theirs) if self.conflict_rule == "max" else min(ours, theirs)

    def _apply_one(self, st: dict[str, Any], cmd: dict[str, Any]) -> None:
        op = cmd["op"]
        branches = st["branches"]
        commits = st["commits"]
        head = st["head"]

        if op == "set":
            st["work"][cmd["file"]] = int(cmd["val"]) % 100
        elif op == "add":
            k = cmd["file"]
            st["work"][k] = (st["work"][k] + int(cmd["delta"])) % 100
        elif op == "checkout":
            target = cmd["branch"]
            if target in branches:
                st["head"] = target
                st["work"] = dict(commits[branches[target]]["f"])
        elif op == "commit":
            tip = branches[head]
            cid = f"c{st['next_id']}"
            st["next_id"] += 1
            commits[cid] = {"p": [tip], "f": dict(st["work"])}
            branches[head] = cid
            _gc_commits(st, self.max_commits)
        elif op == "merge":
            other = cmd["branch"]
            if other not in branches or other == head:
                return
            c_ours = branches[head]
            c_theirs = branches[other]
            if c_ours == c_theirs:
                return
            base = _lca_bfs(commits, c_ours, c_theirs)
            if base == c_theirs:
                # Already up to date
                return
            if base == c_ours:
                # Fast-forward
                branches[head] = c_theirs
                st["work"] = dict(commits[c_theirs]["f"])
                _gc_commits(st, self.max_commits)
                return
            # 3-way merge
            fb = commits[base]["f"]
            fo = commits[c_ours]["f"]
            ft = commits[c_theirs]["f"]
            merged = {}
            for k in FILES:
                if fo[k] == fb[k]:
                    merged[k] = ft[k]
                elif ft[k] == fb[k] or fo[k] == ft[k]:
                    merged[k] = fo[k]
                else:
                    merged[k] = self._resolve_conflict(fo[k], ft[k])
            cid = f"c{st['next_id']}"
            st["next_id"] += 1
            commits[cid] = {"p": [c_ours, c_theirs], "f": merged}
            branches[head] = cid
            st["work"] = dict(merged)
            _gc_commits(st, self.max_commits)
        elif op == "cherry_pick":
            src = cmd["cid"]
            if src not in commits or not commits[src]["p"]:
                return
            parent = commits[src]["p"][0]
            if parent not in commits:
                return
            fp = commits[parent]["f"]
            fs = commits[src]["f"]
            tip = branches[head]
            fo = commits[tip]["f"]
            picked = dict(fo)
            for k in FILES:
                if fs[k] != fp[k]:
                    if fo[k] == fp[k] or fo[k] == fs[k]:
                        picked[k] = fs[k]
                    else:
                        picked[k] = self._resolve_conflict(fo[k], fs[k])
            cid = f"c{st['next_id']}"
            st["next_id"] += 1
            commits[cid] = {"p": [tip], "f": picked}
            branches[head] = cid
            st["work"] = dict(picked)
            _gc_commits(st, self.max_commits)
        elif op == "revert":
            src = cmd["cid"]
            if src not in commits or not commits[src]["p"]:
                return
            parent = commits[src]["p"][0]
            if parent not in commits:
                return
            fp = commits[parent]["f"]
            fs = commits[src]["f"]
            tip = branches[head]
            fo = commits[tip]["f"]
            reverted = dict(fo)
            for k in FILES:
                if fs[k] != fp[k]:
                    # Apply inverse delta (fp[k] - fs[k]) mod 100
                    reverted[k] = (fo[k] + fp[k] - fs[k]) % 100
            cid = f"c{st['next_id']}"
            st["next_id"] += 1
            commits[cid] = {"p": [tip], "f": reverted}
            branches[head] = cid
            st["work"] = dict(reverted)
            _gc_commits(st, self.max_commits)
        elif op == "reset":
            target_cid = cmd["cid"]
            if target_cid in commits:
                branches[head] = target_cid
                st["work"] = dict(commits[target_cid]["f"])
                _gc_commits(st, self.max_commits)
        else:
            raise ValueError(f"Unknown git op {op!r}")

    def step(self, s: dict[str, Any], a: dict[str, Any] | None) -> dict[str, Any]:
        st = copy.deepcopy(s)
        if a is None:
            return st
        cmds = a["cmds"] if a.get("op") == "batch" else [a]
        for cmd in cmds:
            self._apply_one(st, cmd)
        return st

    def step_alt(self, s: dict[str, Any], a: dict[str, Any] | None) -> dict[str, Any]:
        """Independent functional implementation using fixed-point LCA."""
        if a is None:
            return copy.deepcopy(s)
        cmds = a["cmds"] if a.get("op") == "batch" else [a]
        head = s["head"]
        next_id = int(s["next_id"])
        branches = dict(s["branches"])
        work = dict(s["work"])
        commits = {cid: {"p": list(c["p"]), "f": dict(c["f"])} for cid, c in s["commits"].items()}

        def gc_alt() -> None:
            if len(commits) <= self.max_commits:
                return
            keep: set[str] = set()
            frontier = set(branches.values())
            while frontier:
                keep |= frontier
                nxt = set()
                for x in frontier:
                    if x in commits:
                        nxt.update(p for p in commits[x]["p"] if p not in keep)
                frontier = nxt
            for cid in [x for x in commits if x not in keep]:
                del commits[cid]

        for cmd in cmds:
            op = cmd["op"]
            if op == "set":
                work = {**work, cmd["file"]: int(cmd["val"]) % 100}
            elif op == "add":
                k = cmd["file"]
                work = {**work, k: (work[k] + int(cmd["delta"])) % 100}
            elif op == "checkout":
                b = cmd["branch"]
                if b in branches:
                    head = b
                    work = dict(commits[branches[b]]["f"])
            elif op == "commit":
                cid = f"c{next_id}"
                next_id += 1
                commits[cid] = {"p": [branches[head]], "f": dict(work)}
                branches[head] = cid
                gc_alt()
            elif op == "merge":
                other = cmd["branch"]
                if other in branches and other != head:
                    co, ct = branches[head], branches[other]
                    if co != ct:
                        base = _lca_alt(commits, co, ct)
                        if base == ct:
                            pass
                        elif base == co:
                            branches[head] = ct
                            work = dict(commits[ct]["f"])
                            gc_alt()
                        else:
                            fb, fo, ft = commits[base]["f"], commits[co]["f"], commits[ct]["f"]
                            nf = {}
                            for k in FILES:
                                if fo[k] == fb[k]:
                                    nf[k] = ft[k]
                                elif ft[k] == fb[k] or fo[k] == ft[k]:
                                    nf[k] = fo[k]
                                else:
                                    nf[k] = max(fo[k], ft[k]) if self.conflict_rule == "max" else min(fo[k], ft[k])
                            cid = f"c{next_id}"
                            next_id += 1
                            commits[cid] = {"p": [co, ct], "f": nf}
                            branches[head] = cid
                            work = dict(nf)
                            gc_alt()
            elif op == "cherry_pick":
                src = cmd["cid"]
                if src in commits and commits[src]["p"] and commits[src]["p"][0] in commits:
                    fp = commits[commits[src]["p"][0]]["f"]
                    fs = commits[src]["f"]
                    co = branches[head]
                    fo = commits[co]["f"]
                    nf = {
                        k: (
                            fo[k]
                            if fs[k] == fp[k]
                            else (
                                fs[k]
                                if fo[k] == fp[k] or fo[k] == fs[k]
                                else (max(fo[k], fs[k]) if self.conflict_rule == "max" else min(fo[k], fs[k]))
                            )
                        )
                        for k in FILES
                    }
                    cid = f"c{next_id}"
                    next_id += 1
                    commits[cid] = {"p": [co], "f": nf}
                    branches[head] = cid
                    work = dict(nf)
                    gc_alt()
            elif op == "revert":
                src = cmd["cid"]
                if src in commits and commits[src]["p"] and commits[src]["p"][0] in commits:
                    fp = commits[commits[src]["p"][0]]["f"]
                    fs = commits[src]["f"]
                    co = branches[head]
                    fo = commits[co]["f"]
                    nf = {k: (fo[k] + fp[k] - fs[k]) % 100 if fs[k] != fp[k] else fo[k] for k in FILES}
                    cid = f"c{next_id}"
                    next_id += 1
                    commits[cid] = {"p": [co], "f": nf}
                    branches[head] = cid
                    work = dict(nf)
                    gc_alt()
            elif op == "reset":
                tc = cmd["cid"]
                if tc in commits:
                    branches[head] = tc
                    work = dict(commits[tc]["f"])
                    gc_alt()
        return {"head": head, "next_id": next_id, "branches": branches, "work": work, "commits": commits}

    def rules_prompt(self) -> str:
        crule = "max(ours, theirs)" if self.conflict_rule == "max" else "min(ours, theirs)"
        return (
            "You are simulating a deterministic mini-Git repository tracking 6 integer files "
            "(a, b, c, d, e, f, all values mod 100 in 0..99) and 4 branches (main, dev, rel, hot).\n\n"
            "State components:\n"
            "- HEAD: active branch name; next_id: next commit number (new commit id is c<next_id>, then next_id += 1).\n"
            "- branches: mapping branch -> tip commit id.\n"
            "- work: current working-tree file values.\n"
            "- commits: DAG of commits, each with parent list `p=<p1>[,<p2>]` (`p=-` for root) and full file snapshot.\n\n"
            "Commands (executed strictly left-to-right when separated by `;`):\n"
            "1. `set <f>=<v>`: set work[f] = v mod 100.\n"
            "2. `add <f> <d>`: set work[f] = (work[f] + d) mod 100.\n"
            "3. `checkout <branch>`: switch HEAD to <branch> and replace work with that branch tip's snapshot.\n"
            "4. `commit`: create commit `c<next_id>` with parent `[tip(HEAD)]` and snapshot `work`; advance HEAD's branch to it; increment next_id.\n"
            "5. `merge <other>`: merge `<other>` into HEAD's branch (`ours = tip(HEAD)`, `theirs = tip(other)`):\n"
            "   - If `ours == theirs` or `theirs` is already an ancestor of `ours`: no-op.\n"
            "   - If `ours` is an ancestor of `theirs`: fast-forward HEAD's branch to `theirs` and set `work = snap[theirs]` (no new commit).\n"
            "   - Otherwise find the lowest common ancestor `base` (a common ancestor that is not an ancestor of any other common ancestor; "
            "if multiple LCAs exist, break ties by `(dist(ours,b)+dist(theirs,b), max(dist(ours,b),dist(theirs,b)), -num(b))`).\n"
            "   - Perform 3-way merge for each file f: if `ours[f]==base[f]` take `theirs[f]`; elif `theirs[f]==base[f]` or `ours[f]==theirs[f]` take `ours[f]`; "
            f"else conflict -> `{crule}`. Create merge commit `c<next_id>` with parents `[ours, theirs]` and merged snapshot; advance HEAD's branch and set `work` to merged.\n"
            "6. `cherry-pick <cid>`: let `p = first parent of cid`, `ours = tip(HEAD)`. For each file f where `snap[cid][f] != snap[p][f]`, "
            f"if `ours[f]==snap[p][f]` or `ours[f]==snap[cid][f]` set to `snap[cid][f]`, else conflict -> `{crule}`. "
            "Create new commit `c<next_id>` with parent `[ours]`, advance HEAD's branch, set `work` to new snapshot.\n"
            "7. `revert <cid>`: let `p = first parent of cid`, `ours = tip(HEAD)`. For each file f where `snap[cid][f] != snap[p][f]`, "
            "set `new[f] = (ours[f] + snap[p][f] - snap[cid][f]) mod 100`, else keep `ours[f]`. "
            "Create new commit `c<next_id>` with parent `[ours]`, advance HEAD's branch, set `work` to new snapshot.\n"
            "8. `reset <cid>`: move HEAD's branch tip to `<cid>` and set `work = snap[cid]` (no new commit).\n"
            f"Garbage collection: after any commit/merge/cherry-pick/revert/reset, if total commits > {self.max_commits}, "
            "delete all commits not reachable from any branch tip."
        )

    def render(self, s: dict[str, Any], notation: str = "default") -> str:
        lines = [f"HEAD={s['head']} next_id={s['next_id']}"]
        b_str = " ".join(f"{b}={s['branches'][b]}" for b in BRANCHES)
        lines.append(f"branches: {b_str}")
        w_str = " ".join(f"{k}={s['work'][k]}" for k in FILES)
        lines.append(f"work: {w_str}")
        for cid in sorted(s["commits"], key=lambda x: int(x[1:])):
            c = s["commits"][cid]
            p_str = ",".join(c["p"]) if c["p"] else "-"
            f_str = " ".join(f"{k}={c['f'][k]}" for k in FILES)
            lines.append(f"{cid} p={p_str} | {f_str}")
        return "\n".join(lines)

    def _render_cmd(self, cmd: dict[str, Any]) -> str:
        op = cmd["op"]
        if op == "set":
            return f"set {cmd['file']}={cmd['val']}"
        if op == "add":
            d = cmd["delta"]
            return f"add {cmd['file']} {d:+d}"
        if op == "checkout":
            return f"checkout {cmd['branch']}"
        if op == "commit":
            return "commit"
        if op == "merge":
            return f"merge {cmd['branch']}"
        if op == "cherry_pick":
            return f"cherry-pick {cmd['cid']}"
        if op == "revert":
            return f"revert {cmd['cid']}"
        if op == "reset":
            return f"reset {cmd['cid']}"
        return str(cmd)

    def render_action(self, a: dict[str, Any]) -> str:
        if a.get("op") == "batch":
            return " ; ".join(self._render_cmd(c) for c in a["cmds"])
        return self._render_cmd(a)

    def parse_state(self, text: str, notation: str = "default") -> dict[str, Any] | None:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 4:
            return None
        m_h = re.match(r"^HEAD=(\w+)\s+next_id=(\d+)$", lines[0])
        if not m_h:
            return None
        head, next_id = m_h.group(1), int(m_h.group(2))
        if not lines[1].startswith("branches:"):
            return None
        branches = {}
        for tok in lines[1].split(":", 1)[1].strip().split():
            if "=" not in tok:
                return None
            b, cid = tok.split("=", 1)
            branches[b] = cid
        if set(branches) != set(BRANCHES):
            return None
        if not lines[2].startswith("work:"):
            return None
        work = {}
        for tok in lines[2].split(":", 1)[1].strip().split():
            if "=" not in tok:
                return None
            k, v = tok.split("=", 1)
            work[k] = int(v)
        if set(work) != set(FILES):
            return None
        commits = {}
        for ln in lines[3:]:
            mc = re.match(r"^(c\d+)\s+p=([c\d,-]+)\s*\|\s*(.+)$", ln)
            if not mc:
                return None
            cid, p_raw, f_raw = mc.group(1), mc.group(2), mc.group(3)
            parents = [] if p_raw == "-" else [p.strip() for p in p_raw.split(",") if p.strip()]
            fmap = {}
            for tok in f_raw.strip().split():
                if "=" not in tok:
                    return None
                k, v = tok.split("=", 1)
                fmap[k] = int(v)
            if set(fmap) != set(FILES):
                return None
            commits[cid] = {"p": parents, "f": fmap}
        if not commits:
            return None
        return {"head": head, "next_id": next_id, "branches": branches, "work": work, "commits": commits}

    def gradable(self, s: dict[str, Any]) -> dict[str, Any]:
        return s

    def signature(self, s: dict[str, Any]) -> list[int]:
        h_idx = BRANCHES.index(s["head"])
        b_tips = [int(s["branches"][b][1:]) for b in BRANCHES]
        w_vals = [s["work"][k] for k in FILES]
        c_sum = sum(
            (int(cid[1:]) + 1) * sum((i + 1) * c["f"][k] for i, k in enumerate(FILES))
            for cid, c in s["commits"].items()
        ) % 100000
        return [h_idx, s["next_id"], len(s["commits"]), c_sum] + b_tips + w_vals

    def signature_prompt(self) -> str:
        return "14 space-separated integers: head_idx next_id n_commits hash 4_branch_tip_nums 6_work_vals"

    def probe(self, s: dict[str, Any], rng) -> tuple[str, str]:
        b = rng.choice(BRANCHES)
        k = rng.choice(FILES)
        tip = s["branches"][b]
        return f"What is file `{k}` on branch `{b}`?", str(s["commits"][tip]["f"][k])

    def affordances(self, s: dict[str, Any]) -> list[dict[str, Any]]:
        acts: list[dict[str, Any]] = []
        for k in FILES:
            acts.append({"op": "add", "file": k, "delta": 7})
        acts.append({"op": "commit"})
        for b in BRANCHES:
            if b != s["head"]:
                acts.append({"op": "checkout", "branch": b})
                acts.append({"op": "merge", "branch": b})
        non_root = [cid for cid, c in sorted(s["commits"].items()) if c["p"]]
        if non_root:
            acts.append({"op": "cherry_pick", "cid": non_root[-1]})
            acts.append({"op": "revert", "cid": non_root[-1]})
        return acts

    def invariants(self, s: dict[str, Any]) -> None:
        assert s["head"] in s["branches"], f"Invalid HEAD {s['head']}"
        for b, cid in s["branches"].items():
            assert cid in s["commits"], f"Branch {b} points to missing commit {cid}"
        for k in FILES:
            assert 0 <= s["work"][k] < 100
        for cid, c in s["commits"].items():
            assert int(cid[1:]) < s["next_id"], f"Commit {cid} >= next_id {s['next_id']}"
            for p in c["p"]:
                assert p in s["commits"], f"Commit {cid} missing parent {p}"
                assert int(p[1:]) < int(cid[1:]), f"Non-DAG parent {p} for {cid}"
            for k in FILES:
                assert 0 <= c["f"][k] < 100

    def changed_fields(self, a: dict[str, Any], b: dict[str, Any]) -> int:
        n = int(a["head"] != b["head"]) + int(a["next_id"] != b["next_id"])
        n += sum(a["branches"][k] != b["branches"][k] for k in BRANCHES)
        n += sum(a["work"][k] != b["work"][k] for k in FILES)
        all_c = set(a["commits"]) | set(b["commits"])
        n += sum(a["commits"].get(c) != b["commits"].get(c) for c in all_c)
        return n

    def n_fields(self, s: dict[str, Any]) -> int:
        return 2 + len(BRANCHES) + len(FILES) + len(s["commits"])


class GitGenerator:
    domain = "git"
    version = "git-v1"
    default_rule = RuleSpec("git_max_conflict", {"conflict": "max"})
    counterfactual_rule = RuleSpec("git_min_conflict", {"conflict": "min"}, counterfactual=True)

    def build(self, seed: int, knobs: Knobs, rule: RuleSpec) -> GitSystem:
        ex = knobs.extra or {}
        return GitSystem(
            rule=rule,
            seed=seed,
            ops_per_step=int(ex.get("ops_per_step", 4)),
            max_commits=int(ex.get("max_commits", 24)),
        )

    def actions(self, system: GitSystem, seed: int, knobs: Knobs) -> list[dict[str, Any]]:
        rng = rng_for(seed, "git_actions", str(knobs.steps_max), str(system.ops_per_step))
        s = system.initial()
        out: list[dict[str, Any]] = []
        for t in range(knobs.steps_max):
            cmds: list[dict[str, Any]] = []
            cur = copy.deepcopy(s)
            for j in range(system.ops_per_step):
                # Keep commits rich but bounded: mix edits, commits, checkouts, merges, cherry-pick, revert, reset
                non_root = sorted(
                    [cid for cid, c in cur["commits"].items() if c["p"]],
                    key=lambda x: int(x[1:]),
                )
                other_branches = [b for b in BRANCHES if b != cur["head"]]
                # Pick op strategically so every step makes meaningful DAG/file changes
                r = rng.random()
                if j == 0:
                    # Start step with a branch switch or file edit
                    if r < 0.45:
                        cmd = {"op": "checkout", "branch": rng.choice(other_branches)}
                    else:
                        cmd = {"op": "add", "file": rng.choice(FILES), "delta": rng.choice([-17, -11, -7, 9, 13, 19, 23])}
                elif j == system.ops_per_step - 1:
                    # End step with commit / merge / cherry-pick / revert / reset
                    if r < 0.30 and len(cur["commits"]) < system.max_commits - 1:
                        cmd = {"op": "commit"}
                    elif r < 0.58:
                        # Prefer a divergent branch for real 3-way merge
                        div = [
                            b for b in other_branches
                            if cur["branches"][b] != cur["branches"][cur["head"]]
                        ]
                        cmd = {"op": "merge", "branch": rng.choice(div or other_branches)}
                    elif r < 0.76 and non_root:
                        cmd = {"op": "cherry_pick", "cid": rng.choice(non_root[-6:])}
                    elif r < 0.90 and non_root:
                        cmd = {"op": "revert", "cid": rng.choice(non_root[-6:])}
                    else:
                        # Reset to an earlier ancestor to create rollback & trigger GC
                        all_c = sorted(cur["commits"], key=lambda x: int(x[1:]))
                        pool = [c for c in all_c[:-1] if c != cur["branches"][cur["head"]]]
                        cmd = {"op": "reset", "cid": rng.choice(pool)} if pool else {"op": "commit"}
                else:
                    if r < 0.42:
                        cmd = {"op": "add", "file": rng.choice(FILES), "delta": rng.choice([-19, -13, -5, 7, 11, 17, 29])}
                    elif r < 0.65:
                        cmd = {"op": "set", "file": rng.choice(FILES), "val": rng.randrange(1, 99)}
                    elif r < 0.85:
                        cmd = {"op": "commit"}
                    else:
                        cmd = {"op": "checkout", "branch": rng.choice(other_branches)}
                cmds.append(cmd)
                cur = system.step(cur, cmd)
            # Guarantee non-zero change from s (gate c/f)
            if system.changed_fields(s, cur) == 0:
                fix = {"op": "add", "file": FILES[t % len(FILES)], "delta": 11}
                cmds[-1] = fix
                cur = system.step(s, {"op": "batch", "cmds": cmds})
            act = {"op": "batch", "cmds": cmds} if system.ops_per_step > 1 else cmds[0]
            out.append(act)
            s = cur
        return out


GEN = GitGenerator()
