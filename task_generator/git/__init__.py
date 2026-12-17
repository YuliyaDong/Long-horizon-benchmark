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


def _first_parent_rebase_chain(
    commits: dict[str, dict], tip: str, onto: str
) -> list[str] | None:
    """Return oldest-first linear first-parent commits on tip..onto (excluding onto's ancestors).

    Returns [] when tip is already an ancestor of onto (fast-forward).
    Returns None when a merge commit (len(p) != 1) blocks the first-parent walk (no-op).
    """
    onto_anc = _ancestors_bfs(commits, onto)
    if tip in onto_anc:
        return []
    chain: list[str] = []
    cur = tip
    while cur not in onto_anc:
        parents = commits[cur]["p"]
        if len(parents) != 1 or parents[0] not in commits:
            return None
        chain.append(cur)
        cur = parents[0]
        if len(chain) > 128:
            return None
    chain.reverse()
    return chain


def _patch_files(
    fo: dict[str, int],
    fp: dict[str, int],
    fs: dict[str, int],
    conflict_rule: str,
) -> dict[str, int]:
    """Apply patch (fp -> fs) onto fo using the repository conflict rule."""
    out = dict(fo)
    for k in FILES:
        if fs[k] == fp[k]:
            continue
        if fo[k] == fp[k] or fo[k] == fs[k]:
            out[k] = fs[k]
        else:
            out[k] = max(fo[k], fs[k]) if conflict_rule == "max" else min(fo[k], fs[k])
    return out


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
        elif op == "patch":
            for k, delta in cmd["edits"]:
                st["work"][k] = (st["work"][k] + int(delta)) % 100
        elif op == "rebase":
            other = cmd["branch"]
            if other not in branches or other == head:
                return
            tip = branches[head]
            onto = branches[other]
            if tip == onto:
                return
            chain = _first_parent_rebase_chain(commits, tip, onto)
            if chain is None:
                return
            if not chain:
                # tip is already an ancestor of onto -> fast-forward
                branches[head] = onto
                st["work"] = dict(commits[onto]["f"])
                _gc_commits(st, self.max_commits)
                return
            cur_base = onto
            for src in chain:
                parent = commits[src]["p"][0]
                nf = _patch_files(commits[cur_base]["f"], commits[parent]["f"], commits[src]["f"], self.conflict_rule)
                cid = f"c{st['next_id']}"
                st["next_id"] += 1
                commits[cid] = {"p": [cur_base], "f": nf}
                cur_base = cid
            branches[head] = cur_base
            st["work"] = dict(commits[cur_base]["f"])
            _gc_commits(st, self.max_commits)
        elif op == "squash":
            n = int(cmd.get("n", 2))
            if n < 2:
                return
            tip = branches[head]
            cur = tip
            for _ in range(n):
                if cur not in commits or len(commits[cur]["p"]) != 1:
                    return
                parent = commits[cur]["p"][0]
                if parent not in commits:
                    return
                cur = parent
            base = cur
            cid = f"c{st['next_id']}"
            st["next_id"] += 1
            commits[cid] = {"p": [base], "f": dict(commits[tip]["f"])}
            branches[head] = cid
            st["work"] = dict(commits[cid]["f"])
            _gc_commits(st, self.max_commits)
        elif op == "amend":
            tip = branches[head]
            if tip not in commits or not commits[tip]["p"]:
                return
            cid = f"c{st['next_id']}"
            st["next_id"] += 1
            commits[cid] = {"p": list(commits[tip]["p"]), "f": dict(st["work"])}
            branches[head] = cid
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
            elif op == "patch":
                nw = dict(work)
                for k, dlt in cmd["edits"]:
                    nw[k] = (nw[k] + int(dlt)) % 100
                work = nw
            elif op == "rebase":
                other = cmd["branch"]
                if other in branches and other != head:
                    tip, onto = branches[head], branches[other]
                    if tip != onto:
                        # Independent fixed-point ancestor check for onto
                        onto_anc: set[str] = {onto}
                        changed = True
                        while changed:
                            changed = False
                            for x in list(onto_anc):
                                for p in commits[x]["p"]:
                                    if p not in onto_anc:
                                        onto_anc.add(p)
                                        changed = True
                        if tip in onto_anc:
                            branches[head] = onto
                            work = dict(commits[onto]["f"])
                            gc_alt()
                        else:
                            chain = []
                            cur = tip
                            ok = True
                            while cur not in onto_anc:
                                ps = commits[cur]["p"]
                                if len(ps) != 1 or ps[0] not in commits or len(chain) > 128:
                                    ok = False
                                    break
                                chain.append(cur)
                                cur = ps[0]
                            if ok:
                                cur_base = onto
                                for src in reversed(chain):
                                    fp = commits[commits[src]["p"][0]]["f"]
                                    fs = commits[src]["f"]
                                    fo = commits[cur_base]["f"]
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
                                    commits[cid] = {"p": [cur_base], "f": nf}
                                    cur_base = cid
                                branches[head] = cur_base
                                work = dict(commits[cur_base]["f"])
                                gc_alt()
            elif op == "squash":
                n = int(cmd.get("n", 2))
                if n >= 2:
                    tip = branches[head]
                    cur = tip
                    ok = True
                    for _ in range(n):
                        if cur not in commits or len(commits[cur]["p"]) != 1 or commits[cur]["p"][0] not in commits:
                            ok = False
                            break
                        cur = commits[cur]["p"][0]
                    if ok:
                        cid = f"c{next_id}"
                        next_id += 1
                        commits[cid] = {"p": [cur], "f": dict(commits[tip]["f"])}
                        branches[head] = cid
                        work = dict(commits[cid]["f"])
                        gc_alt()
            elif op == "amend":
                tip = branches[head]
                if tip in commits and commits[tip]["p"]:
                    cid = f"c{next_id}"
                    next_id += 1
                    commits[cid] = {"p": list(commits[tip]["p"]), "f": dict(work)}
                    branches[head] = cid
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
            "9. `patch <f1><+/-d1> <f2><+/-d2> ...`: apply each delta in order to `work`: `work[f] = (work[f] + d) mod 100`.\n"
            "10. `rebase <other>`: replay HEAD's linear commit chain onto `onto = tip(other)`:\n"
            "    - If `tip(HEAD) == onto`: no-op. If `tip(HEAD)` is an ancestor of `onto`: fast-forward `branches[HEAD] = onto` and `work = snap[onto]`.\n"
            "    - Otherwise walk first-parent pointers from `tip(HEAD)` until hitting any ancestor of `onto`. If any commit on that walk does not have exactly 1 parent (i.e. a merge commit or root), abort (no-op).\n"
            "    - Replay the collected commits oldest-first onto `cur = onto`: for each commit `src` with parent `p`, apply its patch `(snap[p] -> snap[src])` onto `snap[cur]` using the exact same conflict rule as `cherry-pick`, creating new commit `c<next_id>` with parent `[cur]` and advancing `cur = c<next_id>`, `next_id += 1`.\n"
            "    - Finally set `branches[HEAD] = cur` and `work = snap[cur]`.\n"
            "11. `squash <n>`: collapse the last `n` (`>= 2`) linear single-parent commits on HEAD into one commit: walk `n` first-parent hops from `tip(HEAD)` to `base` (abort / no-op if any of those `n` commits does not have exactly 1 parent); create new commit `c<next_id>` with parent `[base]` and snapshot `snap[tip(HEAD)]`, advance `branches[HEAD]` and `work` to it, increment `next_id`.\n"
            "12. `amend`: replace `tip(HEAD)` with a new commit `c<next_id>` having the same parent list `p` as `tip(HEAD)` and snapshot `work` (no-op if `tip(HEAD)` is root `c0` with `p=-`); advance `branches[HEAD]` to `c<next_id>` and increment `next_id`.\n"
            f"Garbage collection: after any commit/merge/cherry-pick/revert/reset/rebase/squash/amend, if total commits > {self.max_commits}, "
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
        if op == "patch":
            return "patch " + " ".join(f"{k}{d:+d}" for k, d in cmd["edits"])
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
        if op == "rebase":
            return f"rebase {cmd['branch']}"
        if op == "squash":
            return f"squash {cmd['n']}"
        if op == "amend":
            return "amend"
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

    def _live_step_cmds(self, system: GitSystem, s: dict[str, Any], rng) -> list[dict[str, Any]]:
        """Build a zero-dead-code coupled DAG workflow for `live_mix` cells (e.g. batch16).

        Every `patch` modifies 3 files and is immediately committed or amended before any branch/DAG op,
        and every step chains patch+commit -> rebase (2+ commit replay) -> cherry-pick (including
        newly-created commits) -> 3-way merge -> revert -> squash/amend/reset -> GC, while keeping
        total reachable commits compact (~14-30) so token cost stays low across 64 steps.
        """
        cur = copy.deepcopy(s)
        cmds: list[dict[str, Any]] = []
        n_target = system.ops_per_step
        deltas = (-29, -23, -17, -13, -7, 9, 11, 17, 23, 31)

        def push(cmd: dict[str, Any]) -> None:
            nonlocal cur
            cmds.append(cmd)
            cur = system.step(cur, cmd)

        def rand_patch() -> dict[str, Any]:
            ks = rng.sample(FILES, 3)
            return {"op": "patch", "edits": [(k, rng.choice(deltas)) for k in ks]}

        def linear_depth(st: dict[str, Any], cid: str, cap: int = 5) -> int:
            d = 0
            x = cid
            while d < cap and x in st["commits"] and len(st["commits"][x]["p"]) == 1 and st["commits"][x]["p"][0] in st["commits"]:
                x = st["commits"][x]["p"][0]
                d += 1
            return d

        # Phase 1 (5 ops): switch branch, build a 2-commit linear chain (or amend+commit when DAG is wide)
        b1 = rng.choice([b for b in BRANCHES if b != cur["head"]])
        push({"op": "checkout", "branch": b1})
        push(rand_patch())
        # Use amend if tip is non-root and commits already wide, else commit
        tip1 = cur["branches"][cur["head"]]
        if len(cur["commits"]) > system.max_commits + 4 and cur["commits"][tip1]["p"]:
            push({"op": "amend"})
        else:
            push({"op": "commit"})
        push(rand_patch())
        push({"op": "commit"})

        # Phase 2 (1 op): rebase that fresh linear chain onto a divergent branch!
        tip = cur["branches"][cur["head"]]
        rb_cands = []
        for b in BRANCHES:
            if b == cur["head"] or cur["branches"][b] == tip:
                continue
            ch = _first_parent_rebase_chain(cur["commits"], tip, cur["branches"][b])
            if ch and 1 <= len(ch) <= 4:
                rb_cands.append((len(ch), b))
        if rb_cands:
            rb_cands.sort(key=lambda x: (-x[0], x[1]))
            push({"op": "rebase", "branch": rb_cands[0][1]})
        else:
            div = [b for b in BRANCHES if b != cur["head"] and cur["branches"][b] != tip]
            push({"op": "merge", "branch": rng.choice(div or [b for b in BRANCHES if b != cur["head"]])})

        # Phase 3 (3 ops): switch to a different branch, patch + commit/amend
        b2 = rng.choice([b for b in BRANCHES if b != cur["head"]])
        push({"op": "checkout", "branch": b2})
        push(rand_patch())
        tip2 = cur["branches"][cur["head"]]
        if len(cur["commits"]) > system.max_commits + 4 and cur["commits"][tip2]["p"]:
            push({"op": "amend"})
        else:
            push({"op": "commit"})

        # Phase 4 (remaining ops up to n_target): dense coupled DAG ops + depth regulation via squash/amend/reset
        while len(cmds) < n_target:
            rem = n_target - len(cmds)
            non_root = sorted(
                [cid for cid, c in cur["commits"].items() if c["p"] and c["p"][0] in cur["commits"]],
                key=lambda x: int(x[1:]),
            )
            tip = cur["branches"][cur["head"]]
            other_b = [b for b in BRANCHES if b != cur["head"]]
            div_b = [b for b in other_b if cur["branches"][b] != tip]
            ldep = linear_depth(cur, tip)
            wide = len(cur["commits"]) > system.max_commits + 6

            # Keep DAG compact without wasting ops: squash linear chains, amend tips, or reset deep branches!
            if wide and ldep >= 2:
                push({"op": "squash", "n": min(ldep, 3)})
                continue
            if wide and rem >= 2 and cur["commits"][tip]["p"] and rng.random() < 0.45:
                push(rand_patch())
                push({"op": "amend"})
                continue
            if wide:
                # Pick the branch whose tip is deepest and reset it partway back to trigger real GC
                depths = {b: len(_ancestors_bfs(cur["commits"], cur["branches"][b])) for b in BRANCHES}
                deepest_b = max(BRANCHES, key=lambda b: (depths[b], b))
                if deepest_b != cur["head"] and rem >= 2:
                    push({"op": "checkout", "branch": deepest_b})
                    tip = cur["branches"][cur["head"]]
                anc = _ancestors_bfs(cur["commits"], tip)
                # Pick an ancestor 2..4 hops back (not root if possible)
                pool = [c for c, d in anc.items() if 2 <= d <= 4] or [c for c, d in anc.items() if d >= 1]
                if pool:
                    pool.sort(key=lambda x: int(x[1:]))
                    push({"op": "reset", "cid": rng.choice(pool)})
                    continue

            r = rng.random()
            if rem >= 3 and r < 0.24:
                push({"op": "checkout", "branch": rng.choice(other_b)})
                push(rand_patch())
                tip_now = cur["branches"][cur["head"]]
                if cur["commits"][tip_now]["p"] and rng.random() < 0.55:
                    push({"op": "amend"})
                else:
                    push({"op": "commit"})
                continue

            rb_meaty = []
            for b in div_b:
                ch = _first_parent_rebase_chain(cur["commits"], tip, cur["branches"][b])
                if ch and 1 <= len(ch) <= 4:
                    rb_meaty.append(b)

            if r < 0.30 and non_root:
                push({"op": "cherry_pick", "cid": rng.choice(non_root[-4:])})
            elif r < 0.52 and div_b:
                push({"op": "merge", "branch": rng.choice(div_b)})
            elif r < 0.68 and non_root:
                push({"op": "revert", "cid": rng.choice(non_root[-6:])})
            elif r < 0.80 and rb_meaty:
                push({"op": "rebase", "branch": rng.choice(rb_meaty)})
            elif r < 0.90 and ldep >= 2:
                push({"op": "squash", "n": 2})
            elif rem >= 2 and cur["commits"][tip]["p"]:
                push(rand_patch())
                push({"op": "amend"})
            else:
                anc = _ancestors_bfs(cur["commits"], tip)
                pool = [c for c, d in anc.items() if 1 <= d <= 3]
                if pool:
                    push({"op": "reset", "cid": rng.choice(sorted(pool, key=lambda x: int(x[1:])))})
                else:
                    push({"op": "checkout", "branch": rng.choice(other_b)})
        return cmds

    def actions(self, system: GitSystem, seed: int, knobs: Knobs) -> list[dict[str, Any]]:
        ex = knobs.extra or {}
        hard_mix = bool(ex.get("hard_mix", False))
        live_mix = bool(ex.get("live_mix", False))
        tag = "lm" if live_mix else ("hm" if hard_mix else "")
        rng = rng_for(seed, "git_actions", str(knobs.steps_max), str(system.ops_per_step), tag)
        s = system.initial()
        out: list[dict[str, Any]] = []
        for t in range(knobs.steps_max):
            if live_mix:
                cmds = self._live_step_cmds(system, s, rng)
                cur = system.step(s, {"op": "batch", "cmds": cmds})
                if system.changed_fields(s, cur) == 0:
                    cmds[-1] = {"op": "patch", "edits": [(FILES[t % len(FILES)], 11)]}
                    cur = system.step(s, {"op": "batch", "cmds": cmds})
                out.append({"op": "batch", "cmds": cmds})
                s = cur
                continue
            cmds: list[dict[str, Any]] = []
            cur = copy.deepcopy(s)
            for j in range(system.ops_per_step):
                # Keep commits rich but bounded: mix edits, commits, checkouts, merges, cherry-pick, revert, reset
                non_root = sorted(
                    [cid for cid, c in cur["commits"].items() if c["p"]],
                    key=lambda x: int(x[1:]),
                )
                other_branches = [b for b in BRANCHES if b != cur["head"]]
                r = rng.random()
                is_dag_slot = (j == system.ops_per_step - 1) or (hard_mix and j in (3, 6))
                if j == 0:
                    if r < 0.45:
                        cmd = {"op": "checkout", "branch": rng.choice(other_branches)}
                    else:
                        cmd = {"op": "add", "file": rng.choice(FILES), "delta": rng.choice([-17, -11, -7, 9, 13, 19, 23])}
                elif is_dag_slot:
                    if r < 0.16 and len(cur["commits"]) < system.max_commits - 1:
                        cmd = {"op": "commit"}
                    elif r < 0.50:
                        div = [
                            b for b in other_branches
                            if cur["branches"][b] != cur["branches"][cur["head"]]
                        ]
                        cmd = {"op": "merge", "branch": rng.choice(div or other_branches)}
                    elif r < 0.68 and non_root:
                        cmd = {"op": "cherry_pick", "cid": rng.choice(non_root[-8:])}
                    elif r < 0.80 and non_root:
                        cmd = {"op": "revert", "cid": rng.choice(non_root[-8:])}
                    else:
                        all_c = sorted(cur["commits"], key=lambda x: int(x[1:]))
                        pool = [c for c in all_c[:-2] if c != cur["branches"][cur["head"]]]
                        cmd = {"op": "reset", "cid": rng.choice(pool)} if pool else {"op": "commit"}
                else:
                    if r < 0.48:
                        cmd = {"op": "add", "file": rng.choice(FILES), "delta": rng.choice([-19, -13, -5, 7, 11, 17, 29])}
                    elif r < 0.72:
                        cmd = {"op": "set", "file": rng.choice(FILES), "val": rng.randrange(1, 99)}
                    elif r < 0.82 and not hard_mix:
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
