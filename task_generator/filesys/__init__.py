"""迷你文件系统 / 工具在环：部署同构域。

用**纯 Python 模拟**，绝不用 docker——容器会引入 flakiness（StaminaBench 的 harness
方差达 6×），而我们要的正是"方差只剩模型采样方差"。

顶层目录 /a /b /c /d 在初始化时创建且命令永不删除它们，因此签名向量长度固定。
"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

TOPS = ["/a", "/b", "/c", "/d"]
# 权限调色板（八进制显示值）：mkdir 给 755、write 给 644，chmod 从这几个里选
MODE_PALETTE = (600, 644, 700, 755, 777)
# Internal states store numeric permission bitmasks (e.g. octal 755 is decimal
# 493); prompts and signatures expose their familiar octal digit strings.
MODE_VALUES = tuple(int(str(mode), 8) for mode in MODE_PALETTE)


def _join(parent: str, name: str) -> str:
    return ("" if parent == "/" else parent) + "/" + name


def _parent(p: str) -> str:
    return "/" + "/".join(p.strip("/").split("/")[:-1]) if p.count("/") > 1 else "/"


class FsSystem:
    domain = "filesys"
    autonomous = False
    # 树状状态没有 O(1)/目录 的单射摘要：同目录内交换两个 mode 恒不可见。
    # 因此本域头条判分用 exact 通道，签名只作廉价筛查（漏检率记录在案）。
    headline_channel = "exact"

    def __init__(
        self,
        rule: RuleSpec,
        seed: int,
        init_files: int = 2,
        init_chain_depth: int = 0,
        acl_cascade: bool = False,
        acl_scan: bool = False,
        acl_walk: bool = False,
    ):
        self.rule = rule
        self.seed = seed
        self.init_files = init_files  # 每个顶层目录的初始文件数（state_width 旋钮）
        self.init_chain_depth = max(0, int(init_chain_depth))
        self.acl_cascade = bool(acl_cascade)
        self.acl_scan = bool(acl_scan)
        self.acl_walk = bool(acl_walk)
        self.chmod_recursive = bool(rule.params.get("chmod_recursive", True))
        self.cp_preserves_mode = bool(rule.params.get("cp_preserves_mode", True))

    def initial(self):
        nodes = {"/": {"t": "d", "mode": 493}}
        rng = rng_for(self.seed, "fs_init")
        for t in TOPS:
            nodes[t] = {"t": "d", "mode": 493}
            for i in range(max(1, self.init_files + rng.randrange(-1, 2))):
                f = f"{t}/f{i}"
                nodes[f] = {"t": "f", "mode": 420, "size": rng.randrange(1, 40)}
        # Research cells can add one long directory spine.  It increases
        # parent-to-child dependency depth without inflating the state with a
        # wide collection of independent files.
        cur = "/a"
        for i in range(self.init_chain_depth):
            cur = _join(cur, f"d{i}")
            nodes[cur] = {"t": "d", "mode": MODE_VALUES[i % len(MODE_VALUES)]}
        return {"nodes": nodes}

    @staticmethod
    def _mode_index(mode: int) -> int:
        try:
            return MODE_VALUES.index(mode)
        except ValueError:
            # Generated instances use the palette.  This deterministic
            # fallback keeps counterfactual/user-supplied states total.
            return int(mode) % len(MODE_VALUES)

    def _acl_step(self, nodes: dict, a: dict) -> dict:
        path = a["path"]
        seed = int(a["seed"]) % len(MODE_VALUES)
        offset = int(a["offset"]) % len(MODE_VALUES)
        rounds = max(1, int(a.get("rounds", 1)))
        targets = sorted(self._sub(nodes, path), key=lambda p: (p.count("/"), p))
        for _ in range(rounds):
            new_index: dict[str, int] = {}
            for p in targets:
                parent_index = seed if p == path else new_index[_parent(p)]
                idx = (self._mode_index(nodes[p]["mode"]) + parent_index + offset) % len(MODE_VALUES)
                nodes[p]["mode"] = MODE_VALUES[idx]
                new_index[p] = idx
            # Close the dependency chain: the deepest/last updated leaf feeds
            # the root of the next compressed round.
            seed = new_index[targets[-1]]
        return nodes

    def _acl_scan_step(self, nodes: dict, a: dict) -> dict:
        """Sequentially propagate one permission carry over fixed short paths."""
        count = max(1, int(a["count"]))
        paths = sorted(path for path in nodes if path != "/")[:count]
        if len(paths) != count:
            raise ValueError(f"acl-scan requested {count} nodes, only {len(paths)} exist")
        carry = int(a["seed"]) % len(MODE_VALUES)
        offset = int(a["offset"]) % len(MODE_VALUES)
        for _ in range(max(1, int(a.get("rounds", 1)))):
            for path in paths:
                carry = (self._mode_index(nodes[path]["mode"]) + carry + offset) % len(MODE_VALUES)
                nodes[path]["mode"] = MODE_VALUES[carry]
        return nodes

    def _acl_walk_step(self, nodes: dict, a: dict) -> dict:
        """Mutate permissions along one data-dependent pointer-chasing walk.

        Unlike ``acl-scan``, the next path depends on the old and newly written
        mode at the current path.  There is no fixed scan order to parallelize
        or collapse into a five-state linear recurrence.
        """
        count = max(1, int(a["count"]))
        paths = sorted(path for path in nodes if path != "/")[:count]
        if len(paths) != count:
            raise ValueError(f"acl-walk requested {count} nodes, only {len(paths)} exist")
        cursor = int(a["cursor"]) % count
        carry = int(a["seed"]) % len(MODE_VALUES)
        offset = int(a["offset"]) % len(MODE_VALUES)
        for _ in range(max(1, int(a["hops"]))):
            path = paths[cursor]
            old = self._mode_index(nodes[path]["mode"])
            new = (old + carry + offset + cursor % len(MODE_VALUES)) % len(MODE_VALUES)
            nodes[path]["mode"] = MODE_VALUES[new]
            carry = (carry + new + cursor // len(MODE_VALUES)) % len(MODE_VALUES)
            cursor = (cursor + 1 + old + len(MODE_VALUES) * new + carry) % count
        return nodes

    # ---- 物理 ----
    def _sub(self, nodes, path):
        return [p for p in nodes if p == path or p.startswith(path.rstrip("/") + "/")]

    def step(self, s, a):
        nodes = {k: dict(v) for k, v in s["nodes"].items()}
        op = a["op"]
        if op == "mkdir":
            parts = a["path"].strip("/").split("/")
            cur = ""
            for part in parts:
                cur = cur + "/" + part
                if cur not in nodes:
                    nodes[cur] = {"t": "d", "mode": 493}
        elif op == "write":
            if _parent(a["path"]) in nodes:
                nodes[a["path"]] = {"t": "f", "mode": 420, "size": a["size"]}
        elif op == "rm":
            for p in self._sub(nodes, a["path"]):
                if p not in TOPS and p != "/":
                    nodes.pop(p, None)
        elif op == "cp":
            src, dst = a["src"], a["dst"]
            if src in nodes and _parent(dst) in nodes:
                for p in self._sub(nodes, src):
                    q = dst + p[len(src) :]
                    nd = dict(nodes[p])
                    if not self.cp_preserves_mode:
                        nd["mode"] = 493 if nd["t"] == "d" else 420
                    nodes[q] = nd
        elif op == "mv":
            src, dst = a["src"], a["dst"]
            if src in nodes and src not in TOPS and _parent(dst) in nodes:
                moved = {}
                for p in self._sub(nodes, src):
                    moved[dst + p[len(src) :]] = dict(nodes[p])
                for p in self._sub(nodes, src):
                    nodes.pop(p, None)
                nodes.update(moved)
        elif op == "chmod":
            targets = self._sub(nodes, a["path"]) if self.chmod_recursive else [a["path"]]
            for p in targets:
                if p in nodes:
                    nodes[p]["mode"] = a["mode"]
        elif op == "acl":
            nodes = self._acl_step(nodes, a)
        elif op == "acl_scan":
            nodes = self._acl_scan_step(nodes, a)
        elif op == "acl_walk":
            nodes = self._acl_walk_step(nodes, a)
        else:  # pragma: no cover
            raise ValueError(op)
        return {"nodes": nodes}

    def step_alt(self, s, a):
        """第二实现：先建父子索引树，在树上操作再展平（与前缀字符串匹配是不同算法）。"""
        children: dict[str, list[str]] = {}
        for p in s["nodes"]:
            children.setdefault(_parent(p), []).append(p)

        def subtree(path):
            out, stack = [], [path]
            while stack:
                x = stack.pop()
                if x in s["nodes"]:
                    out.append(x)
                stack += [c for c in children.get(x, []) if c != x]
            return out

        nodes = {k: dict(v) for k, v in s["nodes"].items()}
        op = a["op"]
        if op in ("rm", "chmod"):
            tg = subtree(a["path"]) if (op == "rm" or self.chmod_recursive) else [a["path"]]
            for p in tg:
                if op == "rm":
                    if p not in TOPS and p != "/":
                        nodes.pop(p, None)
                elif p in nodes:
                    nodes[p]["mode"] = a["mode"]
            return {"nodes": nodes}
        if op == "acl":
            # Independent recursive implementation.  Sibling order does not
            # matter because every node depends only on its own old mode and
            # its parent's newly computed mode.
            seed = int(a["seed"]) % len(MODE_VALUES)
            offset = int(a["offset"]) % len(MODE_VALUES)
            rounds = max(1, int(a.get("rounds", 1)))
            if a["path"] in nodes:
                feedback_path = max(
                    subtree(a["path"]), key=lambda p: (p.count("/"), p)
                )
                for _ in range(rounds):
                    def visit_round(path: str, parent_index: int) -> int:
                        idx = (
                            self._mode_index(nodes[path]["mode"]) + parent_index + offset
                        ) % len(MODE_VALUES)
                        nodes[path]["mode"] = MODE_VALUES[idx]
                        for child in sorted(children.get(path, [])):
                            if child != path:
                                visit_round(child, idx)
                        return idx

                    visit_round(a["path"], seed)
                    seed = self._mode_index(nodes[feedback_path]["mode"])
            return {"nodes": nodes}
        if op == "acl_scan":
            # Independent array implementation: freeze the lexicographic path
            # vector for each round, compute a new mode vector, then assign it.
            count = max(1, int(a["count"]))
            paths = sorted(path for path in nodes if path != "/")[:count]
            if len(paths) != count:
                raise ValueError(f"acl-scan requested {count} nodes, only {len(paths)} exist")
            carry = int(a["seed"]) % len(MODE_VALUES)
            offset = int(a["offset"]) % len(MODE_VALUES)
            values = [self._mode_index(nodes[path]["mode"]) for path in paths]
            for _ in range(max(1, int(a.get("rounds", 1)))):
                next_values = []
                for old in values:
                    carry = (old + carry + offset) % len(MODE_VALUES)
                    next_values.append(carry)
                values = next_values
            for path, value in zip(paths, values):
                nodes[path]["mode"] = MODE_VALUES[value]
            return {"nodes": nodes}
        if op == "acl_walk":
            # Independent vector implementation.  It intentionally operates
            # only on palette indices and writes the vector back once all
            # pointer-chasing hops have completed.
            count = max(1, int(a["count"]))
            paths = sorted(path for path in nodes if path != "/")[:count]
            if len(paths) != count:
                raise ValueError(f"acl-walk requested {count} nodes, only {len(paths)} exist")
            modes = [self._mode_index(nodes[path]["mode"]) for path in paths]
            position = int(a["cursor"]) % count
            accumulator = int(a["seed"]) % len(MODE_VALUES)
            delta = int(a["offset"]) % len(MODE_VALUES)
            remaining = max(1, int(a["hops"]))
            while remaining:
                previous = modes[position]
                updated = (
                    previous + accumulator + delta + position % len(MODE_VALUES)
                ) % len(MODE_VALUES)
                modes[position] = updated
                accumulator = (
                    accumulator + updated + position // len(MODE_VALUES)
                ) % len(MODE_VALUES)
                position = (
                    position + 1 + previous + len(MODE_VALUES) * updated + accumulator
                ) % count
                remaining -= 1
            for path, mode in zip(paths, modes):
                nodes[path]["mode"] = MODE_VALUES[mode]
            return {"nodes": nodes}
        if op in ("cp", "mv"):
            src, dst = a["src"], a["dst"]
            if src not in nodes or _parent(dst) not in nodes:
                return {"nodes": nodes}
            if op == "mv" and src in TOPS:
                return {"nodes": nodes}
            tg = subtree(src)
            new = {}
            for p in tg:
                nd = dict(nodes[p])
                if op == "cp" and not self.cp_preserves_mode:
                    nd["mode"] = 493 if nd["t"] == "d" else 420
                new[dst + p[len(src) :]] = nd
            if op == "mv":
                for p in tg:
                    nodes.pop(p, None)
            nodes.update(new)
            return {"nodes": nodes}
        return self.step(s, a)  # mkdir / write 与主实现同构，直接复用

    # ---- 文本 ----
    def rules_prompt(self):
        ch = (
            "chmod applies recursively to everything under the directory"
            if self.chmod_recursive else "chmod applies only to the target itself (not recursive)"
        )
        cp = (
            "cp preserves the original permissions"
            if self.cp_preserves_mode
            else "after cp, permissions are reset to defaults (755 for directories, 644 for files)"
        )
        cf = "\nNote: these semantics differ from a common shell." if self.rule.counterfactual else ""
        acl = ""
        if self.acl_cascade:
            acl = (
                "\n- `acl-cascade R S O P`: permissions use the ordered palette "
                "[600,644,700,755,777]. Visit P and all descendants parent-before-child. "
                "For the first of R rounds, P uses parent index S; every other node uses its parent's newly computed "
                "palette index. Set new_index=(old_index+parent_index+O) mod 5, then set that "
                "node's permission to the palette value at new_index. At the end of a round, the "
                "deepest descendant supplies P's parent index for the next round; if several "
                "nodes have the same maximum depth, use the lexicographically greatest path. "
                "S and O are integers 0..4; siblings are independent inside one round, but every "
                "child and every later round uses updated state."
            )
        scan = ""
        if self.acl_scan:
            scan = (
                "\n- `acl-scan R S O N`: take the first N non-root paths in lexicographic order. "
                "Permissions use the ordered palette [600,644,700,755,777]. Starting with carry S, "
                "visit those N paths in order and set new_index=(old_index+carry+O) mod 5, then "
                "replace carry by new_index. Repeat the same scan for R rounds without resetting "
                "carry. S and O are integers 0..4. Paths outside the first N are unchanged."
            )
        walk = ""
        if self.acl_walk:
            walk = (
                "\n- `acl-walk H P S O N`: freeze the first N non-root paths in lexicographic "
                "order as a zero-based array. Permissions use palette [600,644,700,755,777]. "
                "Set cursor=P mod N and carry=S mod 5. Repeat H hops sequentially. At each hop, "
                "let old be the current path's palette index; set "
                "new=(old+carry+O+(cursor mod 5)) mod 5 and write that palette value. Then set "
                "carry=(carry+new+floor(cursor/5)) mod 5, and finally set "
                "cursor=(cursor+1+old+5*new+carry) mod N. Each hop uses the carry and cursor "
                "produced by the previous hop. P is 0..N-1; S and O are 0..4."
            )
        return (
            "This is a miniature filesystem. Every node is a directory (d) or a file (f) and has "
            "octal permissions; files also have a size.\n"
            "Command semantics:\n"
            "- `mkdir -p P`: create directories recursively (skipping any that exist); new "
            "directories get permissions 755;\n"
            "- `write P N`: create or overwrite file P with size N and permissions 644 under an "
            "existing parent directory; if the parent does not exist the whole command has no effect;\n"
            "- `rm -r P`: delete P and all of its descendants (the top-level directories /a /b /c /d "
            "cannot be deleted);\n"
            "- `cp -r A B`: copy A and all of its descendants to B (B's parent must exist);\n"
            "- `mv A B`: move A and all of its descendants to B (top-level directories cannot be moved);\n"
            f"- `chmod M P`: {ch};\n"
            f"- {cp}.{cf}"
        ) + acl + scan + walk

    def render(self, s, notation="default"):
        lines = []
        for p in sorted(s["nodes"]):
            n = s["nodes"][p]
            if n["t"] == "d":
                lines.append(f"d {oct(n['mode'])[2:]} {p}")
            else:
                lines.append(f"f {oct(n['mode'])[2:]} {n['size']:>4} {p}")
        return "\n".join(lines)

    def render_action(self, a):
        op = a["op"]
        if op == "mkdir":
            return f"mkdir -p {a['path']}"
        if op == "write":
            return f"write {a['path']} {a['size']}"
        if op == "rm":
            return f"rm -r {a['path']}"
        if op == "chmod":
            return f"chmod {oct(a['mode'])[2:]} {a['path']}"
        if op == "acl":
            return f"acl-cascade {a.get('rounds', 1)} {a['seed']} {a['offset']} {a['path']}"
        if op == "acl_scan":
            return f"acl-scan {a.get('rounds', 1)} {a['seed']} {a['offset']} {a['count']}"
        if op == "acl_walk":
            return (
                f"acl-walk {a['hops']} {a['cursor']} {a['seed']} "
                f"{a['offset']} {a['count']}"
            )
        return f"{'cp -r' if op=='cp' else 'mv'} {a['src']} {a['dst']}"

    def parse_state(self, text, notation="default"):
        import re

        nodes = {}
        for ln in text.strip().splitlines():
            t = ln.strip()
            m = re.match(r"^d\s+([0-7]{3,4})\s+(\S+)$", t)
            if m:
                nodes[m.group(2)] = {"t": "d", "mode": int(m.group(1), 8)}
                continue
            m = re.match(r"^f\s+([0-7]{3,4})\s+(-?\d+)\s+(\S+)$", t)
            if m:
                nodes[m.group(3)] = {"t": "f", "mode": int(m.group(1), 8), "size": int(m.group(2))}
        if "/" not in nodes:
            return None
        return {"nodes": nodes}

    # ---- 三档通道 ----
    def signature(self, s):
        # 按**路径首段**动态分组，而不是固定的 TOPS：mkdir 可以创建新的顶层目录，
        # 固定列表会让这些节点完全不被签名覆盖（实测因此漏检 11%）。
        # 权限用按调色板计数（distinct/min/max 判别力不足），且用模型看到的八进制表示。
        tops = sorted({("/" + p.strip("/").split("/")[0]) for p in s["nodes"] if p != "/"})
        out = [len(tops)]
        for t in tops:
            sub = [p for p in s["nodes"] if p == t or p.startswith(t + "/")]
            nf = sum(1 for p in sub if s["nodes"][p]["t"] == "f")
            nd = sum(1 for p in sub if s["nodes"][p]["t"] == "d")
            sz = sum(s["nodes"][p].get("size", 0) for p in sub)
            oct_modes = [int(oct(s["nodes"][p]["mode"])[2:]) for p in sub]
            counts = [sum(1 for m in oct_modes if m == pm) for pm in MODE_PALETTE]
            out += [nf, nd, sz] + counts + [len(oct_modes) - sum(counts)]
        out.append(int(oct(s["nodes"]["/"]["mode"])[2:]))
        return out

    def signature_prompt(self):
        pal = ", ".join(str(m) for m in MODE_PALETTE)
        return (
            "first the number of top-level directories; then, for each top-level directory in "
            "lexicographic order: the number of files, the number of directories, the total file "
            f"size, how many nodes have each of the permission values {pal} (in that order), and "
            "how many nodes have any other permission value — all counted over that directory "
            "itself and all of its descendants; and finally the permission value of the root "
            "directory /. Permissions are written as octal digits (e.g. 755). Integers separated "
            "by spaces."
        )

    def probe(self, s, rng):
        kind = rng.choice(["exists", "mode", "count"])
        paths = sorted(s["nodes"])
        p = rng.choice(paths)
        if kind == "exists":
            cand = rng.choice(paths + [_join(x, "zz") for x in TOPS])
            return (
                f"Does the path {cand} currently exist? Answer 1 or 0.",
                "1" if cand in s["nodes"] else "0",
            )
        if kind == "mode":
            return (
                f"What are the permissions of {p} (octal, e.g. 755)? Answer with a single number.",
                oct(s["nodes"][p]["mode"])[2:],
            )
        t = rng.choice(TOPS)
        n = sum(1 for q in s["nodes"] if q.startswith(t + "/") and s["nodes"][q]["t"] == "f")
        return (
            f"How many files are under {t} in total (including all descendants)? "
            "Answer with a single integer.",
            str(n),
        )

    def affordances(self, s):
        dirs = [p for p in s["nodes"] if s["nodes"][p]["t"] == "d"]
        out = [{"op": "mkdir", "path": _join(d, "n1")} for d in dirs[:4]]
        out += [{"op": "write", "path": _join(d, "g1"), "size": 7} for d in dirs[:4]]
        return out

    def invariants(self, s):
        for p in s["nodes"]:
            if p != "/":
                assert _parent(p) in s["nodes"], f"{p} 的父目录缺失"
            assert 0 <= s["nodes"][p]["mode"] <= 511

    def changed_fields(self, a, b):
        ka, kb = set(a["nodes"]), set(b["nodes"])
        n = len(ka ^ kb)
        n += sum(1 for p in ka & kb if a["nodes"][p] != b["nodes"][p])
        return n

    def n_fields(self, s):
        return len(s["nodes"])


class Generator:
    domain = "filesys"
    version = "2.0.0"
    default_rule = RuleSpec("posixish", {"chmod_recursive": True, "cp_preserves_mode": True})
    counterfactual_rule = RuleSpec(
        "nonrecursive_chmod",
        {"chmod_recursive": False, "cp_preserves_mode": False},
        counterfactual=True,
    )

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        # state_width 折算成每个顶层目录的初始文件数（4 个顶层目录 + 根）
        chain = max(0, int(knobs.extra.get("init_chain_depth", 0)))
        init_files = max(1, (int(knobs.state_width) - 5 - chain) // len(TOPS))
        return FsSystem(
            rule,
            seed,
            init_files,
            init_chain_depth=chain,
            acl_cascade=bool(knobs.extra.get("acl_cascade", False)),
            acl_scan=bool(knobs.extra.get("acl_scan", False)),
            acl_walk=bool(knobs.extra.get("acl_walk", False)),
        )

    def actions(self, system: FsSystem, seed, knobs: Knobs):
        rng = rng_for(seed, "fs_acts")
        st = system.initial()
        acts = []
        rec_p = float(knobs.extra.get("prefer_recursive", 0.0))
        acl_p = float(knobs.extra.get("acl_rate", 0.0))
        acl_rounds = max(1, int(knobs.extra.get("acl_rounds", 1)))
        scan_p = float(knobs.extra.get("acl_scan_rate", 0.0))
        scan_rounds = max(1, int(knobs.extra.get("acl_scan_rounds", 1)))
        scan_count = max(1, int(knobs.extra.get("acl_scan_count", 1)))
        walk_p = float(knobs.extra.get("acl_walk_rate", 0.0))
        walk_hops = max(1, int(knobs.extra.get("acl_walk_hops", 1)))
        walk_count = max(1, int(knobs.extra.get("acl_walk_count", 1)))
        max_nodes = int(knobs.extra.get("max_nodes", 120))  # 防止递归复制把树炸成指数
        for i in range(knobs.steps_max):
            for _try in range(40):
                if walk_p and rng.random() < walk_p:
                    a = {
                        "op": "acl_walk",
                        "hops": walk_hops,
                        "cursor": rng.randrange(walk_count),
                        "seed": rng.randrange(len(MODE_PALETTE)),
                        "offset": rng.randrange(1, len(MODE_PALETTE)),
                        "count": walk_count,
                    }
                    nxt = system.step(st, a)
                    if system.changed_fields(st, nxt) > 0:
                        break
                    continue
                if scan_p and rng.random() < scan_p:
                    a = {
                        "op": "acl_scan",
                        "rounds": scan_rounds,
                        "seed": rng.randrange(len(MODE_PALETTE)),
                        "offset": rng.randrange(1, len(MODE_PALETTE)),
                        "count": scan_count,
                    }
                    nxt = system.step(st, a)
                    if system.changed_fields(st, nxt) > 0:
                        break
                    # A scan-only cell must not silently fall through to a
                    # regular filesystem action when one sampled scan is a
                    # no-op.  Resample its carry instead, preserving the
                    # declared per-step critical path.
                    continue
                if acl_p and rng.random() < acl_p:
                    roots = [p for p in TOPS if p in st["nodes"]]
                    path = max(
                        roots,
                        key=lambda q: max(
                            (x.count("/") - q.count("/") for x in st["nodes"] if x == q or x.startswith(q + "/")),
                            default=0,
                        ),
                    )
                    a = {
                        "op": "acl",
                        "path": path,
                        "rounds": acl_rounds,
                        "seed": rng.randrange(len(MODE_PALETTE)),
                        "offset": rng.randrange(1, len(MODE_PALETTE)),
                    }
                    nxt = system.step(st, a)
                    if system.changed_fields(st, nxt) > 0:
                        break
                if rec_p and rng.random() < rec_p:
                    # 递归影响面 = 难度旋钮：挑子孙最多的目录做 cp -r / mv / chmod -R
                    dirs = [q for q in st["nodes"] if st["nodes"][q]["t"] == "d" and q != "/"]
                    if dirs:
                        def ndesc(q):
                            return sum(1 for x in st["nodes"] if x.startswith(q + "/"))
                        big = max(dirs, key=ndesc)
                        op = rng.choice(["cp", "chmod"] if big in TOPS else ["cp", "mv", "chmod"])
                        if op == "chmod":
                            a = {"op": "chmod", "path": big, "mode": rng.choice([384, 420, 448, 493, 511])}
                        else:
                            dst = rng.choice([q for q in dirs if not q.startswith(big)] or dirs)
                            a = {"op": op, "src": big, "dst": _join(dst, f"r{i}")}
                        nxt = system.step(st, a)
                        if system.changed_fields(st, nxt) > 0 and len(nxt["nodes"]) <= max_nodes:
                            break
                dirs = [p for p in st["nodes"] if st["nodes"][p]["t"] == "d" and p != "/"]
                files = [p for p in st["nodes"] if st["nodes"][p]["t"] == "f"]
                kind = rng.random()
                if kind < 0.25 or not files:
                    d = rng.choice(dirs)
                    a = {"op": "mkdir", "path": _join(d, f"d{i}")}
                elif kind < 0.5:
                    d = rng.choice(dirs)
                    a = {"op": "write", "path": _join(d, f"f{i}"), "size": rng.randrange(1, 90)}
                elif kind < 0.65:
                    src = rng.choice(dirs + files)
                    dst = rng.choice(dirs)
                    if src in TOPS or dst.startswith(src):
                        continue
                    a = {"op": "cp", "src": src, "dst": _join(dst, f"c{i}")}
                elif kind < 0.8:
                    src = rng.choice(files + [d for d in dirs if d not in TOPS and d != "/"] or files)
                    dst = rng.choice(dirs)
                    if src in TOPS or dst.startswith(src):
                        continue
                    a = {"op": "mv", "src": src, "dst": _join(dst, f"m{i}")}
                elif kind < 0.9:
                    p = rng.choice([x for x in dirs + files if x != "/"])
                    a = {"op": "chmod", "path": p, "mode": rng.choice([384, 420, 448, 493, 511])}
                else:
                    p = rng.choice([x for x in dirs + files if x not in TOPS and x != "/"] or files)
                    a = {"op": "rm", "path": p}
                if system.changed_fields(st, system.step(st, a)) > 0:
                    break
            acts.append(a)
            st = system.step(st, a)
        return acts


GEN = Generator()
