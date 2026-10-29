"""S₅ 三外衣 + 可解对照：理论锚 + 反 Goodhart 的跨表面域一致性检验。

同一个 NC¹-complete 内核（S₅ word problem）换三种表面叙事；可解对照用 Z₅（阿贝尔）。
若模型在三件外衣上的地平线差异显著，说明测到的是表面形式而非执行能力。
"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

ITEMS = ["A", "B", "C", "D", "E"]


class S5System:
    domain = "s5perm"
    autonomous = False

    def __init__(self, rule: RuleSpec, blocks: int = 1, action_mode: str = "explicit"):
        self.rule = rule
        self.costume = rule.params.get("costume", "pieces")
        self.group = rule.params.get("group", "S5")
        self.blocks = max(1, int(blocks))
        self.action_mode = str(action_mode)

    def initial(self):
        return {"perm": [[0, 1, 2, 3, 4] for _ in range(self.blocks)]}

    # ---- 物理：perm[i] = 位置 i 上的物件编号 ----
    @staticmethod
    def _apply(block: list[int], op: dict) -> list[int]:
        p = list(block)
        if op["k"] == "swap":
            i, j = op["i"], op["j"]
            p[i], p[j] = p[j], p[i]
        else:  # 循环右移 n 位
            n = op["n"] % 5
            p = p[-n:] + p[:-n] if n else p
        return p

    def step(self, s, a):
        p = [list(b) for b in s["perm"]]
        if a.get("op") == "cascade":
            selectors = [int(x) % 5 for x in a["selectors"]]
            for _ in range(max(1, int(a["rounds"]))):
                # Group B from the previous round controls group 1.  Every
                # later group reads the group immediately before it *after*
                # that group has been updated, making the whole ring sweep a
                # true loop-carried dependency rather than parallel fan-out.
                controller = list(p[-1])
                for b in range(self.blocks):
                    i, j, shift_item = (controller[x] for x in selectors)
                    p[b][i], p[b][j] = p[b][j], p[b][i]
                    shift = (shift_item % 4) + 1
                    p[b] = p[b][-shift:] + p[b][:-shift]
                    controller = list(p[b])
            return {"perm": p}
        for op in a["ops"]:
            b = op["blk"] % self.blocks
            p[b] = self._apply(p[b], op)
        return {"perm": p}

    def step_alt(self, s, a):
        """第二实现：用置换矩阵作用（与原地交换是不同路径）。"""
        p = [list(b) for b in s["perm"]]
        n = 5
        if a.get("op") == "cascade":
            selectors = [int(x) % n for x in a["selectors"]]
            for _ in range(max(1, int(a["rounds"]))):
                controller = tuple(p[-1])
                for b in range(self.blocks):
                    i, j, shift_item = (controller[x] for x in selectors)
                    # Build the inverse source-index map for swap followed by
                    # rotation.  This is deliberately separate from the
                    # slice/in-place implementation in step().
                    source = list(range(n))
                    source[i], source[j] = source[j], source[i]
                    shift = (shift_item % 4) + 1
                    p[b] = [p[b][source[(y - shift) % n]] for y in range(n)]
                    controller = tuple(p[b])
            return {"perm": p}
        for op in a["ops"]:
            b = op["blk"] % self.blocks
            m = [[0] * n for _ in range(n)]
            if op["k"] == "swap":
                i, j = op["i"], op["j"]
                for x in range(n):
                    y = j if x == i else (i if x == j else x)
                    m[y][x] = 1
            else:
                sh = op["n"] % 5
                for x in range(n):
                    m[(x + sh) % n][x] = 1
            out = [0] * n
            for y in range(n):
                for x in range(n):
                    if m[y][x]:
                        out[y] = p[b][x]
            p[b] = out
        return {"perm": p}

    # ---- 文本 ----
    def rules_prompt(self):
        g = "arbitrary swaps and whole-group rotations" if self.group == "S5" else "whole-group rotations only"
        if self.blocks > 1 and self.action_mode == "cascade":
            multi = f"There are {self.blocks} groups of 5 positions each.\n"
        elif self.blocks > 1:
            multi = (
                f"There are {self.blocks} groups of 5 positions each. Groups do not affect one another, "
                "and a single instruction may act on several groups at once.\n"
            )
        else:
            multi = ""
        if self.costume == "pieces":
            body = (
                "There are 5 positions (1..5), each holding one piece (A..E). Instructions move the "
                f"pieces. Allowed instructions: {g}. Always report which piece is at each position."
            )
        elif self.costume == "code":
            body = (
                "There are 5 variables x1..x5, initially x1=A, x2=B, ..., x5=E. Each statement is "
                "either a swap assignment or a whole-group rotation. Always report the current value "
                "of each variable."
            )
        else:
            body = (
                "There are 5 boxes (1..5), each containing one object (A..E). Instructions move the "
                "objects. Always report which object is in each box."
            )
        cascade = ""
        if self.action_mode == "cascade":
            cascade = (
                "\nA cascade instruction gives a round count R and three selector positions p,q,r. "
                "For each of R rounds, visit groups 1 through the last group in order. Group 1 is "
                "controlled by the last group as it stood at the start of that round; every later "
                "group is controlled by the already-updated preceding group. Read the items at "
                "controller positions p,q,r, interpreting A=1, B=2, ..., E=5. In the target group, "
                "first swap the two positions numbered by the items read at p and q. Then rotate "
                "the target forward by 1+((the item read at r minus 1) mod 4). The updated target "
                "becomes the controller for the next group."
            )
        return multi + body + (
            "\n(rotating by n means the contents of position i move to position i+n, wrapping around)"
        ) + cascade

    def render(self, s, notation="default"):
        lines = []
        for b, blk in enumerate(s["perm"]):
            if self.costume == "code":
                body = " ".join(f"x{b+1}_{i+1}={ITEMS[v]}" for i, v in enumerate(blk))
            else:
                label = "positions" if self.costume == "pieces" else "boxes"
                body = f"group {b+1}, {label} 1..5: " + " ".join(ITEMS[i] for i in blk)
            lines.append(body)
        return "\n".join(lines)

    def render_action(self, a):
        if a.get("op") == "cascade":
            p, q, r = (int(x) + 1 for x in a["selectors"])
            return (
                f"cascade for {int(a['rounds'])} rounds using controller positions "
                f"p={p}, q={q}, r={r}."
            )
        parts = []
        for op in a["ops"]:
            b = op["blk"] % self.blocks + 1
            pre = f"group {b}: " if self.blocks > 1 else ""
            if op["k"] == "swap":
                i, j = op["i"] + 1, op["j"] + 1
                if self.costume == "code":
                    parts.append(f"{pre}x{b}_{i}, x{b}_{j} = x{b}_{j}, x{b}_{i}")
                elif self.costume == "pieces":
                    parts.append(f"{pre}swap the pieces at positions {i} and {j}")
                else:
                    parts.append(f"{pre}exchange the contents of boxes {i} and {j}")
            else:
                parts.append(f"{pre}rotate everything forward by {op['n']} (wrapping around)")
        return "; ".join(parts) + "."

    def parse_state(self, text, notation="default"):
        import re

        idx = {c: i for i, c in enumerate(ITEMS)}
        blocks = []
        for ln in text.strip().splitlines():
            t = ln.strip()
            if not t:
                continue
            if self.costume == "code":
                vals = [idx[v] for _n, v in re.findall(r"x\d+_(\d+)\s*=\s*([A-E])", t)]
                if not vals:
                    vals = [idx[v] for v in re.findall(r"=\s*([A-E])", t)]
            else:
                tail = t.split(":", 1)[-1]
                vals = [idx[v] for v in re.findall(r"\b([A-E])\b", tail)]
            if len(vals) == 5:
                blocks.append(vals)
        if len(blocks) != self.blocks:
            return None
        return {"perm": blocks}

    # ---- 三档通道 ----
    def signature(self, s):
        return [v for blk in s["perm"] for v in blk]

    def signature_prompt(self):
        return (
            f"{5*self.blocks} integers (0=A, 1=B, 2=C, 3=D, 4=E): group by group, the item index at "
            f"each of the 5 positions ({self.blocks} groups in total)"
        )

    def probe(self, s, rng):
        b, i = rng.randrange(self.blocks), rng.randrange(5)
        label = {"pieces": "position", "code": "variable x", "boxes": "box"}[self.costume]
        return (
            f"In group {b+1}, which item (A-E) is at {label} {i+1}? Answer with a single letter.",
            ITEMS[s["perm"][b][i]],
        )

    def ops_pool(self, blk: int) -> list[dict]:
        if self.group == "S5":
            return [{"k": "swap", "blk": blk, "i": i, "j": j} for i in range(5) for j in range(i + 1, 5)] + [
                {"k": "rot", "blk": blk, "n": n} for n in range(1, 5)
            ]
        return [{"k": "rot", "blk": blk, "n": n} for n in range(1, 5)]

    def affordances(self, s):
        return [{"ops": [op]} for b in range(self.blocks) for op in self.ops_pool(b)]

    def invariants(self, s):
        for blk in s["perm"]:
            assert sorted(blk) == [0, 1, 2, 3, 4], "每组必须是 5 元置换"

    def changed_fields(self, a, b):
        return sum(
            1 for x, y in zip(a["perm"], b["perm"]) for i in range(5) if x[i] != y[i]
        )

    def n_fields(self, s):
        return 5 * self.blocks


class Generator:
    domain = "s5perm"
    version = "3.0.0"
    default_rule = RuleSpec("s5_pieces", {"costume": "pieces", "group": "S5"})
    variants = {
        "s5_pieces": RuleSpec("s5_pieces", {"costume": "pieces", "group": "S5"}),
        "s5_code": RuleSpec("s5_code", {"costume": "code", "group": "S5"}),
        "s5_boxes": RuleSpec("s5_boxes", {"costume": "boxes", "group": "S5"}),
        "z5_pieces": RuleSpec(
            "z5_pieces", {"costume": "pieces", "group": "Z5"}, kernel_class="solvable"
        ),
    }

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        return S5System(
            rule,
            blocks=int(knobs.extra.get("blocks", 1)),
            action_mode=str(knobs.extra.get("action_mode", "explicit")),
        )

    def actions(self, system: S5System, seed, knobs: Knobs):
        rng = rng_for(seed, "s5_acts")
        if system.action_mode == "cascade":
            rounds = max(1, int(knobs.extra.get("cascade_rounds", 1)))
            acts = []
            st = system.initial()
            for _ in range(knobs.steps_max):
                for _try in range(40):
                    selectors = rng.sample(range(5), 3)
                    a = {"op": "cascade", "rounds": rounds, "selectors": selectors}
                    if system.changed_fields(st, system.step(st, a)) > 0:
                        break
                acts.append(a)
                st = system.step(st, a)
            return acts
        ops_per_step = max(1, int(knobs.extra.get("ops_per_step", 1)))
        active_per_step = knobs.extra.get("active_blocks_per_step")
        acts = []
        st = system.initial()
        for _ in range(knobs.steps_max):
            for _try in range(20):
                if active_per_step is not None:
                    # Concentrate many operations on a small active subset so
                    # the knob increases serial composition, not only width.
                    active = rng.sample(
                        range(system.blocks),
                        min(max(1, int(active_per_step)), system.blocks),
                    )
                    blks = [rng.choice(active) for _ in range(ops_per_step)]
                else:
                    blks = (
                        rng.sample(range(system.blocks), min(ops_per_step, system.blocks))
                        if ops_per_step <= system.blocks
                        else [rng.randrange(system.blocks) for _ in range(ops_per_step)]
                    )
                a = {"ops": [rng.choice(system.ops_pool(b)) for b in blks]}
                if system.changed_fields(st, system.step(st, a)) > 0:
                    break
            acts.append(a)
            st = system.step(st, a)
        return acts


GEN = Generator()
