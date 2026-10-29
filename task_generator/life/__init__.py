"""生命游戏：判别力锚。全局同步转移 + 每步变更格多 ⇒ 抄写基线几乎零分。"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for


class GoLSystem:
    domain = "life"
    autonomous = True

    def __init__(self, h: int, w: int, cells: list[list[int]], rule: RuleSpec):
        self.h, self.w, self.rule = h, w, rule
        self._cells = cells
        self.birth = set(rule.params["birth"])
        self.survive = set(rule.params["survive"])
        self.torus = bool(rule.params.get("torus", True))

    # ---- 物理 ----
    def initial(self):
        return [row[:] for row in self._cells]

    def _nb(self, s, r, c):
        n = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if self.torus:
                    rr, cc = rr % self.h, cc % self.w
                elif not (0 <= rr < self.h and 0 <= cc < self.w):
                    continue
                n += s[rr][cc]
        return n

    def step(self, s, a=None):
        out = [[0] * self.w for _ in range(self.h)]
        for r in range(self.h):
            for c in range(self.w):
                n = self._nb(s, r, c)
                out[r][c] = 1 if (n in self.birth if s[r][c] == 0 else n in self.survive) else 0
        return self.env_event(out, a)

    def env_event(self, s, a):
        """环境事件（机制 `event`）：**状态改变不来自模型的动作**。

        这是「异步」最纯粹的形式——`defer` 是模型自己的动作延迟生效，`event` 是环境自己动，
        两者是异步的两个方向。顺序固定为「先完成本步自身转移，再由环境改一次」，
        动作文本会在该步明确预告（announced 变体），所以模型有信息可用、不是猜。
        """
        ev = (a or {}).get("env") if isinstance(a, dict) else None
        if not ev:
            return s
        out = [row[:] for row in s]
        r, c = int(ev["r"]), int(ev["c"])
        out[r][c] = 1 - out[r][c]
        return out

    def step_alt(self, s, a=None):
        """第二实现：numpy 位移求和（与逐格邻域循环是不同算法）。"""
        import numpy as np

        g = np.array(s, dtype=np.int8)
        n = np.zeros_like(g, dtype=np.int8)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                if self.torus:
                    n += np.roll(np.roll(g, dr, axis=0), dc, axis=1)
                else:
                    p = np.zeros_like(g)
                    r0, r1 = max(0, dr), min(self.h, self.h + dr)
                    c0, c1 = max(0, dc), min(self.w, self.w + dc)
                    p[r0 - dr : r1 - dr, c0 - dc : c1 - dc] = g[r0:r1, c0:c1]
                    n += p
        b = np.isin(n, list(self.birth)) & (g == 0)
        srv = np.isin(n, list(self.survive)) & (g == 1)
        return self.env_event((b | srv).astype(int).tolist(), a)

    # ---- 文本 ----
    def rules_prompt(self):
        b = ",".join(map(str, sorted(self.birth)))
        s = ",".join(map(str, sorted(self.survive)))
        top = "toroidal (left/right and top/bottom edges wrap around)" if self.torus else "bounded (outside counts as dead)"
        cf = (
            "\nNote: these are NOT the standard Game of Life rules. Follow the rules stated here exactly."
            if self.rule.counterfactual else ""
        )
        return (
            f"This is a {self.h}x{self.w} two-dimensional cellular automaton. "
            "In each generation ALL cells update **simultaneously**:\n"
            f"- a dead cell (.) becomes alive if and only if it has exactly {b} live neighbours;\n"
            f"- a live cell (#) survives if and only if it has exactly {s} live neighbours, otherwise it dies;\n"
            f"- neighbours are the 8 surrounding cells; the boundary is {top}.{cf}"
        )

    def render(self, s, notation="default"):
        return "\n".join("".join("#" if v else "." for v in row) for row in s)

    def render_action(self, a):
        ev = (a or {}).get("env") if isinstance(a, dict) else None
        if not ev:
            return "Advance one generation."
        return (
            f"Advance one generation, then the environment toggles cell "
            f"(row {ev['r']}, col {ev['c']}) — a live cell there becomes dead and a dead "
            f"cell becomes alive. Apply the generation update first, the toggle second."
        )

    def parse_state(self, text, notation="default"):
        rows = []
        for ln in text.strip().splitlines():
            ln = ln.strip()
            if not ln or not set(ln) <= {"#", ".", "0", "1"}:
                continue
            rows.append([1 if ch in "#1" else 0 for ch in ln])
        if len(rows) != self.h or any(len(r) != self.w for r in rows):
            return None
        return rows

    # ---- 三档通道 ----
    def signature(self, s):
        # 行 + 列：行内换位必然改变列计数（只用行计数时该错误 100% 漏检）
        rows = [sum(row) for row in s]
        cols = [sum(s[r][c] for r in range(self.h)) for c in range(self.w)]
        return rows + cols

    def signature_prompt(self):
        return (
            f"the number of live cells in each row (rows 1..{self.h}), then the number of live cells "
            f"in each column (columns 1..{self.w}): {self.h + self.w} integers separated by spaces"
        )

    def probe(self, s, rng):
        kind = rng.choice(["cell", "row", "total"])
        if kind == "cell":
            r, c = rng.randrange(self.h), rng.randrange(self.w)
            return (
                f"Is the cell at row {r+1}, column {c+1} alive (1) or dead (0)? Answer with 0 or 1 only.",
                str(s[r][c]),
            )
        if kind == "row":
            r = rng.randrange(self.h)
            return f"How many live cells are in row {r+1}? Answer with a single integer.", str(sum(s[r]))
        return "How many live cells are on the whole grid? Answer with a single integer.", str(sum(map(sum, s)))

    def affordances(self, s):
        return []

    def invariants(self, s):
        assert len(s) == self.h and all(len(r) == self.w for r in s), "网格形状错误"
        assert all(v in (0, 1) for r in s for v in r), "细胞取值必须为 0/1"

    def changed_fields(self, a, b):
        return sum(1 for r in range(self.h) for c in range(self.w) if a[r][c] != b[r][c])

    def n_fields(self, s):
        return self.h * self.w


class Generator:
    domain = "life"
    version = "2.0.0"
    default_rule = RuleSpec("life", {"birth": [3], "survive": [2, 3], "torus": True})
    counterfactual_rule = RuleSpec(
        "life_b36s23", {"birth": [3, 6], "survive": [2, 3], "torus": True}, counterfactual=True
    )

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        h = int(knobs.extra.get("h", 12))
        w = int(knobs.extra.get("w", 12))
        d = float(knobs.extra.get("density", 0.35))
        rng = rng_for(seed, "gol_init")
        cells = [[1 if rng.random() < d else 0 for _ in range(w)] for _ in range(h)]
        return GoLSystem(h, w, cells, rule)

    def actions(self, system, seed, knobs):
        from ..core.mechanisms import resolve

        dyn = resolve("life", knobs.extra, seed)
        if "event" not in dyn:
            return None          # 自治系统：无机制时仍然不需要动作流
        cfg = dyn["event"]
        rate = float(cfg.get("rate", 0.25))
        rng = rng_for(seed, "life_events")
        acts = []
        for _ in range(int(knobs.steps_max)):
            a = {"op": "tick"}
            if rng.random() < rate:
                a["env"] = {"r": rng.randrange(system.h), "c": rng.randrange(system.w)}
            acts.append(a)
        return acts


GEN = Generator()
