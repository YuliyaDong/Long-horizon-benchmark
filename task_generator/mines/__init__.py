"""扫雷：flood-fill 连锁展开。点击点的选择就是 change_rate 旋钮。

给出完整雷区（否则退化为约束推理）；状态只有"已揭开"矩阵，雷区在提示里给定。
"""

from __future__ import annotations

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for


class MineSystem:
    domain = "mines"
    autonomous = False

    def __init__(self, h, w, mines: list[list[int]], rule: RuleSpec):
        self.h, self.w, self.mines, self.rule = h, w, mines, rule
        self.diag = bool(rule.params.get("diagonal_neighbors", True))

    def initial(self):
        return {"rev": [[0] * self.w for _ in range(self.h)]}

    def _nbs(self, r, c):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                if not self.diag and dr != 0 and dc != 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.h and 0 <= cc < self.w:
                    yield rr, cc

    def count(self, r, c):
        return sum(self.mines[rr][cc] for rr, cc in self._nbs(r, c))

    def step(self, s, a):
        if "clicks" in a:
            cur = s
            for click in a["clicks"]:
                cur = self.step(cur, {"r": click[0], "c": click[1]})
            return cur
        rev = [row[:] for row in s["rev"]]
        r0, c0 = a["r"], a["c"]
        if rev[r0][c0] or self.mines[r0][c0]:
            return self.env_event({"rev": rev}, a)
        stack = [(r0, c0)]  # 迭代 DFS
        while stack:
            r, c = stack.pop()
            if rev[r][c]:
                continue
            rev[r][c] = 1
            if self.count(r, c) == 0:
                for rr, cc in self._nbs(r, c):
                    if not rev[rr][cc] and not self.mines[rr][cc]:
                        stack.append((rr, cc))
        return self.env_event({"rev": rev}, a)

    def env_event(self, s, a):
        """环境事件（机制 `event`）：**状态改变不来自模型的动作**。

        本域的自然语义是「环境多走一手」：先完成模型这一步自身的转移，再由环境按预告的
        坐标走一手。内部调用 `step` 时传的动作**不带 `env`**，所以递归深度恒为 1。
        动作文本在该步明确预告（announced 变体），模型有信息可用、不是猜。
        """
        ev = (a or {}).get("env") if isinstance(a, dict) else None
        if not ev:
            return s
        return self.step(s, {"r": int(ev["r"]), "c": int(ev["c"])})

    def step_alt(self, s, a):
        """第二实现：BFS 队列 + 先收集再统一写入。"""
        if "clicks" in a:
            cur = s
            for click in a["clicks"]:
                cur = self.step_alt(cur, {"r": click[0], "c": click[1]})
            return self.env_event(cur, a)
        from collections import deque

        rev = [row[:] for row in s["rev"]]
        r0, c0 = a["r"], a["c"]
        if rev[r0][c0] or self.mines[r0][c0]:
            return self.env_event({"rev": rev}, a)
        q, seen = deque([(r0, c0)]), {(r0, c0)}
        while q:
            r, c = q.popleft()
            if self.count(r, c) == 0:
                for rr, cc in self._nbs(r, c):
                    if (rr, cc) not in seen and not rev[rr][cc] and not self.mines[rr][cc]:
                        seen.add((rr, cc))
                        q.append((rr, cc))
        for r, c in seen:
            rev[r][c] = 1
        return self.env_event({"rev": rev}, a)

    # ---- 文本 ----
    def rules_prompt(self):
        nb = "the 8 surrounding cells" if self.diag else "the 4 orthogonally adjacent cells (no diagonals)"
        cf = (
            "\nNote: the neighbourhood definition differs from standard Minesweeper."
            if self.rule.counterfactual else ""
        )
        grid = "\n".join("".join("*" if v else "." for v in row) for row in self.mines)
        return (
            f"This is a {self.h}x{self.w} Minesweeper board. The complete mine layout is given "
            f"(* is a mine):\n{grid}\n"
            f"Rules: clicking an unrevealed non-mine cell reveals it. If the mine count among "
            f"{nb} of that cell is 0, all of its adjacent non-mine cells are revealed as well, "
            f"recursively (a cascade). Clicking an already-revealed cell has no effect.{cf}"
        )

    def render(self, s, notation="default"):
        out = []
        for r in range(self.h):
            row = []
            for c in range(self.w):
                row.append(str(self.count(r, c)) if s["rev"][r][c] else "?")
            out.append("".join(row))
        return "\n".join(out)

    def render_action(self, a):
        """动作文本。带 `env` 时**必须预告环境这一手**——announced 变体的定义就是模型
        有信息可用；不预告就变成了猜，测的不再是执行而是运气。"""
        text = self._render_action_base(a)
        ev = (a or {}).get("env") if isinstance(a, dict) else None
        if not ev:
            return text
        return text + " " + "Then the environment itself clicks row {r}, column {c} (apply your click first, the environment click second).".format(r=int(ev["r"]) + 1, c=int(ev["c"]) + 1)

    def _render_action_base(self, a):
        if "clicks" in a:
            return "Click these cells in order: " + "; ".join(
                f"row {r+1}, column {c+1}" for r, c in a["clicks"]
            ) + "."
        return f"Click row {a['r']+1}, column {a['c']+1}."

    def gradable(self, s):
        # 渲染里显示的数字是派生量。若不纳入判分，模型把数字算错却判对——
        # 与 fs 的权限漏洞同一性质，必须纳入。
        num = [
            [self.count(r, c) if s["rev"][r][c] else None for c in range(self.w)]
            for r in range(self.h)
        ]
        return {"rev": [row[:] for row in s["rev"]], "num": num}

    def parse_state(self, text, notation="default"):
        rows, nums = [], []
        for ln in text.strip().splitlines():
            ln = ln.strip()
            if not ln or not set(ln) <= set("?0123456789"):
                continue
            rows.append([0 if ch == "?" else 1 for ch in ln])
            nums.append([None if ch == "?" else int(ch) for ch in ln])
        if len(rows) != self.h or any(len(r) != self.w for r in rows):
            return None
        return {"rev": rows, "num": nums}

    # ---- 三档通道 ----
    def signature(self, s):
        rows = [sum(row) for row in s["rev"]]
        cols = [sum(s["rev"][r][c] for r in range(self.h)) for c in range(self.w)]
        return rows + cols

    def signature_prompt(self):
        return (
            f"the number of revealed cells in each row (rows 1..{self.h}), then in each column "
            f"(columns 1..{self.w}): {self.h + self.w} integers separated by spaces"
        )

    def probe(self, s, rng):
        r, c = rng.randrange(self.h), rng.randrange(self.w)
        if rng.random() < 0.5:
            return (
                f"Has the cell at row {r+1}, column {c+1} been revealed? Answer 1 (revealed) or 0.",
                str(s["rev"][r][c]),
            )
        return f"How many cells are revealed in row {r+1}? Answer with a single integer.", str(sum(s["rev"][r]))

    def affordances(self, s):
        return [
            {"r": r, "c": c}
            for r in range(self.h)
            for c in range(self.w)
            if not s["rev"][r][c] and not self.mines[r][c]
        ]

    def invariants(self, s):
        for r in range(self.h):
            for c in range(self.w):
                assert not (s["rev"][r][c] and self.mines[r][c]), "雷不可能被揭开"

    def changed_fields(self, a, b):
        return sum(
            1 for r in range(self.h) for c in range(self.w) if a["rev"][r][c] != b["rev"][r][c]
        )

    def n_fields(self, s):
        return self.h * self.w


class Generator:
    domain = "mines"
    version = "2.0.0"
    default_rule = RuleSpec("classic", {"diagonal_neighbors": True})
    counterfactual_rule = RuleSpec(
        "orthogonal", {"diagonal_neighbors": False}, counterfactual=True
    )

    def build(self, seed, knobs: Knobs, rule: RuleSpec):
        h = int(knobs.extra.get("h", 9))
        w = int(knobs.extra.get("w", 9))
        density = float(knobs.extra.get("mine_density", 0.28))
        rng = rng_for(seed, "mine_init")
        mines = [[1 if rng.random() < density else 0 for _ in range(w)] for _ in range(h)]
        return MineSystem(h, w, mines, rule)

    def actions(self, system: MineSystem, seed, knobs: Knobs):
        rng = rng_for(seed, "mine_acts")
        st = system.initial()
        acts = []
        from ..core.mechanisms import resolve

        _dyn = resolve("mines", knobs.extra, seed)
        _ev_rate = float((_dyn.get("event") or {}).get("rate", 0.0)) if "event" in _dyn else 0.0
        _ev_rng = rng_for(seed, "mines_events")
        clicks_per_step = max(1, int(knobs.extra.get("clicks_per_step", 1)))
        for _ in range(knobs.steps_max):
            clicks = []
            cur = st
            for _click in range(clicks_per_step):
                cand = system.affordances(cur)
                if not cand:
                    raise ValueError("盘面已无可点格：轨迹过短")
                # 连锁规模带 = 难度旋钮：每次点击翻多少格。多点击格
                # 在一个 benchmark step 内顺序执行，前一点击影响后一点击。
                lo, hi = knobs.extra.get("fill_band", (2, 12))
                scored = sorted(
                    (system.changed_fields(cur, system.step(cur, x)), i, x)
                    for i, x in enumerate(cand)
                )
                band = [x for n, _, x in scored if lo <= n <= hi]
                if not band:  # 带内无候选时取最接近上界的
                    band = [x for _, _, x in scored[-max(1, len(scored) // 5):]]
                click = rng.choice(band)
                clicks.append([click["r"], click["c"]])
                cur = system.step(cur, click)
            a = (
                {"clicks": clicks}
                if clicks_per_step > 1
                else {"r": clicks[0][0], "c": clicks[0][1]}
            )
            # 机制 `event`：按预告的概率，让环境在本步之后自己走一手。
            # 环境这一手必须从**执行完模型动作之后**的合法着法里选，否则它可能是 no-op，
            # 那就成了「宣布了一件不会发生的事」，比不宣布更坏。
            if _ev_rate:
                _nxt = system.step(st, a)
                if _ev_rng.random() < _ev_rate:
                    # 只从**真的会改变状态**的着法里选。mines 的 affordances 含雷格，
                    # 点雷是 no-op；预告了却不改状态比不预告更坏——模型会照着预告改，反而错。
                    _cand = [
                        x for x in system.affordances(_nxt)
                        if system.changed_fields(_nxt, system.step(_nxt, x)) > 0
                    ]
                    if _cand:
                        _pick = _cand[_ev_rng.randrange(len(_cand))]
                        a = {**a, "env": {"r": int(_pick["r"]), "c": int(_pick["c"])}}
            acts.append(a)
            # 必须用**完整动作**推进，不能用 `cur`：`cur` 只含模型的点击，不含环境事件，
            # 一旦开了 event，生成器的运行态就会与真实 rollout 脱节，后续候选是按过期
            # 状态挑的，预告的格可能早已被揭开（那就成了 no-op 预告）。
            # 无事件时 `system.step(st, a)` 与 `cur` 相等，所以既有轨迹逐位不变。
            st = system.step(st, a)
        return acts


GEN = Generator()
