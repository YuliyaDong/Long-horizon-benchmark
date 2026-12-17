"""Mini Relational Database + Transactions domain (`sql`).

Tests multi-table relational filtering (`WHERE`), cross-table aggregation (`REBALANCE`),
row insert/update/delete, and multi-step ACID transactions (`BEGIN`, `SAVEPOINT`,
`ROLLBACK TO`, `ROLLBACK`, `COMMIT`).  Pure Python, 100% deterministic, dual-oracle verified.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from ..core.interfaces import Knobs, RuleSpec
from ..core.util import rng_for

DEPTS = ("D1", "D2", "D3", "D4")


def _match_where(row: dict[str, Any], cond: dict[str, Any]) -> bool:
    if "id" in cond and row["id"] != cond["id"]:
        return False
    if "dept" in cond and row["dept"] != cond["dept"]:
        return False
    if "active" in cond and row["active"] != cond["active"]:
        return False
    if "lvl_min" in cond and row["lvl"] < cond["lvl_min"]:
        return False
    if "lvl_max" in cond and row["lvl"] > cond["lvl_max"]:
        return False
    if "sal_min" in cond and row["sal"] < cond["sal_min"]:
        return False
    if "sal_max" in cond and row["sal"] > cond["sal_max"]:
        return False
    return True


def _render_where(cond: dict[str, Any]) -> str:
    parts = []
    if "id" in cond:
        parts.append(f"id={cond['id']}")
    if "dept" in cond:
        parts.append(f"dept={cond['dept']}")
    if "active" in cond:
        parts.append(f"active={cond['active']}")
    if "lvl_min" in cond:
        parts.append(f"lvl>={cond['lvl_min']}")
    if "lvl_max" in cond:
        parts.append(f"lvl<={cond['lvl_max']}")
    if "sal_min" in cond:
        parts.append(f"sal>={cond['sal_min']}")
    if "sal_max" in cond:
        parts.append(f"sal<={cond['sal_max']}")
    return " AND ".join(parts) if parts else "TRUE"


class SqlSystem:
    domain = "sql"
    autonomous = False
    headline_channel = "exact"

    def __init__(self, rule: RuleSpec, seed: int, init_emps: int = 12, ops_per_step: int = 5):
        self.rule = rule
        self.seed = seed
        self.init_emps = max(6, int(init_emps))
        self.ops_per_step = max(1, int(ops_per_step))
        self.sal_floor = int(rule.params.get("sal_floor", 10))
        self.max_lvl = int(rule.params.get("max_lvl", 5))

    def initial(self) -> dict[str, Any]:
        rng = rng_for(self.seed, "sql_init")
        depts = {
            d: {"budget": rng.randrange(400, 900), "bonus": rng.randrange(40, 120)}
            for d in DEPTS
        }
        emps = {}
        for i in range(1, self.init_emps + 1):
            eid = f"E{i:02d}"
            emps[eid] = {
                "dept": DEPTS[(i - 1) % len(DEPTS)],
                "lvl": rng.randrange(1, 5),
                "sal": rng.randrange(30, 95),
                "active": 1 if rng.random() < 0.8 else 0,
            }
        return {
            "next_emp": self.init_emps + 1,
            "depts": depts,
            "emps": emps,
            # Transaction stack: list of {"name": "TX"|"s1"|..., "depts": ..., "emps": ..., "next_emp": ...}
            "tx_stack": [],
        }

    def _snapshot(self, st: dict[str, Any], name: str) -> dict[str, Any]:
        return {
            "name": name,
            "next_emp": st["next_emp"],
            "depts": copy.deepcopy(st["depts"]),
            "emps": copy.deepcopy(st["emps"]),
        }

    def _apply_one(self, st: dict[str, Any], cmd: dict[str, Any]) -> None:
        op = cmd["op"]
        if op == "begin":
            if not st["tx_stack"]:
                st["tx_stack"].append(self._snapshot(st, "TX"))
        elif op == "savepoint":
            if st["tx_stack"]:
                name = cmd["name"]
                # Replace if same name exists, else append
                st["tx_stack"] = [x for x in st["tx_stack"] if x["name"] != name]
                st["tx_stack"].append(self._snapshot(st, name))
        elif op == "rollback_to":
            name = cmd["name"]
            idx = next((i for i, x in enumerate(st["tx_stack"]) if x["name"] == name), None)
            if idx is not None:
                snap = st["tx_stack"][idx]
                st["next_emp"] = snap["next_emp"]
                st["depts"] = copy.deepcopy(snap["depts"])
                st["emps"] = copy.deepcopy(snap["emps"])
                # Keep savepoint `name` on stack, discard later savepoints
                st["tx_stack"] = st["tx_stack"][: idx + 1]
        elif op == "rollback":
            if st["tx_stack"]:
                snap = st["tx_stack"][0]
                st["next_emp"] = snap["next_emp"]
                st["depts"] = copy.deepcopy(snap["depts"])
                st["emps"] = copy.deepcopy(snap["emps"])
                st["tx_stack"] = []
        elif op == "commit":
            st["tx_stack"] = []
        elif op == "insert":
            eid = f"E{st['next_emp']:02d}"
            st["next_emp"] += 1
            st["emps"][eid] = {
                "dept": cmd["dept"],
                "lvl": int(cmd["lvl"]),
                "sal": max(self.sal_floor, int(cmd["sal"])),
                "active": int(cmd["active"]),
            }
        elif op == "update_sal":
            cond = cmd["where"]
            delta = int(cmd["delta"])
            for eid in sorted(st["emps"]):
                row = {"id": eid, **st["emps"][eid]}
                if _match_where(row, cond):
                    st["emps"][eid]["sal"] = max(self.sal_floor, st["emps"][eid]["sal"] + delta)
        elif op == "update_dept":
            cond = cmd["where"]
            new_dept = cmd["dept"]
            for eid in sorted(st["emps"]):
                row = {"id": eid, **st["emps"][eid]}
                if _match_where(row, cond):
                    st["emps"][eid]["dept"] = new_dept
        elif op == "set_active":
            cond = cmd["where"]
            val = int(cmd["active"])
            for eid in sorted(st["emps"]):
                row = {"id": eid, **st["emps"][eid]}
                if _match_where(row, cond):
                    st["emps"][eid]["active"] = val
        elif op == "promote":
            cond = cmd["where"]
            bonus_sal = int(cmd["sal_delta"])
            for eid in sorted(st["emps"]):
                row = {"id": eid, **st["emps"][eid]}
                if _match_where(row, cond):
                    st["emps"][eid]["lvl"] = min(self.max_lvl, st["emps"][eid]["lvl"] + 1)
                    st["emps"][eid]["sal"] = max(self.sal_floor, st["emps"][eid]["sal"] + bonus_sal)
        elif op == "delete":
            cond = cmd["where"]
            to_del = [eid for eid in sorted(st["emps"]) if _match_where({"id": eid, **st["emps"][eid]}, cond)]
            for eid in to_del:
                del st["emps"][eid]
        elif op == "rebalance":
            # Cross-table aggregate: budget += bonus - sum(sal of active emps in dept)
            d = cmd["dept"]
            payroll = sum(e["sal"] for e in st["emps"].values() if e["dept"] == d and e["active"] == 1)
            st["depts"][d]["budget"] = st["depts"][d]["budget"] + st["depts"][d]["bonus"] - payroll
        elif op == "transfer_budget":
            src, dst, amt = cmd["src"], cmd["dst"], int(cmd["amt"])
            st["depts"][src]["budget"] -= amt
            st["depts"][dst]["budget"] += amt
        elif op == "pay_bonus":
            d = cmd["dept"]
            act_ids = [eid for eid in sorted(st["emps"], key=lambda x: int(x[1:])) if st["emps"][eid]["dept"] == d and st["emps"][eid]["active"] == 1]
            if act_ids:
                share = st["depts"][d]["bonus"] // len(act_ids)
                for eid in act_ids:
                    st["emps"][eid]["sal"] = max(self.sal_floor, st["emps"][eid]["sal"] + share)
                st["depts"][d]["budget"] -= len(act_ids) * share
        elif op == "rank_promote":
            d = cmd["dept"]
            k = int(cmd["k"])
            delta = int(cmd["sal_delta"])
            cands = [
                eid for eid in st["emps"]
                if st["emps"][eid]["dept"] == d and st["emps"][eid]["active"] == 1
            ]
            cands.sort(key=lambda eid: (-st["emps"][eid]["sal"], -st["emps"][eid]["lvl"], int(eid[1:])))
            picked = cands[:k]
            for eid in picked:
                st["emps"][eid]["lvl"] = min(self.max_lvl, st["emps"][eid]["lvl"] + 1)
                st["emps"][eid]["sal"] = max(self.sal_floor, st["emps"][eid]["sal"] + delta)
            if picked:
                st["depts"][d]["budget"] -= len(picked) * delta
        elif op == "trim_dept":
            d = cmd["dept"]
            k = int(cmd["k"])
            cands = [
                eid for eid in st["emps"]
                if st["emps"][eid]["dept"] == d and st["emps"][eid]["active"] == 1
            ]
            cands.sort(key=lambda eid: (st["emps"][eid]["sal"], st["emps"][eid]["lvl"], int(eid[1:])))
            for eid in cands[:k]:
                st["emps"][eid]["active"] = 0
        else:
            raise ValueError(f"Unknown sql op {op!r}")

    def step(self, s: dict[str, Any], a: dict[str, Any] | None) -> dict[str, Any]:
        st = copy.deepcopy(s)
        if a is None:
            return st
        cmds = a["cmds"] if a.get("op") == "batch" else [a]
        for cmd in cmds:
            self._apply_one(st, cmd)
        return st

    def step_alt(self, s: dict[str, Any], a: dict[str, Any] | None) -> dict[str, Any]:
        """Independent list-of-tuples relational engine with explicit undo-journal replay."""
        if a is None:
            return copy.deepcopy(s)
        cmds = a["cmds"] if a.get("op") == "batch" else [a]
        next_emp = int(s["next_emp"])
        dept_rows = [(d, int(s["depts"][d]["budget"]), int(s["depts"][d]["bonus"])) for d in DEPTS]
        emp_rows = [
            (eid, e["dept"], int(e["lvl"]), int(e["sal"]), int(e["active"]))
            for eid, e in sorted(s["emps"].items())
        ]
        # Re-encode existing tx_stack snapshots as tuple lists
        tx_stack = [
            (
                sp["name"],
                int(sp["next_emp"]),
                [(d, int(sp["depts"][d]["budget"]), int(sp["depts"][d]["bonus"])) for d in DEPTS],
                [
                    (eid, e["dept"], int(e["lvl"]), int(e["sal"]), int(e["active"]))
                    for eid, e in sorted(sp["emps"].items())
                ],
            )
            for sp in s["tx_stack"]
        ]

        def pred(r, cond):
            eid, dept, lvl, sal, act = r
            return (
                ("id" not in cond or eid == cond["id"])
                and ("dept" not in cond or dept == cond["dept"])
                and ("active" not in cond or act == cond["active"])
                and ("lvl_min" not in cond or lvl >= cond["lvl_min"])
                and ("lvl_max" not in cond or lvl <= cond["lvl_max"])
                and ("sal_min" not in cond or sal >= cond["sal_min"])
                and ("sal_max" not in cond or sal <= cond["sal_max"])
            )

        for cmd in cmds:
            op = cmd["op"]
            if op == "begin":
                if not tx_stack:
                    tx_stack.append(("TX", next_emp, list(dept_rows), list(emp_rows)))
            elif op == "savepoint":
                if tx_stack:
                    nm = cmd["name"]
                    tx_stack = [x for x in tx_stack if x[0] != nm]
                    tx_stack.append((nm, next_emp, list(dept_rows), list(emp_rows)))
            elif op == "rollback_to":
                nm = cmd["name"]
                for i, sp in enumerate(tx_stack):
                    if sp[0] == nm:
                        _, next_emp, dept_rows, emp_rows = sp[0], sp[1], list(sp[2]), list(sp[3])
                        tx_stack = tx_stack[: i + 1]
                        break
            elif op == "rollback":
                if tx_stack:
                    sp = tx_stack[0]
                    next_emp, dept_rows, emp_rows = sp[1], list(sp[2]), list(sp[3])
                    tx_stack = []
            elif op == "commit":
                tx_stack = []
            elif op == "insert":
                eid = f"E{next_emp:02d}"
                next_emp += 1
                emp_rows = sorted(
                    emp_rows + [(eid, cmd["dept"], int(cmd["lvl"]), max(self.sal_floor, int(cmd["sal"])), int(cmd["active"]))]
                )
            elif op == "update_sal":
                dlt = int(cmd["delta"])
                emp_rows = [
                    (r[0], r[1], r[2], max(self.sal_floor, r[3] + dlt), r[4]) if pred(r, cmd["where"]) else r
                    for r in emp_rows
                ]
            elif op == "update_dept":
                nd = cmd["dept"]
                emp_rows = [(r[0], nd, r[2], r[3], r[4]) if pred(r, cmd["where"]) else r for r in emp_rows]
            elif op == "set_active":
                nv = int(cmd["active"])
                emp_rows = [(r[0], r[1], r[2], r[3], nv) if pred(r, cmd["where"]) else r for r in emp_rows]
            elif op == "promote":
                bs = int(cmd["sal_delta"])
                emp_rows = [
                    (r[0], r[1], min(self.max_lvl, r[2] + 1), max(self.sal_floor, r[3] + bs), r[4])
                    if pred(r, cmd["where"]) else r
                    for r in emp_rows
                ]
            elif op == "delete":
                emp_rows = [r for r in emp_rows if not pred(r, cmd["where"])]
            elif op == "rebalance":
                td = cmd["dept"]
                pay = sum(r[3] for r in emp_rows if r[1] == td and r[4] == 1)
                dept_rows = [(d, b + bon - pay, bon) if d == td else (d, b, bon) for d, b, bon in dept_rows]
            elif op == "transfer_budget":
                src, dst, amt = cmd["src"], cmd["dst"], int(cmd["amt"])
                dept_rows = [
                    (d, b - amt if d == src else (b + amt if d == dst else b), bon)
                    for d, b, bon in dept_rows
                ]
            elif op == "pay_bonus":
                td = cmd["dept"]
                n_act = sum(1 for r in emp_rows if r[1] == td and r[4] == 1)
                if n_act > 0:
                    bon_val = next(bon for d, _, bon in dept_rows if d == td)
                    share = bon_val // n_act
                    emp_rows = [
                        (r[0], r[1], r[2], max(self.sal_floor, r[3] + share), r[4]) if (r[1] == td and r[4] == 1) else r
                        for r in emp_rows
                    ]
                    dept_rows = [
                        (d, b - n_act * share, bon) if d == td else (d, b, bon)
                        for d, b, bon in dept_rows
                    ]
            elif op == "rank_promote":
                td, k, dlt = cmd["dept"], int(cmd["k"]), int(cmd["sal_delta"])
                act_rows = [r for r in emp_rows if r[1] == td and r[4] == 1]
                act_rows.sort(key=lambda r: (-r[3], -r[2], int(r[0][1:])))
                chosen = {r[0] for r in act_rows[:k]}
                if chosen:
                    emp_rows = [
                        (r[0], r[1], min(self.max_lvl, r[2] + 1), max(self.sal_floor, r[3] + dlt), r[4])
                        if r[0] in chosen else r
                        for r in emp_rows
                    ]
                    dept_rows = [
                        (d, b - len(chosen) * dlt, bon) if d == td else (d, b, bon)
                        for d, b, bon in dept_rows
                    ]
            elif op == "trim_dept":
                td, k = cmd["dept"], int(cmd["k"])
                act_rows = [r for r in emp_rows if r[1] == td and r[4] == 1]
                act_rows.sort(key=lambda r: (r[3], r[2], int(r[0][1:])))
                chosen = {r[0] for r in act_rows[:k]}
                if chosen:
                    emp_rows = [
                        (r[0], r[1], r[2], r[3], 0) if r[0] in chosen else r
                        for r in emp_rows
                    ]

        return {
            "next_emp": next_emp,
            "depts": {d: {"budget": b, "bonus": bon} for d, b, bon in dept_rows},
            "emps": {r[0]: {"dept": r[1], "lvl": r[2], "sal": r[3], "active": r[4]} for r in emp_rows},
            "tx_stack": [
                {
                    "name": sp[0],
                    "next_emp": sp[1],
                    "depts": {d: {"budget": b, "bonus": bon} for d, b, bon in sp[2]},
                    "emps": {r[0]: {"dept": r[1], "lvl": r[2], "sal": r[3], "active": r[4]} for r in sp[3]},
                }
                for sp in tx_stack
            ],
        }

    def rules_prompt(self) -> str:
        return (
            "You are simulating a deterministic mini relational database with two tables (`depts` and `emps`) "
            "plus transaction savepoints.\n\n"
            "Schema:\n"
            "- `next_emp`: integer ID counter for the next INSERT (`E<next_emp:02d>`, then `next_emp += 1`).\n"
            "- `depts`: 4 departments D1..D4, each with `budget` and `bonus` (integers).\n"
            "- `emps`: employees sorted by ID, each with `dept` (D1..D4), `lvl` (1..5), `sal` (integer >= "
            f"{self.sal_floor}), `active` (0 or 1).\n"
            "- `tx`: `none` when no transaction is open, or open savepoints `TX` (plus optional `s1`, `s2`, ...) "
            "each storing the full snapshot of `next_emp`, `depts`, and `emps` at the moment it was created.\n\n"
            "Statements (executed strictly left-to-right when separated by `;`):\n"
            f"1. `INSERT emp dept=<D> lvl=<L> sal=<S> active=<A>`: add `E<next_emp:02d>` (sal clamped >= {self.sal_floor}), next_emp += 1.\n"
            f"2. `UPDATE emp SET sal=sal<+/-d> WHERE <cond>`: add delta to matching rows (clamped >= {self.sal_floor}).\n"
            "3. `UPDATE emp SET dept=<D> WHERE <cond>`: move matching rows to dept <D>.\n"
            "4. `UPDATE emp SET active=<0|1> WHERE <cond>`: set active flag on matching rows.\n"
            f"5. `PROMOTE +<d> WHERE <cond>`: for matching rows, `lvl = min({self.max_lvl}, lvl + 1)` and `sal = max({self.sal_floor}, sal + d)`.\n"
            "6. `DELETE emp WHERE <cond>`: delete all matching rows.\n"
            "7. `REBALANCE <D>`: compute `payroll = SUM(sal)` over all rows in `emps` with `dept=<D> AND active=1`; "
            "update `depts[<D>].budget = budget + bonus - payroll`.\n"
            "8. `TRANSFER_BUDGET <src>-><dst> <amt>`: subtract `<amt>` from `depts[src].budget` and add `<amt>` to `depts[dst].budget`.\n"
            "9. `BEGIN`: if no transaction is open, push snapshot `TX`.\n"
            "10. `SAVEPOINT <name>`: if in a transaction, push (or replace) snapshot `<name>`.\n"
            "11. `ROLLBACK TO <name>`: restore `next_emp`, `depts`, `emps` from snapshot `<name>` and drop any savepoints pushed after `<name>` (keep `<name>`).\n"
            "12. `ROLLBACK`: restore from `TX` and close transaction (`tx: none`).\n"
            "13. `COMMIT`: keep current tables and close transaction (`tx: none`).\n"
            "14. `PAY_BONUS <D>`: let `n` = count of active (`active=1`) rows in `emps` with `dept=<D>`. If `n > 0`, compute integer floor division `share = depts[<D>].bonus // n`, add `share` to `sal` of every active employee in `<D>`, and subtract `n * share` from `depts[<D>].budget`.\n"
            f"15. `RANK_PROMOTE <D> TOP <k> +<d>`: sort all active (`active=1`) employees in `<D>` by `(sal DESC, lvl DESC, numeric id ASC, e.g. E09 before E100)`; for the first `m = min(k, count)` rows, set `lvl = min({self.max_lvl}, lvl + 1)` and `sal = max({self.sal_floor}, sal + d)`, then subtract `m * d` from `depts[<D>].budget`.\n"
            "16. `TRIM_DEPT <D> <k>`: sort all active (`active=1`) employees in `<D>` by `(sal ASC, lvl ASC, numeric id ASC)`; set `active=0` for the first `min(k, count)` rows.\n\n"
            "Exact output format for open transactions (when `tx` is not `none`):\n"
            "List snapshot names comma-separated on the `tx:` line, then one `SNAP <name>:` block per snapshot "
            "with its full table lines indented by 2 spaces, e.g.:\n"
            "tx: TX,s1\n"
            "SNAP TX:\n"
            "  next_emp=13\n"
            "  dept D1 budget=... bonus=...\n"
            "  emp E01 dept=... lvl=... sal=... active=...\n"
            "SNAP s1:\n"
            "  next_emp=13\n"
            "  ..."
        )

    def _render_tables(self, next_emp: int, depts: dict, emps: dict, prefix: str = "") -> list[str]:
        out = [f"{prefix}next_emp={next_emp}"]
        for d in DEPTS:
            out.append(f"{prefix}dept {d} budget={depts[d]['budget']} bonus={depts[d]['bonus']}")
        for eid in sorted(emps, key=lambda x: int(x[1:])):
            e = emps[eid]
            out.append(f"{prefix}emp {eid} dept={e['dept']} lvl={e['lvl']} sal={e['sal']} active={e['active']}")
        return out

    def render(self, s: dict[str, Any], notation: str = "default") -> str:
        lines = self._render_tables(s["next_emp"], s["depts"], s["emps"])
        if not s["tx_stack"]:
            lines.append("tx: none")
        else:
            lines.append("tx: " + ",".join(sp["name"] for sp in s["tx_stack"]))
            for sp in s["tx_stack"]:
                lines.append(f"SNAP {sp['name']}:")
                lines.extend(self._render_tables(sp["next_emp"], sp["depts"], sp["emps"], prefix="  "))
        return "\n".join(lines)

    def _render_cmd(self, cmd: dict[str, Any]) -> str:
        op = cmd["op"]
        if op == "begin":
            return "BEGIN"
        if op == "savepoint":
            return f"SAVEPOINT {cmd['name']}"
        if op == "rollback_to":
            return f"ROLLBACK TO {cmd['name']}"
        if op == "rollback":
            return "ROLLBACK"
        if op == "commit":
            return "COMMIT"
        if op == "insert":
            return f"INSERT emp dept={cmd['dept']} lvl={cmd['lvl']} sal={cmd['sal']} active={cmd['active']}"
        if op == "update_sal":
            return f"UPDATE emp SET sal=sal{cmd['delta']:+d} WHERE {_render_where(cmd['where'])}"
        if op == "update_dept":
            return f"UPDATE emp SET dept={cmd['dept']} WHERE {_render_where(cmd['where'])}"
        if op == "set_active":
            return f"UPDATE emp SET active={cmd['active']} WHERE {_render_where(cmd['where'])}"
        if op == "promote":
            return f"PROMOTE {cmd['sal_delta']:+d} WHERE {_render_where(cmd['where'])}"
        if op == "delete":
            return f"DELETE emp WHERE {_render_where(cmd['where'])}"
        if op == "rebalance":
            return f"REBALANCE {cmd['dept']}"
        if op == "transfer_budget":
            return f"TRANSFER_BUDGET {cmd['src']}->{cmd['dst']} {cmd['amt']}"
        if op == "pay_bonus":
            return f"PAY_BONUS {cmd['dept']}"
        if op == "rank_promote":
            return f"RANK_PROMOTE {cmd['dept']} TOP {cmd['k']} {cmd['sal_delta']:+d}"
        if op == "trim_dept":
            return f"TRIM_DEPT {cmd['dept']} {cmd['k']}"
        return str(cmd)

    def render_action(self, a: dict[str, Any]) -> str:
        if a.get("op") == "batch":
            return " ; ".join(self._render_cmd(c) for c in a["cmds"])
        return self._render_cmd(a)

    def _parse_block(self, lines: list[str]) -> tuple[int, dict, dict] | None:
        if not lines:
            return None
        m_n = re.match(r"^next_emp=(\d+)$", lines[0].strip())
        if not m_n:
            return None
        next_emp = int(m_n.group(1))
        depts, emps = {}, {}
        for ln in lines[1:]:
            s = ln.strip()
            md = re.match(r"^dept\s+(D\d+)\s+budget=(-?\d+)\s+bonus=(-?\d+)$", s)
            if md:
                depts[md.group(1)] = {"budget": int(md.group(2)), "bonus": int(md.group(3))}
                continue
            me = re.match(r"^emp\s+(E\d+)\s+dept=(D\d+)\s+lvl=(\d+)\s+sal=(-?\d+)\s+active=([01])$", s)
            if me:
                emps[me.group(1)] = {
                    "dept": me.group(2),
                    "lvl": int(me.group(3)),
                    "sal": int(me.group(4)),
                    "active": int(me.group(5)),
                }
                continue
            return None
        if set(depts) != set(DEPTS):
            return None
        return next_emp, depts, emps

    def parse_state(self, text: str, notation: str = "default") -> dict[str, Any] | None:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        tx_idx = next((i for i, ln in enumerate(lines) if ln.strip().startswith("tx:")), None)
        if tx_idx is None:
            return None
        main_parsed = self._parse_block(lines[:tx_idx])
        if main_parsed is None:
            return None
        next_emp, depts, emps = main_parsed
        tx_hdr = lines[tx_idx].strip().split(":", 1)[1].strip()
        tx_stack = []
        if tx_hdr != "none":
            expected = [x.strip() for x in tx_hdr.split(",") if x.strip()]
            rest = lines[tx_idx + 1 :]
            cur_name = None
            cur_lines: list[str] = []
            blocks: list[tuple[str, list[str]]] = []
            for ln in rest:
                ms = re.match(r"^SNAP\s+(\w+):$", ln.strip())
                if ms:
                    if cur_name is not None:
                        blocks.append((cur_name, cur_lines))
                    cur_name = ms.group(1)
                    cur_lines = []
                else:
                    cur_lines.append(ln)
            if cur_name is not None:
                blocks.append((cur_name, cur_lines))
            if [b[0] for b in blocks] != expected:
                return None
            for nm, blines in blocks:
                bp = self._parse_block(blines)
                if bp is None:
                    return None
                tx_stack.append({"name": nm, "next_emp": bp[0], "depts": bp[1], "emps": bp[2]})
        return {"next_emp": next_emp, "depts": depts, "emps": emps, "tx_stack": tx_stack}

    def gradable(self, s: dict[str, Any]) -> dict[str, Any]:
        return s

    def signature(self, s: dict[str, Any]) -> list[int]:
        budgets = [s["depts"][d]["budget"] for d in DEPTS]
        by_d = [sum(e["sal"] * (1 + e["active"]) for e in s["emps"].values() if e["dept"] == d) for d in DEPTS]
        return [s["next_emp"], len(s["emps"]), len(s["tx_stack"])] + budgets + by_d

    def signature_prompt(self) -> str:
        return "11 space-separated integers: next_emp n_emps tx_depth 4_dept_budgets 4_dept_sal_sums"

    def probe(self, s: dict[str, Any], rng) -> tuple[str, str]:
        d = rng.choice(DEPTS)
        pay = sum(e["sal"] for e in s["emps"].values() if e["dept"] == d and e["active"] == 1)
        return f"What is the total active payroll (SUM of sal where active=1) in department {d}?", str(pay)

    def affordances(self, s: dict[str, Any]) -> list[dict[str, Any]]:
        acts: list[dict[str, Any]] = [
            {"op": "rebalance", "dept": d} for d in DEPTS
        ]
        acts.append({"op": "update_sal", "where": {"dept": "D1", "active": 1}, "delta": 5})
        acts.append({"op": "promote", "where": {"dept": "D2", "lvl_max": 3}, "sal_delta": 10})
        acts.append({"op": "insert", "dept": "D3", "lvl": 2, "sal": 55, "active": 1})
        if not s["tx_stack"]:
            acts.append({"op": "begin"})
        else:
            acts.append({"op": "commit"})
            acts.append({"op": "rollback"})
        return acts

    def invariants(self, s: dict[str, Any]) -> None:
        assert set(s["depts"]) == set(DEPTS)
        for eid, e in s["emps"].items():
            assert e["dept"] in DEPTS
            assert 1 <= e["lvl"] <= self.max_lvl
            assert e["sal"] >= self.sal_floor
            assert e["active"] in (0, 1)
            assert int(eid[1:]) < s["next_emp"]

    def changed_fields(self, a: dict[str, Any], b: dict[str, Any]) -> int:
        n = int(a["next_emp"] != b["next_emp"])
        n += sum(a["depts"][d] != b["depts"][d] for d in DEPTS)
        all_e = set(a["emps"]) | set(b["emps"])
        n += sum(a["emps"].get(e) != b["emps"].get(e) for e in all_e)
        n += int(a["tx_stack"] != b["tx_stack"])
        return n

    def n_fields(self, s: dict[str, Any]) -> int:
        return 1 + len(DEPTS) + len(s["emps"]) + len(s["tx_stack"])


class SqlGenerator:
    domain = "sql"
    version = "sql-v1"
    default_rule = RuleSpec("sql_standard", {"sal_floor": 10, "max_lvl": 5})
    counterfactual_rule = RuleSpec("sql_high_floor", {"sal_floor": 25, "max_lvl": 6}, counterfactual=True)

    def build(self, seed: int, knobs: Knobs, rule: RuleSpec) -> SqlSystem:
        ex = knobs.extra or {}
        return SqlSystem(
            rule=rule,
            seed=seed,
            init_emps=int(ex.get("init_emps", 12)),
            ops_per_step=int(ex.get("ops_per_step", 5)),
        )

    def _live_sql_op(self, cur: dict[str, Any], rng, min_emps: int, max_emps: int) -> dict[str, Any]:
        """Generate one live coupled SQL statement (no dead-code rollback wipe)."""
        n_e = len(cur["emps"])
        r = rng.random()
        # Pick departments with active employees for aggregate/ranking ops
        active_by_d = {
            d: [eid for eid, e in cur["emps"].items() if e["dept"] == d and e["active"] == 1]
            for d in DEPTS
        }
        non_empty_d = [d for d in DEPTS if active_by_d[d]] or list(DEPTS)
        busy_d = [d for d in DEPTS if len(active_by_d[d]) >= 3] or non_empty_d

        if n_e < min_emps or (r < 0.09 and n_e < max_emps):
            return {
                "op": "insert",
                "dept": rng.choice(DEPTS),
                "lvl": rng.randrange(1, 5),
                "sal": rng.randrange(30, 95),
                "active": 1,
            }
        if n_e > max_emps or (r < 0.16 and n_e > min_emps):
            inact = [eid for eid, e in sorted(cur["emps"].items(), key=lambda kv: int(kv[0][1:])) if e["active"] == 0]
            if inact:
                return {"op": "delete", "where": {"id": rng.choice(inact)}}
            return {"op": "delete", "where": {"id": rng.choice(sorted(cur["emps"], key=lambda x: int(x[1:])))}}
        if r < 0.30:
            d = rng.choice(non_empty_d)
            return {
                "op": "pay_bonus",
                "dept": d,
            }
        if r < 0.45:
            d = rng.choice(non_empty_d)
            return {
                "op": "rank_promote",
                "dept": d,
                "k": rng.choice([2, 2, 3]),
                "sal_delta": rng.choice([7, 9, 11, 13]),
            }
        if r < 0.56:
            d = rng.choice(busy_d)
            return {
                "op": "trim_dept",
                "dept": d,
                "k": rng.choice([1, 1, 2]),
            }
        if r < 0.69:
            d = rng.choice(non_empty_d)
            return {
                "op": "update_sal",
                "where": {"dept": d, "lvl_min": rng.choice([1, 2, 3]), "active": 1},
                "delta": rng.choice([-13, -9, -5, 7, 11, 15]),
            }
        if r < 0.80:
            # Multi-row cross-department migration based on live salaries/levels!
            d1 = rng.choice(busy_d)
            d2 = rng.choice([d for d in DEPTS if d != d1])
            sals = sorted(cur["emps"][eid]["sal"] for eid in active_by_d[d1])
            thresh = sals[len(sals) // 2] if sals else 50
            return {
                "op": "update_dept",
                "where": {"dept": d1, "sal_min": thresh, "active": 1},
                "dept": d2,
            }
        if r < 0.86:
            # Reactivate an inactive employee or toggle one
            inact = [eid for eid, e in sorted(cur["emps"].items(), key=lambda kv: int(kv[0][1:])) if e["active"] == 0]
            if inact:
                return {"op": "set_active", "where": {"id": rng.choice(inact)}, "active": 1}
            eid = rng.choice(sorted(cur["emps"], key=lambda x: int(x[1:])))
            return {"op": "set_active", "where": {"id": eid}, "active": 1 - cur["emps"][eid]["active"]}
        if r < 0.95:
            return {"op": "rebalance", "dept": rng.choice(non_empty_d)}
        d1, d2 = rng.sample(DEPTS, 2)
        return {"op": "transfer_budget", "src": d1, "dst": d2, "amt": rng.randrange(25, 95)}

    def actions(self, system: SqlSystem, seed: int, knobs: Knobs) -> list[dict[str, Any]]:
        ex = knobs.extra or {}
        hard_mix = bool(ex.get("hard_mix", False))
        live_mix = bool(ex.get("live_mix", False))
        min_emps = int(ex.get("min_emps", 10))
        max_emps = int(ex.get("max_emps", 16))
        tag = "lm" if live_mix else ("hm" if hard_mix else "")
        rng = rng_for(seed, "sql_actions", str(knobs.steps_max), str(system.ops_per_step), tag)
        s = system.initial()
        out: list[dict[str, Any]] = []
        for t in range(knobs.steps_max):
            cmds: list[dict[str, Any]] = []
            cur = copy.deepcopy(s)
            if live_mix:
                # Every 4 steps: open TX, apply 2 live ops, savepoint s1, apply 2 ops, rollback to s1,
                # then apply ALL remaining live coupled ops and COMMIT (zero dead-code wipeout!).
                if t % 4 == 2 and system.ops_per_step >= 10:
                    def _push(cmd: dict[str, Any]) -> None:
                        nonlocal cur
                        cmds.append(cmd)
                        cur = system.step(cur, cmd)

                    _push({"op": "begin"})
                    for _ in range(2):
                        _push(self._live_sql_op(cur, rng, min_emps, max_emps))
                    _push({"op": "savepoint", "name": "s1"})
                    for _ in range(2):
                        _push(self._live_sql_op(cur, rng, min_emps, max_emps))
                    _push({"op": "rollback_to", "name": "s1"})
                    while len(cmds) < system.ops_per_step - 2:
                        _push(self._live_sql_op(cur, rng, min_emps, max_emps))
                    _push({"op": "commit"})
                    _push({"op": "rebalance", "dept": rng.choice(DEPTS)})
                else:
                    for j in range(system.ops_per_step):
                        # Finish every step with REBALANCE so all intra-step salary/dept/active mutations sum into budget!
                        if j == system.ops_per_step - 1:
                            cmd = {"op": "rebalance", "dept": DEPTS[t % len(DEPTS)]}
                        else:
                            cmd = self._live_sql_op(cur, rng, min_emps, max_emps)
                        cmds.append(cmd)
                        cur = system.step(cur, cmd)
                if system.changed_fields(s, cur) == 0:
                    cmds[-1] = {"op": "rebalance", "dept": DEPTS[t % len(DEPTS)]}
                    cur = system.step(s, {"op": "batch", "cmds": cmds})
                out.append({"op": "batch", "cmds": cmds})
                s = cur
                continue

            # Legacy / hard_mix schedule (bit-identical for older cells)
            tx_period = 3 if hard_mix else 4
            do_tx = (t % tx_period == 2) and system.ops_per_step >= 4 and not cur["tx_stack"]
            if do_tx:
                d1, d2, d3 = rng.sample(DEPTS, 3)
                c_list = [
                    {"op": "begin"},
                    {"op": "update_sal", "where": {"dept": d1, "active": 1}, "delta": rng.choice([7, 11, -6, 13])},
                    {"op": "savepoint", "name": "s1"},
                    {"op": "promote", "where": {"dept": d2, "lvl_max": 4}, "sal_delta": rng.choice([8, 12])},
                ]
                if hard_mix and system.ops_per_step >= 10:
                    c_list.extend([
                        {"op": "rebalance", "dept": d1},
                        {"op": "savepoint", "name": "s2"},
                        {"op": "update_sal", "where": {"dept": d3, "lvl_min": 2, "active": 1}, "delta": rng.choice([-9, 14])},
                        {"op": "rollback_to", "name": "s1"},
                        {"op": "update_sal", "where": {"dept": d2, "active": 1}, "delta": rng.choice([5, -8, 12])},
                        {"op": "rebalance", "dept": d2},
                        {"op": "commit"} if rng.random() < 0.55 else {"op": "rollback"},
                        {"op": "rebalance", "dept": d3},
                    ])
                elif system.ops_per_step >= 5:
                    if rng.random() < 0.6:
                        c_list.append({"op": "rollback_to", "name": "s1"})
                        if system.ops_per_step >= 6:
                            c_list.append({"op": "commit"})
                    else:
                        c_list.append({"op": "rollback"})
                        if system.ops_per_step >= 6:
                            c_list.append({"op": "rebalance", "dept": d1})
                cmds = c_list[: system.ops_per_step]
                cur = system.step(cur, {"op": "batch", "cmds": cmds})
            else:
                for j in range(system.ops_per_step):
                    if cur["tx_stack"] and j == 0:
                        cmd = {"op": rng.choice(["commit", "rollback"])}
                        cmds.append(cmd)
                        cur = system.step(cur, cmd)
                        continue
                    n_e = len(cur["emps"])
                    r = rng.random()
                    if n_e < min_emps or (r < 0.16 and n_e < max_emps):
                        cmd = {
                            "op": "insert",
                            "dept": rng.choice(DEPTS),
                            "lvl": rng.randrange(1, 5),
                            "sal": rng.randrange(25, 90),
                            "active": 1 if rng.random() < 0.8 else 0,
                        }
                    elif n_e > max_emps or (r < 0.28 and n_e > min_emps):
                        inact = [eid for eid, e in sorted(cur["emps"].items()) if e["active"] == 0]
                        if inact:
                            cmd = {"op": "delete", "where": {"id": rng.choice(inact)}}
                        else:
                            cmd = {"op": "delete", "where": {"id": rng.choice(sorted(cur["emps"]))}}
                    elif r < 0.48:
                        d = rng.choice(DEPTS)
                        cmd = {
                            "op": "update_sal",
                            "where": {"dept": d, "lvl_min": rng.choice([1, 2, 3]), "active": 1},
                            "delta": rng.choice([-12, -7, 6, 9, 14]),
                        }
                    elif r < 0.64:
                        eid = rng.choice(sorted(cur["emps"]))
                        others = [d for d in DEPTS if d != cur["emps"][eid]["dept"]]
                        cmd = {"op": "update_dept", "where": {"id": eid}, "dept": rng.choice(others)}
                    elif r < 0.76:
                        eid = rng.choice(sorted(cur["emps"]))
                        cmd = {"op": "set_active", "where": {"id": eid}, "active": 1 - cur["emps"][eid]["active"]}
                    elif r < 0.86:
                        d = rng.choice(DEPTS)
                        cmd = {
                            "op": "promote",
                            "where": {"dept": d, "sal_min": rng.choice([40, 50, 60]), "active": 1},
                            "sal_delta": rng.choice([5, 10, 15]),
                        }
                    elif r < 0.95:
                        cmd = {"op": "rebalance", "dept": rng.choice(DEPTS)}
                    else:
                        d1, d2 = rng.sample(DEPTS, 2)
                        cmd = {"op": "transfer_budget", "src": d1, "dst": d2, "amt": rng.randrange(20, 80)}
                    cmds.append(cmd)
                    cur = system.step(cur, cmd)

            if system.changed_fields(s, cur) == 0:
                fix = {"op": "rebalance", "dept": DEPTS[t % len(DEPTS)]}
                cmds[-1] = fix
                cur = system.step(s, {"op": "batch", "cmds": cmds})
            act = {"op": "batch", "cmds": cmds} if system.ops_per_step > 1 else cmds[0]
            out.append(act)
            s = cur
        return out


GEN = SqlGenerator()
