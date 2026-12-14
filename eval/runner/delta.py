"""Delta-patch reporting channel (`r="delta"`): model outputs only changed fields.

The harness parses the `DELTA:` block, mechanically patches the model's previous
carried state (never the oracle state, so errors still propagate honestly), and
renders the resulting full `STATE:` text for the exact same grading pipeline.
"""

from __future__ import annotations

import copy
import re

MARK_DELTA = "DELTA:"


def delta_instr(domain: str) -> str:
    if domain == "filesys":
        return (
            f"\nAfter the step, DO NOT output the entire filesystem. Output ONLY what changed:\n"
            f"{MARK_DELTA}\n"
            "One change per line:\n"
            "- For every created or modified directory/file, output: SET <exact state line> "
            "(e.g. `SET d 700 /b` or `SET f 644 22 /a/d0/newfile`)\n"
            "- For every deleted directory/file, output: DEL <path> (e.g. `DEL /b/d0/f1`)\n"
            "- If nothing changed, output: NONE\n"
            "Do not output unchanged lines or any explanation."
        )
    if domain == "ledger":
        return (
            f"\nAfter the step, DO NOT output unchanged accounts. Output ONLY what changed:\n"
            f"{MARK_DELTA}\n"
            "One changed line per line, in the exact same syntax as the state:\n"
            "- Only accounts whose bal or hold changed (e.g. `A: bal=895 hold=0`)\n"
            "- `fees=<n>` if fees changed\n"
            "- `clock=<n>` (always include the new clock)\n"
            "- `pending=...` if pending changed (use `pending=(empty)` if it became empty)\n"
            "Do not output unchanged accounts or any explanation."
        )
    if domain == "life":
        return (
            f"\nAfter the step, DO NOT output the entire grid. Output ONLY the cells that flipped:\n"
            f"{MARK_DELTA}\n"
            "One flipped cell per line using 0-indexed `row,col new_char` (where `#` is alive and `.` is dead), "
            "for example:\n"
            "0,3 #\n"
            "2,5 .\n"
            "If no cell changed, output: NONE\n"
            "Do not output unchanged cells or any explanation."
        )
    if domain == "git":
        return (
            f"\nAfter the step, DO NOT output unchanged commits. Output ONLY what changed:\n"
            f"{MARK_DELTA}\n"
            "Include only changed lines in the exact same syntax as the state:\n"
            "- `HEAD=<bname> next_id=<n>` if HEAD or next_id changed\n"
            "- `branches: ...` if any branch tip changed\n"
            "- `work: ...` if work changed\n"
            "- `SET <commit line>` (e.g. `SET c4 p=c3 | a=10 b=20 ...`) for each added commit\n"
            "- `DEL <cid>` for each garbage-collected commit\n"
            "- If nothing changed, output: NONE\n"
            "Do not output unchanged commits or any explanation."
        )
    if domain == "sql":
        return (
            f"\nAfter the step, DO NOT output unchanged rows. Output ONLY what changed:\n"
            f"{MARK_DELTA}\n"
            "- `next_emp=<n>` if changed\n"
            "- `dept Dk budget=... bonus=...` for each changed department\n"
            "- `emp Exx dept=... lvl=... sal=... active=...` for each added or modified employee\n"
            "- `DEL emp Exx` for each deleted employee\n"
            "- If tx changed, output the updated `tx: ...` line followed by any `SNAP <name>:` blocks\n"
            "- If nothing changed, output: NONE\n"
            "Do not output unchanged rows or any explanation."
        )
    if domain == "sched":
        return (
            f"\nAfter the step, DO NOT output unchanged jobs. Output ONLY what changed:\n"
            f"{MARK_DELTA}\n"
            "- `tick=<t> next_job=<n> cap=cpu:<C>,mem:<M>` if the header changed\n"
            "- `SET <exact job line>` for each added or modified job\n"
            "- `DEL <Jxx>` for each pruned job\n"
            "- If nothing changed, output: NONE\n"
            "Do not output unchanged jobs or any explanation."
        )
    raise ValueError(f"delta channel not implemented for domain {domain!r}")


def extract_delta_block(text: str) -> str | None:
    parts = re.split(r"(?m)^[ \t]*" + re.escape(MARK_DELTA), text)
    if len(parts) < 2:
        return None
    body = re.split(r"\n\s*(?:SIG:|ANS:|STATE:)", parts[-1])[0]
    lines = []
    for ln in body.strip().splitlines():
        s = ln.strip()
        if s.startswith("```"):
            continue
        if s:
            lines.append(s)
    return "\n".join(lines)


def apply_delta(system, prev_state, reply_text: str) -> str | None:
    """Apply `DELTA:` from `reply_text` onto `prev_state` and return `STATE:\\n<rendered>`.

    Returns None on parse failure (missing DELTA: block or malformed line).
    """
    block = extract_delta_block(reply_text)
    if block is None:
        return None
    dom = system.domain
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return None
    if len(lines) == 1 and lines[0].upper() == "NONE":
        return f"STATE:\n{system.render(prev_state)}"

    st = copy.deepcopy(prev_state)
    if dom == "filesys":
        nodes = st["nodes"]
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            m_del = re.match(r"^DEL\s+(\S+)$", ln, re.IGNORECASE)
            if m_del:
                nodes.pop(m_del.group(1), None)
                continue
            body = re.sub(r"^SET\s+", "", ln, flags=re.IGNORECASE).strip()
            m_d = re.match(r"^d\s+([0-7]{3,4})\s+(\S+)$", body)
            if m_d:
                nodes[m_d.group(2)] = {"t": "d", "mode": int(m_d.group(1), 8)}
                continue
            m_f = re.match(r"^f\s+([0-7]{3,4})\s+(-?\d+)\s+(\S+)$", body)
            if m_f:
                nodes[m_f.group(3)] = {"t": "f", "mode": int(m_f.group(1), 8), "size": int(m_f.group(2))}
                continue
            return None
        return f"STATE:\n{system.render(st)}"

    if dom == "ledger":
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            ln_clean = re.sub(r"^SET\s+", "", ln, flags=re.IGNORECASE).strip()
            m_acct = re.match(r"^([A-Za-z_][\w]*)\s*:\s*bal\s*=\s*(-?\d+)\s+hold\s*=\s*(-?\d+)$", ln_clean)
            if m_acct:
                st["bal"][m_acct.group(1)] = int(m_acct.group(2))
                st["hold"][m_acct.group(1)] = int(m_acct.group(3))
                continue
            m_fee = re.match(r"^fees\s*=\s*(-?\d+)$", ln_clean)
            if m_fee:
                st["fees"] = int(m_fee.group(1))
                continue
            m_clk = re.match(r"^clock\s*=\s*(-?\d+)$", ln_clean)
            if m_clk:
                st["clock"] = int(m_clk.group(1))
                continue
            if ln_clean.startswith("pending="):
                body = ln_clean.split("=", 1)[1].strip()
                pending = []
                if body not in ("(empty)", ""):
                    for item in body.split(";"):
                        mi = re.search(r"due@(-?\d+)\s*\[(.*?)\]", item)
                        if not mi:
                            return None
                        legs = []
                        for leg in mi.group(2).split(","):
                            ml = re.match(r"\s*(\w+)->(\w+):(-?\d+)\s*$", leg)
                            if not ml:
                                return None
                            legs.append([ml.group(1), ml.group(2), int(ml.group(3))])
                        pending.append([int(mi.group(1)), legs])
                st["pending"] = pending
                continue
            return None
        return f"STATE:\n{system.render(st)}"

    if dom == "life":
        h, w = len(st), len(st[0])
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            # Accept `r,c #`, `(r,c) -> #`, `(r, c) #`, `r c #`
            m = re.match(r"^\(?\s*(\d+)\s*[,\s]\s*(\d+)\s*\)?\s*(?:->|:|=)?\s*([#.01])$", ln)
            if not m:
                return None
            r_i, c_i, ch = int(m.group(1)), int(m.group(2)), m.group(3)
            if not (0 <= r_i < h and 0 <= c_i < w):
                return None
            st[r_i][c_i] = 1 if ch in "#1" else 0
        return f"STATE:\n{system.render(st)}"

    if dom == "git":
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            m_del = re.match(r"^DEL\s+(c\d+)$", ln, re.IGNORECASE)
            if m_del:
                st["commits"].pop(m_del.group(1), None)
                continue
            body = re.sub(r"^SET\s+", "", ln, flags=re.IGNORECASE).strip()
            mh = re.match(r"^HEAD=(\w+)\s+next_id=(\d+)$", body)
            if mh:
                st["head"], st["next_id"] = mh.group(1), int(mh.group(2))
                continue
            if body.startswith("branches:"):
                for tok in body.split(":", 1)[1].strip().split():
                    if "=" not in tok:
                        return None
                    b, cid = tok.split("=", 1)
                    st["branches"][b] = cid
                continue
            if body.startswith("work:"):
                for tok in body.split(":", 1)[1].strip().split():
                    if "=" not in tok:
                        return None
                    k, v = tok.split("=", 1)
                    st["work"][k] = int(v)
                continue
            mc = re.match(r"^(c\d+)\s+p=([c\d,-]+)\s*\|\s*(.+)$", body)
            if mc:
                cid, p_raw, f_raw = mc.group(1), mc.group(2), mc.group(3)
                parents = [] if p_raw == "-" else [p.strip() for p in p_raw.split(",") if p.strip()]
                fmap = {}
                for tok in f_raw.strip().split():
                    if "=" not in tok:
                        return None
                    k, v = tok.split("=", 1)
                    fmap[k] = int(v)
                st["commits"][cid] = {"p": parents, "f": fmap}
                continue
            return None
        return f"STATE:\n{system.render(st)}"

    if dom == "sql":
        # Split optional trailing `tx:` section cleanly
        tx_idx = next((i for i, ln in enumerate(lines) if ln.startswith("tx:")), None)
        head_lines = lines if tx_idx is None else lines[:tx_idx]
        for ln in head_lines:
            if ln.upper() == "NONE":
                continue
            m_del = re.match(r"^DEL\s+(?:emp\s+)?(E\d+)$", ln, re.IGNORECASE)
            if m_del:
                st["emps"].pop(m_del.group(1), None)
                continue
            body = re.sub(r"^SET\s+", "", ln, flags=re.IGNORECASE).strip()
            mn = re.match(r"^next_emp=(\d+)$", body)
            if mn:
                st["next_emp"] = int(mn.group(1))
                continue
            md = re.match(r"^dept\s+(D\d+)\s+budget=(-?\d+)\s+bonus=(-?\d+)$", body)
            if md:
                st["depts"][md.group(1)] = {"budget": int(md.group(2)), "bonus": int(md.group(3))}
                continue
            me = re.match(r"^emp\s+(E\d+)\s+dept=(D\d+)\s+lvl=(\d+)\s+sal=(-?\d+)\s+active=([01])$", body)
            if me:
                st["emps"][me.group(1)] = {
                    "dept": me.group(2),
                    "lvl": int(me.group(3)),
                    "sal": int(me.group(4)),
                    "active": int(me.group(5)),
                }
                continue
            return None
        if tx_idx is not None:
            # Parse full rendered main + new tx section via system.parse_state
            main_txt = "\n".join(system._render_tables(st["next_emp"], st["depts"], st["emps"]))
            tx_txt = "\n".join(lines[tx_idx:])
            reparsed = system.parse_state(main_txt + "\n" + tx_txt)
            if reparsed is None:
                return None
            st = reparsed
        return f"STATE:\n{system.render(st)}"

    if dom == "sched":
        for ln in lines:
            if ln.upper() == "NONE":
                continue
            m_del = re.match(r"^DEL\s+(J\d+)$", ln, re.IGNORECASE)
            if m_del:
                st["jobs"].pop(m_del.group(1), None)
                continue
            body = re.sub(r"^SET\s+", "", ln, flags=re.IGNORECASE).strip()
            mh = re.match(r"^tick=(\d+)\s+next_job=(\d+)\s+cap=cpu:(\d+),mem:(\d+)$", body)
            if mh:
                st["tick"], st["next_job"], st["cap_cpu"], st["cap_mem"] = map(int, mh.groups())
                continue
            mj = re.match(
                r"^(J\d+)\s+(WAIT|RUN|DONE|CANC)\s+prio=(\d+)\s+cpu=(\d+)\s+mem=(\d+)\s+"
                r"lock=(none|L\d+)\s+rem=(\d+)\s+deps=([J\d,-]+)$",
                body,
            )
            if mj:
                jid, status, prio, cpu, mem, lock, rem, deps_raw = mj.groups()
                deps = [] if deps_raw == "-" else sorted(d.strip() for d in deps_raw.split(",") if d.strip())
                st["jobs"][jid] = {
                    "status": status, "prio": int(prio), "cpu": int(cpu), "mem": int(mem),
                    "lock": lock, "rem": int(rem), "deps": deps,
                }
                continue
            return None
        return f"STATE:\n{system.render(st)}"

    return None


def make_oracle_delta(system, prev_state, next_state) -> str:
    """Build the exact minimal ground-truth `DELTA:` block between two states (for testing)."""
    dom = system.domain
    out = [MARK_DELTA]
    if dom == "filesys":
        p_nodes, n_nodes = prev_state["nodes"], next_state["nodes"]
        for path in sorted(set(p_nodes) - set(n_nodes)):
            out.append(f"DEL {path}")
        for path in sorted(n_nodes):
            if p_nodes.get(path) != n_nodes[path]:
                nd = n_nodes[path]
                if nd["t"] == "d":
                    out.append(f"SET d {oct(nd['mode'])[2:]} {path}")
                else:
                    out.append(f"SET f {oct(nd['mode'])[2:]} {nd['size']:>4d} {path}")
    elif dom == "ledger":
        for k in sorted(next_state["bal"]):
            if prev_state["bal"].get(k) != next_state["bal"][k] or prev_state["hold"].get(k) != next_state["hold"][k]:
                out.append(f"{k}: bal={next_state['bal'][k]} hold={next_state['hold'][k]}")
        if prev_state["fees"] != next_state["fees"]:
            out.append(f"fees={next_state['fees']}")
        if prev_state["clock"] != next_state["clock"]:
            out.append(f"clock={next_state['clock']}")
        if prev_state.get("pending") != next_state.get("pending"):
            for ln in system.render(next_state).splitlines():
                if ln.startswith("pending="):
                    out.append(ln)
    elif dom == "life":
        for r in range(len(next_state)):
            for c in range(len(next_state[0])):
                if prev_state[r][c] != next_state[r][c]:
                    out.append(f"{r},{c} {'#' if next_state[r][c] else '.'}")
    elif dom == "git":
        if prev_state["head"] != next_state["head"] or prev_state["next_id"] != next_state["next_id"]:
            out.append(f"HEAD={next_state['head']} next_id={next_state['next_id']}")
        if prev_state["branches"] != next_state["branches"]:
            b_str = " ".join(f"{b}={next_state['branches'][b]}" for b in ("main", "dev", "rel", "hot"))
            out.append(f"branches: {b_str}")
        if prev_state["work"] != next_state["work"]:
            w_str = " ".join(f"{k}={next_state['work'][k]}" for k in ("a", "b", "c", "d", "e", "f"))
            out.append(f"work: {w_str}")
        for cid in sorted(set(prev_state["commits"]) - set(next_state["commits"]), key=lambda x: int(x[1:])):
            out.append(f"DEL {cid}")
        for cid in sorted(next_state["commits"], key=lambda x: int(x[1:])):
            if prev_state["commits"].get(cid) != next_state["commits"][cid]:
                c = next_state["commits"][cid]
                p_str = ",".join(c["p"]) if c["p"] else "-"
                f_str = " ".join(f"{k}={c['f'][k]}" for k in ("a", "b", "c", "d", "e", "f"))
                out.append(f"SET {cid} p={p_str} | {f_str}")
    elif dom == "sql":
        if prev_state["next_emp"] != next_state["next_emp"]:
            out.append(f"next_emp={next_state['next_emp']}")
        for d in ("D1", "D2", "D3", "D4"):
            if prev_state["depts"][d] != next_state["depts"][d]:
                out.append(f"dept {d} budget={next_state['depts'][d]['budget']} bonus={next_state['depts'][d]['bonus']}")
        for eid in sorted(set(prev_state["emps"]) - set(next_state["emps"])):
            out.append(f"DEL emp {eid}")
        for eid in sorted(next_state["emps"]):
            if prev_state["emps"].get(eid) != next_state["emps"][eid]:
                e = next_state["emps"][eid]
                out.append(f"emp {eid} dept={e['dept']} lvl={e['lvl']} sal={e['sal']} active={e['active']}")
        if prev_state["tx_stack"] != next_state["tx_stack"]:
            full = system.render(next_state).splitlines()
            tx_i = next(i for i, ln in enumerate(full) if ln.startswith("tx:"))
            out.extend(full[tx_i:])
    elif dom == "sched":
        if any(prev_state[k] != next_state[k] for k in ("tick", "next_job", "cap_cpu", "cap_mem")):
            out.append(
                f"tick={next_state['tick']} next_job={next_state['next_job']} "
                f"cap=cpu:{next_state['cap_cpu']},mem:{next_state['cap_mem']}"
            )
        for jid in sorted(set(prev_state["jobs"]) - set(next_state["jobs"]), key=lambda x: int(x[1:])):
            out.append(f"DEL {jid}")
        for jid in sorted(next_state["jobs"], key=lambda x: int(x[1:])):
            if prev_state["jobs"].get(jid) != next_state["jobs"][jid]:
                j = next_state["jobs"][jid]
                d_str = ",".join(j["deps"]) if j["deps"] else "-"
                out.append(
                    f"SET {jid} {j['status']} prio={j['prio']} cpu={j['cpu']} mem={j['mem']} "
                    f"lock={j['lock']} rem={j['rem']} deps={d_str}"
                )
    if len(out) == 1:
        out.append("NONE")
    return "\n".join(out)
