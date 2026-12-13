#!/usr/bin/env python3
"""Input-vs-Output & Multi-Turn History Probe.

- Test A (exact failing-step replay): given real failing steps k where steps 1..k-1
  were 100% correct, compare:
    1) A1_only_prev: single step with only S_{k-1} + action a_k
    2) A2_multiturn_hist: full 1..k-1 history as user/assistant multi-turn messages
    3) A3_folded_input: exact same 1..k-1 history folded into a single user prompt
- Test B (single-pass continuous output vs exact same prefix as input prompt):
    1) B1_one_pass: generate STEP 1..STEP N in one continuous output stream
    2) B2_prefix_as_input: move the exact correct generated prefix STEP 1..(k*-1)
       into the input prompt and ask only for STEP k*
    3) B3_only_prev_as_input: ask only for STEP k* from S_{k*-1}
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.grading.channels import MARK_STATE, grade_state
from eval.runner.cases import cases_for_cell
from eval.runner.client import LiteLLMClient
from eval.runner.protocol import Arm, _report_instr

# Real failing steps observed in gpt-6.1-sol low & medium full-history runs
FAILING_CASES = [
    # (effort_name, effort_int, domain, cell, seed, label, k)
    ("low", 1, "life",    "w1s48",         1003, "i0",    33),
    ("low", 1, "life",    "w1s48",         1007, "i1",    17),
    ("low", 1, "life",    "w1s48",         1011, "i2",     4),
    ("low", 1, "ledger",  "w4s150+defer",  1000, "s1000",  8),
    ("low", 1, "ledger",  "w4s150+defer",  1001, "s1001", 13),
    ("low", 1, "ledger",  "w4s150+defer",  1002, "s1002", 11),
    ("low", 1, "filesys", "w6s48@batch12", 1000, "s1000",  6),
    ("low", 1, "filesys", "w6s48@batch12", 1001, "s1001", 28),
    ("low", 1, "filesys", "w6s48@batch12", 1002, "s1002", 21),
    ("med", 2, "life",    "w1s48",         1003, "i0",    32),
    ("med", 2, "life",    "w1s48",         1007, "i1",    18),
    ("med", 2, "life",    "w1s48",         1011, "i2",    33),
    ("med", 2, "ledger",  "w4s150+defer",  1000, "s1000", 19),
    ("med", 2, "ledger",  "w4s150+defer",  1001, "s1001", 37),
    ("med", 2, "ledger",  "w4s150+defer",  1002, "s1002", 55),
    ("med", 2, "filesys", "w6s48@batch12", 1001, "s1001", 28),
]


def load_env(env_file: Path | None) -> None:
    if env_file and env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def build_messages_test_a(sys_obj, tr, k: int, cond: str) -> list[dict]:
    arm = Arm(m="inf", k=1, r="snapshot")
    sys_msg = {
        "role": "system",
        "content": (
            sys_obj.rules_prompt()
            + "\n\nYour task is to maintain the state step by step, following the rules exactly.\n"
            + _report_instr(sys_obj, arm, derive=False)
        ),
    }
    act_k = sys_obj.render_action(None if tr.actions is None else tr.actions[k - 1])

    if cond == "A1_only_prev":
        user = (
            f"Current state:\n{sys_obj.render(tr.states[k - 1])}\n\n"
            f"Next action: {act_k}\n"
            "Output the complete state after applying this one action."
        )
        return [sys_msg, {"role": "user", "content": user}]

    if cond == "A2_multiturn_hist":
        msgs = [sys_msg]
        for t in range(1, k):
            act_t = sys_obj.render_action(None if tr.actions is None else tr.actions[t - 1])
            if t == 1:
                u = (
                    f"Initial state:\n{sys_obj.render(tr.states[0])}\n\n"
                    f"First action: {act_t}\nReport the result after applying it."
                )
            else:
                u = f"Next action: {act_t}"
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": f"{MARK_STATE}\n{sys_obj.render(tr.states[t])}"})
        msgs.append({"role": "user", "content": f"Next action: {act_k}"})
        return msgs

    if cond == "A3_folded_input":
        parts = [f"Initial state:\n{sys_obj.render(tr.states[0])}"]
        for t in range(1, k):
            act_t = sys_obj.render_action(None if tr.actions is None else tr.actions[t - 1])
            parts.append(f"Step {t} action: {act_t}\n{MARK_STATE}\n{sys_obj.render(tr.states[t])}")
        parts.append(f"Now apply Step {k} action: {act_k}\nReport the resulting state after Step {k}.")
        return [sys_msg, {"role": "user", "content": "\n\n".join(parts)}]

    raise ValueError(cond)


def run_test_a(case_cache: dict, model: str, n_resample: int, workers: int) -> list[dict]:
    jobs = [
        (eff_name, eff_int, dom, cell, seed, label, k, cond, rep)
        for eff_name, eff_int, dom, cell, seed, label, k in FAILING_CASES
        for cond in ("A1_only_prev", "A2_multiturn_hist", "A3_folded_input")
        for rep in range(n_resample)
    ]

    def worker(job):
        eff_name, eff_int, dom, cell, seed, label, k, cond, rep = job
        sys_obj, tr = case_cache[(dom, cell, seed)]
        msgs = build_messages_test_a(sys_obj, tr, k, cond)
        cli = LiteLLMClient(model=model, thinking_budget=eff_int, timeout_s=180)
        try:
            rp = cli.chat(msgs, max_tokens=16384)
            ok, info = grade_state(rp.text, sys_obj, tr.states[k], tr.states[k - 1])
            return {
                "eff": eff_name, "domain": dom, "seed": seed, "label": label, "k": k,
                "cond": cond, "rep": rep, "ok": ok,
                "parse_fail": bool(info.get("parse_fail")),
                "prompt_tok": rp.usage.prompt_tok,
                "reasoning_tok": rp.usage.reasoning_tok,
                "cost_usd": rp.usage.cost_usd,
                "error": None,
            }
        except Exception as e:
            return {
                "eff": eff_name, "domain": dom, "seed": seed, "label": label, "k": k,
                "cond": cond, "rep": rep, "ok": False, "parse_fail": False,
                "prompt_tok": 0, "reasoning_tok": 0, "cost_usd": 0.0, "error": repr(e),
            }

    print(f"[Test A] Running {len(jobs)} single-step probe calls ({workers} workers)...", flush=True)
    out = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(worker, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            out.append(f.result())
            if i % 40 == 0 or i == len(jobs):
                print(f"  [Test A] {i}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)
    return out


def parse_one_pass_steps(text: str, n_steps: int) -> dict[int, str]:
    """Extract STEP t: blocks from a single continuous multi-step output."""
    matches = list(re.finditer(r"(?mi)^[ \t]*(?:#+\s*)?STEP\s+(\d+)\s*:?[ \t]*$", text))
    blocks = {}
    for idx, m in enumerate(matches):
        t = int(m.group(1))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        body = re.sub(r"(?m)^```.*$", "", body).strip()
        body = re.sub(r"(?mi)^STATE:\s*", "", body).strip()
        if 1 <= t <= n_steps:
            blocks[t] = body
    return blocks


def run_test_b(case_cache: dict, model: str, n_steps: int, n_resample: int, workers: int) -> dict:
    """Literal single-pass continuous output vs exact same prefix fed as input prompt."""
    instances = [
        ("life",    "w1s48",         1003, "i0"),
        ("life",    "w1s48",         1007, "i1"),
        ("life",    "w1s48",         1011, "i2"),
        ("ledger",  "w4s150+defer",  1000, "s1000"),
        ("ledger",  "w4s150+defer",  1001, "s1001"),
        ("ledger",  "w4s150+defer",  1002, "s1002"),
        ("filesys", "w6s48@batch12", 1000, "s1000"),
        ("filesys", "w6s48@batch12", 1001, "s1001"),
        ("filesys", "w6s48@batch12", 1002, "s1002"),
    ]

    def run_b1(inst):
        dom, cell, seed, label = inst
        sys_obj, tr = case_cache[(dom, cell, seed)]
        acts = "\n".join(
            f"Step {t}: {sys_obj.render_action(None if tr.actions is None else tr.actions[t - 1])}"
            for t in range(1, n_steps + 1)
        )
        msgs = [
            {
                "role": "system",
                "content": (
                    sys_obj.rules_prompt()
                    + "\n\nExecute ALL listed actions sequentially in ONE single response.\n"
                    f"Output the complete resulting state after every step using exact headers `STEP 1:` through `STEP {n_steps}:` "
                    "(each followed immediately by the complete state in the exact same format as Initial state, with no extra explanation)."
                ),
            },
            {
                "role": "user",
                "content": f"Initial state:\n{sys_obj.render(tr.states[0])}\n\nActions:\n{acts}\n\nOutput STEP 1: through STEP {n_steps}: now.",
            },
        ]
        cli = LiteLLMClient(model=model, thinking_budget=2, timeout_s=300)
        rp = cli.chat(msgs, max_tokens=32768)
        blocks = parse_one_pass_steps(rp.text, n_steps)
        step_ok = []
        first_fail = None
        for t in range(1, n_steps + 1):
            b = blocks.get(t)
            if b is None:
                ok = False
            else:
                ok, _ = grade_state(f"{MARK_STATE}\n{b}", sys_obj, tr.states[t], tr.states[t - 1])
            step_ok.append(ok)
            if not ok and first_fail is None:
                first_fail = t
        return {
            "domain": dom, "cell": cell, "seed": seed, "label": label,
            "step_ok": step_ok, "first_fail": first_fail,
            "blocks": blocks,
            "reasoning_tok": rp.usage.reasoning_tok,
            "completion_tok": rp.usage.completion_tok,
            "cost_usd": rp.usage.cost_usd,
        }

    print(f"[Test B1] Running {len(instances)} single-pass {n_steps}-step generations on {model} (medium)...", flush=True)
    b1_res = []
    with ThreadPoolExecutor(max_workers=min(9, workers)) as ex:
        for r in ex.map(run_b1, instances):
            b1_res.append(r)
            pref = (r["first_fail"] - 1) if r["first_fail"] else n_steps
            print(
                f"  [B1] {r['domain']}-{r['label']}: first_fail={r['first_fail']} | prefix={pref}/{n_steps} | rtok={r['reasoning_tok']} | ${r['cost_usd']:.3f}",
                flush=True,
            )

    follow_jobs = [
        (r, r["first_fail"], cond, rep)
        for r in b1_res
        if r["first_fail"] is not None
        for cond in ("B2_prefix_as_input", "B3_only_prev_as_input")
        for rep in range(n_resample)
    ]

    def run_b_follow(job):
        r, k, cond, rep = job
        dom, cell, seed, label = r["domain"], r["cell"], r["seed"], r["label"]
        sys_obj, tr = case_cache[(dom, cell, seed)]
        arm = Arm(m="inf", k=1, r="snapshot")
        sys_msg = {
            "role": "system",
            "content": (
                sys_obj.rules_prompt()
                + "\n\nYour task is to maintain the state step by step, following the rules exactly.\n"
                + _report_instr(sys_obj, arm, derive=False)
            ),
        }
        act_k = sys_obj.render_action(None if tr.actions is None else tr.actions[k - 1])
        if cond == "B2_prefix_as_input":
            acts = "\n".join(
                f"Step {t}: {sys_obj.render_action(None if tr.actions is None else tr.actions[t - 1])}"
                for t in range(1, k + 1)
            )
            prefix_txt = "\n\n".join(f"STEP {t}:\n{r['blocks'][t]}" for t in range(1, k))
            user = (
                f"Initial state:\n{sys_obj.render(tr.states[0])}\n\n"
                f"Actions:\n{acts}\n\n"
                + (f"Completed states so far:\n{prefix_txt}\n\n" if prefix_txt else "")
                + f"Now compute ONLY Step {k} (applying `{act_k}`) and output its complete resulting state."
            )
        else:
            user = (
                f"Current state:\n{sys_obj.render(tr.states[k - 1])}\n\n"
                f"Next action: {act_k}\n"
                "Output the complete state after applying this one action."
            )
        cli = LiteLLMClient(model=model, thinking_budget=2, timeout_s=180)
        rp = cli.chat([sys_msg, {"role": "user", "content": user}], max_tokens=16384)
        ok, info = grade_state(rp.text, sys_obj, tr.states[k], tr.states[k - 1])
        return {
            "domain": dom, "label": label, "k": k, "cond": cond, "rep": rep,
            "ok": ok, "parse_fail": bool(info.get("parse_fail")),
            "reasoning_tok": rp.usage.reasoning_tok, "cost_usd": rp.usage.cost_usd,
        }

    print(f"[Test B2/B3] Running {len(follow_jobs)} prefix-as-input vs only-prev calls ({workers} workers)...", flush=True)
    b_follow = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(run_b_follow, follow_jobs):
            b_follow.append(res)

    b1_clean = [{k: v for k, v in r.items() if k != "blocks"} for r in b1_res]
    return {"b1_one_pass": b1_clean, "b2_b3_follow": b_follow}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--n-resample", type=int, default=5)
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "input-vs-output" / "results.json")
    ap.add_argument("--env-file", type=Path, default=None)
    args = ap.parse_args()

    load_env(args.env_file)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    case_cache = {}
    for dom, cell, seed in {
        ("life", "w1s48", 1003), ("life", "w1s48", 1007), ("life", "w1s48", 1011),
        ("ledger", "w4s150+defer", 1000), ("ledger", "w4s150+defer", 1001), ("ledger", "w4s150+defer", 1002),
        ("filesys", "w6s48@batch12", 1000), ("filesys", "w6s48@batch12", 1001), ("filesys", "w6s48@batch12", 1002),
    }:
        cs = cases_for_cell(dom, cell, 1, seed, strict_seeds=True, gate_output_budget=524288)
        case_cache[(dom, cell, seed)] = (cs[0][1], cs[0][2])

    res_a = run_test_a(case_cache, args.model, args.n_resample, args.workers)
    res_b = run_test_b(case_cache, args.model, args.n_steps, args.n_resample, args.workers)

    args.out.write_text(json.dumps({"test_a": res_a, "test_b": res_b}, indent=2, ensure_ascii=False))
    print(f"Saved all results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
