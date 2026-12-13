#!/usr/bin/env python3
"""GPT family vertical scaling pool: size/generation ladder + thinking-effort ladder."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

INSTANCES = [
    ("life", "w1s48", 1003, "i0"),
    ("life", "w1s48", 1007, "i1"),
    ("life", "w1s48", 1011, "i2"),
    ("ledger", "w4s150+defer", 1000, "s1000"),
    ("ledger", "w4s150+defer", 1001, "s1001"),
    ("ledger", "w4s150+defer", 1002, "s1002"),
    ("filesys", "w6s48@batch12", 1000, "s1000"),
    ("filesys", "w6s48@batch12", 1001, "s1001"),
    ("filesys", "w6s48@batch12", 1002, "s1002"),
]

# Ordered cheapest/fastest first so full curves appear progressively
CONDITIONS = [
    # Thinking effort sweep on gpt-6.1-sol
    ("gpt-6.1-sol-low", "gpt-6.1-sol", "low"),
    ("gpt-6.1-sol-medium", "gpt-6.1-sol", "medium"),
    ("gpt-6.1-sol-high", "gpt-6.1-sol", "high"),
    ("gpt-6.1-sol-max", "gpt-6.1-sol", "max"),
    # Same-generation size ladder (top effort = xhigh)
    ("gpt-5.4-nano-xhigh", "gpt-5.4-nano", "xhigh"),
    ("gpt-5.4-mini-xhigh", "gpt-5.4-mini", "xhigh"),
    ("gpt-5.4-xhigh", "gpt-5.4", "xhigh"),
    # Next-generation ladder (top effort = max)
    ("gpt-6-luna-max", "gpt-6-luna", "max"),
    ("gpt-6.2-sol-max", "gpt-6.2-sol", "max"),
]


def load_env(env_file: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    if env_file and env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_one(
    task: tuple[str, str, str, str, str, int, str],
    out_root: Path,
    batch_id: str,
    env: dict[str, str],
) -> str:
    tag, model, effort, domain, cell, seed, label = task
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{domain}-{cell}-{label}.jsonl"
    out_log = out_dir / f"{domain}-{cell}-{label}.log"

    if out_jsonl.exists() and out_jsonl.stat().st_size > 0:
        return f"SKIP {tag}/{out_jsonl.name}"

    cmd = [
        sys.executable,
        "scripts/run.py",
        "--domain", domain,
        "--cells", cell,
        "--arms", "hist",
        "--provider", "litellm",
        "--model", model,
        "--effort", effort,
        "--instances", "1",
        "--seed-start", str(seed),
        "--strict-seeds",
        "--max-tokens", "524288",
        "--api-max-tokens", "65536",
        "--stop-at-first-dev",
        "--no-probe",
        "--save-transcript",
        "--heartbeat", "5",
        "--batch-id", batch_id,
        "--out", str(out_jsonl),
    ]
    t0 = time.time()
    with open(out_log, "w") as lf:
        proc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    status = "OK" if proc.returncode == 0 else f"ERR({proc.returncode})"
    return f"{status:8s} {tag:20s} {domain}-{label:5s} ({dt:.0f}s)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--batch-id", default="gpt-family-scaling")
    ap.add_argument("--env-file", type=Path, default=None)
    args = ap.parse_args()

    out_root = REPO / "results" / args.batch_id / "runs"
    env = load_env(args.env_file)
    tasks = [
        (tag, model, effort, domain, cell, seed, label)
        for tag, model, effort in CONDITIONS
        for domain, cell, seed, label in INSTANCES
    ]
    print(
        f"[{time.strftime('%H:%M:%S')}] Starting {len(tasks)} runs with max_workers={args.workers}",
        flush=True,
    )
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, t, out_root, args.batch_id, env) for t in tasks]
        for f in as_completed(futs):
            done += 1
            print(f"[{time.strftime('%H:%M:%S')}] ({done:2d}/{len(tasks)}) {f.result()}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] ALL DONE.", flush=True)


if __name__ == "__main__":
    main()
