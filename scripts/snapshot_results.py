#!/usr/bin/env python3
"""Create an immutable, content-addressed inventory of local result artifacts.

``results/`` is intentionally git-ignored, so every experiment batch needs a
small manifest that records exactly which raw files existed at a checkpoint.
The manifest excludes itself and contains no credentials or environment dump.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_paths(root: Path) -> list[Path]:
    """Return the artifact files represented by a file or directory root."""
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        return [root]
    return sorted(path for path in root.rglob("*") if path.is_file())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results", help="result tree relative to repo root")
    ap.add_argument("--out", required=True, help="manifest path relative to repo root")
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    result_root = (ROOT / args.results).resolve()
    out = (ROOT / args.out).resolve()
    try:
        result_root.relative_to(ROOT)
        out.relative_to(ROOT)
    except ValueError as exc:
        raise SystemExit("paths must remain inside the repository") from exc

    files = []
    for path in artifact_paths(result_root):
        if path == out:
            continue
        files.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    payload = {
        "schema_version": 1,
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "result_root": str(result_root.relative_to(ROOT)),
        "file_count": len(files),
        "total_bytes": sum(row["bytes"] for row in files),
        "files": files,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{out.relative_to(ROOT)}: {len(files)} files, {payload['total_bytes']} bytes")


if __name__ == "__main__":
    main()
