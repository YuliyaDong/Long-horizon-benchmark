"""Crash-safe, deduplicating storage for evaluation jobs and result rows."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from task_generator.core.util import canon, sha256
from .result_schema import validate_result_row


TERMINAL = {"complete", "terminal_model_filter", "quarantined_infra"}


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_key(
    *,
    batch_id: str | None,
    instance_id: str,
    arm_id: str,
    rep: int,
    config_id: str,
    record_kind: str = "trajectory",
    position: int | None = None,
) -> str:
    payload = {
        "record_kind": record_kind,
        "batch_id": batch_id,
        "instance_id": instance_id,
        "arm_id": arm_id,
        "position": position,
        "rep": int(rep),
        "config_id": config_id,
    }
    return sha256(canon(payload))[:20]


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


class RunStore:
    """One atomic artifact and one state record per stable run key.

    The user-facing JSONL is rebuilt from artifacts after every commit, so a
    retry replaces its previous failed attempt instead of appending a duplicate.
    Store internals live under ``.runstore/`` and therefore do not match normal
    ``raw/*.jsonl`` analysis globs.
    """

    def __init__(self, output: Path | str):
        self.output = Path(output)
        self.root = self.output.parent / ".runstore" / self.output.name
        self.artifacts = self.root / "artifacts"
        self.jobs = self.root / "jobs"
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.jobs.mkdir(parents=True, exist_ok=True)
        self._import_existing()

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def _job_path(self, run_key: str) -> Path:
        return self.jobs / f"{run_key}.json"

    def _artifact_path(self, run_key: str) -> Path:
        return self.artifacts / f"{run_key}.json"

    def state(self, run_key: str) -> dict | None:
        path = self._job_path(run_key)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def should_run(self, run_key: str) -> bool:
        state = self.state(run_key)
        if state is None or state.get("status") == "retryable_infra":
            return True
        if state.get("status") == "running":
            return not _pid_alive(state.get("owner_pid"))
        return False

    def mark_running(self, run_key: str, metadata: dict[str, Any]) -> int:
        previous = self.state(run_key)
        if previous and previous.get("status") in TERMINAL:
            raise ValueError(f"run {run_key} is already terminal: {previous['status']}")
        attempts = list((previous or {}).get("attempts") or [])
        attempt = len(attempts) + 1
        attempts.append({"attempt": attempt, "started_at": utcnow(), "owner_pid": os.getpid()})
        state = {
            "schema_version": 1,
            "run_key": run_key,
            "status": "running",
            "owner_pid": os.getpid(),
            "attempt_count": attempt,
            "updated_at": utcnow(),
            "metadata": metadata,
            "attempts": attempts,
        }
        _atomic_text(self._job_path(run_key), json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        self._rebuild_ledger()
        return attempt

    def commit(self, run_key: str, row: dict, *, status: str) -> None:
        if status not in TERMINAL | {"retryable_infra"}:
            raise ValueError(f"unsupported job status: {status}")
        state = self.state(run_key)
        if state is None or state.get("status") != "running":
            raise ValueError(f"run {run_key} must be running before commit")
        row = dict(row)
        validate_result_row(row)
        row["run_key"] = run_key
        row["attempt_count"] = int(state["attempt_count"])
        artifact_text = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        _atomic_text(self._artifact_path(run_key), artifact_text)

        attempts = list(state.get("attempts") or [])
        attempts[-1].update(
            finished_at=utcnow(),
            outcome=status,
            error=row.get("error"),
        )
        state.update(
            status=status,
            owner_pid=None,
            updated_at=utcnow(),
            attempts=attempts,
            artifact_sha256=sha256(artifact_text),
        )
        _atomic_text(self._job_path(run_key), json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        self._rebuild_output()
        self._rebuild_ledger()

    def _rebuild_output(self) -> None:
        rows = []
        for path in sorted(self.artifacts.glob("*.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        rows.sort(
            key=lambda row: (
                str(row.get("category") or row.get("domain")),
                str(row.get("cell")),
                str(row.get("instance_id")),
                int(row.get("position") or 0),
                str(row.get("arm") or row.get("record_kind")),
                int(row.get("rep") or 0),
            )
        )
        _atomic_text(
            self.output,
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        )

    def _rebuild_ledger(self) -> None:
        states = [json.loads(path.read_text(encoding="utf-8")) for path in self.jobs.glob("*.json")]
        states.sort(key=lambda state: state["run_key"])
        _atomic_text(
            self.root / "jobs.jsonl",
            "".join(json.dumps(state, ensure_ascii=False, sort_keys=True) + "\n" for state in states),
        )

    def _import_existing(self) -> None:
        """Import an append-only JSONL once, preserving resume compatibility."""
        if any(self.artifacts.glob("*.json")) or not self.output.exists():
            return
        for line in self.output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            run_key = row.get("run_key") or make_run_key(
                batch_id=row.get("batch_id"),
                instance_id=str(row["instance_id"]),
                arm_id=str(row.get("arm") or row.get("record_kind") or "trajectory"),
                rep=int(row.get("rep", 0)),
                config_id=str(row.get("config_id", "legacy")),
                record_kind=str(row.get("record_kind") or "trajectory"),
                position=row.get("position"),
            )
            row["run_key"] = run_key
            row.setdefault("attempt_count", 1)
            _atomic_text(
                self._artifact_path(run_key),
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n",
            )
            status = (
                "terminal_model_filter"
                if row.get("completion_status") == "filtered"
                or "content_filter" in str(row.get("error") or "").lower()
                else "retryable_infra"
                if row.get("error")
                else "complete"
            )
            state = {
                "schema_version": 1,
                "run_key": run_key,
                "status": status,
                "owner_pid": None,
                "attempt_count": int(row.get("attempt_count", 1)),
                "updated_at": utcnow(),
                "metadata": {"imported": True},
                "attempts": [{"attempt": 1, "outcome": status, "imported": True}],
            }
            _atomic_text(self._job_path(run_key), json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        self._rebuild_output()
        self._rebuild_ledger()
