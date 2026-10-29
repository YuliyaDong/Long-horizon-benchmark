"""oracle 轨迹容器。

存 gzip JSON（spec 原写 .npz；改为 .json.gz 以保持域无关：状态是 JSON 原生结构，
不同域形状差异很大，统一走 JSON 更简单且可读）。trace 不入 git，由 seed 逐位重放。
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .util import canon, sha256


@dataclass
class Trace:
    domain: str
    instance_id: str
    states: list[Any]  # S_0 .. S_steps
    actions: list[Any] | None
    changed: list[int]  # changed[i] = S_i -> S_{i+1} 的变更字段数

    @property
    def steps(self) -> int:
        return len(self.states) - 1

    def digest(self) -> str:
        return sha256(canon({"s": self.states, "a": self.actions}))

    def save(self, root: Path) -> Path:
        p = root / (self.instance_id.split("/")[-1] + ".json.gz")
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            json.dump(
                {
                    "domain": self.domain,
                    "instance_id": self.instance_id,
                    "states": self.states,
                    "actions": self.actions,
                    "changed": self.changed,
                },
                f,
            )
        return p

    @classmethod
    def load(cls, path: Path) -> "Trace":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["domain"], d["instance_id"], d["states"], d["actions"], d["changed"])
