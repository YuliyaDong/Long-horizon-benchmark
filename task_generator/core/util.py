"""canonical JSON / 哈希 / instance_id / 受控 RNG。"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, is_dataclass
from typing import Any


def canon(obj: Any) -> str:
    """canonical JSON：排序键、无多余空格、确保跨版本稳定。"""
    if is_dataclass(obj) and not isinstance(obj, type):
        obj = asdict(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(s: str | bytes) -> str:
    if isinstance(s, str):
        s = s.encode()
    return hashlib.sha256(s).hexdigest()


def instance_id(domain: str, version: str, seed: int, knobs: Any, rule: Any) -> str:
    payload = "|".join([domain, version, str(seed), canon(knobs), canon(rule)])
    return f"{domain}/{version}/{sha256(payload)[:12]}"


def rng_for(seed: int, *tags: str) -> random.Random:
    """从 (seed, tags) 派生独立随机流——禁止使用全局随机源。"""
    h = sha256(f"{seed}|" + "|".join(tags))
    return random.Random(int(h[:16], 16))


def gradable_of(system, state):
    """可判分投影，带回退。

    Protocol 里的默认实现不会被鸭子类型的域继承，所以统一走这个helper：
    域显式定义了 gradable 就用它（扫雷把显示数字纳入判分），否则恒等。
    """
    fn = getattr(system, "gradable", None)
    return fn(state) if callable(fn) else state
