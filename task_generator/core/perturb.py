"""通用状态扰动族：用于闸门 h（签名通道的检出率）。

判分通道够不够用不能靠判断，要靠测量。做法是构造**模型真实会犯的**错误状态，
看廉价通道（签名）是否能把它与真值区分开。漏检率高的通道不允许承担头条判分。

扰动是**结构通用**的（在 JSON 叶子上操作），不需要为每个域单独写：
- flip_one      改一个整数叶子（0/1 翻转，或 ±1）
- swap_sibling  交换**同一父容器内**的两个叶子（网格的行内换位、同目录内换值）
- swap_far      交换不同父容器的两个叶子（跨行交换）
- move_value    把一个非零值搬到一个零位（移动一子 / 挪一笔钱）

其中 swap_sibling 是最关键的一族：任何"按行聚合"的签名对它天然盲。
"""

from __future__ import annotations

import copy
from typing import Any, Callable

Path = tuple


def _walk(node: Any, path: Path = ()) -> list[tuple[Path, Any]]:
    """收集所有 int/bool 叶子及其路径。"""
    out: list[tuple[Path, Any]] = []
    if isinstance(node, bool) or isinstance(node, int):
        return [(path, node)]
    if isinstance(node, list):
        for i, v in enumerate(node):
            out += _walk(v, path + (i,))
    elif isinstance(node, dict):
        for k in sorted(node):
            out += _walk(node[k], path + (k,))
    return out


def _get(state: Any, path: Path) -> Any:
    cur = state
    for p in path:
        cur = cur[p]
    return cur


def _set(state: Any, path: Path, value: Any) -> None:
    cur = state
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = value


def flip_one(state: Any, rng) -> Any | None:
    leaves = _walk(state)
    if not leaves:
        return None
    path, v = rng.choice(leaves)
    st = copy.deepcopy(state)
    if v in (0, 1):
        _set(st, path, 1 - v)
    else:
        _set(st, path, v + rng.choice([-1, 1]))
    return st


def _by_parent(leaves: list[tuple[Path, Any]]) -> dict[Path, list[tuple[Path, Any]]]:
    groups: dict[Path, list[tuple[Path, Any]]] = {}
    for path, v in leaves:
        groups.setdefault(path[:-1], []).append((path, v))
    return groups


def swap_sibling(state: Any, rng) -> Any | None:
    """同一父容器内交换两个**不同值**的叶子——按行聚合的签名对此天然盲。"""
    groups = _by_parent(_walk(state))
    cands = [g for g in groups.values() if len({v for _p, v in g}) > 1]
    if not cands:
        return None
    g = rng.choice(cands)
    for _ in range(20):
        (p1, v1), (p2, v2) = rng.sample(g, 2)
        if v1 != v2:
            st = copy.deepcopy(state)
            _set(st, p1, v2)
            _set(st, p2, v1)
            return st
    return None


def swap_far(state: Any, rng) -> Any | None:
    """跨父容器交换两个不同值的叶子。"""
    groups = _by_parent(_walk(state))
    keys = [k for k, g in groups.items() if g]
    if len(keys) < 2:
        return None
    for _ in range(20):
        k1, k2 = rng.sample(keys, 2)
        (p1, v1) = rng.choice(groups[k1])
        (p2, v2) = rng.choice(groups[k2])
        if v1 != v2:
            st = copy.deepcopy(state)
            _set(st, p1, v2)
            _set(st, p2, v1)
            return st
    return None


def move_value(state: Any, rng) -> Any | None:
    """把一个非零值搬到一个零位（棋子移位 / 金额挪动）。"""
    leaves = _walk(state)
    nz = [(p, v) for p, v in leaves if v not in (0, False)]
    z = [(p, v) for p, v in leaves if v in (0, False)]
    if not nz or not z:
        return None
    (p1, v1) = rng.choice(nz)
    (p2, _v2) = rng.choice(z)
    st = copy.deepcopy(state)
    _set(st, p1, 0 if isinstance(v1, int) else False)
    _set(st, p2, v1)
    return st


FAMILIES: dict[str, Callable[[Any, Any], Any | None]] = {
    "flip_one": flip_one,
    "swap_sibling": swap_sibling,
    "swap_far": swap_far,
    "move_value": move_value,
}


def miss_rates(system, state: Any, rng, n: int = 120) -> dict[str, float]:
    """每个扰动族的漏检率：扰动后签名仍与真值相同的比例。"""
    from .util import canon

    base_sig = system.signature(state)
    base = canon(state)
    out: dict[str, float] = {}
    for name, fn in FAMILIES.items():
        miss = tot = 0
        for _ in range(n):
            bad = fn(state, rng)
            if bad is None or canon(bad) == base:
                continue
            tot += 1
            if system.signature(bad) == base_sig:
                miss += 1
        out[name] = (miss / tot) if tot else float("nan")
    return out
