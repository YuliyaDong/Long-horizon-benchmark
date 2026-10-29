"""token 记账。生成期就算清每步三档通道的开销（spec §5.5）。

用 tiktoken 的 cl100k_base 作为统一标尺。它不等于任何具体模型的分词器，但我们只需要
一个**跨域可比**的常数尺度来执行"预算余量 ≥2×"闸门；模型侧真实用量由 eval/runner
从 API 返回值记账。
"""

from __future__ import annotations

import functools


@functools.lru_cache(maxsize=1)
def _enc():
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # pragma: no cover - 降级路径
        return None


def ntok(text: str) -> int:
    e = _enc()
    if e is None:
        return max(1, len(text) // 4)  # 粗略降级
    return len(e.encode(text))
