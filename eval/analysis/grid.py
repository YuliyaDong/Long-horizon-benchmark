"""发布网格的**唯一定义**。分析脚本一律从这里 import，不要再各自抄一份。

在此之前 `cprs.py` / `aggregate.py` / `main_figure.py` 各自硬编码了一份同样的 `GRID`
（三份 md5 相同）。三份副本意味着改网格必须同时改三处，而没有任何东西保证这一点 ——
一旦漏改一处，两张图会画在不同的格上，而它们看起来一样。

## `GRID`：v1，八域各一格，**不要改**

所有已发布的结论都建在它上面（§IX 的八域正式扫、§XVI 的模型画像、`aggregate.py` 的锚定
比较点全部按它取数）。改动其中任何一格都会让新旧结果**不可比而看不出来**。
要加难度档就往 `TIERS` 里加，不要动这里。

## `TIERS`：v2 新增的档位，与 `GRID` **并列**而不是替换

2026-08-13/14 标定出来的、值得入库的档：

- `codetrace/frontier`（`w4b24s200@nv16`，200 步）—— 宽变量池（16 个变量，见
  `VARS_WIDE`）把 ops 指数从 0.46 抬到 1.46，是唯一逃出「旋钮虚」的 codetrace 档。
  **94 条 run 验证**：把 `gpt-5.5`（B50=18）与 `gpt-5.1`/`gpt-5.6-sol`（102/99）分开 5.7 倍。
  ⚠️ 它**分不开**顶部那一对（差 1.03 倍，需要约 17,500 个事件，见 §XXIII）。
- `s5perm/easy` 与 `s5perm/hard` —— s5perm 的深度旋钮**每档乘 7–11 倍**，一步就跨出可用带
  （§XXII），所以细旋钮不是深度而是 `blocks`/`rounds`。这两档在 `gpt-5.5` 上相对默认格
  是 `r = 3.92` 与 `1.67`，**正落在设计目标 2–4 区间**。
  ⚠️ 它们在 `gpt-5.6-sol` 上**不单调**（§XXIV：`blocks2` 对它反而容易）——
  这是「按面板里最弱的模型排档」那条限制的实例，不是 bug。

## 不入库的档（记下来免得重跑）

- `s5perm/w9s150@cascade`：`gpt-5.1` 与 `gpt-5.6-sol` 都在**第 1–2 步**断裂（q=0.31，B50=2）。
  可用带装不下它，别再往这个方向加档。
- `mines` 24×24 中连锁、`mines+event`：**生成失败**（守恒关系，连锁也消耗格子）。
- `filesys`：没有 `event` 实现。
"""

from __future__ import annotations

# 域 -> (格名, 窗口步数)
GRID: dict[str, tuple[str, int]] = {
    "codetrace": ("w2b8s200", 200),
    "ledger": ("w4s150+defer", 150),
    "s5perm": ("w8s150@cascade", 150),
    "mines": ("w2s150@20x20", 150),
    "weiqi": ("w2s200@n17", 200),
    "othello": ("w2s150@16x16", 150),
    "life": ("w2s48@12x12d30", 48),
    "filesys": ("w2s120@n30", 120),
}

# 域 -> 档名 -> (格名, 窗口步数)。`base` 一律指向 `GRID` 里那一格。
TIERS: dict[str, dict[str, tuple[str, int]]] = {
    "codetrace": {
        "base": GRID["codetrace"],
        "frontier": ("w4b24s200@nv16", 200),
    },
    "s5perm": {
        "easy": ("w8s150@cascade,rounds1", 150),
        "base": GRID["s5perm"],
        "hard": ("w8s150@cascade,blocks2", 150),
    },
}

# 判定为不可用的格：名字 -> 原因。留在这里是为了**不被重跑**。
REJECTED: dict[str, str] = {
    "s5perm/w9s150@cascade": "两个模型都在第 1–2 步断裂（q=0.31，B50=2），跨出可用带",
    "mines/24x24-cascade": "生成失败：连锁也消耗格子，守恒关系不允许",
    "mines/+event": "生成失败：事件同样消耗格子",
    "filesys/+event": "没有 event 实现",
}

MIN_RUNS = 12       # 少于这么多条 run 的 (格, 模型) 不进任何汇总
