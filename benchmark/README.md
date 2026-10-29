# benchmark — 题库（生成产物）

按类别分子目录，目录名与 `task_generator` 的包名可以不同，`domain` 字段是唯一权威。

```
<category>/
  instances.jsonl   每行一个 TaskInstance 元数据（入库）
  traces/           oracle 全状态轨迹（**不入库**，由 seed 重放）
  MANIFEST.json     generator 版本 + seed 清单 + 闸门报告摘要
```

| 类别 | 说明 | 污染风险 |
|---|---|---|
| `life` | 生命游戏，自治系统，判别力最高（每步变更格多） | 无 |
| `ledger` | 账本/库存：交易流 + 派生不变量。与生产语义同构，头条候选 | 无 |
| `filesys` | 迷你文件系统 + 命令流；工具在环漂移设定。**纯 Python 模拟，不用 docker** | 无 |
| `codetrace` | 代码/SQL 执行追踪 | 中 |
| `mines` | flood-fill 连锁；点击点选择即 change_rate 旋钮 | 无 |
| `othello` | 射线翻转，后果隐含度满分 | 低 |
| `weiqi` | 长 trace 之王，但每步仅变 1–2 点位 ⇒ 稀疏变更对照域；需外部 SGF 语料 | **高** |
| `s5perm` | S₅ 置换三外衣 + 可解对照（奇偶/计数），复杂度二分 | 无 |

题库不手写、不外购：全部由 `task_generator` 生成并过九道闸门（`traces/` 缺失时用 seed 重放）。唯一例外是 `weiqi` 的真实棋谱 split，语料流水线见 ../doc/lhef-task-spec.md §8.1。
