# task_generator — 任务生成器

每个域一个包，内含：

```
<domain>/
  generator.py   实现 core.interfaces.TaskGenerator：generate(seed, knobs, rule)
  oracle.py      实现 core.interfaces.TransitionSystem：step 为唯一真值来源
  render.py      记法（多版本，notation_ambiguity 轴用）
  rules/*.json   RuleSpec 数据；反事实臂 = 改一行；留出内核放 heldout/
```

`core/` 是公共层：[`interfaces.py`](core/interfaces.py) 定义契约，另有 trace/通道/预算/闸门实现。

## 硬约束（详见 ../doc/lhef-task-spec.md §5）

1. **步数是判分窗口，不是生成参数**——只生成最长轨迹，前缀在判分时切；一条 run = 一整条生存曲线。
2. **规则是数据，oracle 是解释器**——不许硬编码语义。
3. **难度只用 oracle 可算的量定义**——禁止用模型表现反标。
4. **`change_rate` 一等公民**——生成期测量并分层，这是抄写污染的生成期解法。
5. **预算生成期算完**——`tok_per_step` 三档全算。
6. **纯函数、内容寻址**——无网络/时钟/全局随机源；`instance_id` 可重放。

新增一个域的顺序：`oracle.py`（先写第二实现做交叉验证）→ `signature/probe/affordances` → `generator.py` → 九道闸门 → 20 seeds 先导。
