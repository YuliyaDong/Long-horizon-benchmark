# tests — 九道闸门与回归

每个生成实例都要过（详见 ../doc/lhef-task-spec.md §7），不过即丢：

| 闸门 | 检查 | 失败含义 |
|---|---|---|
| a 确定性 | 同 seed 重放两次逐位相同，匹配 `trace_sha256` | 生成器不纯 |
| b oracle 正确性 | 与第二个独立实现在 >=1e4 随机轨迹上比对 | 真值错，结论全废 |
| c 抄写基线 | `copy_forward_survives <= 1` | 题可被"抄上一步"刷分 |
| d 预算 | 目标步数下三档通道余量 >= 2x | 测到的是打字长度 |
| e 无捷径 | GoL/黑白棋周期与静物检测；代码域闭式解检测；扫雷退化检测 | 步数免费送 |
| f 变更率 | `mean_changed_fields` 在目标带内且 `min_changed_fields > 0` | 存在"什么都没变"的步 |
| g 不变量 | 全程 `invariants()` 成立 | oracle/生成器有 bug |
| h 检出率 | 头条通道对结构化扰动的漏检率 <=5% | 判分通道看不见真实错误 |
| i 解析往返 | `parse_state(render(s)) == gradable(s)` | 文本格式与状态判分不一致 |

**c 与 e 是最容易漏也最致命的两个。**

另有 golden-seed 回归、判分器对抗用例和动态账本回归。标准入口：

```bash
pytest
```

## 提交前用 `scripts/verify.py`，不要自己 grep 失败行

```bash
python scripts/verify.py            # 全套
python scripts/verify.py -k hazard  # 子集（自动放宽用例数下限）
```

2026-08-05 的一次真实事故：提交门写成 `F=$(grep -c "FAILED|ERROR")` + `[ "$F" -eq 0 ] && git commit`。
被 `pkill` 掉的 pytest 既不打印 FAILED 也不打印 ERROR，于是 `F=0`、门放行，
**一个没跑过测试的提交被推了出去**（日志里留着 `测试 0 个, 失败 0` / `pushed`）。

教训：**「没有打印失败」不等于「通过了」。** 被 kill、超时、collection error、导入失败，
全都不会打印失败行。判据必须是**肯定的**——`verify.py` 用 pytest 的退出码
（0 才是「跑完且全通过」），再加一个用例数下限防 `-k` 打错字把套件筛空。

⚠️ `pyproject.toml` 里已经有 `addopts = "-q"`。再传一个 `-q` 会变成 `-qq`，
**汇总行 `N passed` 会被整个吞掉** —— 所以别指望那行存在，这也是第一版判据打空的原因。
