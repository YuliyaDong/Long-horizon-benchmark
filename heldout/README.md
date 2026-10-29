# heldout — 私有留出内核（不公开）

放不公开的 `RuleSpec` 族与转移内核：另几组 GoL B/S 集合、另一种账本策略、另一组群等。

用途：公开 leaderboard 用公开规则集；论文的**泛化检验**用留出集。一旦步数地平线成为公开指标，
逐步 PRM 训练会直接优化它（SWE-TRACE / StepPO / ScalingInter-RL 已是 2026 主流），留出集 +
滚动重采 + 跨表面域一致性是三道防线。

**本目录内容永不进 git 主仓**（见根 .gitignore）。
