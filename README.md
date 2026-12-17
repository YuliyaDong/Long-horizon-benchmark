# Long-Horizon Execution Benchmark

A deterministic, multi-step state-tracking benchmark for evaluating long-horizon execution reliability of frontier LLMs across six orthogonal domains:

- **`life`** — Conway's Game of Life (`w1s48`: 8×8 board, 48 steps; dense 2D parallel spatial updates)
- **`ledger`** — Multi-account double-entry ledger with deferred settlement (`w4s150+defer`: 24 accounts, 20 transfer legs/step + deferred queue, 150 steps; exact arithmetic & queued triggers)
- **`filesys`** — POSIX-like nested filesystem with sequential compound commands and `find` filters (`w3s48@batch4`–`w6s48@batch12`: ~42 nodes, 4–12 commands/step, 48 steps; tree paths & sparse edits)
- **`git`** — Mini Git commit DAG & branch merge (`w8s64@batch16` flagship: 4 branches, 6 tracked files, 16 live ops/step across 64 steps; 3-way LCA merge, patch, rebase, squash, amend, cherry-pick, revert, reset, GC)
- **`sql`** — Mini relational database with transactions (`w8s64@batch16` flagship: 16 live ops/step across 64 steps; multi-table `WHERE` filtering, `PAY_BONUS`, `RANK_PROMOTE`, `TRIM_DEPT`, payroll rebalance, `BEGIN`/`SAVEPOINT`/`ROLLBACK TO`/`COMMIT`)
- **`sched`** — Resource & dependency workflow scheduler (`w6s64@batch12` flagship: 12 ops/step with 3 interleaved `TICK` waves across 64 steps; CPU/RAM/lock limits, priority greedy dispatch, DAG prerequisite unblocking, transitive cancellation)

Every task instance is deterministically generated from `(domain, seed, knobs)` and verified by an independent dual-oracle step engine and 9 automated quality gates (`task_generator/core/gates.py`). Grading (`eval/grading/channels.py`, rules `g2`) is 100% programmatic with no LLM judge.

## 6-Domain Unified Leaderboard (Matched 3 Seeds)

Full breakdown, per-seed prefixes, cost table, and `n=10` notes are in [`exports/LEADERBOARD_6GAMES.md`](exports/LEADERBOARD_6GAMES.md) and [`exports/leaderboard_6games_2026-12-16.json`](exports/leaderboard_6games_2026-12-16.json).

![6-Domain Unified Leaderboard](exports/leaderboard_6games_2026-12-16.png)

| Rank | Model | `life` (48) | `ledger` (150) | `filesys` (48) | `git` (64) | `sql` (64) | `sched` (64) | Orig 3 Avg | New 3 Avg | **6-Game Avg** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #1 | **GPT-6.1-sol (max)** | 68.8% | 69.6% | 100.0% | 100.0% | 84.4% | 83.9% | 79.4% | 89.4% | **84.4%** |
| #2 | **Claude-Opus-5-5 (max)** | 97.9% | 30.9% | 74.3% | 100.0% | 100.0% | 93.2% | 67.7% | 97.7% | **82.7%** |
| #3 | **GPT-6.1-sol (high)** | 92.4% | 89.1% | 100.0% | 81.8% | 80.7% | 41.7% | 93.8% | 68.1% | **80.9%** |
| #4 | **GPT-6.2-sol (max)** | 77.8% | 76.0% | 98.6% | 96.9% | 56.2% | 42.7% | 84.1% | 65.3% | **74.7%** |
| #5 | **Gemini-4-Argon (HIGH)** | 100.0% | 42.2% | 100.0% | 100.0% | 68.2% | 36.5% | 80.7% | 68.2% | **74.5%** |
| #6 | **DeepSeek-V4-Pro (high)** | 47.9% | 8.7% | — | 9.4% | 29.7% | 20.3% | 28.3% | 19.8% | **23.2%** *(5/6)* |
| #7 | **GLM-5.3 (max)** | 11.1% | 22.9% | 2.1% | 3.6% | 10.4% | 6.2% | 12.0% | 6.8% | **9.4%** |

## Layout

```text
task_generator/
  core/        # Registry, driver, difficulty metrics, 9 quality gates, mechanisms
  life/        # Game of Life task generator & dual oracle
  ledger/      # Multi-leg ledger + deferred settlement generator & dual oracle
  filesys/     # Nested filesystem + compound batch command generator & dual oracle
  git/         # Mini Git DAG, 3-way LCA merge, cherry-pick, revert & dual oracle
  sql/         # Mini relational DB + savepoint/rollback transactions & dual oracle
  sched/       # Resource/lock/DAG workflow scheduler & dual oracle
benchmark/     # Pre-generated verified instances for all 6 domains
eval/
  grading/     # Deterministic exact-state & g2 multi-state grading
  runner/      # Multi-turn protocol, delta channel (r="delta"), store, and API clients (LiteLLM, Zhipu, DeepSeek, etc.)
  analysis/    # Survival & compatibility helpers
scripts/
  run.py                       # Run models on any domain/cell/arm (hist, win8, oneshot, hist.delta, win8.delta)
  run_gpt_family_pool.py       # Vertical scaling pool (model size/generation + effort ladder)
  run_diag_ablation.py         # 4-arm diagnostic ablation (hist vs win8 vs oneshot vs hist.delta)
  run_input_vs_output_probe.py # Input-vs-output & multi-turn vs single-user-prompt history probe
  generate.py                  # Generate new verified benchmark instances
  rescore.py                   # Re-grade saved runs under current grading rules
  summarize_trajectories.py    # Summarize run logs
  compare.py                   # Paired model comparison
  verify.py                    # Test gate
tests/
  test_benchmark.py         # Core unit & regression tests
```

## Setup

```bash
pip install numpy openai httpx anthropic tiktoken pytest
```

Set the environment variables for whichever provider you use:
- LiteLLM gateway (`--provider litellm`): `LITELLM_API_BASE` and `LITELLM_API_KEY`
- Zhipu direct (`--provider zhipu`): `GLM_API_KEY`
- DeepSeek direct (`--provider deepseek`): `DEEPSEEK_API_KEY`

## Usage

### 1. Run tests

```bash
pytest
```

### 2. Smoke-test the pipeline without API calls

```bash
python scripts/run.py --domain filesys --cells w5s48@batch8 --model mock --p 0.95 --instances 2 --seed-start 1000 --strict-seeds --max-tokens 524288
```

### 3. Run frontier models at each model's maximum reasoning level (`--effort max`)

`LiteLLMClient` automatically handles vendor-specific reasoning endpoints:
- **OpenAI GPT/o-series** (`gpt-6.1-sol`, etc.): routes through `/v1/responses` with `reasoning={"effort": "max"}`
- **Anthropic Claude** (`claude-opus-5-5`, etc.): sends `reasoning_effort="max"` with prompt cache breakpoints (keep concurrency ≤ 1–2 to avoid rate limits)
- **Google Gemini** (`vertex_ai/gemini-4-argon`, etc.): sends `thinkingConfig={"thinkingLevel": "HIGH", "includeThoughts": True}` (clamped to Google's top valid level `HIGH`) and preserves `thought_signatures` across turns
- **Zhipu GLM** (`glm-5.3`, `--provider zhipu`): sends `reasoning_effort="max"` and captures `reasoning_content`
- **DeepSeek** (`deepseek-v4-pro`, `--provider deepseek`): official endpoint with full thinking

Example commands:

```bash
# life (w1s48)
python scripts/run.py --domain life --cells w1s48 --arms hist \
  --provider litellm --model gpt-6.1-sol --effort max \
  --instances 3 --max-tokens 524288 --api-max-tokens 65536 \
  --stop-at-first-dev --no-probe --save-transcript

# ledger (w4s150+defer)
python scripts/run.py --domain ledger --cells w4s150+defer --arms hist \
  --provider litellm --model claude-opus-5-5 --effort max \
  --instances 3 --seed-start 1000 --strict-seeds \
  --max-tokens 524288 --api-max-tokens 65536 \
  --stop-at-first-dev --no-probe --save-transcript

# filesys (w5s48@batch8 or w6s48@batch12)
python scripts/run.py --domain filesys --cells w5s48@batch8 --arms hist \
  --provider litellm --model vertex_ai/gemini-4-argon --effort max \
  --instances 3 --seed-start 1000 --strict-seeds \
  --max-tokens 524288 --api-max-tokens 65536 \
  --stop-at-first-dev --no-probe --save-transcript
```

### 4. Generate new verified instances

```bash
python scripts/generate.py --domain filesys --cells w5s48@batch8 --per-cell 10 --seed-start 1000
```

### 5. Diagnostic ablations & input-vs-output history probe

```bash
# Delta-patch arm (model outputs only DELTA: changed fields; harness patches carried state)
python scripts/run.py --domain filesys --cells w6s48@batch12 --arms hist.delta \
  --provider litellm --model gpt-6.1-sol --effort low --instances 3 --seed-start 1000 --strict-seeds \
  --max-tokens 524288 --api-max-tokens 65536 --stop-at-first-dev --no-probe

# Vertical scaling sweep (supports --effort xhigh for GPT-5.4 family)
python scripts/run_gpt_family_pool.py --workers 10

# 4-arm ablation (win8, oneshot, hist.delta)
python scripts/run_diag_ablation.py --workers 12

# Input-vs-output & multi-turn vs single-user-prompt history probe
python scripts/run_input_vs_output_probe.py --model gpt-6.1-sol --n-resample 5
```
