# 6-Domain Unified Leaderboard (2026-12-16)

Unified comparison of 7 frontier reasoning models across all **6 orthogonal domains** of the Long-Horizon Execution Benchmark (`hist` arm, deterministic `g2` grading, `--stop-at-first-dev`).

- **Metric**: Mean error-free prefix completion rate `mean((first_dev - 1) / T)` over the **identical matched 3 seeds** per domain (`1003, 1007, 1011` on `life/w1s48`; `1000, 1001, 1002` on the other 5 domains).
- **Original 3 domains**: `life/w1s48` (48 steps), `ledger/w4s150+defer` (150 steps), `filesys/w6s48@batch12` (48 steps).
- **New 3 domains**: `git/w8s64@batch16` (64 steps, 16 live ops/step), `sql/w8s64@batch16` (64 steps, 16 live ops/step), `sched/w6s64@batch12` (64 steps, 12 ops/step, 3 interleaved tick waves).
- All 63 runs on the 3 new domains completed with **0 infrastructure errors, 0 parse failures, and 0 spec bugs**.

![6-Domain Unified Leaderboard](leaderboard_6games_2026-12-16.png)

## Overall Leaderboard (Matched 3 Seeds)

| Rank | Model | `life` (48) | `ledger` (150) | `filesys` (48) | `git` (64) | `sql` (64) | `sched` (64) | Orig 3 Avg | New 3 Avg | **6-Game Avg** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #1 | **GPT-6.1-sol (max)** | 68.8% | 69.6% | 100.0% | 100.0% | 84.4% | 83.9% | 79.4% | 89.4% | **84.4%** |
| #2 | **Claude-Opus-5-5 (max)** | 97.9% | 30.9% | 74.3% | 100.0% | 100.0% | 93.2% | 67.7% | 97.7% | **82.7%** |
| #3 | **GPT-6.1-sol (high)** | 92.4% | 89.1% | 100.0% | 81.8% | 80.7% | 41.7% | 93.8% | 68.1% | **80.9%** |
| #4 | **GPT-6.2-sol (max)** | 77.8% | 76.0% | 98.6% | 96.9% | 56.2% | 42.7% | 84.1% | 65.3% | **74.7%** |
| #5 | **Gemini-4-Argon (HIGH)** | 100.0% | 42.2% | 100.0% | 100.0% | 68.2% | 36.5% | 80.7% | 68.2% | **74.5%** |
| #6 | **DeepSeek-V4-Pro (high)** | 47.9% | 8.7% | — | 9.4% | 29.7% | 20.3% | 28.3% | 19.8% | **23.2%** *(5/6)* |
| #7 | **GLM-5.3 (max)** | 11.1% | 22.9% | 2.1% | 3.6% | 10.4% | 6.2% | 12.0% | 6.8% | **9.4%** |

## Per-Seed Error-Free Prefix Breakdown (`*` = full pass)

| Model | `life` (48) | `ledger` (150) | `filesys` (48) | `git` (64) | `sql` (64) | `sched` (64) | New-3 Cost (9 runs) |
|---|---|---|---|---|---|---|---:|
| GPT-6.1-sol (max) | `34,42,23` | `94,150*,69` | `48*,48*,48*` | `64*,64*,64*` | `64*,64*,34` | `33,64*,64*` | $16.82 |
| Claude-Opus-5-5 (max) | `45,48*,48*` | `36,66,37` | `48*,11,48*` | `64*,64*,64*` | `64*,64*,64*` | `64*,51,64*` | $97.53 |
| GPT-6.1-sol (high) | `48*,37,48*` | `150*,101,150*` | `48*,48*,48*` | `29,64*,64*` | `64*,64*,27` | `8,8,64*` | $6.27 |
| GPT-6.2-sol (max) | `38,40,34` | `122,88,132` | `48*,46,48*` | `64*,64*,58` | `18,53,37` | `5,13,64*` | $9.66 |
| Gemini-4-Argon (HIGH) | `48*,48*,48*` | `148,11,31` | `48*,48*,48*` | `64*,64*,64*` | `64*,64*,3` | `1,64*,5` | $40.39 |
| DeepSeek-V4-Pro (high) | `15,19,35` | `2,37,0` | — | `0,15,3` | `11,14,32` | `22,9,8` | $6.17 |
| GLM-5.3 (max) | `0,15,1` | `24,45,34` | `0,3,0` | `0,5,2` | `9,2,9` | `1,3,8` | $2.07 |

## Notes & Transparency

1. **Matched 3-seed vs full `n=10` on `life` / `ledger`**: Three models (`Gemini-4-Argon`, `DeepSeek-V4-Pro`, `GLM-5.3`) were previously evaluated on `n=10` seeds for `life/w1s48` and `ledger/w4s150+defer`. The headline table above restricts them to the exact same 3 seeds (`1003, 1007, 1011` and `1000, 1001, 1002`) for apples-to-apples comparison. Their full `n=10` scores are:
   - `Gemini-4-Argon (HIGH)`: `life` 86.2% (vs 100.0% on 3 seeds), `ledger` 29.8% (vs 42.2% on 3 seeds) -> 6-game avg with `n=10` = **70.1%**.
   - `DeepSeek-V4-Pro (high)`: `life` 29.8% (vs 47.9% on 3 seeds), `ledger` 7.3% (vs 8.7% on 3 seeds) -> 5-game avg with `n=10` = **19.3%**.
   - `GLM-5.3 (max)`: `life` 5.0% (vs 11.1% on 3 seeds), `ledger` 12.3% (vs 22.9% on 3 seeds) -> 6-game avg with `n=10` = **6.6%**.
2. **`DeepSeek-V4-Pro (high)` on `filesys/w6s48@batch12`**: Not evaluated (`—`); its overall average is computed over the 5 evaluated domains.
3. **Endpoint correctness**: All OpenAI GPT models (`GPT-6.1-sol max/high`, `GPT-6.2-sol max`) use the fixed `/v1/responses` reasoning endpoint across all 6 domains; `Claude-Opus-5-5 (max)` uses clean sequential runs without rate-limit contamination.
4. **Key takeaways**:
   - **Sharp domain specialization**: `Claude-Opus-5-5 (max)` dominates the 3 new structural/software-engineering domains (**97.7%**), whereas `GPT-6.1-sol` leads on exact multi-account arithmetic (`ledger`, 69.6%–89.1%) and ranks #1 overall at `max` effort (**84.4%** vs Claude's **82.7%**).
   - **Effort scaling on hard coupled tasks**: `GPT-6.1-sol (max)` beats `GPT-6.1-sol (high)` by **+21.3 pp** on the 3 new domains (89.4% vs 68.1%), driven by `+42.2 pp` on `sched` and `+18.2 pp` on `git`.
   - **Clear tier separation across all 6 domains**: Top tier (`GPT-6.1-sol`, `Claude-Opus-5-5`: 80.9%–84.4%) > Mid tier (`GPT-6.2-sol`, `Gemini-4-Argon`: ~74.6%) >> Lower tier (`DeepSeek-V4-Pro`: ~23.2%, `GLM-5.3`: ~9.4%).
