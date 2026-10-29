# GPT-5.6 frontier cell confirmation preregistration v2

Status: **frozen before confirmation model calls**.  V1 made zero model calls: its strict
preflight found four preregistered ledger seeds that narrowly failed the 2× output-headroom
gate at 32,768 tokens.  V2 changes only `max_tokens` to 65,536; cells, seeds, model,
sampling design, estimands, missingness policy, and decision rules remain unchanged.

## Frozen design

| field | value |
|---|---|
| model | `gpt-5.6-sol` via Azure Responses |
| cells | `ledger/w4s24+defer,undo,loop`; `weiqi/w4s24` |
| arm / channel | `hist`; exact snapshot |
| inference | high effort, temperature 0, structured output, no probe |
| output budget | **65,536 tokens per call**; generation gate d uses this same budget |
| format policy | `format_retries=0`; a parse failure is a model-output failure |
| design per cell | **30 independent instances × 5 stochastic repetitions = 150 runs** |
| instance seeds | **2000..2029** (calibration used 1000..1002) |
| steps | 24 requested and realized per run |
| seed policy | strict contiguous seeds; any failed gate aborts, never substitute a later seed |
| evaluator provenance | one frozen `eval_commit`, spec hash, difficulty spec ID and `config_id` per cell |

Five repetitions are not five independent tasks.  Confidence intervals resample the 30
instance clusters and retain all repetitions within each sampled cluster.

## Why 30 × 5

The conservative common design was chosen before confirmation.  Under the planning model
(24 steps, H@50=3, instance log-frailty SD 0.6), 30×5 gives ledger-like median H@50 CI width
3 steps (0.80 probability of width ≤4; 0.89 shape power) and weiqi-like median width 1 step.
The simulations choose sample size and are not evidence about the model; inputs and outputs
are content-addressed in `doc/result-manifests/power-*.json`.

## Outcomes and estimands

Primary per-cell outcomes are H@50 and H@90 from the discrete all-correct-prefix survival
curve with 95% instance-cluster bootstrap intervals, plus exact completion probability at
24 steps with a cluster interval.

Required secondary outcomes are normalized exact prefix score, first-deviation distribution,
per-position hazard, recovery rate, parse-failure count, prompt/output/reasoning tokens and
wall time.  Partial-field scores are diagnostic only.  No confirmatory cross-domain average
is planned.

## Missingness and exclusions

- HTTP/network/timeout/provider failures are infrastructure outcomes and may be resumed by
  the job ledger; they never become model errors.
- Provider content filters are reported and excluded from model-difficulty denominators.
- A successful response whose state is missing, malformed or incomplete is a model-output
  failure and remains in the denominator.
- Budget exhaustion is reported separately and is not silently converted into an incorrect
  full trajectory.
- Runs are never removed after inspecting answers; terminal quarantine requires a reason code.

## Decision rule after confirmation

A cell becomes a release candidate only if all generation gates pass, evaluator compatibility
is resolved, and its survival curve is not pinned to step 0/1 or 24.  Results never trigger
replacement by a favorable seed subset.  A floor/ceiling cell remains archived and any new
task spec requires a new calibration and preregistration.
