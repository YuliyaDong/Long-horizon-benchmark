# GPT-5.6 frontier cell confirmation preregistration v1

Status: **void at preflight; zero confirmation model calls and no lock created**.  The
fail-closed seed check found that ledger seeds 2009, 2013, 2018, and 2025 exceeded gate d's
2× output-headroom requirement at `max_tokens=32768` (required 33,216–33,888).  No seed was
substituted.  The unchanged 30×5 design is versioned as v2 with `max_tokens=65536`; this v1
record remains to document why the frozen launch did not start.

## Frozen design

| field | value |
|---|---|
| model | `gpt-5.6-sol` via Azure Responses |
| cells | `ledger/w4s24+defer,undo,loop`; `weiqi/w4s24` |
| arm / channel | `hist`; exact snapshot |
| inference | high effort, temperature 0, structured output, no probe |
| format policy | `format_retries=0`; a parse failure is a model-output failure |
| design per cell | **30 independent instances × 5 stochastic repetitions = 150 runs** |
| instance seeds | **2000..2029** (calibration used 1000..1002) |
| steps | 24 requested and realized per run |
| evaluator provenance | one frozen `eval_commit` and `config_id` per reported cell |

The design is clustered by instance.  Five repetitions do not count as five independent
tasks: confidence intervals resample the 30 instance clusters and retain all repetitions
inside each sampled cluster.

## Why 30 × 5

The preregistration uses the conservative common design required by the ledger pilot.
Under the planning model (24 steps, H@50=3, instance log-frailty SD 0.6), 30×5 gives:

- ledger-like decreasing hazard (Weibull k=0.7): median H@50 CI width 3 steps,
  0.80 probability of width ≤4, and 0.89 power to detect non-exponential hazard shape;
- weiqi-like increasing hazard (k=1.5): median H@50 CI width 1 step and approximately
  1.00 precision/shape power.

These simulations choose sample size; they are not evidence about the model.  The exact
tables and inputs are content-addressed in `doc/result-manifests/power-*.json`.

## Outcomes and estimands

Primary per-cell outcomes:

1. H@50 and H@90 from the discrete all-correct-prefix survival curve, with 95%
   instance-cluster bootstrap intervals;
2. probability of completing all 24 steps exactly, with a cluster interval.

Required secondary outcomes: normalized exact prefix score, first-deviation distribution,
per-position hazard, recovery rate, parse-failure count, prompt/output/reasoning tokens and
wall time.  No partial-field score is an ability outcome.

No confirmatory cross-domain average is planned.  The two cells have different transition
semantics and are reported separately.

## Missingness and exclusions

- HTTP/network/timeout/provider failures are infrastructure outcomes, are retried by the
  job ledger, and never become model errors.
- Provider content filters are reported and excluded from model-difficulty denominators.
- A successful response whose `state` is missing, malformed or incomplete is a model
  output failure and remains in the denominator.
- Budget exhaustion is reported separately and is not silently converted into an
  incorrect full trajectory.
- Runs are never removed after inspecting their answers.  Any terminal infrastructure
  quarantine requires an explicit reason code.

## Decision rule after confirmation

A cell becomes a frozen release candidate only if it passes all generation gates, has no
unresolved evaluator incompatibility, and its confirmation survival curve is not pinned to
step 0/1 or step 24.  Confirmation results do not trigger replacement by a better-looking
seed subset.  If a cell is at a floor or ceiling, a new task spec is calibrated under a new
preregistration and the present result remains archived.
