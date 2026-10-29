#!/usr/bin/env bash
# 2026-08-24 实验队列的触发脚本。**设计、样本量与预登记的决策规则见
# doc/experiment-queue-2026-08-24.md** —— 这里只有命令，没有判断。
#
# 用法：
#   bash scripts/queue_2026_08_24.sh --provider tuzi --dry-run      # 只打印命令（无凭证也能验）
#   bash scripts/queue_2026_08_24.sh --provider tuzi --only q1      # 单项
#   bash scripts/queue_2026_08_24.sh --provider tuzi                # Q1 → Q2 → Q3
#
# 为什么要 --dry-run：这一批的两条最贵的命令（Q1a、Q2c）跑起来分别是数小时，
# 而 v43/v44 两整批曾因为漏了 --max-tokens 被输出预算闸门全部跳过 ——
# 先把命令打出来看一眼比跑完再看便宜得多。

set -euo pipefail

PROVIDER=""
ONLY="all"
DRY=0
OUTDIR="results/queue-2026-08-24"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --provider) PROVIDER="$2"; shift 2 ;;
    --only)     ONLY="$2"; shift 2 ;;
    --dry-run)  DRY=1; shift ;;
    --out)      OUTDIR="$2"; shift 2 ;;
    -h|--help)  sed -n '1,20p' "$0"; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

[[ -n "$PROVIDER" ]] || { echo "必须给 --provider（glm / tuzi / azure56 / local_chat）" >&2; exit 2; }

# 凭证检查放在最前面：让它在第一条命令之前失败，而不是在第 40 道题上失败。
if [[ $DRY -eq 0 ]]; then
  case "$PROVIDER" in
    glm)  [[ -n "${GLM_API_KEY:-}${ZHIPU_API_KEY:-}" ]] || { echo "缺 GLM_API_KEY / ZHIPU_API_KEY" >&2; exit 3; } ;;
    tuzi) [[ -n "${TUZI_KEY:-}${OPENAI_API_KEY:-}" ]] || { echo "缺 TUZI_KEY / OPENAI_API_KEY" >&2; exit 3; } ;;
    azure56)
      base="${AZURE_GPT56_BASE_URL:-http://127.0.0.1:9877}"
      curl -sf -o /dev/null --max-time 5 "$base/v1/models" \
        || { echo "azure56 端点不通：$base" >&2; exit 3; } ;;
  esac
fi

mkdir -p "$OUTDIR"

run() {   # run <名字> <命令...>
  local name="$1"; shift
  echo
  echo "=== $name ==="
  printf '%q ' "$@"; echo
  if [[ $DRY -eq 1 ]]; then return 0; fi
  "$@" 2>&1 | tee -a "$OUTDIR/$name.log"
}

want() { [[ "$ONLY" == "all" || "$ONLY" == "$1" || "$ONLY" == "${1%%[a-z]}" ]]; }

# ---------------------------------------------------------------- Q1 审计干净档
# 干净对照 20 条/模型（现有 5 条，Fisher p=0.0476）。注入题按深度截到 10 道 ——
# 注入闸门产出率实测 46–71%，所以 --instances 要比 10 大。
if want q1a; then
  run q1a-audit-sol python scripts/run_audit.py \
    --domain ledger --cell "w4s150+defer" \
    --model gpt-5.6-sol --provider "$PROVIDER" --effort high \
    --depths 20,70,130 --clean-per-instance 1 --instances 20 \
    --seed-start 1000 --max-tokens 32768 --timeout 900 \
    --out "$OUTDIR/q1a-audit-sol.jsonl"
fi

if want q1b; then
  # gpt-5.5 的注入题**不能**压预算：实测要 6,018–15,218 个思考 token。
  run q1b-audit-55-injected python scripts/run_audit.py \
    --domain ledger --cell "w4s150+defer" \
    --model gpt-5.5 --provider "$PROVIDER" --effort high \
    --depths 20,70,130 --clean-per-instance 1 --instances 20 \
    --seed-start 1000 --max-tokens 32768 --timeout 900 \
    --out "$OUTDIR/q1b-audit-55-injected.jsonl"
fi

if want q1c; then
  # 干净对照压到 8,192：测的是「会不会终止」。顶格 + 可见输出 0 = 不终止的证据；
  # 若是 ReadTimeout 且 token 未顶格，则归因传输，8-18 那条结论要降级。
  run q1c-audit-55-clean-8k python scripts/run_audit.py \
    --domain ledger --cell "w4s150+defer" \
    --model gpt-5.5 --provider "$PROVIDER" --effort high \
    --depths "" --clean-per-instance 1 --instances 20 \
    --seed-start 2000 --max-tokens 8192 --timeout 900 \
    --out "$OUTDIR/q1c-audit-55-clean-8k.jsonl"
fi

# ---------------------------------------------------------------- Q2 补跑可判定的对
# 臂必须对齐 minf-k1-rsnapshot（= hist）。并臂会把判定翻掉，见 Q0。
if want q2a; then
  # weiqi/w4s48：库里 30 条实例，此前只用了前 10 条 ⇒ 直接取 10..29，不用扩库。
  for m in gpt-5.4 gpt-5.5; do
    run "q2a-weiqi-w4s48-$m" python scripts/run.py \
      --domain weiqi --cells w4s48 --model "$m" --provider "$PROVIDER" --effort high \
      --arms hist --instances 20 --instance-start 10 --reps 1 \
      --max-tokens 262144 --no-probe --stop-at-first-dev --heartbeat 10 \
      --batch-id "q2a-2026-08-24" --out "$OUTDIR/q2a-weiqi-w4s48.jsonl"
  done
fi

if want q2b; then
  # filesys/w2s120@n30：库里 52 条已全部用过 ⇒ 先把库扩到 80（确定性 seed，本地免费），
  # 再取 52..79。⚠️ 这会改 benchmark/filesys/instances.jsonl（入 git 的文件）。
  run q2b-extend-library python scripts/generate.py \
    --domain filesys --cells "w2s120@n30" --per-cell 80 --seed-start 1000
  for m in gpt-5.4 gpt-5.5; do
    run "q2b-filesys-w2s120-$m" python scripts/run.py \
      --domain filesys --cells "w2s120@n30" --model "$m" --provider "$PROVIDER" --effort high \
      --arms hist --instances 28 --instance-start 52 --reps 1 \
      --max-tokens 524288 --no-probe --stop-at-first-dev --heartbeat 10 \
      --batch-id "q2b-2026-08-24" --out "$OUTDIR/q2b-filesys-w2s120.jsonl"
  done
fi

if want q2c; then
  # s5perm/w8s150@cascade：只补 gpt-5.4 那一侧（sol 已有 124 条实例）。
  run q2c-extend-library python scripts/generate.py \
    --domain s5perm --cells "w8s150@cascade" --per-cell 80 --seed-start 1000
  run q2c-s5perm-cascade-54 python scripts/run.py \
    --domain s5perm --cells "w8s150@cascade" --model gpt-5.4 --provider "$PROVIDER" --effort high \
    --arms hist --instances 30 --instance-start 48 --reps 1 \
    --max-tokens 65536 --no-probe --stop-at-first-dev --heartbeat 10 \
    --batch-id "q2c-2026-08-24" --out "$OUTDIR/q2c-s5perm-cascade.jsonl"
fi

# ---------------------------------------------------------------- Q3 入门档标定
# --instances 3 而不是默认的 1：1 个实例 24 步在 q≈0.002 量级上期望 0.1 次失败，
# 那个区间从地板跨到窗口外 —— calibrate_tier.py 文件头记着这个教训。
# ⚠️ gpt-4.1 / gpt-4o 必须 --effort none（部署不支持 reasoning.effort）。
if want q3a; then
  run q3a-life-entry python scripts/calibrate_tier.py \
    --domain life --tiers w0s20,w0s64,w1s24 \
    --model gpt-4.1 --provider "$PROVIDER" --effort none \
    --instances 3 --horizon 48 --json-out "$OUTDIR/q3a-life-entry.json"
fi

if want q3b; then
  # 入门档是「域 × 模型」的属性：mines 的 w 已经是 1.0，工作量轴到底了，
  # 所以换参照模型问同一个问题。
  for d in mines othello weiqi; do
    case "$d" in
      mines)   tiers="w0s12,w1s20" ;;
      othello) tiers="w0s12,w1s20" ;;
      weiqi)   tiers="w0s16,w1s24" ;;
    esac
    run "q3b-$d-entry" python scripts/calibrate_tier.py \
      --domain "$d" --tiers "$tiers" \
      --model gpt-5.4 --provider "$PROVIDER" --effort high \
      --instances 3 --horizon 48 --json-out "$OUTDIR/q3b-$d-entry.json"
  done
fi

# ---------------------------------------------------------------- 跑完的必做检查
cat <<'NEXT'

=== 跑完先做这三件事，再看数字 ===
1) 批次体检（可用观测不足会**拒绝估计**，别先看结果）：
     python scripts/batch_status.py results/queue-2026-08-24
2) Q2 的判定要用**同臂**口径重算（并臂会翻判定）：
     python scripts/ladder.py --results "results/breakage*.jsonl" "results/queue-2026-08-24/q2*.jsonl" --pairs
3) Q1 的结论按 doc/experiment-queue-2026-08-24.md 的预登记规则读，
   不要看着数字再定阈值。
NEXT
