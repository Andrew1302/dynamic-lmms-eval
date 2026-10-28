#!/bin/bash
# =============================================================================
# Google GraphQA runner (baharef/GraphQA, text-only).
#
# Same decision layer as the dynamic graph benchmark: prompting/plan.py resolves
# the model, window and generation budget for PROMPT_ID. There is no dataset to
# prepare; lmms-eval reads the HF dataset directly.
#
# Required env vars:
#   MODEL_PRETRAINED   HF identifier
#   JOB_NAME           Logical job id; drives ./logs/$JOB_NAME
# Optional:
#   LIMIT              Rows per GraphQA config (default: all of them)
#   GRAPHQA_START      First zero_shot_test row of each config (default 0)
#   PROMPT_ID          prompt template (default direct_v1); see prompting/
#   THINKING           1 enables the model's native reasoning mode
#   GRAPHQA_TASKS      lmms-eval task or group names (default: the whole group)
#   MAIN_PROCESS_PORT  accelerate port; distinct per job when two share a box
# =============================================================================

set -euo pipefail

: "${MODEL_PRETRAINED:?MODEL_PRETRAINED is required}"
: "${JOB_NAME:?JOB_NAME is required}"
: "${LIMIT:=}"
: "${GRAPHQA_START:=0}"
: "${PROMPT_ID:=direct_v1}"
: "${THINKING:=0}"
: "${GRAPHQA_TASKS:=google_graphqa}"

# Reaches the task hooks through the environment, as for the benchmark.
export PROMPT_ID GRAPHQA_START

PLAN_ARGS=(
    --pretrained "$MODEL_PRETRAINED"
    --thinking "$THINKING"
    --job-name "$JOB_NAME"
    --prompt-id "$PROMPT_ID"
    --lmms-tasks "$GRAPHQA_TASKS"
)
mapfile -t LMMS_ARGS < <(python -m prompting.plan "${PLAN_ARGS[@]}" --format argv)
while IFS='=' read -r _k _v; do
    [ -n "$_k" ] && export "$_k=$_v"
done < <(python -m prompting.plan "${PLAN_ARGS[@]}" --format env)

echo "[graphqa] job=$JOB_NAME pretrained=$MODEL_PRETRAINED prompt=$PROMPT_ID start=$GRAPHQA_START limit=${LIMIT:-all} tasks=$GRAPHQA_TASKS"
echo "[graphqa]   plan: ${LMMS_ARGS[*]}"

accelerate launch --num_processes=1 --main_process_port="${MAIN_PROCESS_PORT:-12346}" -m lmms_eval \
    "${LMMS_ARGS[@]}" ${LIMIT:+--limit "$LIMIT"}

# cli_evaluate catches exceptions and still returns 0; trust only written samples.
if [ "$(find "./logs/${JOB_NAME}" -name '*_samples_*.jsonl' 2>/dev/null | wc -l)" -eq 0 ]; then
    echo "[graphqa] lmms-eval exited 0 but wrote no samples" >&2
    exit 1
fi
echo "[graphqa] done; results under ./logs/${JOB_NAME}"
