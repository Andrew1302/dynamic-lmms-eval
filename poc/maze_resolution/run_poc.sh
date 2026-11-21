#!/bin/bash
# Maze-resolution PoC runner, from the repo root on one box. Qwen3.5 with thinking on the
# connectivity rows at each maze scale; the original surface runs once, with scale 1.
# Jobs run one after another (they share ./dynamic_graph_benchmark_data); a finished job is
# skipped on re-run.
#
# usage: poc/maze_resolution/run_poc.sh <4b|27b> [scales...]   (default scales: 1 2 3 4)
set -euo pipefail

model="$1"; shift
scales="${*:-1 2 3 4}"
case "$model" in
    4b)  export MODEL_PRETRAINED="Qwen/Qwen3.5-4B" VLLM_MAX_NUM_SEQS_OVERRIDE=64 ;;
    # On 2x24 GiB the bf16 KV holds ~16k tokens (5-7 thinking sequences); fp8 KV
    # roughly triples that (0.97 ran out of memory at runtime). Same setting at every scale.
    27b) export MODEL_PRETRAINED="Qwen/Qwen3.5-27B" VLLM_GPU_UTIL_OVERRIDE=0.92 VLLM_KV_CACHE_DTYPE_OVERRIDE=fp8 ;;
    *)   echo "model must be 4b or 27b" >&2; exit 2 ;;
esac

export THINKING=1 TASKS="directed_connectivity" NUM_SAMPLES=100 CHUNK_SIZE=200
# One window at every scale: the 4x hard maze is ~8.5k visual tokens + 13,312 generated.
export VLLM_MAX_MODEL_LEN_OVERRIDE=24576

mkdir -p logs
for k in $scales; do
    for d in easy medium hard; do
        export DIFFICULTY="$d"
        export DATASET_DIR="./poc/maze_resolution/data/x$k/$d"
        export FROZEN_DATASET_MANIFEST="poc/maze_resolution/manifests/x${k}_$d.sha256"
        export JOB_NAME="poc_maze_x${k}_${d}_qwen35_$model"
        if [ "$k" = 1 ]; then export TASK_VARIANTS="direct disguise"; else export TASK_VARIANTS="disguise"; fi
        if [ -f "logs/$JOB_NAME.done" ]; then echo "skip $JOB_NAME"; continue; fi
        echo "[$(date -Iseconds)] start $JOB_NAME"
        bash examples/models/dynamic_graph_benchmark/run_eval.sh > "logs/$JOB_NAME.log" 2>&1
        touch "logs/$JOB_NAME.done"
        echo "[$(date -Iseconds)] end $JOB_NAME"
    done
done
echo "[$(date -Iseconds)] POC_DONE $model"
