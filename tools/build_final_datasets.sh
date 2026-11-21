#!/bin/bash
# Build the final-paper ablation inputs (n=500, maze at 3x) from the frozen 10_standard
# datasets, from the repo root of a deployed checkout:
#   bash tools/build_final_datasets.sh <sweep_edges_src> <sweep_nodes_src>
# Instances 0-99 of every ablation already ran, so only 100-499 are built, plus the
# connectivity disguise of all 500 at 3x. Images come from the frozen datasets wherever the
# ablation does not change them (adjacency-list prompts, colour's disguise); label styles
# change every image and are rendered fresh. Every output is checked against the frozen
# instances (prompt/answer/seed) and its images byte-verified by the tool that wrote it.
set -euo pipefail

F=frozen_datasets
T=frozen_datasets/_build_tmp
W="nice -n 19 .venv/bin/python"
P="$W tools/prepare_dynamic_graph_benchmark.py --seed 42 --edge-style straight --num-workers 8"
ALL="coloring directed_connectivity shortest_path"
mkdir -p "$T"

# id -> {prompt, answer, seed} from a prepared dataset, for derive_prompt_variant.py
export_prompts() {
    $W - "$1" "$2" <<'PY'
import json, sys
from datasets import load_from_disk
ds = load_from_disk(sys.argv[1])["test"].remove_columns("image")
json.dump({r["id"]: {"prompt": r["prompt"], "answer": r["answer"], "seed": r["seed"]} for r in ds},
          open(sys.argv[2], "w", encoding="utf-8"))
PY
}

# A freshly rendered variant must hold exactly the frozen instances (same ids, answers, seeds).
same_instances() {
    $W - "$1" "$2" <<'PY'
import sys
from datasets import load_from_disk
a = {r["id"]: (r["answer"], r["seed"], r["n_vertices"], r["n_edges"])
     for r in load_from_disk(sys.argv[1])["test"].remove_columns("image")}
b = {r["id"]: (r["answer"], r["seed"], r["n_vertices"], r["n_edges"])
     for r in load_from_disk(sys.argv[2])["test"].remove_columns("image") if r["id"] in a}
bad = [k for k in a if b.get(k) != a[k]]
if len(b) != len(a) or bad:
    sys.exit(f"{sys.argv[1]}: {len(bad)} instances differ from {sys.argv[2]} (e.g. {bad[:3]})")
print(f"{sys.argv[1]}: {len(a)} rows, same instances as {sys.argv[2]}")
PY
}

for d in easy medium hard; do
    # Adjacency-list prompts (today's code reproduces the paper's exactly) on frozen images.
    [ -d "$T/adj_$d" ] || $P --tasks $ALL --difficulty "$d" --num-samples 500 --start-index 0 \
        --include-adjacency-matrix --output-dir "$T/adj_$d" > /dev/null
    export_prompts "$T/adj_$d" "$T/adj_$d.json"
    $W tools/derive_prompt_variant.py "$F/10_standard_${d}_from100" "$F/10_standard_${d}_from100_adj" \
        --prompts-json "$T/adj_$d.json" --chunk-size 600
    $W tools/derive_prompt_variant.py "$F/10_standard_${d}_from100" "$F/10_standard_${d}_from100_adjpts" \
        --prompts-json "$T/adj_$d.json" --question-points --chunk-size 600
    $W tools/derive_prompt_variant.py "$F/10_standard_${d}_maze3x" "$F/10_standard_${d}_maze3x_adj" \
        --prompts-json "$T/adj_$d.json" --chunk-size 500
    $W tools/derive_prompt_variant.py "$F/10_standard_${d}_maze3x" "$F/10_standard_${d}_maze3x_adjpts" \
        --prompts-json "$T/adj_$d.json" --question-points --chunk-size 500

    # Label styles change every image: render 100-499, and the connectivity rows of 0-499 for 3x.
    for style in letters none; do
        [ -d "$F/10_standard_${d}_from100_$style" ] || $P --tasks $ALL --difficulty "$d" --num-samples 400 \
            --start-index 100 --label-style "$style" --chunk-size 600 \
            --output-dir "$F/10_standard_${d}_from100_$style" > /dev/null
        same_instances "$F/10_standard_${d}_from100_$style" "$F/10_standard_${d}_from100"
        [ -d "$T/conn_${style}_$d" ] || $P --tasks directed_connectivity --difficulty "$d" --num-samples 500 \
            --start-index 0 --label-style "$style" --output-dir "$T/conn_${style}_$d" > /dev/null
        same_instances "$T/conn_${style}_$d" "$F/10_standard_${d}_maze3x"
        $W tools/derive_hires_disguise.py "$T/conn_${style}_$d" "$F/10_standard_${d}_maze3x_$style" --scale 3 \
            --chunk-size 500 --tasks directed_connectivity --only-tasks --label-style "$style"
    done

    # Node colour leaves the disguise untouched: new originals, frozen disguise images.
    [ -d "$T/color_$d" ] || $P --tasks $ALL --difficulty "$d" --num-samples 400 --start-index 100 \
        --node-color '#F1948A' --output-dir "$T/color_$d" > /dev/null
    same_instances "$T/color_$d" "$F/10_standard_${d}_from100"
    $W tools/swap_frozen_images.py "$T/color_$d" "$F/10_standard_${d}_from100" "$F/10_standard_${d}_from100_color" \
        --variants disguise --chunk-size 600
done

# Size sweeps: the paper's datasets, mazes redrawn at 3x from each row's seed and node count.
$W tools/derive_hires_disguise.py "$1" "$F/sweep_edges_maze3x" --scale 3 --chunk-size 500 \
    --tasks directed_connectivity --only-tasks --node-count-from-row
$W tools/derive_hires_disguise.py "$2" "$F/sweep_nodes_maze3x" --scale 3 --chunk-size 500 \
    --tasks directed_connectivity --only-tasks --node-count-from-row
echo BUILD_DONE
