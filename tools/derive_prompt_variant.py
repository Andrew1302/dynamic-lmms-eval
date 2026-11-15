"""Derive a prompt variant of a frozen prepared dataset, keeping images byte-identical.

Adjacency-list ablation inputs: replace each prompt with the one an earlier
campaign used (--prompts-json, id -> {"prompt": ...}, e.g. the 4B thinkadj run),
so a new model sees the same text on the same frozen images.

--question-points additionally states the disguise question's endpoints in text,
right before the final "A:" (rebuttal condition: graph AND endpoints in text):
  maze      "The green cell is node {u} and the red cell is node {v}."
  route map "The start city is node {s} ({name}) and the end city is node {t} ({name})."
u/v (s/t) come from the paired original prompt of the same instance, which names
them with the adjacency list's node ids; city names are recomputed with the
generator's own sampler from (instance seed, n), exactly as the map drew them.

usage: python tools/derive_prompt_variant.py <src_dataset_dir> <out_dir> --prompts-json f.json
       [--question-points] --chunk-size 200
"""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
from datasets import DatasetDict, Image, load_from_disk

_spec = importlib.util.spec_from_file_location(
    "prepare", Path(__file__).resolve().parent / "prepare_dynamic_graph_benchmark.py"
)
_prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prepare)  # also puts dynamic-dataset on sys.path
from src.benchmark.rendering import latin_america_map as _lam  # noqa: E402

_ENDPOINTS = {
    "directed_connectivity": re.compile(r"from node (\d+) to node (\d+)\?"),
    "shortest_path": re.compile(r"from vertex (\d+) to vertex (\d+)\?"),
}


def _city_names(seed: int, n: int) -> list[str]:
    chosen = _lam._farthest_first(_lam._CITIES, n, np.random.default_rng(seed))
    chosen.sort(key=lambda r: -r[1])
    return [c[0] for c in chosen]


def _points_sentence(row: dict, direct_prompt: str) -> str:
    u, v = _ENDPOINTS[row["task"]].search(direct_prompt).groups()
    if row["task"] == "directed_connectivity":
        return f"The green cell is node {u} and the red cell is node {v}."
    names = _city_names(int(row["seed"]), int(row["n_vertices"]))
    return (f"The start city is node {u} ({names[int(u)]}) and the end city is "
            f"node {v} ({names[int(v)]}).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--prompts-json", required=True)
    p.add_argument("--question-points", action="store_true")
    p.add_argument("--chunk-size", type=int, required=True)
    args = p.parse_args()

    src = load_from_disk(args.src)["test"]
    variant = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    direct = {rid.replace("_direct_", "_disguise_"): variant[rid]["prompt"]
              for rid in variant if "_direct_" in rid}

    def rewrite(row):
        ref = variant[row["id"]]
        if (ref["answer"], int(ref["seed"])) != (row["answer"], int(row["seed"])):
            raise SystemExit(f"{row['id']}: prompt source is a different instance")
        prompt = ref["prompt"]
        if args.question_points and row["variant"] == "disguise" and row["task"] in _ENDPOINTS:
            if not prompt.endswith("\nA:"):
                raise SystemExit(f"{row['id']}: prompt does not end with 'A:'")
            prompt = prompt[: -len("A:")] + _points_sentence(row, direct[row["id"]]) + "\nA:"
        return {"prompt": prompt}

    # Undecoded images pass through map() as raw bytes (no PIL re-encode).
    raw = src.cast_column("image", Image(decode=False))
    out_ds = raw.map(rewrite, desc="prompts").cast_column("image", Image(decode=True))
    out = Path(args.out)
    DatasetDict({"test": out_ds}).save_to_disk(str(out))
    _prepare._write_chunks(out_ds, args.chunk_size, out / "chunks")

    before = _png_by_id(src)
    for part in [load_from_disk(str(out))["test"]] + [
            load_from_disk(str(c))["test"] for c in sorted((out / "chunks").glob("chunk_*"))]:
        for rid, digest in _png_by_id(part).items():
            if digest != before[rid]:
                sys.exit(f"image bytes changed for {rid}")
    print(f"{len(out_ds)} rows -> {out}; images verified unchanged")


def _png_by_id(ds) -> dict[str, str]:
    table = ds.with_format("arrow")[:]
    ids = table.column("id").to_pylist()
    pngs = table.column("image").combine_chunks().field("bytes").to_pylist()
    return {rid: hashlib.sha256(b).hexdigest() for rid, b in zip(ids, pngs)}


if __name__ == "__main__":
    main()
