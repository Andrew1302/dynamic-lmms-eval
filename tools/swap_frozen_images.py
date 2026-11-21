"""Put a frozen dataset's images back into a freshly prepared variant, for the surfaces the
variant does not change.

A render ablation (e.g. node colour) that leaves the disguise untouched still re-renders it,
and today's renderer drifts from the frozen one on a few images. Taking those surfaces from
the frozen dataset keeps them byte-identical to the instances already run. Every swapped row
must match the frozen instance (prompt, answer, seed, graph size) first.

usage: python tools/swap_frozen_images.py <variant_dir> <frozen_dir> <out_dir> --variants disguise --chunk-size 600
"""

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

from datasets import DatasetDict, Image, load_from_disk

_spec = importlib.util.spec_from_file_location(
    "prepare", Path(__file__).resolve().parent / "prepare_dynamic_graph_benchmark.py"
)
_prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prepare)

_SAME = ("prompt", "answer", "seed", "n_vertices", "n_edges")


def _png_by_id(ds) -> dict[str, str]:
    table = ds.with_format("arrow")[:]
    ids = table.column("id").to_pylist()
    pngs = table.column("image").combine_chunks().field("bytes").to_pylist()
    return {rid: hashlib.sha256(b).hexdigest() for rid, b in zip(ids, pngs)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("frozen")
    p.add_argument("out")
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--chunk-size", type=int, required=True)
    args = p.parse_args()

    var = load_from_disk(args.variant)["test"].cast_column("image", Image(decode=False))
    frozen = {r["id"]: r for r in load_from_disk(args.frozen)["test"].cast_column("image", Image(decode=False))}

    def swap(row):
        if row["variant"] not in args.variants:
            return {"image": row["image"]}
        ref = frozen.get(row["id"])
        if ref is None or any(ref[k] != row[k] for k in _SAME):
            sys.exit(f"{row['id']}: not the same instance as the frozen row")
        return {"image": ref["image"]}

    out_ds = var.map(swap, desc="swap").cast_column("image", Image(decode=True))
    out = Path(args.out)
    DatasetDict({"test": out_ds}).save_to_disk(str(out))
    _prepare._write_chunks(out_ds, args.chunk_size, out / "chunks")

    want_frozen = _png_by_id(load_from_disk(args.frozen)["test"])
    want_var = _png_by_id(var)
    for part in [load_from_disk(str(out))["test"]] + [
            load_from_disk(str(c))["test"] for c in sorted((out / "chunks").glob("chunk_*"))]:
        for rid, digest in _png_by_id(part).items():
            from_frozen = rid.split("_")[-2] in args.variants
            if digest != (want_frozen[rid] if from_frozen else want_var[rid]):
                sys.exit(f"{rid}: image bytes not as intended")
    print(f"{len(out_ds)} rows -> {out}; frozen images on {args.variants}, verified")


if __name__ == "__main__":
    main()
