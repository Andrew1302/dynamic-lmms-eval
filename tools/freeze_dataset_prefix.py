"""Cut N consecutive instances per subtask out of a frozen prepared dataset.

The thinking ablation (15_abl_think) used n=100/task, and its instances are the
first 100 of 10_standard (prefix-stable generation). Subsetting the frozen
10_standard copy, instead of regenerating, keeps every image byte-identical to
what the standard arm saw. Rows keep their order, so a run's doc_id is the
original sample index minus --start (0 for a prefix).

usage: python tools/freeze_dataset_prefix.py <src_dataset_dir> <out_dir> --n 100 --chunk-size 200 [--start 100]
       python tools/freeze_dataset_prefix.py <src_dataset_dir> <out_dir> --all --chunk-size 200   (every row, e.g. a size sweep)
"""

import argparse
import hashlib
import importlib.util
from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_from_disk

_spec = importlib.util.spec_from_file_location(
    "prepare", Path(__file__).resolve().parent / "prepare_dynamic_graph_benchmark.py"
)
_prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prepare)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--n", type=int)
    p.add_argument("--all", action="store_true", help="keep every row (size sweeps number ids across subtasks)")
    p.add_argument("--chunk-size", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()

    src = load_from_disk(args.src)["test"]
    if args.all == (args.n is not None):
        raise SystemExit("give exactly one of --n and --all")
    keep = range(len(src)) if args.all else [
        i for i, rid in enumerate(src["id"]) if args.start <= int(rid.rsplit("_", 1)[1]) < args.start + args.n]
    sub = src.select(keep)

    per_subtask = Counter(rid.rsplit("_", 1)[0] for rid in sub["id"])
    if not args.all and set(per_subtask.values()) != {args.n}:
        raise SystemExit(f"expected {args.n} rows per subtask, got {dict(per_subtask)}")

    out = Path(args.out)
    DatasetDict({"test": sub}).save_to_disk(str(out))
    _prepare._write_chunks(sub, args.chunk_size, out / "chunks")

    # Read back what was written and compare raw (undecoded) image bytes per id.
    src_png = _png_by_id(src)
    written = [load_from_disk(str(out))["test"]]
    written += [load_from_disk(str(c))["test"] for c in sorted((out / "chunks").glob("chunk_*"))]
    for part in written:
        for rid, digest in _png_by_id(part).items():
            if digest != src_png[rid]:
                raise SystemExit(f"image bytes changed for {rid} in {part.cache_files}")
    print(f"{len(sub)} rows ({dict(per_subtask)}) -> {out}; image bytes verified")


def _png_by_id(ds) -> dict[str, str]:
    table = ds.with_format("arrow")[:]
    ids = table.column("id").to_pylist()
    pngs = table.column("image").combine_chunks().field("bytes").to_pylist()
    return {rid: hashlib.sha256(b).hexdigest() for rid, b in zip(ids, pngs)}


if __name__ == "__main__":
    main()
