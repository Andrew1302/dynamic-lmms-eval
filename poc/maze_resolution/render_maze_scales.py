"""Maze-resolution PoC: the connectivity rows of a frozen dataset, with the disguise maze
redrawn at several scales (cell_px x k). Original-surface rows keep their frozen bytes.

Each instance's graph is regenerated from its stored seed, its gold re-solved, and its 1x
redraw compared with the frozen image, so the only change across scales is resolution.

usage: python poc/maze_resolution/render_maze_scales.py <frozen_dataset_dir> <difficulty> --scales 1 2 3 4
writes poc/maze_resolution/data/x<k>/<difficulty>/ (HF dataset + chunks/) and
poc/maze_resolution/manifests/x<k>_<difficulty>.sha256 (paths relative to the dataset dir).
"""

import argparse
import dataclasses
import hashlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from datasets import DatasetDict, Image, load_from_disk
from PIL import Image as PILImage

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("prepare", _REPO / "tools" / "prepare_dynamic_graph_benchmark.py")
_prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prepare)  # also puts dynamic-dataset on sys.path
from src.benchmark import get_all_tasks  # noqa: E402
from src.benchmark.rendering import RenderConfig  # noqa: E402

_TASK = "directed_connectivity"
_HERE = Path(__file__).resolve().parent
_CHUNK_SIZE = 200
_TOKEN_PX = 32  # Qwen3.5: one visual token per 32x32 px


def _png(img: PILImage.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_manifest(dataset_dir: Path, manifest: Path) -> None:
    files = sorted(p for p in dataset_dir.rglob("*") if p.is_file() and not p.name.endswith(".lock"))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dataset_dir).as_posix()}" for p in files]
    manifest.write_text("\n".join(lines) + "\n", newline="\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("difficulty")
    p.add_argument("--scales", type=int, nargs="+", required=True)
    args = p.parse_args()

    task = get_all_tasks()[_TASK]()
    raw = load_from_disk(args.src)["test"].cast_column("image", Image(decode=False))
    rows = raw.filter(lambda r: r["task"] == _TASK)
    frozen_png = dict(zip(rows["id"], (r["bytes"] for r in rows["image"])))

    mazes = {}
    for row in rows:
        if row["variant"] != "disguise":
            continue
        G = task.sample_graph(np.random.default_rng(int(row["seed"])), row["difficulty"], node_count=None)
        if task.solve(G) != row["answer"]:
            sys.exit(f"{row['id']}: regenerated gold {task.solve(G)} != stored {row['answer']}")
        obj = task.disguise(G, int(row["seed"]), RenderConfig())
        frozen = np.asarray(PILImage.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")).astype(int)
        redraw = np.asarray(obj.render().convert("RGB")).astype(int)
        if redraw.shape != frozen.shape or np.abs(redraw - frozen).max() != 0:
            sys.exit(f"{row['id']}: 1x redraw differs from the frozen image")
        mazes[row["id"]] = obj
    print(f"{args.difficulty}: {len(mazes)} mazes regenerated, gold and 1x redraw identical to frozen")

    (_HERE / "manifests").mkdir(exist_ok=True)
    for k in args.scales:
        def rewrite(row):
            if row["id"] not in mazes or k == 1:
                return {"image": row["image"]}
            obj = mazes[row["id"]]
            return {"image": {"bytes": _png(dataclasses.replace(obj, cell_px=obj.cell_px * k).render()), "path": None}}

        out_ds = rows.map(rewrite, desc=f"x{k}").cast_column("image", Image(decode=True))
        out = _HERE / "data" / f"x{k}" / args.difficulty
        DatasetDict({"test": out_ds}).save_to_disk(str(out))
        _prepare._write_chunks(out_ds, _CHUNK_SIZE, out / "chunks")

        tbl = load_from_disk(str(out))["test"].with_format("arrow")[:]
        written = dict(zip(tbl.column("id").to_pylist(), tbl.column("image").combine_chunks().field("bytes").to_pylist()))
        changed = {i for i in written if written[i] != frozen_png[i]}
        expected = set(mazes) if k > 1 else set()
        if changed != expected:
            sys.exit(f"x{k}: changed rows {len(changed)} != expected {len(expected)}")
        sizes = [PILImage.open(io.BytesIO(written[i])).size[0] for i in sorted(mazes)]
        toks = [(s // _TOKEN_PX) ** 2 for s in sizes]
        _write_manifest(out, _HERE / "manifests" / f"x{k}_{args.difficulty}.sha256")
        print(f"x{k} {args.difficulty}: {len(out_ds)} rows, maze width {min(sizes)}-{max(sizes)} px, "
              f"~{min(toks)}-{max(toks)} visual tokens")


if __name__ == "__main__":
    main()
