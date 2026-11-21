"""Re-render the disguise of a frozen dataset at a higher resolution (rebuttal P3).

Same instances, same scene, more pixels: the maze is redrawn with a larger cell_px and
the coloring map is saved at a higher dpi; every other row keeps its frozen bytes.
Each instance's graph is regenerated with its stored seed, its gold re-solved, and its
1x redraw compared with the frozen image, so the only change is resolution.

usage: python tools/derive_hires_disguise.py <src_dataset_dir> <out_dir> --scale 2 --chunk-size 200
       [--tasks directed_connectivity] [--only-tasks] [--label-style letters] [--node-color '#F1948A']
       [--node-count-from-row]
--tasks picks the disguises to re-render; --only-tasks drops every other task's rows.
--label-style / --node-color set the RenderConfig the source dataset was drawn with;
--node-count-from-row regenerates each graph at its stored n_vertices (sweep datasets).
"""

import argparse
import dataclasses
import hashlib
import importlib.util
import io
import sys
from pathlib import Path

import matplotlib.figure
import numpy as np
from datasets import DatasetDict, Image, load_from_disk
from PIL import Image as PILImage

_spec = importlib.util.spec_from_file_location(
    "prepare", Path(__file__).resolve().parent / "prepare_dynamic_graph_benchmark.py"
)
_prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prepare)  # also puts dynamic-dataset on sys.path
from src.benchmark import get_all_tasks  # noqa: E402
from src.benchmark.rendering import RenderConfig  # noqa: E402

RENDERABLE = ("directed_connectivity", "coloring")
_MAP_DPI = 150  # dpi the planar-map renderer saves at

_savefig = matplotlib.figure.Figure.savefig


def _render(task: str, obj, scale: int) -> PILImage.Image:
    if task == "directed_connectivity":
        return dataclasses.replace(obj, cell_px=obj.cell_px * scale).render()

    def savefig(self, *a, **kw):
        if kw.get("dpi") == _MAP_DPI:
            kw["dpi"] = _MAP_DPI * scale
        return _savefig(self, *a, **kw)

    matplotlib.figure.Figure.savefig = savefig
    try:
        return obj.render()
    finally:
        matplotlib.figure.Figure.savefig = _savefig


def _png(img: PILImage.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--scale", type=int, required=True)
    p.add_argument("--chunk-size", type=int, required=True)
    p.add_argument("--tasks", nargs="+", choices=RENDERABLE, default=list(RENDERABLE))
    p.add_argument("--only-tasks", action="store_true")
    p.add_argument("--label-style", default="numeric")
    p.add_argument("--node-color", default=RenderConfig().node_color)
    p.add_argument("--node-count-from-row", action="store_true")
    args = p.parse_args()

    tasks = get_all_tasks()
    cfg = RenderConfig(label_style=args.label_style, node_color=args.node_color)
    report = {"rows": 0, "max_abs_1x": 0, "px_over_32_1x": 0}

    def rewrite(row):
        if row["variant"] != "disguise" or row["task"] not in args.tasks:
            return {"image": row["image"]}
        t = tasks[row["task"]]()
        i = int(row["id"].rsplit("_", 1)[1])
        extra = {"target_chromatic": 2 + i % 3} if row["task"] == "coloring" else {}
        node_count = int(row["n_vertices"]) if args.node_count_from_row else None
        G = t.sample_graph(np.random.default_rng(int(row["seed"])), row["difficulty"], node_count=node_count, **extra)
        if t.solve(G) != row["answer"]:
            sys.exit(f"{row['id']}: regenerated gold {t.solve(G)} != stored {row['answer']}")
        obj = t.disguise(G, int(row["seed"]), cfg)
        frozen = np.asarray(PILImage.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")).astype(int)
        redraw = np.asarray(obj.render().convert("RGB")).astype(int)
        if redraw.shape != frozen.shape:
            sys.exit(f"{row['id']}: 1x redraw {redraw.shape} != frozen {frozen.shape}")
        diff = np.abs(redraw - frozen).max(axis=2)
        report["rows"] += 1
        report["max_abs_1x"] = max(report["max_abs_1x"], int(diff.max()))
        report["px_over_32_1x"] += int((diff > 32).sum())
        return {"image": {"bytes": _png(_render(row["task"], obj, args.scale)), "path": None}}

    raw = load_from_disk(args.src)["test"].cast_column("image", Image(decode=False))
    if args.only_tasks:
        raw = raw.filter(lambda r: r["task"] in args.tasks)
    out_ds = raw.map(rewrite, desc="hires").cast_column("image", Image(decode=True))
    print(f"1x redraw vs frozen over {report['rows']} disguise rows: max |diff| = {report['max_abs_1x']}, "
          f"pixels with |diff|>32 = {report['px_over_32_1x']}")
    out = Path(args.out)
    DatasetDict({"test": out_ds}).save_to_disk(str(out))
    _prepare._write_chunks(out_ds, args.chunk_size, out / "chunks")

    def png_by_id(ds):
        tbl = ds.with_format("arrow")[:]
        return dict(zip(tbl.column("id").to_pylist(),
                        (hashlib.sha256(b).hexdigest() for b in tbl.column("image").combine_chunks().field("bytes").to_pylist())))

    before, after = png_by_id(raw), png_by_id(load_from_disk(str(out))["test"])
    changed = {k for k in before if before[k] != after[k]}
    expected = {k for k in before if "_disguise_" in k and k.split("_disguise_")[0] in args.tasks}
    if changed != expected:
        sys.exit(f"changed rows {len(changed)} != expected {len(expected)}")
    print(f"{len(out_ds)} rows -> {out}; {len(changed)} disguise images re-rendered at {args.scale}x, rest unchanged")


if __name__ == "__main__":
    main()
