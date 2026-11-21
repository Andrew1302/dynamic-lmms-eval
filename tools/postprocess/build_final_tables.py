"""Consolidate the final-paper results (final_cells) into tables for writing.

Per cell: accuracy on the original and disguise surfaces, and paired accuracy (the same instance
answered correctly on both), each with n, a 95% Wilson interval, empty answers and mean output
tokens, per difficulty and pooled over difficulties. Size sweeps are reported per sweep value.

Writes to remote_results/_final/:
  final_results.xlsx       run_info, sources, one sheet per experiment, sweeps, long
  final_results_long.csv   one row per (experiment, model, arm, task, surface|paired, difficulty)
  final_sweeps_long.csv    one row per (model, axis, value, task, surface|paired)
  final_instances.csv.gz   one row per answered instance (for paired significance tests)
  FINAL_RESULTS.md         the same tables in percent, for writing
usage: python tools/postprocess/build_final_tables.py
"""
from __future__ import annotations

import ast
import collections
import csv
import datetime as dt
import gzip
import math
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Font

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _excel import CELL_BORDER, CENTER, LEFT, autosize, style_header_row, write_accuracy_cell
from compare_direct_disguise import build_pair_rows
from final_cells import (DIFFS, EXPERIMENTS, MODELS, N_INSTANCES, ND, RESULTS, SMALL, SWEEP_AXES,
                         TASKS, TS5, cells, load_cell, read_leaf, sweep_sources)

OUT = RESULTS / "_final"
DIFF_ALL = DIFFS + ["all"]
MEASURES = ["original", "disguise", "paired"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _norm(r: dict) -> dict:
    """Leaves store accuracy as a dict or its repr; build_pair_rows needs the dict."""
    acc = r["accuracy"]
    return {**r, "accuracy": ast.literal_eval(acc) if isinstance(acc, str) else acc}


def _empty(r: dict) -> bool:
    v = r.get("filtered_resps", "")
    v = v[0] if isinstance(v, list) and v else v
    return str(v or "").strip() == ""


def _tokens(r: dict) -> int | None:
    tc = r.get("token_counts") or [None]
    return tc[0].get("output_tokens") if isinstance(tc[0], dict) else None


def _stats(rows: list[dict]) -> dict:
    k = sum(int(round(float(r["accuracy"]["score"]))) for r in rows)
    toks = [t for t in map(_tokens, rows) if t is not None]
    lo, hi = wilson(k, len(rows))
    return {"n": len(rows), "correct": k, "accuracy": k / len(rows) if rows else float("nan"),
            "ci95_low": lo, "ci95_high": hi, "empty": sum(map(_empty, rows)),
            "mean_output_tokens": round(sum(toks) / len(toks), 1) if toks else ""}


def _paired(orig: dict[int, dict], disg: dict[int, dict]) -> dict:
    _, s = build_pair_rows(orig, disg)
    lo, hi = wilson(s["paired_correct"], s["n_paired"])
    return {"n": s["n_paired"], "correct": s["paired_correct"],
            "accuracy": s["paired_correct"] / s["n_paired"] if s["n_paired"] else float("nan"),
            "ci95_low": lo, "ci95_high": hi, "empty": "", "mean_output_tokens": ""}


def collect():
    """Long rows for every cell, its paired measure, and pooled 'all' difficulty."""
    loaded = {}  # (e, m, a, task, surface, d) -> {instance: row}
    sources = []
    instances = []
    for c in cells():
        rows = {i: _norm(r) for i, r in load_cell(c).items()}
        loaded[(c.experiment, c.model, c.arm, c.task, c.surface, c.difficulty)] = rows
        sources.append([c.experiment, c.model, c.arm, c.ts, c.difficulty,
                        "; ".join(f"{camp}/{c.ts}/{leaf}.jsonl (+{off})" for camp, leaf, off in c.sources)])
        for i, r in sorted(rows.items()):
            instances.append([c.experiment, c.model, c.arm, c.task, c.surface, c.difficulty, i,
                              int(round(float(r["accuracy"]["score"]))), int(_empty(r)), _tokens(r) or ""])
    long_rows = []
    groups = sorted({k[:4] for k in loaded}, key=lambda k: (list(EXPERIMENTS).index(k[0]), list(MODELS).index(k[1]), k[2], TASKS.index(k[3])))
    for e, m, a, t in groups:
        per_surface = {s: {d: loaded.get((e, m, a, t, s, d)) for d in DIFFS} for s in ["original", "disguise"]}
        for s, by_d in per_surface.items():
            if not all(by_d.values()):
                continue
            for d in DIFF_ALL:
                rows = [r for dd in (DIFFS if d == "all" else [d]) for r in by_d[dd].values()]
                long_rows.append({"experiment": e, "model": m, "arm": a, "task": t, "measure": s, "difficulty": d, **_stats(rows)})
        if all(per_surface["original"].values()) and all(per_surface["disguise"].values()):
            for d in DIFF_ALL:
                ds = DIFFS if d == "all" else [d]
                # Instance ids repeat across difficulties, so pair within each difficulty.
                orig = {(dd, i): r for dd in ds for i, r in per_surface["original"][dd].items()}
                disg = {(dd, i): r for dd in ds for i, r in per_surface["disguise"][dd].items()}
                long_rows.append({"experiment": e, "model": m, "arm": a, "task": t, "measure": "paired", "difficulty": d, **_paired(orig, disg)})
    return long_rows, sources, instances


def collect_sweeps():
    out = []
    for m in SMALL:
        for axis in SWEEP_AXES:
            leaves = {}
            for ts in TS5 + [ND]:
                campaign, leaf = sweep_sources(m, axis, ts)
                leaves[ts] = {int(r["doc_id"]): _norm(r) for r in read_leaf(campaign, ts, leaf)}
            for t in TASKS:
                o, g = leaves[f"{t}/original"], leaves[f"{t}/disguise"]
                for i in o.keys() & g.keys():
                    ao, ag = o[i]["accuracy"], g[i]["accuracy"]
                    if (o[i]["target"], ao["n_vertices"], ao["n_edges"], ao["constraint_value"]) != (g[i]["target"], ag["n_vertices"], ag["n_edges"], ag["constraint_value"]):
                        raise ValueError(f"sweep {m} {axis} {t}: instance {i} differs between surfaces")
                values = sorted({r["accuracy"]["constraint_value"] for r in o.values()})
                for v in values:
                    ov = {i: r for i, r in o.items() if r["accuracy"]["constraint_value"] == v}
                    gv = {i: r for i, r in g.items() if r["accuracy"]["constraint_value"] == v}
                    for s, rows in [("original", ov), ("disguise", gv)]:
                        out.append({"model": m, "axis": axis, "value": v, "task": t, "measure": s, **_stats(list(rows.values()))})
                    out.append({"model": m, "axis": axis, "value": v, "task": t, "measure": "paired", **_paired(ov, gv)})
    return out


def frozen_ranges():
    """Node/edge ranges of the frozen instances per task and difficulty (from the rows themselves)."""
    out = []
    for t, ts in [("coloring", "coloring/original"), ("connectivity", "connectivity/original"), ("shortest_path", "shortest_path/original")]:
        for d in DIFFS:
            rows = [_norm(r)["accuracy"] for r in read_leaf("10_standard", ts, f"qwen_{d}")]
            nv, ne = [a["n_vertices"] for a in rows], [a["n_edges"] for a in rows]
            out.append([t, d, len(rows), f"{min(nv)}-{max(nv)}", f"{min(ne)}-{max(ne)}"])
    return out


# ---------------------------------------------------------------- writers

LONG_COLS = ["experiment", "model", "arm", "task", "measure", "difficulty", "n", "correct", "accuracy",
             "ci95_low", "ci95_high", "empty", "mean_output_tokens"]
SWEEP_COLS = ["model", "axis", "value", "task", "measure", "n", "correct", "accuracy", "ci95_low", "ci95_high",
              "empty", "mean_output_tokens"]


def _write_rows(ws, header, rows, acc_cols=()):
    ws.append(header)
    style_header_row(ws)
    for row in rows:
        ws.append(row)
        for j, h in enumerate(header, start=1):
            cell = ws.cell(row=ws.max_row, column=j)
            if h in acc_cols and isinstance(cell.value, float) and not math.isnan(cell.value):
                write_accuracy_cell(cell, cell.value)
            else:
                cell.border = CELL_BORDER
                cell.alignment = LEFT
    ws.freeze_panes = "A2"
    autosize(ws)


def _wide(long_rows, e):
    """Rows (model, arm, difficulty) x columns (task, measure) for one experiment."""
    rows = [r for r in long_rows if r["experiment"] == e]
    cols = [(t, s) for t in TASKS for s in MEASURES if any(r["task"] == t and r["measure"] == s for r in rows)]
    idx = {(r["model"], r["arm"], r["difficulty"], r["task"], r["measure"]): r for r in rows}
    keys = sorted({(r["model"], r["arm"]) for r in rows}, key=lambda k: (list(MODELS).index(k[0]), k[1] != "nothink", k[1]))
    table = []
    for m, a in keys:
        for d in DIFF_ALL:
            table.append([MODELS[m][0], a, d] + [idx[(m, a, d, t, s)]["accuracy"] if (m, a, d, t, s) in idx else "" for t, s in cols])
    return cols, table


def write_xlsx(long_rows, sweep_rows, sources):
    wb = Workbook()
    ws = wb.active
    ws.title = "run_info"
    info = [
        ["Built", dt.datetime.now().isoformat(timespec="seconds")],
        ["Built by", "tools/postprocess/build_final_tables.py (cell map: tools/postprocess/final_cells.py)"],
        ["Instances", f"{N_INSTANCES} per difficulty, the frozen 10_standard instances 0-{N_INSTANCES - 1}, the same in every experiment"],
        ["Size sweeps", "100 instances per sweep value (edges: 7 values; nodes: 12 values)"],
        ["Connectivity disguise", "Maze rendered at 3x resolution in every experiment and sweep"],
        ["Measures", "original / disguise = accuracy on that surface; paired = same instance correct on both surfaces"],
        ["Intervals", "95% Wilson score interval"],
        ["Pooled rows", "difficulty 'all' pools easy, medium and hard (n = 1500 per task and surface)"],
        ["Empty", "answers whose extracted response is empty (e.g. thinking that never reached an answer); scored as wrong"],
        [],
        ["Model key", "Paper name", "HF id"],
        *[[k, *v] for k, v in MODELS.items()],
        [],
        ["Experiment", "Title", "What changes", "Models", "Arms", "Cells (task/surface x difficulty)"],
    ]
    for e, (title, what) in EXPERIMENTS.items():
        er = [r for r in long_rows if r["experiment"] == e and r["measure"] != "paired" and r["difficulty"] != "all"]
        info.append([e, title, what, ", ".join(MODELS[m][0] for m in dict.fromkeys(r["model"] for r in er)),
                     ", ".join(sorted({r["arm"] for r in er})), len(er)])
    info += [[], ["Task", "Difficulty", "Instances", "Nodes", "Edges"], *frozen_ranges()]
    for row in info:
        ws.append(row)
    for r in ws.iter_rows():
        if r and r[0].value in ("Model key", "Experiment", "Task"):
            for c in r:
                c.font = Font(bold=True)
    autosize(ws)

    _write_rows(wb.create_sheet("sources"), ["experiment", "model", "arm", "task/surface", "difficulty", "sources (campaign/leaf, +doc_id offset)"], sources)
    for e, (title, _) in EXPERIMENTS.items():
        cols, table = _wide(long_rows, e)
        header = ["model", "arm", "difficulty"] + [f"{t} {s}" for t, s in cols]
        _write_rows(wb.create_sheet(e[:31]), header, table, acc_cols=header[3:])
    _write_rows(wb.create_sheet("sweeps"), SWEEP_COLS, [[r[c] for c in SWEEP_COLS] for r in sweep_rows], acc_cols=("accuracy",))
    _write_rows(wb.create_sheet("long"), LONG_COLS, [[r[c] for c in LONG_COLS] for r in long_rows], acc_cols=("accuracy",))
    wb.save(OUT / "final_results.xlsx")


def _pct(v) -> str:
    return "" if v == "" or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.1f}"


def write_markdown(long_rows, sweep_rows):
    L = ["# Final results", "",
         f"Generated {dt.date.today().isoformat()} by `tools/postprocess/build_final_tables.py` from the cell map in "
         "`tools/postprocess/final_cells.py`. Workbook, CSVs and per-instance data are next to this file.", "",
         f"- Every cell has {N_INSTANCES} instances per difficulty, the same frozen instances (0-{N_INSTANCES - 1}) in every experiment. "
         "Size sweeps have 100 instances per sweep value.",
         "- Connectivity disguise (the maze) is rendered at 3x resolution everywhere.",
         "- Values are accuracy in percent. *orig* / *disg*: accuracy on the original / disguise surface. "
         "*paired*: the same instance answered correctly on both. *all*: easy, medium and hard pooled (n = 1500).",
         "- 95% Wilson intervals, empty-answer counts and mean output tokens are in `final_results_long.csv`.", ""]
    short = {"original": "orig", "disguise": "disg", "paired": "paired"}
    for e, (title, what) in EXPERIMENTS.items():
        cols, table = _wide(long_rows, e)
        L += [f"## {title} (`{e}`)", "", what, "",
              "| Model | Arm | Difficulty | " + " | ".join(f"{t.replace('_', ' ')} {short[s]}" for t, s in cols) + " |",
              "|---|---|---|" + "---:|" * len(cols)]
        L += ["| " + " | ".join([*map(str, row[:3]), *(_pct(v) for v in row[3:])]) + " |" for row in table]
        L.append("")
    L += ["## Size sweeps (`sweeps`)", "",
          "Accuracy per sweep value, 100 instances each; 4B models, no thinking, standard config.", ""]
    for axis in SWEEP_AXES:
        values = sorted({r["value"] for r in sweep_rows if r["axis"] == axis})
        idx = {(r["model"], r["axis"], r["value"], r["task"], r["measure"]): r["accuracy"] for r in sweep_rows}
        L += [f"### {axis}", "", "| Model | Task | Measure | " + " | ".join(map(str, values)) + " |",
              "|---|---|---|" + "---:|" * len(values)]
        for m in SMALL:
            for t in TASKS:
                for s in MEASURES:
                    L.append(f"| {MODELS[m][0]} | {t.replace('_', ' ')} | {short[s]} | " + " | ".join(_pct(idx[(m, axis, v, t, s)]) for v in values) + " |")
        L.append("")
    (OUT / "FINAL_RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    long_rows, sources, instances = collect()
    sweep_rows = collect_sweeps()
    with open(OUT / "final_results_long.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, LONG_COLS)
        w.writeheader()
        w.writerows(long_rows)
    with open(OUT / "final_sweeps_long.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, SWEEP_COLS)
        w.writeheader()
        w.writerows(sweep_rows)
    with gzip.open(OUT / "final_instances.csv.gz", "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["experiment", "model", "arm", "task", "surface", "difficulty", "instance", "correct", "empty", "output_tokens"])
        w.writerows(instances)
    write_xlsx(long_rows, sweep_rows, sources)
    write_markdown(long_rows, sweep_rows)
    counts = collections.Counter(r["experiment"] for r in long_rows)
    print(f"long rows {len(long_rows)} {dict(counts)}; sweep rows {len(sweep_rows)}; instance rows {len(instances)} -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
