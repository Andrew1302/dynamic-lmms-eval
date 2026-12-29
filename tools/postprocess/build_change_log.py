"""What changed in the final results since the first consolidated tables (2026-11-21), per cell.

For every (experiment, model, arm, task, measure) cell, pooled over difficulties, compares:
  before  - the stored scores of the original leaves (what the first tables showed);
  scorer  - the same leaves rescored with the audited answer extraction (no cut-off rule);
  now     - remote_results/_final/final_results_long.csv (scorer + cut-off rule + reruns).
and names the cause: the Gemma-4-E2B and Qwen3.5-27B reruns, the scorer, or the cut-off rule.
Writes remote_results/_final/final_changes.csv.
usage: python tools/postprocess/build_change_log.py
"""
from __future__ import annotations

import ast
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_cells as F
import build_final_tables as B

ROUND = 1e-9


def _stored(r):
    a = r["accuracy"]
    return float((ast.literal_eval(a) if isinstance(a, str) else a)["score"])


def _rescored(r, task):
    t = B._SCORER_TASK[task]
    pred = r.get("filtered_resps", "")
    pred = str((pred[0] if isinstance(pred, list) and pred else pred) or "")
    return 1.0 if B._task._normalize(pred, t) == B._task._normalize(str(r["target"]), t) else 0.0


def main() -> int:
    F.GEMMA_TERSE, F.QWEN27B_TP = False, False  # the original leaves
    acc = collections.defaultdict(lambda: collections.defaultdict(list))  # key -> measure -> (stored, rescored) per (diff, id)
    for c in F.cells():
        for i, r in F.load_cell(c).items():
            acc[(c.experiment, c.model, c.arm, c.task)][(c.surface, c.difficulty, i)] = (_stored(r), _rescored(r, c.task))
    now = {(r["experiment"], r["model"], r["arm"], r["task"], r["measure"]): float(r["accuracy"])
           for r in csv.DictReader(open(B.OUT / "final_results_long.csv", encoding="utf-8")) if r["difficulty"] == "all"}
    out = []
    for (e, m, a, t), rows in acc.items():
        for measure in ["original", "disguise", "paired"]:
            if measure == "paired":
                keys = [(d, i) for (s, d, i) in rows if s == "original" and ("disguise", d, i) in rows]
                if not keys:
                    continue
                before = sum(rows[("original", d, i)][0] * rows[("disguise", d, i)][0] for d, i in keys) / len(keys)
                scorer = sum(rows[("original", d, i)][1] * rows[("disguise", d, i)][1] for d, i in keys) / len(keys)
            else:
                vals = [v for (s, d, i), v in rows.items() if s == measure]
                if not vals:
                    continue
                before = sum(v[0] for v in vals) / len(vals)
                scorer = sum(v[1] for v in vals) / len(vals)
            after = now[(e, m, a, t, measure)]
            if abs(after - before) < ROUND:
                continue
            if m == "gemma" and a != "think":
                cause = "rerun: Gemma-4-E2B short-answer directive (campaign 36)"
            elif m == "qwen27b" and a == "think":
                cause = "rerun: Qwen3.5-27B thinking on TP=2 (campaign 37)"
            elif abs(after - scorer) < ROUND:
                cause = "scorer: answer read correctly"
            elif abs(scorer - before) < ROUND:
                cause = "cut-off: answer cut at the token cap without an explicit answer"
            else:
                cause = "scorer and cut-off"
            out.append({"experiment": e, "model": m, "model_name": F.MODELS[m][0], "arm": a, "task": t, "measure": measure,
                        "before_pct": round(100 * before, 1), "scorer_only_pct": round(100 * scorer, 1), "now_pct": round(100 * after, 1),
                        "change_pts": round(100 * (after - before), 1), "cause": cause})
    out.sort(key=lambda r: -abs(r["change_pts"]))
    cols = list(out[0])
    with open(B.OUT / "final_changes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(out)
    big = [r for r in out if abs(r["change_pts"]) >= 1]
    print(f"{len(out)} pooled cells changed, {len(big)} by >= 1 point -> {B.OUT / 'final_changes.csv'}")
    print(collections.Counter(r["cause"] for r in big))
    return 0


if __name__ == "__main__":
    sys.exit(main())
