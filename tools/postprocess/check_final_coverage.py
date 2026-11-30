"""Final-paper coverage check over final_cells: every cell holds instances 0-499 exactly, every
sweep 100 rows per value, every row sits on its frozen 10_standard instance (answer, node and
edge count), and no generation shows the engine-corruption signatures of generation_integrity.
usage: python tools/postprocess/check_final_coverage.py
"""
from __future__ import annotations

import ast
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_cells import N_INSTANCES, ND, SMALL, SWEEP_AXES, TS5, cells, load_cell, read_leaf, sweep_sources
from generation_integrity import flags

_parse = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
_STD: dict = {}


def _instance(r: dict) -> tuple:
    acc = _parse(r["accuracy"])
    return str(r["target"]), acc["n_vertices"], acc["n_edges"]


def _frozen(ts: str, d: str) -> dict[int, tuple]:
    if (ts, d) not in _STD:
        _STD[(ts, d)] = {int(r["doc_id"]): _instance(r) for r in read_leaf("10_standard", ts, f"qwen_{d}")}
    return _STD[(ts, d)]


def main() -> int:
    problems = 0
    per = collections.Counter()
    rows_checked = 0
    for c in cells():
        rows = load_cell(c)
        if sorted(rows) != list(range(N_INSTANCES)):
            print(f"GAP {c.experiment} {c.model} {c.arm} {c.ts} {c.difficulty}: n={len(rows)}")
            problems += 1
        frozen = _frozen(c.ts, c.difficulty)
        bad = sum(1 for i, r in rows.items() if _instance(r) != frozen.get(i))
        rows_checked += len(rows)
        if bad:
            print(f"INSTANCE {c.experiment} {c.model} {c.arm} {c.ts} {c.difficulty}: {bad} rows differ")
            problems += 1
        corrupted = sorted(i for i, r in rows.items() if flags(r, c.task))
        if corrupted:
            print(f"CORRUPTED {c.experiment} {c.model} {c.arm} {c.ts} {c.difficulty}: {len(corrupted)} rows, e.g. {corrupted[:5]}")
            problems += 1
        per[c.experiment] += 1
    for m in SMALL:
        for axis, n in SWEEP_AXES.items():
            for ts in TS5 + [ND]:
                campaign, leaf = sweep_sources(m, axis, ts)
                rows = read_leaf(campaign, ts, leaf)
                if len(rows) != n:
                    print(f"SWEEP {m} {axis} {ts}: {len(rows)} rows, expected {n}")
                    problems += 1
                corrupted = [r["doc_id"] for r in rows if flags(r, ts.split("/")[0])]
                if corrupted:
                    print(f"CORRUPTED sweep {m} {axis} {ts}: {len(corrupted)} rows")
                    problems += 1
                per["sweep"] += 1
    print(dict(per))
    print(f"cells: {sum(per.values())}, rows checked: {rows_checked}, problems: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
