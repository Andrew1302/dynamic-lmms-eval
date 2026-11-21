"""Maze-resolution PoC: accuracy on the disguised maze at each scale vs 1x, same instances.

Reads the lmms-eval sample logs under logs/poc_maze_x<k>_<diff>_qwen35_<model>/ (fetched from
the boxes). Pair = original and disguise both correct; McNemar counts instances correct only
at scale k vs only at 1x.

usage: python poc/maze_resolution/analyze.py <logs_dir>
"""

import ast
import json
import math
import re
import sys
from pathlib import Path

DIFFS = ("easy", "medium", "hard")
P = lambda x: ast.literal_eval(x) if isinstance(x, str) else x


def load(logs: Path, model: str, k: int, diff: str, variant: str) -> dict | None:
    files = sorted((logs / f"poc_maze_x{k}_{diff}_qwen35_{model}").rglob(
        f"*_samples_dynamic_graph_benchmark_directed_connectivity_{variant}.jsonl"))
    if not files:
        return None
    rows = {}
    for f in files:  # one file per chunk; doc_ids are global within the subtask
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            rows[int(r["doc_id"])] = r
    return rows


def main() -> None:
    logs = Path(sys.argv[1])
    print("| Model | Scale | n | Orig | Disg | Pair | Yes % (disg) | Unclosed think | Only-k / only-1x correct | McNemar z |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for model in ("4b", "27b"):
        orig = {d: load(logs, model, 1, d, "direct") for d in DIFFS}
        base = {d: load(logs, model, 1, d, "disguise") for d in DIFFS}
        for k in (1, 2, 3, 4):
            o, g, pr, yes, unclosed, b, c = [], [], [], 0, 0, 0, 0
            for d in DIFFS:
                cur = load(logs, model, k, d, "disguise")
                if not (cur and orig[d] and base[d]):
                    continue
                if not (cur.keys() == orig[d].keys() == base[d].keys()):
                    sys.exit(f"doc ids differ: {model} x{k} {d}")
                for i, r in cur.items():
                    if r["target"] != base[d][i]["target"] or r["input"] != base[d][i]["input"]:
                        sys.exit(f"instance mismatch: {model} x{k} {d} doc {i}")
                    s, s1, so = (P(x["accuracy"])["score"] for x in (r, base[d][i], orig[d][i]))
                    o.append(so); g.append(s); pr.append(so * s)
                    yes += str(r["filtered_resps"]).strip().lower().startswith("yes")
                    raw = str(r.get("resps", ""))
                    unclosed += "</think>" not in raw and len(raw) > 200
                    b += int(s and not s1); c += int(s1 and not s)
            if not g:
                continue
            m = lambda x: 100 * sum(x) / len(x)
            z = f"{(b - c) / math.sqrt(b + c):.2f}" if k > 1 and b + c else "-"
            print(f"| Qwen3.5-{model.upper()} | {k}x | {len(g)} | {m(o):.1f} | {m(g):.1f} | {m(pr):.1f} | "
                  f"{100 * yes / len(g):.0f} | {unclosed} | {f'{b} / {c}' if k > 1 else '-'} | {z} |")


if __name__ == "__main__":
    main()
