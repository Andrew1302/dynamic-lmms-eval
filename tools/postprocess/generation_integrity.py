"""Flags for generations the engine corrupted, as opposed to wrong answers.

Two signatures were found in Qwen3.5-27B's thinking arm under PP=2 (vllm 0.19.1) when image
prompts were preempted and recomputed:
  - garbage: the text dissolves into a long run of "!" (token 0);
  - foreign: the answer talks about another task's picture (a driving map in a coloring
    question, a maze in a shortest-path question), i.e. another request's image or state.
No other model or configuration shows either, so any hit means the run must be redone.

usage: python tools/postprocess/generation_integrity.py <jsonl> [...]   (exit 1 on any flag)
"""
from __future__ import annotations

import json
import re
import sys

GARBAGE_RE = re.compile(r"!{12,}")
# Words that belong to another task's picture: the maze (connectivity disguise), the driving map
# (shortest-path disguise), the chromatic number (coloring).
FOREIGN_RE = {
    "coloring": re.compile(r"driving time|punta arenas|tijuana|green cell|red cell|\bmaze\b|two images", re.I),
    "connectivity": re.compile(r"driving time|punta arenas|tijuana|chromatic|minimum number of colou?rs|two images", re.I),
    "shortest_path": re.compile(r"green cell|red cell|\bmaze\b|chromatic|minimum number of colou?rs|two images", re.I),
}


def task_of(path: str) -> str:
    for t in ("coloring", "connectivity", "shortest_path"):
        if t in path:
            return t
    raise ValueError(f"no task in {path}")


def flags(row: dict, task: str) -> list[str]:
    """'garbage' and/or 'foreign' for a corrupted generation, else []."""
    resp = row.get("filtered_resps", "")
    resp = str((resp[0] if isinstance(resp, list) and resp else resp) or "")
    raw = json.dumps(row.get("resps", ""))
    out = []
    if GARBAGE_RE.search(resp) or GARBAGE_RE.search(raw):
        out.append("garbage")
    if FOREIGN_RE[task].search(resp):
        out.append("foreign")
    return out


def main() -> int:
    bad = 0
    for path in sys.argv[1:]:
        task = task_of(path)
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                f = flags(row, task)
                if f:
                    bad += 1
                    print(f"{path} doc {row['doc_id']}: {', '.join(f)}")
    print(f"corrupted generations: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
