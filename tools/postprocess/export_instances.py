"""Flatten a campaign's per-task jsonls into one per-instance jsonl (rebuttal deliverable).

One line per (model, condition, task, difficulty, surface, doc): id, task, difficulty,
surface, condition, model, raw_response, parsed_response, gold, correct.
Leaf files follow organize_results.py: <task>/<original|disguise>/<model>_<diff>[_<condition>].jsonl.

usage: python tools/postprocess/export_instances.py remote_results/22_abl_adjpoints [...]
"""

import ast
import json
import re
import sys
from pathlib import Path

_LEAF = re.compile(r"^(?P<model>[a-z0-9]+)_(?P<diff>easy|medium|hard)(?:_(?P<cond>.+))?$")


def main() -> None:
    for camp in map(Path, sys.argv[1:]):
        out = camp / "instances.jsonl"
        n = 0
        with open(out, "w", encoding="utf-8") as f:
            for p in sorted(camp.glob("*/*/*.jsonl")):
                task, surface = p.parts[-3], p.parts[-2]
                m = _LEAF.match(p.stem)
                if not m:
                    sys.exit(f"unexpected leaf name {p}")
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    acc = r["accuracy"] if isinstance(r["accuracy"], dict) else ast.literal_eval(r["accuracy"])
                    f.write(json.dumps({
                        "id": f"{task}_{surface}_{m['diff']}_{int(r['doc_id']):06d}",
                        "task": task, "difficulty": m["diff"], "surface": surface,
                        "condition": m["cond"] or "", "model": m["model"],
                        # the logger drops resps when it equals the parsed answer
                        "raw_response": r.get("resps", r["filtered_resps"]), "parsed_response": r["filtered_resps"],
                        "gold": r["target"], "correct": bool(acc["score"]),
                    }, ensure_ascii=False) + "\n")
                    n += 1
        print(f"{out}: {n} rows")


if __name__ == "__main__":
    main()
