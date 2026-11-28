"""Audit packs for checking answer extraction by reading the models' answers.

For every final-paper cell and sweep, traces which rule of the task's `_normalize` decided each
answer (first token, final statement, last line, integer fallback, ...) and writes one Markdown
pack per model: per cell the counts per rule, the most common extracted answers, and real
examples of each rule, scored right and wrong, with the raw-file path to dig further.

usage: python tools/postprocess/audit_answer_extraction.py <out_dir>
"""
from __future__ import annotations

import ast
import collections
import importlib.util
import os
import random
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final_cells import MODELS, ND, RESULTS, SMALL, SWEEP_AXES, TS5, cells, read_leaf, sweep_sources

sys.modules.setdefault("loguru", types.SimpleNamespace(logger=None))
_spec = importlib.util.spec_from_file_location(
    "graph_task_utils", RESULTS.parent / "lmms_eval" / "tasks" / "dynamic_graph_benchmark" / "utils.py")
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)
SCORER_TASK = {"coloring": "coloring", "connectivity": "directed_connectivity", "shortest_path": "shortest_path"}


def trace(prediction: str, task: str) -> tuple[str, str]:
    """(extracted answer, rule that decided it), from the task scorer itself."""
    return U._extract(prediction, task)


def _resp(r: dict) -> str:
    f = r.get("filtered_resps", "")
    return str((f[0] if isinstance(f, list) and f else f) or "")


def _tokens(r: dict):
    tc = r.get("token_counts") or [None]
    return tc[0].get("output_tokens") if isinstance(tc[0], dict) else None


def _clip(text: str, head: int = 220, tail: int = 380) -> str:
    text = text.replace("```", "'''")
    return text if len(text) <= head + tail + 20 else f"{text[:head]}\n[... {len(text) - head - tail} chars ...]\n{text[-tail:]}"


def units():
    """(model, label, task, [(difficulty, path, offset, rows)])"""
    groups = collections.defaultdict(list)
    for c in cells():
        for camp, leaf, off in c.sources:
            groups[(c.model, f"{c.experiment}/{c.arm}/{c.ts}", c.task)].append((c.difficulty, f"remote_results/{camp}/{c.ts}/{leaf}.jsonl", off, read_leaf(camp, c.ts, leaf)))
    for m in SMALL:
        for axis in SWEEP_AXES:
            for ts in TS5 + [ND]:
                camp, leaf = sweep_sources(m, axis, ts)
                groups[(m, f"sweep_{axis}/-/{ts}", ts.split("/")[0])].append(("-", f"remote_results/{camp}/{ts}/{leaf}.jsonl", 0, read_leaf(camp, ts, leaf)))
    return groups


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(20261122)
    packs = collections.defaultdict(list)
    for (model, label, task), parts in sorted(units().items()):
        t = SCORER_TASK[task]
        by_rule = collections.defaultdict(list)
        extracted = collections.Counter()
        n = 0
        for diff, path, off, rows in parts:
            for r in rows:
                n += 1
                text = _resp(r)
                ans, rule = trace(text, t)
                gold = U._normalize(str(r["target"]), t)
                if ans != U._normalize(text, t):
                    raise AssertionError(f"trace disagrees with _normalize on {path} doc {r['doc_id']}")
                extracted[ans[:30]] += 1
                by_rule[rule].append((diff, path, r["doc_id"], str(r["target"]), ans[:40], ans == gold, _tokens(r), text))
        L = [f"## {MODELS[model][0]} · {label}", "",
             f"n = {n}. Raw files: " + ", ".join(sorted({p for _, p, _, _ in parts})), "",
             "| rule | answers | scored correct |", "|---|---:|---:|"]
        for rule, items in sorted(by_rule.items(), key=lambda kv: -len(kv[1])):
            L.append(f"| {rule} | {len(items)} | {sum(1 for x in items if x[5])} |")
        L += ["", "Most common extracted answers: " + ", ".join(f"`{a or '(empty)'}` {k}" for a, k in extracted.most_common(10)), ""]
        for rule, items in sorted(by_rule.items(), key=lambda kv: -len(kv[1])):
            right = [x for x in items if x[5]]
            wrong = [x for x in items if not x[5]]
            unusual = rule not in ("first_token", "single_integer")
            picks = rnd.sample(right, min(len(right), 3 if unusual else 2)) + rnd.sample(wrong, min(len(wrong), 6 if unusual else 3))
            for diff, path, doc, gold, ans, ok, toks, text in picks:
                L += [f"**{rule}** · {diff} · doc {doc} · gold `{gold}` · extracted `{ans}` · {'RIGHT' if ok else 'WRONG'} · output tokens {toks}",
                      "```", _clip(text), "```", ""]
        packs[model].append("\n".join(L))
    for model, sections in packs.items():
        (out / f"pack_{model}.md").write_text(f"# Answer-extraction audit pack: {MODELS[model][0]}\n\n" + "\n\n".join(sections), encoding="utf-8")
        print(model, len(sections), "units", round((out / f"pack_{model}.md").stat().st_size / 1024), "KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
