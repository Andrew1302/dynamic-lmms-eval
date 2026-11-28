"""Dynamic Graph Benchmark task utilities for lmms-eval.

The benchmark package (``dynamic-dataset/src/benchmark``) generates, for each
graph task, a pair of samples: a ``direct`` rendering (plain graph image) and
a ``disguise`` rendering (maze / map / etc.), sharing a single ground-truth
answer. This module:

  * filters a combined on-disk dataset down to a specific (task, variant) slice
    via ``process_docs_*`` hooks bound from each leaf YAML;
  * formats prompts for both legacy ``doc_to_text`` consumers and chat-style
    ``doc_to_messages`` models;
  * normalizes predictions per-task (yes/no vs. integer) so that model output
    shape matches the ground-truth answer shape;
  * aggregates scores into per-(task, variant) accuracy plus an overall number.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict

from loguru import logger as eval_logger

_YESNO_TASKS = {"connectivity", "directed_connectivity"}
_INTEGER_TASKS = {"coloring", "shortest_path"}
# Tasks whose prompt forces the model to echo vertex indices ("from vertex X
# to vertex Y") — picking the FIRST integer would lock onto a vertex id when
# the model violates "answer with a single integer". The last integer is far
# more often the actual answer (path total / chromatic number / etc.).
_LAST_INT_TASKS = {"shortest_path"}

_YES_PATTERNS = {"yes", "y", "true", "t"}
_NO_PATTERNS = {"no", "n", "false", "f"}

# Models (InternVL3.5 especially) echo the prompt's answer cue, producing
# "A: Yes" / "Answer: 4". The first-token rule read that as "a" and scored a
# correct answer 0 — 66 connectivity think-arm answers in the thinkadj n=100
# run alone. Strip the cue before token rules.
_ANSWER_PREFIX_RE = re.compile(r"^\s*(?:a|answer|final answer)\s*[:\-]\s*", re.IGNORECASE)
# "YesA: No" (InternVL) glues the answer to the echoed cue.
_GLUED_CUE_RE = re.compile(r"^(\W*)(yes|no)(?=A\s*:)", re.IGNORECASE)

# Template text models write into their answers (InternVL3.5-38B: "<|answer|>\n3\n<|answer|>",
# "[answer]..[/answer]", stray </think>/<think>; code fences) holds no answer: such lines are
# skipped when the last line is read.
_MARKER_LINE_RE = re.compile(r"^\s*(?:</?think>|<\|answer\|>|\[/?answer\]|'''\w*|```\w*)\s*$", re.IGNORECASE)
# A line holding only an integer ("4", "**4**", "$4$", "\boxed{4}").
_BARE_INT_LINE_RE = re.compile(r"^[\s*_`\"'>#$\\(\[]*(?:\\boxed\s*\{\s*)?(-?\d+)\s*\}?[\s*_`\"'.!$\\)\]]*$")

# Verbose worked solutions bury the answer mid-prose where neither first- nor
# last-integer is reliable (node ids, color-class listings, edge weights all
# emit integers). An explicit final-answer statement ("the chromatic number
# is 4", "answer: 14", "\boxed{3}") is; take the LAST such statement — the
# model's standing claim. The copula (is|=|:) is required so question echoes
# ("path total from vertex 0") don't match; "{" counts only after "boxed", so a
# LaTeX subscript ("odd cycle $C_{2k+1}$") is not read as an answer.
_FINAL_STMT_RE = re.compile(
    r"(?:final answer|answer|chromatic number(?: of the graph)?"
    r"|minimum number of colors(?: needed| required)?"
    r"|\bchi\b(?:\(g\))?"
    r"|minimum total driving time|minimum[- ]weight path total)"
    r"[^.\d\n]{0,20}?(?:\bis(?![a-z])|=|:)\s*\**\s*(-?\d+)"
    r"|boxed\s*\{\s*(?:\\text\s*\{\s*)?(-?\d+)\s*\}",
    re.IGNORECASE,
)
# The model's own answer line, "A: 3" (InternVL), is a final statement too.
_A_LINE_RE = re.compile(r"(?m)^[ \t*_>#-]*A[*_]*\s*:[ \t*_]*(?:\\boxed\{)?\s*(-?\d+)")
# "is 3 + 6 = 9": the statement's value is the result, not the first operand.
_ARITH_TAIL_RE = re.compile(r"(?:\s*\+\s*\d+)+\s*=\s*\**\s*(-?\d+)")


# The yes/no counterpart of _FINAL_STMT_RE: worked solutions end in "A: No", "the answer
# is **Yes**" or "\boxed{No}"; take the LAST one. A bare "A" needs its colon so prose such
# as "a no-entry arrow" can't match.
_YESNO_STMT_RE = re.compile(
    r"(?:\b(?:final answer|answer)\b[*_]*(?:\s+is)?[*_]*\s*[:\-]?|\bA[*_]*\s*[:\-]|\\boxed\{\s*(?:\\text\{)?)"
    r"\s*[*_`\"']*\s*(yes|no)\b",
    re.IGNORECASE,
)
# ...or a last line holding only the answer ("**No**").
_YESNO_LAST_LINE_RE = re.compile(r"^[\s*_`\"'>#-]*(yes|no)[\s*_`\"'.!]*$", re.IGNORECASE)


def _statement_values(pred: str) -> list[tuple[int, str]]:
    """(position, value) of every explicit final-answer statement for an integer task."""
    out = []
    for m in _FINAL_STMT_RE.finditer(pred):
        g = 1 if m.group(1) is not None else 2
        # "To determine the chromatic number:\n\n1. **Check ..." is a list item, not an answer.
        if g == 1 and "\n" in pred[m.start():m.start(1)] and re.match(r"[.)][ \t]*[^\s\d]", pred[m.end(1):m.end(1) + 4]):
            continue
        tail = _ARITH_TAIL_RE.match(pred, m.end(g))
        out.append((m.start(), tail.group(1) if tail else m.group(g)))
    for m in _A_LINE_RE.finditer(pred):
        tail = _ARITH_TAIL_RE.match(pred, m.end(1))
        out.append((m.start(), tail.group(1) if tail else m.group(1)))
    return sorted(out)


def _extract(prediction: str, task: str) -> tuple[str, str]:
    """(normalized answer, the rule that found it). The rule names feed the answer audit
    (tools/postprocess/audit_answer_extraction.py) and the cut-off policy of the final tables."""
    pred = _ANSWER_PREFIX_RE.sub("", _GLUED_CUE_RE.sub(r"\1\2 ", (prediction or "").strip()))
    if not pred:
        return "", "empty"
    lines = [line for line in pred.splitlines() if line.strip()]
    content = [line for line in lines if not _MARKER_LINE_RE.match(line)]

    if task in _YESNO_TASKS:
        first = pred.lower().split()
        token = re.sub(r"[^a-z]", "", first[0]) if first else ""
        if token in _YES_PATTERNS:
            return "yes", "first_token"
        if token in _NO_PATTERNS:
            return "no", "first_token"
        # Short answers whose first token is noise ("*? No.") but that contain
        # exactly one yes/no word are unambiguous. Length-capped so long
        # reasoning prose can't flip on an incidental "yes".
        if len(pred) <= 120:
            words = set(re.findall(r"\b(yes|no)\b", pred.lower()))
            if len(words) == 1:
                return words.pop(), "short_unique_word"
        stmts = list(_YESNO_STMT_RE.finditer(pred))
        if stmts:
            return stmts[-1].group(1).lower(), "final_statement"
        last = _YESNO_LAST_LINE_RE.match(content[-1]) if content else None
        if last:
            return last.group(1).lower(), "last_line"
        return token, "unparsed"

    if task in _INTEGER_TASKS:
        ints = re.findall(r"-?\d+", pred)
        if not ints:
            return pred.lower(), "no_integer"
        if len(ints) == 1:
            return ints[0], "single_integer"
        # An answer standing alone on the closing line, after a blank line, is the model's answer
        # even when the reasoning above it states lemmas ("an odd cycle is 3"). A run of bare
        # integers, or a leaked </think>, is a degenerate tail and gets no such priority.
        raw = pred.splitlines()
        closing = _BARE_INT_LINE_RE.match(raw[-1])
        if closing and len(raw) >= 3 and not raw[-2].strip() and "</think>" not in pred:
            if not _BARE_INT_LINE_RE.match([line for line in raw[:-1] if line.strip()][-1]):
                return closing.group(1), "closing_answer_line"
        stmts = _statement_values(pred)
        if stmts:
            return stmts[-1][1], "final_statement"
        if content:
            if _MARKER_LINE_RE.match(lines[-1]):
                bare = _BARE_INT_LINE_RE.match(content[-1])
                if bare:
                    return bare.group(1), "last_line"
            else:
                last_line_ints = re.findall(r"-?\d+", content[-1])
                if len(last_line_ints) == 1:
                    return last_line_ints[0], "last_line"
            first_line = _BARE_INT_LINE_RE.match(content[0])
            if first_line:
                return first_line.group(1), "first_line"
        return (ints[-1], "fallback_last_integer") if task in _LAST_INT_TASKS else (ints[0], "fallback_first_integer")

    return pred.lower(), "other_task"


def _normalize(prediction: str, task: str) -> str:
    return _extract(prediction, task)[0]


def _normalize_answer(answer: str, task: str) -> str:
    return _normalize(answer, task)


def _scramble_pixels(img, seed: int = 20260707):
    """Deterministically permute every pixel of an RGB image.

    Destroys all spatial structure (the graph is unrecognizable) while keeping
    the exact dimensions and colour histogram — so the model still receives an
    image of identical vision-token cost that carries no usable graph info.
    Used by the "no-image (scrambled)" control ablation: if accuracy is
    unchanged vs. the intact-image run, the image was not contributing.
    """
    import numpy as np
    from PIL import Image

    arr = np.asarray(img)
    n = arr.shape[0] * arr.shape[1]
    perm = np.random.default_rng(seed).permutation(n)
    flat = arr.reshape(n, -1)
    return Image.fromarray(flat[perm].reshape(arr.shape))


def dynamic_graph_benchmark_doc_to_visual(doc):
    # Image ablations (control conditions). Gated by env so a single conf toggles
    # them without touching the dataset render, keeping graphs/prompts identical:
    #   NO_IMAGE=1        -> drop the image entirely (true no-image ablation)
    #   SCRAMBLE_IMAGE=1  -> pixel-shuffle the image (present but unrecognizable)
    if os.environ.get("NO_IMAGE") == "1":
        return []
    if doc.get("image") is not None:
        img = doc["image"].convert("RGB")
        if os.environ.get("SCRAMBLE_IMAGE") == "1":
            img = _scramble_pixels(img)
        return [img]
    return []


def dynamic_graph_benchmark_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    pre = kwargs.get("pre_prompt", "")
    post = kwargs.get("post_prompt", "")
    return f"{pre}{doc['prompt']}{post}"


def dynamic_graph_benchmark_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    visuals = dynamic_graph_benchmark_doc_to_visual(doc)
    text = dynamic_graph_benchmark_doc_to_text(doc, lmms_eval_specific_kwargs)

    content = []
    for visual in visuals:
        content.append({"type": "image", "url": visual})
    content.append({"type": "text", "text": text})

    return [{"role": "user", "content": content}]


def dynamic_graph_benchmark_process_results(doc, results):
    prediction = results[0] if results else ""
    task = doc.get("task", "unknown")
    variant = doc.get("variant", "unknown")
    answer = str(doc.get("answer", ""))

    norm_pred = _normalize(prediction, task)
    norm_gt = _normalize_answer(answer, task)

    score = 1.0 if norm_pred == norm_gt else 0.0
    return {
        "accuracy": {
            "task": task,
            "variant": variant,
            "score": score,
            # lmms-eval strips most doc fields from the saved jsonl; surface
            # the axis info here so post-hoc reports can pivot per constraint
            # value without round-tripping through the cached HF dataset.
            "n_vertices": int(doc.get("n_vertices", 0) or 0),
            "n_edges": int(doc.get("n_edges", 0) or 0),
            "constraint": str(doc.get("constraint", "") or ""),
            "constraint_value": int(doc.get("constraint_value", -1) or -1),
        }
    }


def dynamic_graph_benchmark_aggregate_results(results):
    bucket: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in results:
        bucket[(r["task"], r["variant"])].append(r["score"])

    total_correct = 0.0
    total_samples = 0
    for (task, variant), scores in sorted(bucket.items()):
        acc = sum(scores) / len(scores)
        eval_logger.info(
            f"dynamic_graph_benchmark | {task}/{variant}: "
            f"{acc:.3f} ({int(sum(scores))}/{len(scores)})"
        )
        total_correct += sum(scores)
        total_samples += len(scores)

    overall = total_correct / total_samples if total_samples > 0 else 0.0
    eval_logger.info(
        f"dynamic_graph_benchmark | overall: "
        f"{overall:.3f} ({int(total_correct)}/{total_samples})"
    )
    return overall


def _filter(dataset, task: str, variant: str):
    return dataset.filter(lambda row: row["task"] == task and row["variant"] == variant)


def filter_connectivity_direct(dataset):
    return _filter(dataset, "connectivity", "direct")


def filter_connectivity_disguise(dataset):
    return _filter(dataset, "connectivity", "disguise")


def filter_coloring_direct(dataset):
    return _filter(dataset, "coloring", "direct")


def filter_coloring_disguise(dataset):
    return _filter(dataset, "coloring", "disguise")


def filter_directed_connectivity_direct(dataset):
    return _filter(dataset, "directed_connectivity", "direct")


def filter_directed_connectivity_disguise(dataset):
    return _filter(dataset, "directed_connectivity", "disguise")


def filter_shortest_path_direct(dataset):
    return _filter(dataset, "shortest_path", "direct")


def filter_shortest_path_disguise(dataset):
    return _filter(dataset, "shortest_path", "disguise")
