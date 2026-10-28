"""Google GraphQA task hooks for lmms-eval.

Text-only benchmark: baharef/GraphQA on HuggingFace, used here only as a source
of graphs and questions. How a question is asked and how the answer is read back
live in the top-level ``prompting`` package, selected by ``PROMPT_ID`` exactly as
for dynamic_graph_benchmark: the template wraps the stored question, the model
ends its reply with the answer, and the template's answer spec reads both the
reply and the gold answer.

Each row becomes a prompting document ``{task: "graphqa/<config>", prompt,
variant: "text"}``. The config name is not a dataset column, so each task YAML
tags its rows through its own ``process_docs`` below.
"""

from __future__ import annotations

import dataclasses
import os
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from prompting import render  # noqa: E402
from prompting.answers import LabelAnswer  # noqa: E402
from prompting.registry import active_template  # noqa: E402

_LABEL_OPTIONS = re.compile(r"like (\w+) or (\w+)\?")


def _tagger(config: str):
    def process_docs(dataset):
        # GRAPHQA_START resumes a split past rows already run; row_index keeps the
        # original position, since doc_id restarts at 0 for the slice.
        start = int(os.environ.get("GRAPHQA_START", "0"))
        rows = dataset.select(range(start, len(dataset)))
        return rows.map(lambda _, i: {"graphqa_config": config, "row_index": start + i}, with_indices=True)

    return process_docs


process_docs_connected_nodes = _tagger("connected_nodes")
process_docs_cycle_check = _tagger("cycle_check")
process_docs_disconnected_nodes = _tagger("disconnected_nodes")
process_docs_edge_count = _tagger("edge_count")
process_docs_edge_existence = _tagger("edge_existence")
process_docs_maximum_flow = _tagger("maximum_flow")
process_docs_node_classification = _tagger("node_classification")
process_docs_node_count = _tagger("node_count")
process_docs_node_degree = _tagger("node_degree")
process_docs_reachability = _tagger("reachability")
process_docs_shortest_path = _tagger("shortest_path")
process_docs_triangle_counting = _tagger("triangle_counting")


def _as_prompt_doc(doc: dict) -> dict:
    # The stored question ends "\nA: "; trimming the space leaves the same
    # "Q: ...\nA:" shape the benchmark stores, which templates know how to strip.
    return {"task": f"graphqa/{doc['graphqa_config']}", "variant": "text", "prompt": doc["question"].rstrip()}


def google_graphqa_doc_to_visual(doc):
    """Text-only task: no image of its own. Exemplar images come from the template."""
    return []


def google_graphqa_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    template = active_template()
    pdoc = _as_prompt_doc(doc)
    text, _ = render.to_flat(template.turns(pdoc), template.system(pdoc), [])
    return text


def google_graphqa_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    template = active_template()
    pdoc = _as_prompt_doc(doc)
    return render.to_messages(template.turns(pdoc), template.system(pdoc), [])


def google_graphqa_process_results(doc, results):
    template = active_template()
    pdoc = _as_prompt_doc(doc)
    spec = template.answer_spec(pdoc["task"])
    if isinstance(spec, LabelAnswer):
        spec = dataclasses.replace(spec, options=_LABEL_OPTIONS.search(doc["task_description"]).groups())
    gold = spec.parse(str(doc["answer"]))
    return {"accuracy": float(spec.parse(results[0] if results else "") == gold)}
