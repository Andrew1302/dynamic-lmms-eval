"""GraphQA answer parsing: every gold answer reads back as itself, and the
reply shapes a chain of thought produces are read the way a person would.

The gold fixture holds every distinct answer in zero_shot_test, per config
(extracted once from baharef/GraphQA), so this runs without the dataset.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import pytest

from prompting.answers import GRAPHQA_ANSWERS, LabelAnswer, cot_answer_spec, default_answer_spec

GOLD = json.loads((Path(__file__).parent / "fixtures" / "graphqa_gold_answers.json").read_text(encoding="utf-8"))


def _bind(spec, task_description: str | None):
    if isinstance(spec, LabelAnswer):
        return dataclasses.replace(spec, options=re.search(r"like (\w+) or (\w+)\?", task_description).groups())
    return spec


def _gold_rows():
    for config, answers in GOLD.items():
        for gold in answers:
            if isinstance(gold, dict):
                yield config, gold["answer"], gold["task_description"]
            else:
                yield config, gold, None


def test_fixture_covers_every_registered_config():
    assert {f"graphqa/{c}" for c in GOLD} == set(GRAPHQA_ANSWERS)


@pytest.mark.parametrize("make_spec", [default_answer_spec, cot_answer_spec], ids=["terse", "cot"])
def test_every_gold_answer_parses_to_a_stable_value(make_spec):
    for config, gold, desc in _gold_rows():
        spec = _bind(make_spec(f"graphqa/{config}"), desc)
        parsed = spec.parse(gold)
        assert parsed, f"{config}: gold {gold!r} parsed to nothing"
        # The gold is its own best prediction.
        assert spec.parse(parsed) == parsed, f"{config}: {gold!r} -> {parsed!r} is not a fixed point"


def _cot(task: str, options: tuple[str, ...] = ()):
    spec = cot_answer_spec(f"graphqa/{task}")
    return dataclasses.replace(spec, options=options) if options else spec


def test_no_path_is_not_read_as_a_length():
    spec = _cot("shortest_path")
    assert spec.parse("There is no path from node 0 to node 1.") == "no path"
    assert spec.parse("Node 3 is unreachable from node 0.\nno path") == "no path"
    assert spec.parse("no path") != spec.parse("0.")


def test_a_node_set_is_compared_as_a_set():
    spec = _cot("connected_nodes")
    assert spec.parse("2, 0, 1") == spec.parse("0, 1, 2.")
    assert spec.parse("0, 8") != spec.parse("0.")


def test_none_and_no_nodes_both_mean_the_empty_set():
    spec = _cot("disconnected_nodes")
    assert spec.parse("None") == spec.parse("No nodes.") == spec.parse("Final answer: none")


def test_a_trailing_justification_does_not_hijack_the_answer():
    spec = _cot("connected_nodes")
    reply = "Node 14 has neighbours 0 and 3.\nFinal answer: 0, 3\n(Node 5 is excluded because node 7 is not adjacent.)"
    assert spec.parse(reply) == spec.parse("0, 3.")


def test_the_query_node_before_a_colon_is_not_part_of_the_set():
    spec = _cot("connected_nodes")
    assert spec.parse("Reasoning...\nThe nodes connected to 14 are: 4, 2") == spec.parse("2, 4.")


def test_bold_markup_is_read_through():
    assert _cot("cycle_check").parse("Checking edges...\n**Yes**") == "yes"
    assert _cot("edge_count").parse("Counting...\n**18**") == "18"


def test_a_label_is_read_from_the_answer_not_the_reasoning():
    spec = _cot("node_classification", ("golf", "soccer"))
    assert spec.parse("Its neighbours mostly like golf, but...\nNode 8 likes soccer.") == "soccer"


def test_a_label_absent_from_the_answer_line_is_not_rescued_from_the_reasoning():
    spec = _cot("node_classification", ("golf", "soccer"))
    assert spec.parse("Half its neighbours like golf, half like soccer.\nNeither") not in ("golf", "soccer")


def test_a_label_needs_its_options_bound():
    with pytest.raises(ValueError):
        _cot("node_classification").parse("golf")


def test_graphqa_shortest_path_does_not_shadow_the_benchmark_task():
    assert type(default_answer_spec("shortest_path")).__name__ == "IntegerAnswer"
    assert type(default_answer_spec("graphqa/shortest_path")).__name__ == "IntegerOrNoPathAnswer"
