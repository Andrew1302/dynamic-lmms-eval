"""Answer formats: the instruction that asks for one, and the parser that reads it.

These two are deliberately one object. They were previously separated — the
instruction sat in each task YAML's ``pre_prompt`` while the parser lived in the
task's ``utils.py`` — so a reworded prompt could silently degrade scoring with
nothing failing. A template cannot now change how it asks without seeing the
parser that reads the reply.

The parsing logic is moved **verbatim** from
``lmms_eval/tasks/dynamic_graph_benchmark/utils.py``; the regexes below are the
ones benchmarked against the thinkadj sample logs (see their comments). The only
behavioural change: an unrecognised task now raises instead of silently
lower-casing the prediction, which previously masked malformed rows.
"""

from __future__ import annotations

import dataclasses
import re
from abc import ABC, abstractmethod

# Models (InternVL3.5 especially) echo the prompt's answer cue, producing
# "A: Yes" / "Answer: 4". The first-token rule read that as "a" and scored a
# correct answer 0 — 66 connectivity think-arm answers in the thinkadj n=100
# run alone. Strip the cue before token rules.
_ANSWER_PREFIX_RE = re.compile(r"^\s*(?:a|answer|final answer)\s*[:\-]\s*", re.IGNORECASE)

_YES_PATTERNS = {"yes", "y", "true", "t"}
_NO_PATTERNS = {"no", "n", "false", "f"}

# Verbose worked solutions bury the answer mid-prose where neither first- nor
# last-integer is reliable (node ids, color-class listings, edge weights all
# emit integers). An explicit final-answer statement ("the chromatic number
# is 4", "answer: 14", "\boxed{3}") is; take the LAST such statement — the
# model's standing claim. The copula (is|=|:|{) is required so question echoes
# ("path total from vertex 0") don't match. Benchmarked on all thinkadj
# jsonls: coloring +160/-20 vs first-int, shortest_path ±2, connectivity
# +66/-0 (with the prefix strip + unique-word fallback below).
_FINAL_STMT_RE = re.compile(
    r"(?:final answer|answer|chromatic number(?: of the graph)?"
    r"|minimum number of colors(?: needed| required)?"
    r"|\bchi\b(?:\(g\))?|boxed"
    r"|minimum total driving time|minimum[- ]weight path total)"
    r"[^.\d\n]{0,20}?(?:is|=|:|\{)\s*\**\s*(-?\d+)",
    re.IGNORECASE,
)

INTEGER_INSTRUCTION = "Answer with a single integer and nothing else."
YESNO_INSTRUCTION = "Answer with only 'Yes' or 'No'."


class AnswerSpec(ABC):
    """An answer format: how to ask for it, and how to read it back."""

    instruction_text: str

    def instruction(self) -> str:
        return self.instruction_text

    @abstractmethod
    def parse(self, raw: str) -> str:
        """Normalize a model response (or a gold answer) to comparable form."""

    def with_instruction(self, text: str) -> "AnswerSpec":
        """Same parser, different wording — what a CoT template needs."""
        return dataclasses.replace(self, instruction_text=text)


@dataclasses.dataclass(frozen=True)
class IntegerAnswer(AnswerSpec):
    instruction_text: str = INTEGER_INSTRUCTION
    # Prompts that make the model echo vertex indices ("from vertex X to
    # vertex Y") would lock onto a vertex id under a first-integer rule; the
    # last integer is far more often the real answer there.
    prefer_last: bool = False

    def parse(self, raw: str) -> str:
        pred = _strip_cue(raw)
        ints = re.findall(r"-?\d+", pred)
        if not ints:
            return pred.lower()
        if len(ints) == 1:
            return ints[0]
        stmts = list(_FINAL_STMT_RE.finditer(pred))
        if stmts:
            return stmts[-1].group(1)
        last_line_ints = re.findall(r"-?\d+", pred.strip().splitlines()[-1])
        if len(last_line_ints) == 1:
            return last_line_ints[0]
        return ints[-1] if self.prefer_last else ints[0]


@dataclasses.dataclass(frozen=True)
class YesNoAnswer(AnswerSpec):
    instruction_text: str = YESNO_INSTRUCTION
    # Terse answers put the verdict first; a chain of thought puts it LAST, and
    # the first-token rule would score the model's opening word. A template that
    # asks for reasoning must therefore pair itself with prefer_last=True.
    prefer_last: bool = False

    def parse(self, raw: str) -> str:
        pred = _strip_cue(raw)
        if self.prefer_last:
            tail = self._from_tail(pred)
            if tail is not None:
                return tail
        first = pred.lower().split()
        token = re.sub(r"[^a-z]", "", first[0]) if first else ""
        if token in _YES_PATTERNS:
            return "yes"
        if token in _NO_PATTERNS:
            return "no"
        # Short answers whose first token is noise ("*? No.") but that contain
        # exactly one yes/no word are unambiguous. Length-capped so long
        # reasoning prose can't flip on an incidental "yes".
        if len(pred) <= 120:
            words = set(re.findall(r"\b(yes|no)\b", pred.lower()))
            if len(words) == 1:
                return words.pop()
        return token

    @staticmethod
    def _from_tail(pred: str) -> str | None:
        """Read the verdict from the end: last line first, else last mention."""
        lines = [ln for ln in pred.strip().splitlines() if ln.strip()]
        if lines:
            in_last = re.findall(r"\b(yes|no)\b", lines[-1].lower())
            if len(set(in_last)) == 1:
                return in_last[-1]
        anywhere = re.findall(r"\b(yes|no)\b", pred.lower())
        return anywhere[-1] if anywhere else None


def _strip_cue(raw: str) -> str:
    return _ANSWER_PREFIX_RE.sub("", (raw or "").strip())


# An explicit statement ("Final answer: 0, 3") beats the last line: a chain of
# thought may add a justification line after it, full of node ids.
_ANSWER_STMT_RE = re.compile(r"^.*\b(?:final answer|answer)\b[^:\n]*:(.*)$", re.IGNORECASE | re.MULTILINE)
_MARKUP_RE = re.compile(r"\\boxed\{([^}]*)\}|[*`$]")


def _answer_line(raw: str) -> str:
    """The text holding the model's standing answer, with markup removed."""
    text = _MARKUP_RE.sub(lambda m: m.group(1) or "", (raw or "").strip())
    stmts = [m.group(1).strip() for m in _ANSWER_STMT_RE.finditer(text) if m.group(1).strip()]
    if stmts:
        return stmts[-1]
    lines = [ln.strip() for ln in _strip_cue(text).splitlines() if ln.strip()]
    return lines[-1] if lines else ""


@dataclasses.dataclass(frozen=True)
class IntegerOrNoPathAnswer(AnswerSpec):
    """A path length, or "no path" when the endpoints are disconnected.

    The "no path" check comes first: its sentence names both endpoints, whose
    ids would otherwise parse as a length.
    """

    instruction_text: str = "Answer with a single integer, or 'no path' if the nodes are not connected."
    prefer_last: bool = False

    def parse(self, raw: str) -> str:
        line = _answer_line(raw) if self.prefer_last else _strip_cue(raw)
        if re.search(r"\bno path\b", line, re.IGNORECASE):
            return "no path"
        return IntegerAnswer(prefer_last=self.prefer_last).parse(line)


@dataclasses.dataclass(frozen=True)
class NodeSetAnswer(AnswerSpec):
    """An order-insensitive set of node ids; "No nodes." / "none" is the empty set."""

    instruction_text: str = "Answer with a comma-separated list of node ids, or 'none' if there are none."
    prefer_last: bool = False

    def parse(self, raw: str) -> str:
        line = _answer_line(raw) if self.prefer_last else _strip_cue(raw)
        if re.search(r"\b(?:no nodes|none)\b", line, re.IGNORECASE):
            return "none"
        # "The nodes connected to 14 are: 0, 2" -- the query node precedes the colon.
        ids = re.findall(r"\d+", line.rsplit(":", 1)[-1])
        return ",".join(sorted(set(ids), key=int)) if ids else line.lower()


@dataclasses.dataclass(frozen=True)
class LabelAnswer(AnswerSpec):
    """One of the labels the question offers ("Does node 8 like golf or soccer?").

    The options are per document, so the task adapter binds them with
    dataclasses.replace before parsing.
    """

    instruction_text: str = "Answer with only the label."
    prefer_last: bool = False
    options: tuple[str, ...] = ()

    def parse(self, raw: str) -> str:
        if not self.options:
            raise ValueError("LabelAnswer.parse needs the document's options bound first")
        pattern = re.compile(rf"\b({'|'.join(map(re.escape, self.options))})\b", re.IGNORECASE)
        # A chain of thought names both labels while weighing them, so a reply
        # whose answer line names neither ("unknown") must not be rescued from it.
        text = _answer_line(raw) if self.prefer_last else _strip_cue(raw)
        found = pattern.findall(text)
        if found:
            return (found[-1] if self.prefer_last else found[0]).lower()
        return text.lower()


# The benchmark's task set is closed: dynamic-dataset registers exactly these
# three (src/benchmark/tasks/__init__.py). GraphQA's are added below.
_DEFAULTS: dict[str, AnswerSpec] = {
    "coloring": IntegerAnswer(),
    "shortest_path": IntegerAnswer(prefer_last=True),
    "directed_connectivity": YesNoAnswer(),
}

# baharef/GraphQA, one entry per config. Namespaced: "shortest_path" already
# names the weighted benchmark task above, and the two are answered differently.
GRAPHQA_ANSWERS: dict[str, AnswerSpec] = {
    **{f"graphqa/{c}": YesNoAnswer() for c in ("cycle_check", "edge_existence", "reachability")},
    **{f"graphqa/{c}": IntegerAnswer() for c in ("node_count", "edge_count", "node_degree", "triangle_counting", "maximum_flow")},
    "graphqa/shortest_path": IntegerOrNoPathAnswer(),
    "graphqa/connected_nodes": NodeSetAnswer(),
    "graphqa/disconnected_nodes": NodeSetAnswer(),
    "graphqa/node_classification": LabelAnswer(),
}
_DEFAULTS.update(GRAPHQA_ANSWERS)


def default_answer_spec(task: str) -> AnswerSpec:
    """The terse format every campaign up to and including 17_abl_scram used."""
    try:
        return _DEFAULTS[task]
    except KeyError:
        raise KeyError(f"no answer format registered for task {task!r}; known: {sorted(_DEFAULTS)}") from None


COT_TAIL = "When you have finished reasoning, state your final answer on the last line"

_COT_TAIL_BY_KIND = {
    IntegerAnswer: f"{COT_TAIL} as a single integer.",
    YesNoAnswer: f"{COT_TAIL} as only 'Yes' or 'No'.",
    IntegerOrNoPathAnswer: f"{COT_TAIL} as a single integer, or as 'no path' if the nodes are not connected.",
    NodeSetAnswer: f"{COT_TAIL} as a comma-separated list of node ids, or as 'none' if there are none.",
    LabelAnswer: f"{COT_TAIL} as only the label.",
}


def cot_answer_spec(task: str) -> AnswerSpec:
    """Same parsers, retuned to read the answer from the END of a chain of thought.

    Shared by every reasoning template so the instruction wording and the
    prefer_last switch can never drift apart.
    """
    spec = default_answer_spec(task)
    return dataclasses.replace(
        spec,
        instruction_text=_COT_TAIL_BY_KIND[type(spec)],
        prefer_last=True,
    )
