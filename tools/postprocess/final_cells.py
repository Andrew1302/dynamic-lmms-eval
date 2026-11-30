"""The final-paper result set: which organized leaves make each n=500 cell.

A cell is (experiment, model, arm, task/surface, difficulty). Its rows are the union of its
sources, each a (campaign, leaf, doc_id offset): the 0-99 leaf of the original ablation plus the
100-499 leaf of its 500 extension, or one 3x-maze leaf covering 0-499 for connectivity disguise.
Doc ids are re-based to the frozen 10_standard instance index (0-499).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "remote_results"
N_INSTANCES = 500

MODELS = {  # leaf prefix -> (paper name, HF id)
    "qwen": ("Qwen3.5-4B", "Qwen/Qwen3.5-4B"),
    "internvl": ("InternVL3.5-4B", "OpenGVLab/InternVL3_5-4B"),
    "gemma": ("Gemma-4-E2B", "google/gemma-4-E2B-it"),
    "qwen27b": ("Qwen3.5-27B", "Qwen/Qwen3.5-27B"),
    "gemma31b": ("Gemma-4-31B", "google/gemma-4-31B-it"),
    "internvl38b": ("InternVL3.5-38B", "OpenGVLab/InternVL3_5-38B"),
    "muse30b": ("Muse-Glimmer-30B", "meta-models/Muse-Glimmer-30B"),
}
SMALL = ["qwen", "internvl", "gemma"]
LARGE = ["qwen27b", "gemma31b", "internvl38b", "muse30b"]
DIFFS = ["easy", "medium", "hard"]
TASKS = ["coloring", "connectivity", "shortest_path"]
SURFACES = ["original", "disguise"]

# Gemma-4-E2B's no-think cells read their 36_gemma_terse reruns (terse-answer directive, 1024
# tokens) instead of the original leaves, whose shortest-path answers hit the 64-token cap.
GEMMA_TERSE = True
TERSE_CAMPAIGN = "36_gemma_terse"


# Qwen3.5-27B's thinking cells read their 37_qwen27b_think_tp reruns (TP=2) wherever the source
# job ran under PP=2 with preemption; connectivity original (25, almost no preemption) stays.
QWEN27B_TP = True
TP_CAMPAIGN = "37_qwen27b_think_tp"
_TP_SOURCES = {"21_abl_think_large", "26_maze3x_large"}


def _terse(model: str, arm: str, sources: tuple, ts: str = "") -> tuple:
    if GEMMA_TERSE and model == "gemma" and arm != "think":
        return tuple((TERSE_CAMPAIGN, f"{camp}__{leaf}", off) for camp, leaf, off in sources)
    if QWEN27B_TP and model == "qwen27b" and arm == "think":
        return tuple((TP_CAMPAIGN, f"{camp}__{leaf}", off)
                     if camp in _TP_SOURCES or (camp == "25_think500_large" and ts != NO) else (camp, leaf, off)
                     for camp, leaf, off in sources)
    return sources

CO, CD = "coloring/original", "coloring/disguise"
NO, ND = "connectivity/original", "connectivity/disguise"
SO, SD = "shortest_path/original", "shortest_path/disguise"
TS4, TS5 = [CO, CD, SO, SD], [CO, CD, SO, SD, NO]

EXPERIMENTS = {  # key -> (title, what changes vs the main benchmark)
    "main": ("Main benchmark", "Image + question; no thinking. 4B models use the standard config; ~30B models are served on vLLM."),
    "thinking": ("Thinking on / off", "Same inputs with the model's thinking mode on or off (4B models), and thinking on for the ~30B models, whose off arm is the main benchmark."),
    "thinkadj": ("Thinking x adjacency list", "Adjacency list added to the prompt, thinking on and off."),
    "adjlist": ("Adjacency list in the prompt", "Adjacency list added to the prompt; no thinking."),
    "labels_letters": ("Node labels: letters", "Nodes labelled with letters instead of numbers; no thinking."),
    "labels_none": ("Node labels: none", "Nodes drawn without labels; no thinking."),
    "color": ("Node fill colour", "Node fill colour #F1948A instead of #AED6F1 on original images; disguise images unchanged; no thinking."),
    "adjpts": ("Disguise + list + endpoints", "Disguise image plus the adjacency list and a sentence naming the question's endpoints; thinking on and off."),
    "noimg": ("No image", "Same prompt with no image sent; thinking on and off."),
}


@dataclass(frozen=True)
class Cell:
    experiment: str
    model: str
    arm: str  # "think", "nothink" or "-" (experiment has one arm)
    ts: str   # "<task>/<surface>"
    difficulty: str
    sources: tuple[tuple[str, str, int], ...]

    @property
    def task(self) -> str:
        return self.ts.split("/")[0]

    @property
    def surface(self) -> str:
        return self.ts.split("/")[1]


def cells() -> list[Cell]:
    out: list[Cell] = []

    def add(e, m, a, ts, d, *src):
        out.append(Cell(e, m, a, ts, d, _terse(m, a, tuple(src), ts)))

    for d in DIFFS:
        for m in SMALL:
            for ts in TS5:
                add("main", m, "-", ts, d, ("10_standard", f"{m}_{d}", 0))
            add("main", m, "-", ND, d, ("28_maze3x_4b", f"{m}_{d}_standard", 0))
            for a in ["think", "nothink"]:
                # No-think 0-99 of Gemma and of Qwen easy/medium sat on mixed instances; their
                # reruns are the _fix0to99 leaves. Qwen hard no-think was clean.
                fixed = a == "nothink" and (m == "gemma" or (m == "qwen" and d != "hard"))
                base = ("27_think500_4b", f"{m}_{d}_nothink_fix0to99", 0) if fixed else ("15_abl_think", f"{m}_{d}_{a}", 0)
                for ts in TS5:
                    add("thinking", m, a, ts, d, base, ("27_think500_4b", f"{m}_{d}_{a}", 100))
                add("thinking", m, a, ND, d, ("28_maze3x_4b", f"{m}_{d}_think15{a}", 0))
                for ts in TS4:
                    add("thinkadj", m, a, ts, d, ("16_abl_thinkadj", f"{m}_{d}_{a}", 0), ("33_thinkadj500_4b", f"{m}_{d}_{a}_cs", 100))
                add("thinkadj", m, a, NO, d, ("16_abl_thinkadj", f"{m}_{d}_{a}", 0), ("33_thinkadj500_4b", f"{m}_{d}_{a}_connorig", 100))
                add("thinkadj", m, a, ND, d, ("33_thinkadj500_4b", f"{m}_{d}_{a}_maze3x", 0))
                first = ("22_abl_adjpoints", f"qwen_{d}_{a}_adjpts", 0) if m == "qwen" else ("34_adjpts500_4b", f"{m}_{d}_{a}_spfirst100", 0)
                add("adjpts", m, a, SD, d, first, ("34_adjpts500_4b", f"{m}_{d}_{a}_spfrom100", 100))
                add("adjpts", m, a, ND, d, ("34_adjpts500_4b", f"{m}_{d}_{a}_maze3x", 0))
                first = ("23_abl_noimage", f"qwen_{d}_{a}", 0) if m == "qwen" else ("29_noimg500_4b", f"{m}_{d}_{a}_first100", 0)
                for ts in TS5 + [ND]:
                    add("noimg", m, a, ts, d, first, ("29_noimg500_4b", f"{m}_{d}_{a}_from100", 100))
            for e, old, new, sfx in [("adjlist", "12_abl_adjlist", "30_adjlist500_4b", ""),
                                     ("color", "14_abl_color", "32_color500_4b", ""),
                                     ("labels_letters", "13_abl_labels", "31_labels500_4b", "_letters"),
                                     ("labels_none", "13_abl_labels", "31_labels500_4b", "_none")]:
                for ts in TS4:
                    add(e, m, "-", ts, d, (old, f"{m}_{d}{sfx}", 0), (new, f"{m}_{d}{sfx}_cs", 100))
                add(e, m, "-", NO, d, (old, f"{m}_{d}{sfx}", 0), (new, f"{m}_{d}{sfx}_connorig", 100))
                add(e, m, "-", ND, d, (new, f"{m}_{d}{sfx}_maze3x", 0))
        for m in LARGE:
            for ts in TS5:
                add("main", m, "-", ts, d, ("20_standard_muse" if m == "muse30b" else "19_standard_large", f"{m}_{d}", 0))
            add("main", m, "-", ND, d, ("26_maze3x_large", f"{m}_{d}_nothink", 0))
            for ts in TS5:
                add("thinking", m, "think", ts, d, ("21_abl_think_large", f"{m}_{d}_think", 0), ("25_think500_large", f"{m}_{d}_think", 100))
            add("thinking", m, "think", ND, d, ("26_maze3x_large", f"{m}_{d}_think", 0))
    return out


SWEEP_AXES = {"edges": 700, "nodes": 1200}  # rows per task/surface: 100 per sweep value


def sweep_sources(model: str, axis: str, ts: str) -> tuple[str, str]:
    """Size sweeps keep 100 instances per value; only the connectivity maze is redrawn at 3x."""
    return _terse(model, "-", (("35_sweep3x_4b" if ts == ND else "11_sweep_size", f"{model}_{axis}", 0),))[0][:2]


def read_leaf(campaign: str, ts: str, leaf: str) -> list[dict]:
    with open(RESULTS / campaign / ts / f"{leaf}.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_cell(cell: Cell) -> dict[int, dict]:
    """Rows of a cell keyed by frozen instance index; raises on a duplicate index."""
    rows: dict[int, dict] = {}
    for campaign, leaf, offset in cell.sources:
        for r in read_leaf(campaign, cell.ts, leaf):
            i = int(r["doc_id"]) + offset
            if i in rows:
                raise ValueError(f"duplicate instance {i} in {cell}")
            rows[i] = {**r, "doc_id": i}
    return rows
