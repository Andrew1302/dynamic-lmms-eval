"""Rerun confs for Gemma-4-E2B's no-think cells with the terse-answer directive (campaign 36).

run_eval.sh now gives Gemma-4-E2B's no-think arm the same "final answer only" directive and
1024-token budget as Qwen3.5, Gemma-4-31B and Muse; before, its shortest-path answers ran into
the 64-token cap before any number. Every job behind a Gemma no-think cell of the final paper
(tools/postprocess/final_cells.py) is copied as `<job>__terse`, on exactly the inputs it had:
jobs that already read a frozen dataset keep it; the main benchmark reads the frozen
10_standard; older jobs that generated their data at run time read a frozen copy of the
dataset they generated (`old_<job>`, built on the box from the copy kept in remote_results or on
vm03). Where a cell's coloring came from a different dataset than its other tasks (a separate
chi-controlled coloring run), SPLITS reruns the two parts as `__terse` (connectivity and shortest
path) and `__tersecol` (coloring), each from the dataset that matches the cell row for row.

usage: python remote_execution_scripts/jobs/make_gemma_terse_jobs.py
writes jobs/gemma_terse/*.conf, batches/gemma_terse_s02_gpu{0,1}.txt, and prints the
datasets the jobs read.
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "postprocess"))
import organize_results as O  # noqa: E402
from final_cells import ND, SWEEP_AXES, TS5, cells, sweep_sources  # noqa: E402

JOBS = REPO / "remote_execution_scripts" / "jobs"
OUT = JOBS / "gemma_terse"
BATCHES = REPO / "remote_execution_scripts" / "batches"
MANIFESTS = "examples/models/dynamic_graph_benchmark/frozen_datasets"
CAMPAIGN = "36_gemma_terse"
# The 4090 settings of the original final4b Gemma jobs (scheduling only).
GEMMA_ENV = {"VLLM_MAX_NUM_SEQS_OVERRIDE": "64", "BATCH_SIZE": "256", "VLLM_GPU_UTIL_OVERRIDE": "0.90",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
DROP = set(GEMMA_ENV) | {"CUDA_VISIBLE_DEVICES", "CAMPAIGN", "FROZEN_DATASET_MANIFEST"}


def source_jobs() -> list[str]:
    """Jobs whose leaves feed a Gemma-4-E2B no-think cell or sweep."""
    need = set()
    for c in cells():
        if c.model == "gemma" and c.arm != "think":
            need.update((camp, leaf) for camp, leaf, _ in c.sources)
    for axis in SWEEP_AXES:
        for ts in TS5 + [ND]:
            need.add(sweep_sources("gemma", axis, ts))
    produced = collections.defaultdict(list)
    for conf in (JOBS / "graph_benchmark").glob("*gemma4_e2b.conf"):
        m = O.match_job(conf.stem)
        if m:
            produced[(m[0], m[1].format(**m[2]))].append(conf.stem)
    missing = [k for k in need if not produced.get(k)]
    if missing:
        raise SystemExit(f"no job produces {missing}")
    return sorted({j for k in need for j in produced[k]})


CONN_SP = "directed_connectivity shortest_path"
# job -> [(suffix, frozen dataset or None for the default, TASKS or None to keep)] where no single
# dataset holds all of a cell's rows.
SPLITS = {}
for _d in ("easy", "medium", "hard"):
    _adj = f"10_standard_{_d}_first100_adj"
    SPLITS[f"graph_bench_ablation_adjlist_{_d}_gemma4_e2b"] = [("__terse", None, CONN_SP), ("__tersecol", _adj, "coloring")]
    _thinkadj_col = "old_vm03_graph_bench_thinkadj_nothink_hard_gemma4_e2b" if _d == "hard" else _adj
    SPLITS[f"graph_bench_thinkadj_nothink_{_d}_gemma4_e2b"] = [("__terse", None, CONN_SP), ("__tersecol", _thinkadj_col, "coloring")]
for _d in ("easy", "medium"):
    SPLITS[f"graph_bench_ablation_labels_letters_{_d}_gemma4_e2b"] = [
        ("__terse", None, CONN_SP), ("__tersecol", f"old_vm03_graph_bench_ablation_labels_letters_{_d}_gemma4_e2b", "coloring")]
for _s in ("edges", "nodes"):
    SPLITS[f"graph_bench_sweep_{_s}_gemma4_e2b"] = [("__terse", f"old_sweep_src_{_s}", None)]


def terse_conf(job: str, gpu: int, suffix: str = "__terse", dataset: str | None = None,
               tasks: str | None = None) -> tuple[str, str]:
    """(conf text, frozen dataset name) for one rerun job."""
    text = (JOBS / "graph_benchmark" / f"{job}.conf").read_text(encoding="utf-8")
    frozen = re.search(r'^export FROZEN_DATASET_MANIFEST=".*/([^/]+)\.sha256"$', text, re.M)
    if dataset:
        name = dataset
    elif frozen:
        name = frozen.group(1)
    elif job.startswith("graph_bench_standard_"):
        name = f"10_standard_{re.search(r'_(easy|medium|hard)_', job).group(1)}"
    else:
        name = f"old_{job}"
    lines = []
    for line in text.splitlines():
        m = re.match(r'^(?:export )?([A-Z_]+)=', line)
        key = m.group(1) if m else None
        if key in DROP:
            continue
        if key == "JOB_NAME":
            line = f'JOB_NAME="{job}{suffix}"'
        elif key == "TASKS" and tasks:
            line = f'export TASKS="{tasks}"'
        elif key == "DATASET_DIR":
            line = f'DATASET_DIR="./frozen_datasets/{name}"'
        elif key == "CHUNK_SIZE":
            line = 'export CHUNK_SIZE="600"'
        elif line == "export DATASET_DIR":
            env = {"CAMPAIGN": CAMPAIGN, **GEMMA_ENV, "FROZEN_DATASET_MANIFEST": f"{MANIFESTS}/{name}.sha256",
                   "CUDA_VISIBLE_DEVICES": str(gpu)}
            lines += [f'export {k}="{v}"' for k, v in env.items()]
        lines.append(line)
    header = (f"# Gemma-4-E2B no-think rerun with the terse-answer directive (campaign {CAMPAIGN}),\n"
              f"# a copy of {job} on the same inputs. Written by make_gemma_terse_jobs.py.\n")
    return header + "\n".join(lines) + "\n", name


def priority(job: str) -> int:
    """Main-table cells first, sweeps last."""
    for i, key in enumerate(["standard_", "maze3x4b_standard", "think500", "maze3x4b_think15", "noimg500"]):
        if key in job:
            return i
    return 9 if "sweep" in job else 5


def main() -> int:
    OUT.mkdir(exist_ok=True)
    jobs = sorted(source_jobs(), key=lambda j: (priority(j), j))
    queues = {0: [], 1: []}
    datasets = collections.Counter()
    for old in OUT.glob("*.conf"):
        old.unlink()
    k = 0
    for job in jobs:
        for suffix, dataset, tasks in SPLITS.get(job, [("__terse", None, None)]):
            gpu = k % 2
            k += 1
            text, name = terse_conf(job, gpu, suffix, dataset, tasks)
            if (f'JOB_NAME="{job}{suffix}"' not in text or f"{MANIFESTS}/{name}.sha256" not in text
                    or (tasks and f'TASKS="{tasks}"' not in text)):
                raise SystemExit(f"{job}{suffix}: conf rewrite failed")
            (OUT / f"{job}{suffix}.conf").write_text(text, encoding="utf-8", newline="\n")
            queues[gpu].append(f"gemma_terse/{job}{suffix}")
            datasets[name] += 1
    for gpu, q in queues.items():
        (BATCHES / f"gemma_terse_s02_gpu{gpu}.txt").write_text("\n".join(q) + "\n", encoding="utf-8", newline="\n")
    print(f"{k} jobs from {len(jobs)} source jobs: gpu0 {len(queues[0])}, gpu1 {len(queues[1])}")
    print("datasets:", " ".join(sorted(datasets)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
