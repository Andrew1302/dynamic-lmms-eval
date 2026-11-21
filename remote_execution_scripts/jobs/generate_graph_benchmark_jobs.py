"""Generate the ablation/sweep job conf files under jobs/graph_benchmark/.

Each conf is a small bash-sourceable file (matching the existing format
used by ``01_deploy.sh`` / ``02_run.sh``) that exports a handful of env
vars consumed by ``examples/models/dynamic_graph_benchmark/run_eval.sh``.

Re-run this script after editing the model lists below; it overwrites
existing confs but leaves any *manually-added* confs alone.

    cd remote_execution_scripts
    python jobs/generate_graph_benchmark_jobs.py

Also emits batches/ manifests so a single ``run_batch.sh -f`` invocation
can chain all jobs in a class (standard, ablation_labels, etc.).
"""

from __future__ import annotations

import dataclasses
import os
import sys
import textwrap
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_OUT_DIR = _HERE / "graph_benchmark"
_BATCH_DIR = _HERE.parent / "batches"
_REPO_ROOT = _HERE.parent.parent

# Single source of truth for the job-name -> NN_campaign mapping. The same
# classifier files fetched results into the numbered tree (tools/postprocess/
# organize_results.py), so a job's CAMPAIGN stamp here and where 04_fetch.sh
# ultimately places it can never drift. Adding a new ablation family means
# adding one SPEC entry there; the drift check at the end of main() flags any
# job that isn't covered.
sys.path.insert(0, str(_REPO_ROOT / "tools" / "postprocess"))
from organize_results import (  # noqa: E402
    campaign_for_name,
    SCRATCH_RE,
    CAMPAIGN_DESC,
)


@dataclasses.dataclass(frozen=True)
class Model:
    short: str  # used in JOB_NAME / DATASET_DIR
    pretrained: str  # HF id


# Primary panel: small-enough to fit on the eval VMs.
# Trimmed to the three models the current campaign cares about
# (Qwen3.5-4B, InternVL3.5-4B, Gemma-4-E2B/"2B"). Add back others here.
MODELS_4B = [
    Model("internvl35_4b", "OpenGVLab/InternVL3_5-4B"),
    Model("qwen35_4b", "Qwen/Qwen3.5-4B"),
    Model("gemma4_e2b", "google/gemma-4-E2B-it"),
]


# Rebuttal ~30B panel (dense), run on c2d with tensor parallelism over both
# RTX 5090s. Per-model vllm settings live in run_eval.sh.
MODELS_LARGE = [
    Model("qwen35_27b", "Qwen/Qwen3.5-27B"),
    Model("gemma4_31b", "google/gemma-4-31B-it"),
    Model("internvl35_38b", "OpenGVLab/InternVL3_5-38B"),
]
_FROZEN_MANIFEST_DIR = "examples/models/dynamic_graph_benchmark/frozen_datasets"
MODEL_MUSE = Model("museglimmer_30b", "meta-models/Muse-Glimmer-30B")
_MUSE_OVERRIDE = "examples/models/dynamic_graph_benchmark/muse_vllm_override.txt"

STANDARD_N = 5000
ABLATION_N = 500
# Difficulty-separated label/color ablation: n per task per difficulty. The
# ablation only needs to detect a shift, so 100/task/difficulty is enough.
ABLATION_DIFF_N = 100
TASKS = "coloring directed_connectivity shortest_path"
DIFFICULTY = "medium"
DIFFICULTY_OVERRIDES = "shortest_path=easy"

# Difficulty-separated standard runs: one job per (difficulty, model), n=500
# generations/task (→ 1500 direct + 1500 disguise rows). Each difficulty is
# pure — every task is rendered at that difficulty (no per-task override), so
# the three runs form a clean easy→medium→hard gradient.
STANDARD_DIFFICULTIES = ("easy", "medium", "hard")
STANDARD_DIFF_N = 500

# Adjacency-list ablation: same difficulty-separated layout as the standard
# runs but a lighter n=100/task (the ablation only needs to detect a shift,
# not estimate accuracy tightly). The dynamic-dataset INCLUDE_ADJ_MATRIX flag
# now renders a text adjacency *list* (see dynamic-dataset "replace adj matrix
# with adj list").
ADJLIST_DIFF_N = 100

# Sweep config. Node ranges cover the union of the three difficulty
# presets (3..14 across tasks). Edge values are picked to span the
# observed edge-count ranges seen in the three difficulties.
SWEEP_NODE_VALUES = "3..14"
SWEEP_NODE_SPV = 100
SWEEP_EDGE_VALUES = "3,5,8,12,18,25,35"  # log-ish, covers easy..hard
SWEEP_EDGE_SPV = 100

# Chunking. CHUNK_SIZE rows per lmms-eval invocation; sentinels under
# $RUN_DIR/chunks/ let a re-run of ./02_run.sh resume from the first
# failed/pending chunk. 0 = no chunking. Values must be even to keep
# direct/disguise pairs together (prepare bumps odd values up by 1).
# Standard 5k runs amortise model-load overhead better at higher chunk
# sizes; small ablation runs stay effectively monolithic at 500.
CHUNK_STANDARD = 500
CHUNK_ABLATION = 100
CHUNK_SWEEP = 200

# Thinking-vs-no-thinking ablation. n=100/task/difficulty; one arm per THINKING
# value. Thinking generations are long (max_new_tokens=4096) and slow, so the
# think arm uses a smaller chunk so a mid-run failure resumes with less lost work.
THINK_ABLATION_N = 100
CHUNK_THINK = 50
# The frozen first-100 subsets are pre-chunked at 200 rows (3 chunks per job).
CHUNK_THINK_LARGE = 200
# Instances 100-499 are pre-chunked at 600 rows: fewer engine restarts for the
# decode-bound thinking arm.
CHUNK_THINK500 = 600
# The 3x-maze datasets hold 1000 connectivity rows per difficulty, pre-chunked at 500.
CHUNK_MAZE3X = 500

# Thinking-ablation panel — all three 4B models. Qwen3.5-4B is now included:
# its no-think arm is coerced terse by a reasoning_prompt directive (fits the
# 1024-tok answer budget) and its think arm uses vllm's native thinking-token
# budget (12288) so its heavy over-deliberation force-closes </think> instead of
# truncating the answer (was ~40% lost → ~0%). InternVL3.5 (R1 <think> prompt,
# fp8) and Gemma-4-E2B (enable_thinking, bf16) as before. Per-model thinking
# mechanism + budgets all live in run_eval.sh keyed on MODEL_PRETRAINED.
THINK_MODELS = MODELS_4B


_PREAMBLE = """\
# =============================================================================
# Generated by remote_execution_scripts/jobs/generate_graph_benchmark_jobs.py
# Do not edit by hand — re-run the generator instead.
# =============================================================================
"""

_FOOTER = textwrap.dedent("""\

    UPLOAD_PATHS=(
        "lmms_eval"
        "tools"
        "examples/models/dynamic_graph_benchmark"
        "pyproject.toml"
        "uv.lock"
        "setup.py"
        "README.md"
    )

    DATASET_UPLOAD_PATHS=(
        "src"
        "pyproject.toml"
        "uv.lock"
    )

    REMOTE_SETUP_CMD="__SETUP_CMD__"

    REMOTE_RUN_CMD="bash examples/models/dynamic_graph_benchmark/run_eval.sh"
""")

_RESULT_PATHS = ('"logs/${JOB_NAME}"', '"${DATASET_DIR}"', '"${DATASET_DIR}_images"')
_SETUP_CMD = "uv sync && uv pip install adjustText cartopy"


def _compare_pairs_block(tasks: str) -> str:
    """Build a COMPARE_PAIRS bash array covering only the job's TASKS.

    07_batch_report.sh's collect_paired_job indexes by_task_ts for *every*
    referenced pair, so a pair whose task produced no jsonl raises KeyError
    and the whole job is dropped as NO_DATA. Coloring-only jobs therefore
    must reference only the coloring pair. The spec format is uniform:
    ``<task>:dynamic_graph_benchmark_<task>_direct:..._disguise``.
    """
    lines = ["\nCOMPARE_PAIRS=("]
    for t in tasks.split():
        lines.append(
            f'    "{t}:dynamic_graph_benchmark_{t}_direct:'
            f'dynamic_graph_benchmark_{t}_disguise"'
        )
    lines.append(")\n")
    return "\n".join(lines)


def _write_conf(
    *,
    name: str,
    description: str,
    env: dict[str, str],
    dataset_dir: str | None = None,
    result_paths: tuple[str, ...] = _RESULT_PATHS,
    setup_cmd: str = _SETUP_CMD,
) -> Path:
    """Write a single bash-sourceable conf. ``env`` keys are exported."""
    lines: list[str] = [_PREAMBLE, f"# {description}\n"]
    # Each env var as a bash assignment (sourced into the parent shell
    # via 01_deploy.sh / 02_run.sh / run_eval.sh's env contract).
    lines.append(f'JOB_NAME="{name}"\n')
    lines.append(f'DATASET_DIR="{dataset_dir or f"./dataset_{name}"}"\n')
    # Provenance: which numbered campaign this job belongs to. 04_fetch.sh files
    # the fetched run under this campaign in remote_results/. Empty for
    # smoke/experimental jobs (they land in _scratch/).
    campaign = campaign_for_name(name)
    if campaign:
        lines.append(f'export CAMPAIGN="{campaign}"\n')
    for k, v in env.items():
        lines.append(f'export {k}="{v}"\n')
    lines.append("export DATASET_DIR\n")
    lines.append("export JOB_NAME\n")
    lines.append(_FOOTER.replace("__SETUP_CMD__", setup_cmd))
    lines.append("\nRESULT_PATHS=(\n" + "".join(f"    {p}\n" for p in result_paths) + ")\n")
    # COMPARE_PAIRS is derived from the job's TASKS so single-task jobs (e.g.
    # the coloring re-run) don't reference pairs with no data — see
    # _compare_pairs_block. TASKS defaults to all three tasks via _standard_env.
    tasks = env.get("TASKS", "coloring directed_connectivity shortest_path")
    lines.append(_compare_pairs_block(tasks))

    path = _OUT_DIR / f"{name}.conf"
    # newline="\n" prevents Path.write_text from doing platform translation on
    # Windows — bash + `source` chokes on `export FOO\r` lines.
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path


def _standard_env(num_samples: int, chunk_size: int) -> dict[str, str]:
    return {
        "NUM_SAMPLES": str(num_samples),
        "DIFFICULTY": DIFFICULTY,
        "DIFFICULTY_OVERRIDES": DIFFICULTY_OVERRIDES,
        "TASKS": TASKS,
        "LABEL_STYLE": "numeric",
        "NODE_COLOR": "#AED6F1",
        "EDGE_STYLE": "straight",
        "INCLUDE_ADJ_MATRIX": "0",
        "CHUNK_SIZE": str(chunk_size),
    }


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _BATCH_DIR.mkdir(parents=True, exist_ok=True)

    batches: dict[str, list[str]] = {}

    # --- Standard jobs: difficulty-separated, n=500/task, 4B panel ------------
    # One job per (difficulty, model): graph_bench_standard_<difficulty>_<model>.
    # Ordered difficulty-major so the batch runs easy→medium→hard.
    batches["standard"] = []
    for diff in STANDARD_DIFFICULTIES:
        for m in MODELS_4B:
            name = f"graph_bench_standard_{diff}_{m.short}"
            env = _standard_env(STANDARD_DIFF_N, CHUNK_STANDARD)
            env["DIFFICULTY"] = diff
            # Pure per-difficulty: every task rendered at this difficulty.
            env.pop("DIFFICULTY_OVERRIDES", None)
            env["MODEL_PRETRAINED"] = m.pretrained
            _write_conf(
                name=name,
                description=f"Standard run (n={STANDARD_DIFF_N}/task, difficulty={diff}) for {m.pretrained}",
                env=env,
            )
            batches["standard"].append(name)

    # --- Rebuttal: standard re-run with the ~30B panel (campaign 19) ----------
    # Inputs are the exact 10_standard datasets, frozen + checksum-verified
    # (run_eval FROZEN_DATASET_MANIFEST): the generator code that produced them
    # was never committed, so regenerating cannot reproduce them byte for byte.
    # One batch per model (the whole c2d box serves one model at a time), plus a
    # 10-row/task hard smoke per model that files into _scratch.
    for m in MODELS_LARGE:
        batches[f"large_standard_{m.short}"] = []
        for diff in STANDARD_DIFFICULTIES:
            env = _standard_env(STANDARD_DIFF_N, CHUNK_STANDARD)
            env["DIFFICULTY"] = diff
            env.pop("DIFFICULTY_OVERRIDES", None)
            env["MODEL_PRETRAINED"] = m.pretrained
            env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}.sha256"
            if m.short.startswith("internvl"):
                env["INTERNVL_HF_PARITY"] = "1"
            frozen = dict(dataset_dir=f"./frozen_datasets/10_standard_{diff}",
                          result_paths=('"logs/${JOB_NAME}"',))
            name = f"graph_bench_large_standard_{diff}_{m.short}"
            _write_conf(
                name=name,
                description=f"Rebuttal standard run (frozen 10_standard {diff} inputs, n={STANDARD_DIFF_N}/task) for {m.pretrained}",
                env=env, **frozen,
            )
            batches[f"large_standard_{m.short}"].append(name)
            if diff == "hard":
                smoke = f"graph_bench_large_smoke_hard_{m.short}"
                _write_conf(
                    name=smoke,
                    description=f"Smoke (LMMS_LIMIT=10/task/chunk) of {name}",
                    env={**env, "LMMS_LIMIT": "10"}, **frozen,
                )
                batches[f"large_smoke_{m.short}"] = [smoke]
                # Thinking probe on the same smoke rows: does reasoning close the
                # gap to the frontier probe (GPT-5.6 reasons; the standard arm doesn't)?
                if m.short == "qwen35_27b":
                    think = f"graph_bench_large_smokethink_hard_{m.short}"
                    _write_conf(name=think, description=f"Thinking probe on the smoke rows of {name}",
                                env={**env, "LMMS_LIMIT": "10", "THINKING": "1"}, **frozen)
                    batches[f"large_smokethink_{m.short}"] = [think]

    # Backend bridge: 10_standard ran InternVL3.5-4B through the HF wrapper (bf16),
    # but the 38B only fits through vllm (fp8 LM). Re-running the 4B through the
    # 38B's exact vllm path on the same frozen inputs isolates the backend effect.
    batches["large_bridge_internvl35_4b"] = []
    for diff in STANDARD_DIFFICULTIES:
        env = _standard_env(STANDARD_DIFF_N, CHUNK_STANDARD)
        env["DIFFICULTY"] = diff
        env.pop("DIFFICULTY_OVERRIDES", None)
        env["MODEL_PRETRAINED"] = "OpenGVLab/InternVL3_5-4B"
        env["MODEL_NAME_OVERRIDE"] = "vllm"
        env["INTERNVL_HF_PARITY"] = "1"
        env["VLLM_GPU_UTIL_OVERRIDE"] = "0.90"
        env["VLLM_MAX_NUM_SEQS_OVERRIDE"] = "128"
        env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}.sha256"
        name = f"graph_bench_large_bridge_{diff}_internvl35_4b"
        _write_conf(
            name=name,
            description=f"Backend bridge: InternVL3.5-4B via the 38B vllm path (frozen 10_standard {diff} inputs)",
            env=env, dataset_dir=f"./frozen_datasets/10_standard_{diff}",
            result_paths=('"logs/${JOB_NAME}"',),
        )
        batches["large_bridge_internvl35_4b"].append(name)
    # Thinking arm for the ~30B panel (campaign 21), comparable to 15_abl_think:
    # its instances are the first 100 per subtask of 10_standard, so the frozen
    # prefix subset gives the same samples (byte-identical images to the
    # standard arm) and the no-think arm is the matching rows of campaign 19.
    # Per-family thinking settings mirror the 4B think jobs (InternVL: vllm +
    # internvl_r1_v1, no HF parity, exactly as its 4B sibling ran).
    for m in MODELS_LARGE:
        batches[f"large_think_{m.short}"] = []
        for diff in STANDARD_DIFFICULTIES:
            env = _standard_env(THINK_ABLATION_N, CHUNK_THINK_LARGE)
            env["DIFFICULTY"] = diff
            env.pop("DIFFICULTY_OVERRIDES", None)
            env["THINKING"] = "1"
            env["MODEL_PRETRAINED"] = m.pretrained
            env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_first100.sha256"
            if m.short.startswith("internvl"):
                env["INTERNVL_R1_VARIANT"] = "internvl_r1_v1"
            frozen = dict(dataset_dir=f"./frozen_datasets/10_standard_{diff}_first100",
                          result_paths=('"logs/${JOB_NAME}"',))
            name = f"graph_bench_large_think_{diff}_{m.short}"
            _write_conf(name=name,
                        description=f"Thinking arm (first 100/task of frozen 10_standard {diff}) for {m.pretrained}",
                        env=env, **frozen)
            batches[f"large_think_{m.short}"].append(name)
            if diff == "hard":
                smoke = f"graph_bench_large_thinksmoke_hard_{m.short}"
                _write_conf(name=smoke, description=f"Smoke (LMMS_LIMIT=5/task/chunk) of {name}",
                            env={**env, "LMMS_LIMIT": "5"}, **frozen)
                batches[f"large_thinksmoke_{m.short}"] = [smoke]

    batches["large_think_all"] = [n for m in MODELS_LARGE for n in batches[f"large_think_{m.short}"]]

    # Thinking arm completed to n=500 (campaign 25): instances 100-499 of
    # 10_standard; 0-99 are campaign 21 and are reused. Connectivity's disguise
    # waits on the maze-resolution decision, so connectivity runs its original
    # surface only. Same settings as campaign 21; Muse runs from its own venv.
    think500_parts = {"cs": {"TASKS": "coloring shortest_path"},
                      "connorig": {"TASKS": "directed_connectivity", "TASK_VARIANTS": "direct"}}
    for m in MODELS_LARGE + [MODEL_MUSE]:
        batches[f"large_think500_{m.short}"] = []
        for diff in STANDARD_DIFFICULTIES:
            for part, extra in think500_parts.items():
                env = _standard_env(THINK_ABLATION_N, CHUNK_THINK500)
                env["DIFFICULTY"] = diff
                env.pop("DIFFICULTY_OVERRIDES", None)
                env["THINKING"] = "1"
                env["MODEL_PRETRAINED"] = m.pretrained
                env.update(extra)
                env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_from100.sha256"
                if m.short.startswith("internvl"):
                    env["INTERNVL_R1_VARIANT"] = "internvl_r1_v1"
                frozen = dict(dataset_dir=f"./frozen_datasets/10_standard_{diff}_from100",
                              result_paths=('"logs/${JOB_NAME}"',))
                if m is MODEL_MUSE:
                    frozen["setup_cmd"] = f"uv pip install -e . --override {_MUSE_OVERRIDE}"
                name = f"graph_bench_large_think500_{part}_{diff}_{m.short}"
                _write_conf(name=name,
                            description=f"Thinking arm, instances 100-499 of frozen 10_standard {diff} ({part}) for {m.pretrained}",
                            env=env, **frozen)
                batches[f"large_think500_{m.short}"].append(name)

    # Final-paper mazes at 3x (campaign 26): the connectivity disguise of all 500
    # instances, maze cell 18 -> 54 px, both arms, with each model's campaign
    # 19/21 settings. The datasets hold only connectivity rows
    # (tools/derive_hires_disguise.py --tasks directed_connectivity --only-tasks).
    batches["maze3x_large"], batches["maze3x_muse"] = [], []
    for thinking in ("0", "1"):
        arm = "think" if thinking == "1" else "nothink"
        for m in MODELS_LARGE + [MODEL_MUSE]:
            for diff in STANDARD_DIFFICULTIES:
                n = THINK_ABLATION_N if thinking == "1" else STANDARD_DIFF_N
                env = _standard_env(n, CHUNK_MAZE3X)
                env["DIFFICULTY"] = diff
                env.pop("DIFFICULTY_OVERRIDES", None)
                env["THINKING"] = thinking
                env["MODEL_PRETRAINED"] = m.pretrained
                env.update({"TASKS": "directed_connectivity", "TASK_VARIANTS": "disguise"})
                env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_maze3x.sha256"
                if m.short.startswith("internvl"):
                    env["INTERNVL_R1_VARIANT" if thinking == "1" else "INTERNVL_HF_PARITY"] = (
                        "internvl_r1_v1" if thinking == "1" else "1")
                frozen = dict(dataset_dir=f"./frozen_datasets/10_standard_{diff}_maze3x",
                              result_paths=('"logs/${JOB_NAME}"',))
                if m is MODEL_MUSE:
                    frozen["setup_cmd"] = f"uv pip install -e . --override {_MUSE_OVERRIDE}"
                name = f"graph_bench_maze3x_{arm}_{diff}_{m.short}"
                _write_conf(name=name,
                            description=f"Maze at 3x, connectivity disguise ({arm}, {diff}, all 500) for {m.pretrained}",
                            env=env, **frozen)
                batches["maze3x_muse" if m is MODEL_MUSE else "maze3x_large"].append(name)

    # --- Rebuttal round 2: Qwen3.5-4B and -27B, both arms, first 100/task ------
    # P1 (22): adjacency list + the question's endpoints in text. adjpts =
    # disguise prompts with the endpoints sentence (only conn/sp have one);
    # adjfull = the 4B thinkadj prompts as-is, both surfaces (27B only: the 4B
    # already ran them). P2 (23): the main experiment with no image sent.
    # The 4B runs one job per RTX 5090: GPU0 jobs in c2d_large, GPU1 jobs in
    # c2d_gpu1 (a separate checkout), pinned via CUDA_VISIBLE_DEVICES.
    qwen4b = next(m for m in MODELS_4B if m.short == "qwen35_4b")
    qwen27b = next(m for m in MODELS_LARGE if m.short == "qwen35_27b")
    families = [  # name prefix, dataset suffix, extra env, models
        ("adjpts", "_first100_adjpts", {"TASKS": "directed_connectivity shortest_path",
                                        "TASK_VARIANTS": "disguise", "INCLUDE_ADJ_MATRIX": "1"},
         [qwen4b, qwen27b]),
        ("adjfull", "_first100_adj", {"INCLUDE_ADJ_MATRIX": "1"}, [qwen27b]),
        ("noimg", "_first100", {"NO_IMAGE": "1"}, [qwen4b, qwen27b]),
    ]
    reb = {"4b": [], "27b": []}
    for prefix, suffix, extra, models in families:
        for m in models:
            for thinking in ("0", "1"):
                arm = "think" if thinking == "1" else "nothink"
                for diff in STANDARD_DIFFICULTIES:
                    env = _standard_env(THINK_ABLATION_N, CHUNK_THINK_LARGE)
                    env["DIFFICULTY"] = diff
                    env.pop("DIFFICULTY_OVERRIDES", None)
                    env["THINKING"] = thinking
                    env["MODEL_PRETRAINED"] = m.pretrained
                    env.update(extra)
                    env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}{suffix}.sha256"
                    tier = "27b" if m is qwen27b else "4b"
                    if tier == "4b":
                        # One job per 32 GiB card: the VM-sized max_num_seqs=6 would
                        # leave most of it idle (scheduling only; same model config).
                        env["VLLM_MAX_NUM_SEQS_OVERRIDE"] = "64"
                    name = f"graph_bench_{prefix}_{arm}_{diff}_{m.short}"
                    reb[tier].append((name, env, diff))
                    _write_conf(name=name, description=f"Rebuttal {prefix} ({arm}, {diff}) for {m.pretrained}",
                                env=env, dataset_dir=f"./frozen_datasets/10_standard_{diff}{suffix}",
                                result_paths=('"logs/${JOB_NAME}"',))
    # GPU split for the 4B: alternate jobs (think and no-think interleave) and
    # rewrite each conf with its card pinned.
    for gpu in ("0", "1"):
        batches[f"rebuttal_4b_gpu{gpu}"] = []
    seen = {"0": 0, "1": 0}
    for name, env, diff in reb["4b"]:
        arm = env["THINKING"]
        gpu = str(seen[arm] % 2)
        seen[arm] += 1
        env = {**env, "CUDA_VISIBLE_DEVICES": gpu}
        _write_conf(name=name, description=f"Rebuttal job on GPU {gpu}",
                    env=env, dataset_dir=f"./frozen_datasets/10_standard_{diff}"
                    + next(s for p, s, _, _ in families if name.startswith(f"graph_bench_{p}_")),
                    result_paths=('"logs/${JOB_NAME}"',))
        batches[f"rebuttal_4b_gpu{gpu}"].append(name)
    # 27B: thinking first in priority order (no-think collapses to constant
    # answers on the disguise), the no-think jobs only if time remains.
    batches["rebuttal_27b"] = ([n for n, e, _ in reb["27b"] if e["THINKING"] == "1"]
                               + [n for n, e, _ in reb["27b"] if e["THINKING"] == "0"])

    # P3 (24): the conn and coloring disguise re-rendered at 2x (same instances,
    # frozen originals reused for Pair). The 4B runs on GPU0 of c2d_large.
    hires = {"4b": [], "27b": []}
    for m in (qwen4b, qwen27b):
        tier = "27b" if m is qwen27b else "4b"
        for thinking in ("1", "0"):
            arm = "think" if thinking == "1" else "nothink"
            for diff in STANDARD_DIFFICULTIES:
                env = _standard_env(THINK_ABLATION_N, CHUNK_THINK_LARGE)
                env["DIFFICULTY"] = diff
                env.pop("DIFFICULTY_OVERRIDES", None)
                env["THINKING"] = thinking
                env["MODEL_PRETRAINED"] = m.pretrained
                env.update({"TASKS": "directed_connectivity coloring", "TASK_VARIANTS": "disguise"})
                env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_first100_hires2x.sha256"
                if tier == "4b":
                    env.update({"VLLM_MAX_NUM_SEQS_OVERRIDE": "64", "CUDA_VISIBLE_DEVICES": "0"})
                name = f"graph_bench_hires_{arm}_{diff}_{m.short}"
                hires[tier].append(name)
                _write_conf(name=name, description=f"Rebuttal hires2x ({arm}, {diff}) for {m.pretrained}",
                            env=env, dataset_dir=f"./frozen_datasets/10_standard_{diff}_first100_hires2x",
                            result_paths=('"logs/${JOB_NAME}"',))
    # Thinking first: the no-think disguise collapses to constant answers.
    batches["rebuttal_hires_4b_think_gpu0"] = [n for n in hires["4b"] if "_think_" in n]
    batches["rebuttal_hires_27b"] = hires["27b"]

    # Muse-Glimmer-30B (campaign 20): same frozen inputs, but its arch needs a
    # newer vllm, so it lives in a separate venv (profile c2d_muse) whose setup
    # installs with the override instead of the uv.lock `uv sync`.
    muse_setup = f"uv pip install -e . --override {_MUSE_OVERRIDE}"
    batches["muse_standard"] = []
    for diff in STANDARD_DIFFICULTIES:
        env = _standard_env(STANDARD_DIFF_N, CHUNK_STANDARD)
        env["DIFFICULTY"] = diff
        env.pop("DIFFICULTY_OVERRIDES", None)
        env["MODEL_PRETRAINED"] = MODEL_MUSE.pretrained
        env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}.sha256"
        frozen = dict(dataset_dir=f"./frozen_datasets/10_standard_{diff}",
                      result_paths=('"logs/${JOB_NAME}"',), setup_cmd=muse_setup)
        name = f"graph_bench_muse_standard_{diff}_{MODEL_MUSE.short}"
        _write_conf(
            name=name,
            description=f"Rebuttal standard run (frozen 10_standard {diff} inputs) for {MODEL_MUSE.pretrained}",
            env=env, **frozen,
        )
        batches["muse_standard"].append(name)
        if diff == "hard":
            smoke = f"graph_bench_muse_smoke_hard_{MODEL_MUSE.short}"
            _write_conf(name=smoke, description=f"Smoke (LMMS_LIMIT=10/task/chunk) of {name}",
                        env={**env, "LMMS_LIMIT": "10"}, **frozen)
            batches["muse_smoke"] = [smoke]

    # Muse thinking arm (campaign 21, beside the rest of the ~30B panel): same
    # first-100 instances, run from the Muse venv; smoke first in the queue.
    batches["muse_think"] = []
    for diff in STANDARD_DIFFICULTIES:
        env = _standard_env(THINK_ABLATION_N, CHUNK_THINK_LARGE)
        env["DIFFICULTY"] = diff
        env.pop("DIFFICULTY_OVERRIDES", None)
        env["THINKING"] = "1"
        env["MODEL_PRETRAINED"] = MODEL_MUSE.pretrained
        env["FROZEN_DATASET_MANIFEST"] = f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_first100.sha256"
        frozen = dict(dataset_dir=f"./frozen_datasets/10_standard_{diff}_first100",
                      result_paths=('"logs/${JOB_NAME}"',), setup_cmd=muse_setup)
        name = f"graph_bench_large_think_{diff}_{MODEL_MUSE.short}"
        _write_conf(name=name,
                    description=f"Thinking arm (first 100/task of frozen 10_standard {diff}) for {MODEL_MUSE.pretrained}",
                    env=env, **frozen)
        batches["muse_think"].append(name)
        if diff == "hard":
            smoke = f"graph_bench_large_thinksmoke_hard_{MODEL_MUSE.short}"
            _write_conf(name=smoke, description=f"Smoke (LMMS_LIMIT=5/task/chunk) of {name}",
                        env={**env, "LMMS_LIMIT": "5"}, **frozen)
            batches["muse_think"].insert(0, smoke)

    # The whole campaign as one on-box queue (run_batch_vm.sh), InternVL last.
    batches["large_all"] = [n for m in MODELS_LARGE for n in batches[f"large_standard_{m.short}"]]
    batches["large_all"] += batches["large_bridge_internvl35_4b"]

    # NOTE (2026-07-16): χ-controlled coloring (uniform {2,3,4}, linear 2→3→4)
    # is now the prepare tool's UNCONDITIONAL behavior, so the old separate
    # `*_coloring_*` SPECIAL_COLORING jobs are gone: coloring rides in every
    # base job's TASKS alongside conn+shortest_path. The old 03_coloring_chi
    # campaign is absorbed into 01_standard. This halves the job count per
    # ablation family.

    # --- Label-style ablation: letters + none, difficulty-separated, n=100 ----
    # One job per (style, difficulty, model), all three tasks (coloring is
    # χ-controlled by default). Mirrors the standard difficulty layout so the
    # report keeps a clean easy→medium→hard gradient per model.
    batches["ablation_labels"] = []
    batches["ablation_labels_letters"] = []
    batches["ablation_labels_none"] = []
    for style in ("letters", "none"):
        for diff in STANDARD_DIFFICULTIES:
            for m in MODELS_4B:
                name = f"graph_bench_ablation_labels_{style}_{diff}_{m.short}"
                env = _standard_env(ABLATION_DIFF_N, CHUNK_ABLATION)
                env["DIFFICULTY"] = diff
                env.pop("DIFFICULTY_OVERRIDES", None)
                env["LABEL_STYLE"] = style
                env["MODEL_PRETRAINED"] = m.pretrained
                _write_conf(
                    name=name,
                    description=(
                        f"Ablation: label_style={style}, all tasks "
                        f"(n={ABLATION_DIFF_N}/task, difficulty={diff}) for {m.pretrained}"
                    ),
                    env=env,
                )
                batches["ablation_labels"].append(name)
                batches[f"ablation_labels_{style}"].append(name)

    # --- Node-color ablation: alt color, difficulty-separated, n=100 ----------
    # One job per (difficulty, model), all three tasks.
    batches["ablation_color"] = []
    alt_color = "#F1948A"
    for diff in STANDARD_DIFFICULTIES:
        for m in MODELS_4B:
            name = f"graph_bench_ablation_color_{diff}_{m.short}"
            env = _standard_env(ABLATION_DIFF_N, CHUNK_ABLATION)
            env["DIFFICULTY"] = diff
            env.pop("DIFFICULTY_OVERRIDES", None)
            env["NODE_COLOR"] = alt_color
            env["MODEL_PRETRAINED"] = m.pretrained
            _write_conf(
                name=name,
                description=(
                    f"Ablation: node_color={alt_color}, all tasks "
                    f"(n={ABLATION_DIFF_N}/task, difficulty={diff}) for {m.pretrained}"
                ),
                env=env,
            )
            batches["ablation_color"].append(name)

    # --- Adjacency-list ablation: difficulty-separated, n=100/task, 4B panel --
    # One job per (difficulty, model): graph_bench_ablation_adjlist_<diff>_<m>.
    # Pure per-difficulty (every task rendered at this difficulty, no override)
    # so the runs form a clean easy→medium→hard gradient, mirroring the
    # standard layout. INCLUDE_ADJ_MATRIX=1 now appends a text adjacency *list*
    # to the prompt (the flag name is retained for compatibility).
    batches["ablation_adjlist"] = []
    for diff in STANDARD_DIFFICULTIES:
        for m in MODELS_4B:
            name = f"graph_bench_ablation_adjlist_{diff}_{m.short}"
            env = _standard_env(ADJLIST_DIFF_N, CHUNK_ABLATION)
            env["DIFFICULTY"] = diff
            env.pop("DIFFICULTY_OVERRIDES", None)
            env["INCLUDE_ADJ_MATRIX"] = "1"
            env["MODEL_PRETRAINED"] = m.pretrained
            _write_conf(
                name=name,
                description=(
                    f"Ablation: include adjacency list in prompt "
                    f"(n={ADJLIST_DIFF_N}/task, difficulty={diff}) for {m.pretrained}"
                ),
                env=env,
            )
            batches["ablation_adjlist"].append(name)

    # --- Sweep over nodes: 4B panel, 250 samples per value --------------------
    batches["sweep_nodes"] = []
    for m in MODELS_4B:
        name = f"graph_bench_sweep_nodes_{m.short}"
        env = _standard_env(
            ABLATION_N, CHUNK_SWEEP
        )  # NUM_SAMPLES ignored in sweep mode
        env["MODEL_PRETRAINED"] = m.pretrained
        env["CONSTRAINT"] = "nodes"
        env["CONSTRAINT_VALUES"] = SWEEP_NODE_VALUES
        env["SAMPLES_PER_VALUE"] = str(SWEEP_NODE_SPV)
        # Difficulty overrides don't apply in sweep mode.
        env.pop("DIFFICULTY_OVERRIDES", None)
        _write_conf(
            name=name,
            description=f"Sweep: vertex-count axis ({SWEEP_NODE_VALUES}, {SWEEP_NODE_SPV}/value) for {m.pretrained}",
            env=env,
        )
        batches["sweep_nodes"].append(name)

    # --- Sweep over edges: 4B panel, 100 samples per value --------------------
    batches["sweep_edges"] = []
    for m in MODELS_4B:
        name = f"graph_bench_sweep_edges_{m.short}"
        env = _standard_env(ABLATION_N, CHUNK_SWEEP)
        env["MODEL_PRETRAINED"] = m.pretrained
        env["CONSTRAINT"] = "edges"
        env["CONSTRAINT_VALUES"] = SWEEP_EDGE_VALUES
        env["SAMPLES_PER_VALUE"] = str(SWEEP_EDGE_SPV)
        env.pop("DIFFICULTY_OVERRIDES", None)
        _write_conf(
            name=name,
            description=f"Sweep: edge-count axis ({SWEEP_EDGE_VALUES}, {SWEEP_EDGE_SPV}/value) for {m.pretrained}",
            env=env,
        )
        batches["sweep_edges"].append(name)

    # --- Thinking vs no-thinking ablation: difficulty-separated, n=100/task ----
    # Two arms (THINKING=0/1) × 3 difficulties × 3 models, all three tasks per
    # job (coloring χ-controlled by default). The run_eval THINKING flag flips
    # enable_thinking (vllm) / the R1 system prompt (InternVL) and raises
    # max_new_tokens so the <think> block can close. Think jobs are the
    # expensive ones (long reasoning).
    think_jobs: list[str] = []
    nothink_jobs: list[str] = []
    for mode, thinking in (("nothink", "0"), ("think", "1")):
        bucket = think_jobs if thinking == "1" else nothink_jobs
        chunk = CHUNK_THINK if thinking == "1" else CHUNK_ABLATION
        for diff in STANDARD_DIFFICULTIES:
            for m in THINK_MODELS:
                name = f"graph_bench_think_{mode}_{diff}_{m.short}"
                env = _standard_env(THINK_ABLATION_N, chunk)
                env["DIFFICULTY"] = diff
                env.pop("DIFFICULTY_OVERRIDES", None)
                env["THINKING"] = thinking
                env["MODEL_PRETRAINED"] = m.pretrained
                # InternVL runs through vllm for the ablation (batched/fast, and
                # temperature actually applies — the HF wrapper silently drops it).
                # Its R1 thinking is set by run_eval via system_prompt=internvl_r1.
                # Both arms use vllm so they differ only by thinking; Gemma already
                # maps to vllm.
                if m.short == "internvl35_4b":
                    env["MODEL_NAME_OVERRIDE"] = "vllm"
                    env["INTERNVL_R1_VARIANT"] = "internvl_r1_v1"  # commit-rule R1 (0% trunc, best acc)
                _write_conf(
                    name=name,
                    description=(
                        f"Thinking ablation ({mode}): all tasks, "
                        f"n={THINK_ABLATION_N}/task, difficulty={diff} "
                        f"for {m.pretrained}"
                    ),
                    env=env,
                )
                bucket.append(name)

    batches["think_ablation"] = think_jobs + nothink_jobs

    # --- Final paper, 4B panel on the 4090s (s01/s02): everything at n=500 ----
    # Each job extends a paper campaign with that campaign's own settings
    # (_paper_env): "think15" = the thinking ablation above (InternVL on vllm +
    # R1 prompt), "standard10" = the standard jobs (InternVL on the HF wrapper).
    # 27: instances 100-499 of the thinking ablation (both arms) and a re-run of
    # its no-think 0-99 cells that ran on mixed instances (Qwen easy/medium,
    # Gemma all). 28: connectivity disguise with the maze at 3x, all 500, for
    # the standard run and both thinking-ablation arms. 29: no image, n=500.
    # run_eval sizes Gemma-E2B for the 12 GiB VMs (batch 4, util 0.97). On a 4090 batch 4
    # starves vllm, and 64 live sequences need activation headroom that 0.97 leaves out.
    GEMMA_4090_ENV = {"BATCH_SIZE": "256", "VLLM_GPU_UTIL_OVERRIDE": "0.90",
                      "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

    # Connectivity's disguise lives only in 28; scheduling runs 64 sequences.
    def _paper_env(m, kind, thinking, diff, chunk):
        env = _standard_env(THINK_ABLATION_N if kind == "think15" else STANDARD_DIFF_N, chunk)
        env["DIFFICULTY"] = diff
        env.pop("DIFFICULTY_OVERRIDES", None)
        env["MODEL_PRETRAINED"] = m.pretrained
        env["VLLM_MAX_NUM_SEQS_OVERRIDE"] = "64"
        if m.short == "gemma4_e2b":
            env.update(GEMMA_4090_ENV)
        if kind == "think15":
            env["THINKING"] = thinking
            if m.short == "internvl35_4b":
                env["MODEL_NAME_OVERRIDE"] = "vllm"
                env["INTERNVL_R1_VARIANT"] = "internvl_r1_v1"
        return env

    parts = {"cs": {"TASKS": "coloring shortest_path"},
             "connorig": {"TASKS": "directed_connectivity", "TASK_VARIANTS": "direct"}}
    final4b = {m.short: [] for m in MODELS_4B}
    for m in MODELS_4B:
        for thinking in ("1", "0"):
            arm = "think" if thinking == "1" else "nothink"
            for diff in STANDARD_DIFFICULTIES:
                # 27: instances 100-499 of the thinking ablation
                for part, extra in parts.items():
                    env = {**_paper_env(m, "think15", thinking, diff, CHUNK_THINK500), **extra,
                           "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_from100.sha256"}
                    name = f"graph_bench_think500_{arm}_{part}_{diff}_{m.short}"
                    final4b[m.short].append((name, env, f"./frozen_datasets/10_standard_{diff}_from100",
                                             f"Thinking ablation ({arm}, {part}), instances 100-499, {diff}, {m.pretrained}"))
                # 27: re-run of the no-think 0-99 cells that ran on mixed instances
                if thinking == "0" and (m.short == "gemma4_e2b" or (m.short == "qwen35_4b" and diff != "hard")):
                    for part, extra in parts.items():
                        env = {**_paper_env(m, "think15", "0", diff, CHUNK_THINK_LARGE), **extra,
                               "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_first100.sha256"}
                        name = f"graph_bench_think500fix_nothink_{part}_{diff}_{m.short}"
                        final4b[m.short].append((name, env, f"./frozen_datasets/10_standard_{diff}_first100",
                                                 f"Thinking ablation no-think re-run on the correct 0-99 ({part}), {diff}, {m.pretrained}"))
                # 28: maze at 3x, all 500
                kinds = [("think15", f"think15{arm}")] + ([("standard10", "standard")] if thinking == "0" else [])
                for kind, tag in kinds:
                    env = {**_paper_env(m, kind, thinking, diff, CHUNK_MAZE3X),
                           "TASKS": "directed_connectivity", "TASK_VARIANTS": "disguise",
                           "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_maze3x.sha256"}
                    name = f"graph_bench_maze3x4b_{tag}_{diff}_{m.short}"
                    final4b[m.short].append((name, env, f"./frozen_datasets/10_standard_{diff}_maze3x",
                                             f"Maze at 3x, connectivity disguise ({tag}), all 500, {diff}, {m.pretrained}"))
                # 29: no image, n=500 (Qwen's 0-99 already ran in campaign 23)
                for rng, suffix, chunk in (("from100", "_from100", CHUNK_THINK500), ("first100", "_first100", CHUNK_THINK_LARGE)):
                    if rng == "first100" and m.short == "qwen35_4b":
                        continue
                    env = {**_paper_env(m, "think15", thinking, diff, chunk), "NO_IMAGE": "1",
                           "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}{suffix}.sha256"}
                    name = f"graph_bench_noimg500_{arm}_{rng}_{diff}_{m.short}"
                    final4b[m.short].append((name, env, f"./frozen_datasets/10_standard_{diff}{suffix}",
                                             f"No image ({arm}), instances {rng}, {diff}, {m.pretrained}"))
    # Two jobs at a time per box, one per RTX 4090 (each GPU has its own
    # checkout, profile c2d_s0X / c2d_s0X_gpu1); a model's jobs alternate cards.
    # s02 runs Qwen then Gemma; s01 runs InternVL.
    # After the 2026-11-19 outage Gemma's remaining main jobs moved to s02 with
    # its ablations, leaving s01 to InternVL.
    boxes = {"s02": ["qwen35_4b", "gemma4_e2b"], "s01": ["internvl35_4b"]}
    for box, shorts in boxes.items():
        for gpu in ("0", "1"):
            batches[f"final4b_{box}_gpu{gpu}"] = []
        for short in shorts:
            for k, (name, env, ddir, desc) in enumerate(final4b[short]):
                gpu = str(k % 2)
                _write_conf(name=name, description=f"{desc} (GPU {gpu})", env={**env, "CUDA_VISIBLE_DEVICES": gpu},
                            dataset_dir=ddir, result_paths=('"logs/${JOB_NAME}"',))
                batches[f"final4b_{box}_gpu{gpu}"].append(name)

    # --- Final paper, the remaining 4B ablations at n=500 (campaigns 30-35) ---
    # Inputs from tools/build_final_datasets.sh: instances 100-499 of each
    # ablation (0-99 already ran) and the connectivity disguise of all 500 at 3x.
    # 30/31/32 = adjacency list / label styles / node colour with the standard
    # settings, 33/34 = adjacency list (+ endpoints sentence) with the thinking-
    # ablation settings, 35 = the size sweeps' mazes at 3x. Queued after final4b.
    abl = {m.short: [] for m in MODELS_4B}

    def _abl_job(m, name, env, ddir, desc):
        abl[m.short].append((name, env, ddir, desc))

    def _cells(m, prefix, kind, thinking, diff, knobs, rest_ds, maze_ds, arm_tag):
        for part, extra in parts.items():
            env = {**_paper_env(m, kind, thinking, diff, CHUNK_THINK500), **knobs, **extra,
                   "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_{rest_ds}.sha256"}
            _abl_job(m, f"graph_bench_{prefix}_{arm_tag}_{part}_{diff}_{m.short}", env,
                     f"./frozen_datasets/10_standard_{diff}_{rest_ds}",
                     f"{prefix} ({arm_tag}, {part}), instances 100-499, {diff}, {m.pretrained}")
        env = {**_paper_env(m, kind, thinking, diff, CHUNK_MAZE3X), **knobs,
               "TASKS": "directed_connectivity", "TASK_VARIANTS": "disguise",
               "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_{maze_ds}.sha256"}
        _abl_job(m, f"graph_bench_{prefix}_{arm_tag}_maze3x_{diff}_{m.short}", env,
                 f"./frozen_datasets/10_standard_{diff}_{maze_ds}",
                 f"{prefix} ({arm_tag}), connectivity disguise at 3x, all 500, {diff}, {m.pretrained}")

    for m in MODELS_4B:
        for diff in STANDARD_DIFFICULTIES:
            _cells(m, "adjlist500", "standard10", "0", diff, {"INCLUDE_ADJ_MATRIX": "1"}, "from100_adj", "maze3x_adj", "nothink")
            for style in ("letters", "none"):
                _cells(m, f"labels500{style}", "standard10", "0", diff, {"LABEL_STYLE": style},
                       f"from100_{style}", f"maze3x_{style}", "nothink")
            _cells(m, "color500", "standard10", "0", diff, {"NODE_COLOR": "#F1948A"}, "from100_color", "maze3x", "nothink")
            for thinking in ("1", "0"):
                arm = "think" if thinking == "1" else "nothink"
                _cells(m, "thinkadj500", "think15", thinking, diff, {"INCLUDE_ADJ_MATRIX": "1"},
                       "from100_adj", "maze3x_adj", arm)
                # 34: endpoints sentence, disguise only: maze at 3x for all 500,
                # shortest path 100-499 (+ 0-99 for the models that never ran it).
                knobs = {"INCLUDE_ADJ_MATRIX": "1", "TASK_VARIANTS": "disguise"}
                env = {**_paper_env(m, "think15", thinking, diff, CHUNK_MAZE3X), **knobs,
                       "TASKS": "directed_connectivity",
                       "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_maze3x_adjpts.sha256"}
                _abl_job(m, f"graph_bench_adjpts500_{arm}_maze3x_{diff}_{m.short}", env,
                         f"./frozen_datasets/10_standard_{diff}_maze3x_adjpts",
                         f"adjpts500 ({arm}), maze at 3x, all 500, {diff}, {m.pretrained}")
                for rng, chunk in (("from100", CHUNK_THINK500), ("first100", CHUNK_THINK_LARGE)):
                    if rng == "first100" and m.short == "qwen35_4b":
                        continue
                    env = {**_paper_env(m, "think15", thinking, diff, chunk), **knobs, "TASKS": "shortest_path",
                           "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/10_standard_{diff}_{rng}_adjpts.sha256"}
                    _abl_job(m, f"graph_bench_adjpts500_{arm}_sp{rng}_{diff}_{m.short}", env,
                             f"./frozen_datasets/10_standard_{diff}_{rng}_adjpts",
                             f"adjpts500 ({arm}), shortest path, instances {rng}, {diff}, {m.pretrained}")
        for axis, values, spv in (("edges", SWEEP_EDGE_VALUES, SWEEP_EDGE_SPV), ("nodes", SWEEP_NODE_VALUES, SWEEP_NODE_SPV)):
            env = _standard_env(ABLATION_N, CHUNK_MAZE3X)
            env.pop("DIFFICULTY_OVERRIDES", None)
            env.update({"MODEL_PRETRAINED": m.pretrained, "CONSTRAINT": axis, "CONSTRAINT_VALUES": values,
                        "SAMPLES_PER_VALUE": str(spv), "TASKS": "directed_connectivity", "TASK_VARIANTS": "disguise",
                        "VLLM_MAX_NUM_SEQS_OVERRIDE": "64",
                        "FROZEN_DATASET_MANIFEST": f"{_FROZEN_MANIFEST_DIR}/sweep_{axis}_maze3x.sha256"})
            if m.short == "gemma4_e2b":
                env.update(GEMMA_4090_ENV)
            _abl_job(m, f"graph_bench_sweep500_{axis}_maze3x_{m.short}", env, f"./frozen_datasets/sweep_{axis}_maze3x",
                     f"Size sweep ({axis}), connectivity disguise at 3x, {spv}/value, {m.pretrained}")

    # s02 finishes Qwen first, so it also takes Gemma's ablations; s01 keeps InternVL's.
    abl_boxes = {"s02": ["qwen35_4b", "gemma4_e2b"], "s01": ["internvl35_4b"]}
    for box, shorts in abl_boxes.items():
        for gpu in ("0", "1"):
            batches[f"final4b_abl_{box}_gpu{gpu}"] = []
        for short in shorts:
            for k, (name, env, ddir, desc) in enumerate(abl[short]):
                gpu = str(k % 2)
                _write_conf(name=name, description=f"{desc} (GPU {gpu})", env={**env, "CUDA_VISIBLE_DEVICES": gpu},
                            dataset_dir=ddir, result_paths=('"logs/${JOB_NAME}"',))
                batches[f"final4b_abl_{box}_gpu{gpu}"].append(name)
    # Split across the two eval VMs. Interleave *within* each arm so vm02 and
    # vm03 each get ~half the (slow) think jobs and ~half the no-think jobs —
    # balance by cost, not job count.
    batches["think_ablation_vm02"] = think_jobs[0::2] + nothink_jobs[0::2]
    batches["think_ablation_vm03"] = think_jobs[1::2] + nothink_jobs[1::2]

    # --- Thinking × adjacency-list combined ablation --------------------------
    # Crosses the two ablation axes: run the *entire, already-proven* thinking
    # ablation (both arms, 3 models, 3 difficulties, all tasks, the per-model
    # think mechanism + fp8/budget tuning that live in run_eval.sh) but ALSO
    # inject the text adjacency list into the prompt (INCLUDE_ADJ_MATRIX=1). The
    # only difference from graph_bench_think_* is the adjacency-list prompt, so
    # the think-vs-nothink effect stays directly comparable to the image-only
    # thinking ablation, and thinkadj-vs-think isolates the adjacency effect.
    def _emit_thinkadj(job_prefix, num_samples, thinking_chunk, difficulties, smoke,
                       start_index=0):
        think_j: list[str] = []
        nothink_j: list[str] = []
        for mode, thinking in (("nothink", "0"), ("think", "1")):
            bucket = think_j if thinking == "1" else nothink_j
            chunk = thinking_chunk if thinking == "1" else CHUNK_ABLATION
            for diff in difficulties:
                for m in THINK_MODELS:
                    name = f"{job_prefix}_{mode}_{diff}_{m.short}"
                    env = _standard_env(num_samples, chunk)
                    env["DIFFICULTY"] = diff
                    env.pop("DIFFICULTY_OVERRIDES", None)
                    env["INCLUDE_ADJ_MATRIX"] = "1"
                    env["THINKING"] = thinking
                    # Incremental run: generate samples [start_index, +num_samples)
                    # so an existing lower-N run can be reused (prefix-stable gen).
                    if start_index:
                        env["START_INDEX"] = str(start_index)
                    env["MODEL_PRETRAINED"] = m.pretrained
                    # Mirror the pure thinking ablation exactly: InternVL runs
                    # through vllm with the commit-rule R1 preset (0% trunc).
                    if m.short == "internvl35_4b":
                        env["MODEL_NAME_OVERRIDE"] = "vllm"
                        env["INTERNVL_R1_VARIANT"] = "internvl_r1_v1"
                    _write_conf(
                        name=name,
                        description=(
                            f"Thinking×adjacency-list ablation ({mode}"
                            f"{', SMOKE' if smoke else ''}): all tasks, "
                            f"adjacency list injected in prompt, "
                            f"n={num_samples}/task, difficulty={diff} "
                            f"for {m.pretrained}"
                        ),
                        env=env,
                    )
                    bucket.append(name)
        return think_j, nothink_j

    # Full combined ablation: 2 arms × 3 diff × 3 models = 18 jobs (all tasks
    # per job), n=100/task. Same cost-balanced VM interleave as the pure
    # thinking ablation.
    ta_think, ta_nothink = _emit_thinkadj(
        "graph_bench_thinkadj", THINK_ABLATION_N, CHUNK_THINK,
        STANDARD_DIFFICULTIES, smoke=False,
    )
    batches["thinkadj_ablation"] = ta_think + ta_nothink
    batches["thinkadj_ablation_vm02"] = ta_think[0::2] + ta_nothink[0::2]
    batches["thinkadj_ablation_vm03"] = ta_think[1::2] + ta_nothink[1::2]

    # --- thinkadj at n=500 (standard sample size), INCREMENTAL ----------------
    # The n=100 thinkadj run already exists. Generation is prefix-stable (sample i
    # = f(seed, task, i), independent of N — verified), so we only run the extra
    # 400 samples (indices 100..499, START_INDEX=100) per cell and POOL with the
    # existing 100 at report time to get an exact n=500 result. Same per-model
    # think mechanism/budgets as thinkadj (all in run_eval.sh). 18 jobs.
    inc_think, inc_nothink = _emit_thinkadj(
        "graph_bench_thinkadj500inc", 400, CHUNK_THINK,
        STANDARD_DIFFICULTIES, smoke=False, start_index=100,
    )
    batches["thinkadj500inc"] = inc_think + inc_nothink
    # Cost-balanced VM split: interleave within each arm so each VM gets ~half
    # the slow (InternVL) think jobs and ~half the fast no-think jobs.
    batches["thinkadj500inc_vm02"] = inc_think[0::2] + inc_nothink[0::2]
    batches["thinkadj500inc_vm03"] = inc_think[1::2] + inc_nothink[1::2]

    # Smoke gate: hard only (worst case for prompt length + over-deliberation),
    # n=10, both arms, all 3 models = 6 jobs. Confirms before
    # the multi-hour full run that (a) the adjacency list is injected alongside
    # thinking, (b) the longer prompt doesn't OOM the 12 GiB card, (c) reasoning
    # still closes (Qwen native budget) with ~0 truncation, (d) the answer stays
    # isolated from the adjacency-list integers. Split 6/6 across the two VMs.
    sm_think, sm_nothink = _emit_thinkadj(
        "graph_bench_thinkadjsmoke", 10, CHUNK_THINK, ("hard",), smoke=True,
    )
    batches["thinkadj_smoke"] = sm_think + sm_nothink
    batches["thinkadj_smoke_vm02"] = sm_think[0::2] + sm_nothink[0::2]
    batches["thinkadj_smoke_vm03"] = sm_think[1::2] + sm_nothink[1::2]

    # --- Scrambled-image (no-image control) x thinking x adjacency-list -------
    # Identical to the thinkadj THINK condition (adjacency list + thinking) except
    # the rendered image is pixel-shuffled at eval load (SCRAMBLE_IMAGE=1, handled
    # in utils.dynamic_graph_benchmark_doc_to_visual): the image is present with
    # identical vision-token cost but carries no recoverable graph structure. If
    # accuracy matches the intact-image thinkadj run, the image wasn't helping —
    # a "dummy but necessary" control. Think arm only. (NO_IMAGE=1, drop image
    # entirely, is also wired in doc_to_visual for the later true-no-image run.)
    # Both arms: think (reasoning on) and nothink (reasoning off) — so the image
    # effect can be read in each arm, giving the full 2x2 with the intact-image
    # thinkadj runs (intact/scrambled x think/nothink).
    def _emit_scram(difficulties):
        think_j: list[str] = []
        nothink_j: list[str] = []
        for mode, thinking in (("think", "1"), ("nothink", "0")):
            bucket = think_j if thinking == "1" else nothink_j
            chunk = CHUNK_THINK if thinking == "1" else CHUNK_ABLATION
            for diff in difficulties:
                for m in THINK_MODELS:
                    name = f"graph_bench_scram_{mode}_{diff}_{m.short}"
                    env = _standard_env(THINK_ABLATION_N, chunk)
                    env["DIFFICULTY"] = diff
                    env.pop("DIFFICULTY_OVERRIDES", None)
                    env["INCLUDE_ADJ_MATRIX"] = "1"
                    env["THINKING"] = thinking
                    env["SCRAMBLE_IMAGE"] = "1"
                    env["MODEL_PRETRAINED"] = m.pretrained
                    if m.short == "internvl35_4b":
                        env["MODEL_NAME_OVERRIDE"] = "vllm"
                        env["INTERNVL_R1_VARIANT"] = "internvl_r1_v1"
                    _write_conf(
                        name=name,
                        description=(
                            f"Scrambled-image (no-image control) + {mode} + adjacency list: "
                            f"all tasks, n={THINK_ABLATION_N}/task, "
                            f"difficulty={diff} for {m.pretrained}"
                        ),
                        env=env,
                    )
                    bucket.append(name)
        return think_j, nothink_j

    scram_think, scram_nothink = _emit_scram(STANDARD_DIFFICULTIES)
    batches["scram_ablation"] = scram_think + scram_nothink
    # Cost-balanced VM split, same interleave as the other think-family batches.
    batches["scram_ablation_vm02"] = scram_think[0::2] + scram_nothink[0::2]
    batches["scram_ablation_vm03"] = scram_think[1::2] + scram_nothink[1::2]

    # --- Combined difficulty-separated ablation batch -------------------------
    # labels(letters+none) + node-color, difficulty-separated, n=100/task, all
    # three tasks (coloring via special χ∈{2,3,4}). This is the single manifest
    # to hand to run_batch.sh for the full campaign.
    batches["ablation_labels_color_100"] = (
        list(batches["ablation_labels"]) + list(batches["ablation_color"])
    )

    # --- Emit batch manifests -------------------------------------------------
    # load_job() takes the conf path *relative to jobs/* without the .conf
    # suffix, so for confs in graph_benchmark/ the job id is
    # "graph_benchmark/<name>".
    total = 0
    for batch_name, job_names in batches.items():
        manifest = _BATCH_DIR / f"{batch_name}.txt"
        manifest.write_text(
            "\n".join(f"graph_benchmark/{n}" for n in job_names) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        total += len(job_names)
        print(f"[batch] {batch_name}: {len(job_names)} jobs -> {manifest}")

    print(
        f"\nWrote {total} conf files under {_OUT_DIR}/ and "
        f"{len(batches)} batch manifests under {_BATCH_DIR}/."
    )

    # Drift guard: every emitted job must resolve to a campaign or be an
    # explicit smoke/experimental job (-> _scratch). Anything else means a new
    # family was added without a matching SPEC in organize_results.py, so its
    # fetched results would sit unfiled. Report the numbered layout + flag gaps.
    all_names = sorted({n for names in batches.values() for n in names})
    by_campaign: dict[str, int] = {}
    unclassified: list[str] = []
    for n in all_names:
        camp = campaign_for_name(n)
        if camp:
            by_campaign[camp] = by_campaign.get(camp, 0) + 1
        elif not SCRATCH_RE.search(n):
            unclassified.append(n)
    print("\nCampaign layout (job-name -> remote_results/NN_campaign):")
    for camp in sorted(CAMPAIGN_DESC):
        print(f"  {camp:18s} {by_campaign.get(camp, 0):3d} jobs")
    if unclassified:
        print("\n!! UNCLASSIFIED jobs (add a SPEC to tools/postprocess/"
              "organize_results.py so fetches file them):")
        for n in unclassified:
            print(f"     {n}")


if __name__ == "__main__":
    main()
