# Maze resolution 1x-4x: results (2026-11-16)

Qwen3.5 with thinking, connectivity only, the first 100 instances per difficulty of the frozen
`10_standard` (n = 300 per scale; the same instances at every scale). Run on 2x RTX 4090:
4B on s02 (one GPU), 27B on s01 (pipeline-parallel over both GPUs).

**Run settings:** campaign-21 thinking settings, with three deviations:
- the window is 24,576 tokens at every scale;
- the 27B stores its KV cache in fp8 at 0.92 GPU memory. Its 1x easy cell ran with bf16 KV at 0.90, because it had finished before the switch and was kept;
- the original surface runs once, with 1x, so every scale's Pair uses the same originals.

## Overall

| Model | Scale | Maze width (hard) | Visual tokens (hard) | Orig | Disg | Pair | Yes % (disg) | Unclosed thinking | Only-kx / only-1x correct | McNemar z |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | 1x | 450-738 px | 196-529 | 89.0 | 53.3 | 47.0 | 40 | 3 | - | - |
| Qwen3.5-4B | 2x | 900-1476 px | 784-2116 | 89.0 | 53.0 | 48.3 | 54 | 4 | 67 / 68 | -0.09 |
| Qwen3.5-4B | 3x | 1350-2214 px | 1764-4761 | 89.0 | 57.0 | 51.3 | 52 | 5 | 77 / 66 | 0.92 |
| Qwen3.5-4B | 4x | 1800-2952 px | 3136-8464 | 89.0 | 59.0 | 53.0 | 54 | 2 | 82 / 65 | 1.40 |
| Qwen3.5-27B | 1x | 450-738 px | 196-529 | 95.3 | 54.3 | 52.0 | 64 | 2 | - | - |
| Qwen3.5-27B | 2x | 900-1476 px | 784-2116 | 95.3 | 65.0 | 62.7 | 73 | 2 | 75 / 43 | 2.95 |
| Qwen3.5-27B | 3x | 1350-2214 px | 1764-4761 | 95.3 | 72.7 | 69.7 | 70 | 0 | 82 / 27 | 5.27 |
| Qwen3.5-27B | 4x | 1800-2952 px | 3136-8464 | 95.3 | 72.0 | 69.7 | 70 | 0 | 81 / 28 | 5.08 |

Gold Yes rate on these instances is about 51%.

## Disguise accuracy by difficulty (1x / 2x / 3x / 4x)

| Model | Easy | Medium | Hard |
|---|---|---|---|
| Qwen3.5-4B | 53 / 61 / 64 / 59 | 53 / 44 / 49 / 53 | 54 / 54 / 58 / 65 |
| Qwen3.5-27B | 66 / 63 / 78 / 81 | 43 / 61 / 69 / 73 | 54 / 71 / 71 / 62 |

## Reading

- **Qwen3.5-27B:** the disguised maze gets easier with resolution up to 3x, then plateaus.
  - Disg goes 54.3 / 65.0 / 72.7 / 72.0 and Pair 52.0 / 62.7 / 69.7 / 69.7.
  - Significant against 1x from 2x on (z = 2.95, 5.27, 5.08).
  - At 3-4x it closes about 45% of its gap to the original (95.3); it never reaches the 99.0 it gets with the graph as text (campaign 22).
- **Qwen3.5-4B:** a small upward drift (53.3 → 59.0 at 4x), not significant at any scale (largest z = 1.40).
- **Cross-check with s12 (5090, campaign 24):** the 27B 2x gain has the same direction there, but a larger size (57.7 → 73.0 vs 54.3 → 65.0 here). Hardware, KV dtype and sampling all differ, so only within-PoC scale comparisons are clean.

## Files

- **Data and manifests:** `data/x<k>/<diff>/` (git-ignored), `manifests/x<k>_<diff>.sha256`.
- **Sample logs:** `results/logs/poc_maze_x<k>_<diff>_qwen35_<model>/`.
- **Regenerate the tables:** `python poc/maze_resolution/analyze.py poc/maze_resolution/results/logs`.
