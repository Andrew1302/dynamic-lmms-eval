# PoC: maze resolution 1x-4x

Does the disguised maze get easier as its resolution grows? Qwen3.5-4B and Qwen3.5-27B, thinking
arm, connectivity only, the first 100 instances per difficulty of the frozen `10_standard`
(n = 300 per scale). Separate from the paper pipeline: it only reuses `run_eval.sh` and the
frozen first-100 datasets.

- **Scales:** maze `cell_px` 18 (1x), 36, 54, 72 (4x). The original-surface rows keep their
  frozen bytes and run once, with scale 1.
- **Window:** 24,576 tokens at every scale (the 4x hard maze is about 8.5k visual tokens plus
  13,312 generated); otherwise the campaign-21 thinking settings.

```bash
# 1. render (where the frozen first-100 datasets live), per difficulty
python poc/maze_resolution/render_maze_scales.py frozen_datasets/10_standard_easy_first100 easy --scales 1 2 3 4
# 2. run on a box, from the repo root
bash poc/maze_resolution/run_poc.sh 27b
# 3. analyze the fetched logs
python poc/maze_resolution/analyze.py logs
```
