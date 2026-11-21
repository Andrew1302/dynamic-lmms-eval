#!/bin/bash
# =============================================================================
# profiles/c2d_s02_gpu1.sh — second checkout on c2d-s02, for jobs pinned to GPU 1.
# =============================================================================
# Two jobs on one box need separate checkouts (each repoints
# ./dynamic_graph_benchmark_data). hf_cache, uv_cache and frozen_datasets are
# symlinks into the main root (profile c2d_s02), so nothing is stored twice.
# =============================================================================

source "$(dirname "${BASH_SOURCE[0]}")/../lib/box.sh"
box_identity C2D_S02

REMOTE_SSD_BASE="${REMOTE_SSD_BASE:-/home/${VM_USER}/dynamic_graphqa_gpu1}"

SSH_KEY="${SSH_KEY:-$HOME/.ssh/vm_c2d_s12}"
