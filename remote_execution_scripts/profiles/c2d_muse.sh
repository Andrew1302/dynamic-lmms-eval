#!/bin/bash
# =============================================================================
# profiles/c2d_muse.sh — c2d-s12, Muse-Glimmer-30B runs (campaign 20).
# =============================================================================
# Same box as profiles/c2d_large.sh but its own root and venv: Muse-Glimmer
# needs vllm >= 0.28, while every other campaign stays on the uv.lock pin
# (0.19.1). Never deploy a non-muse job here (its `uv sync` would downgrade
# this venv); the muse confs' REMOTE_SETUP_CMD installs with the override file.
# =============================================================================

source "$(dirname "${BASH_SOURCE[0]}")/../lib/box.sh"
box_identity C2D_S12

REMOTE_SSD_BASE="${REMOTE_SSD_BASE:-/home/${VM_USER}/dynamic_graphqa_muse}"

SSH_KEY="${SSH_KEY:-$HOME/.ssh/vm_c2d_s12}"
