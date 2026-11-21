#!/bin/bash
# =============================================================================
# profiles/c2d_s02.sh — c2d-s02 (2x RTX 4090 24GB), shared lab box.
# =============================================================================
# Maze-resolution PoC (poc/maze_resolution) and the planned 4B-panel runs.
# Same key as the s12 profiles; the box's other users may need the GPUs.
# =============================================================================

source "$(dirname "${BASH_SOURCE[0]}")/../lib/box.sh"
box_identity C2D_S02

REMOTE_SSD_BASE="${REMOTE_SSD_BASE:-/home/${VM_USER}/dynamic_graphqa}"

SSH_KEY="${SSH_KEY:-$HOME/.ssh/vm_c2d_s12}"
