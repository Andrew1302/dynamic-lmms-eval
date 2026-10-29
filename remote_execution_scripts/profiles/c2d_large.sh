#!/bin/bash
# =============================================================================
# profiles/c2d_large.sh — c2d-s12 (2x RTX 5090 32GB), rebuttal ~30B campaign.
# =============================================================================
# Same box and credentials as profiles/c2d.sh, but a separate root so the
# ~30B-model runs (campaign 19) never share a checkout, venv, .runs/ sentinels
# or dataset dirs with the earlier 4B c2d runs. The venv here is Python 3.12
# from `uv python install` (the box's system Python moved to 3.14).
# =============================================================================

source "$(dirname "${BASH_SOURCE[0]}")/../lib/box.sh"
box_identity C2D_S12

REMOTE_SSD_BASE="${REMOTE_SSD_BASE:-/home/${VM_USER}/dynamic_graphqa_large}"

SSH_KEY="${SSH_KEY:-$HOME/.ssh/vm_c2d_s12}"
