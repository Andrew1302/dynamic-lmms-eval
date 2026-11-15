#!/bin/bash
# =============================================================================
# profiles/c2d_gpu1.sh — c2d-s12 second root, for single-GPU jobs on GPU 1.
# =============================================================================
# Two single-GPU jobs cannot share a checkout: the task YAMLs read the dataset
# through the cwd-relative ./dynamic_graph_benchmark_data symlink. This root
# mirrors c2d_large (same lock, its own .venv/.runs/logs/frozen_datasets); the
# HF cache is a symlink to c2d_large's. Jobs meant for it pin
# CUDA_VISIBLE_DEVICES=1 in their conf.
# =============================================================================

source "$(dirname "${BASH_SOURCE[0]}")/../lib/box.sh"
box_identity C2D_S12

REMOTE_SSD_BASE="${REMOTE_SSD_BASE:-/home/${VM_USER}/dynamic_graphqa_gpu1}"

SSH_KEY="${SSH_KEY:-$HOME/.ssh/vm_c2d_s12}"
