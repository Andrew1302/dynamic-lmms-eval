#!/bin/bash
# =============================================================================
# resume_batches.sh — relaunch interrupted on-box batches (e.g. after a reboot).
# =============================================================================
# Usage:
#   ./resume_batches.sh --vm <profile> --name <resume_name> [--after <file>] [--skip <names.txt>] [--dry-run]
#                       -f <batch.txt> [-f ...]
#
# Concatenates the given batch lists in order, drops queue gates (wait_* jobs)
# and every job whose .runs/<job>/exit_code is 0 on the box, and launches the
# rest as one batch named <resume_name>. Finished jobs keep their run logs and
# results; an interrupted job restarts from its first unfinished chunk
# (run_eval.sh skips chunks marked done). --after <file> keeps one gate: the
# new batch first waits until that batch.status file says COMPLETE. --skip <file>
# also drops the job names it lists (jobs that finished on another checkout).
# =============================================================================
set -euo pipefail
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VM=""; NAME=""; AFTER=""; SKIP=""; DRY=0; FILES=()
while [ $# -gt 0 ]; do
    case "$1" in
        --vm) VM="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --after) AFTER="$2"; shift 2 ;;
        --skip) SKIP="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -f) FILES+=("$2"); shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ -n "$VM" ] && [ -n "$NAME" ] && [ ${#FILES[@]} -gt 0 ] || { echo "usage: see header" >&2; exit 2; }

# shellcheck disable=SC1090
source "$_HERE/profiles/$VM.sh"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 -i "$SSH_KEY" -p "$VM_PORT" "$VM_USER@$VM_HOST")
RUNS="${REMOTE_SSD_BASE}/dynamic/dynamic-lmms-eval/.runs"
# The gate file is committed, so it names the home folder without the user.
AFTER="${AFTER/#"/home/$VM_USER/"/\$HOME/}"

jobs=$(cat "${FILES[@]}" | grep -v '^wait_' | grep -v '^\s*$')
done_jobs=$("${SSH[@]}" "cd '$RUNS' && for d in */; do [ \"\$(cat \"\$d/exit_code\" 2>/dev/null)\" = 0 ] && echo \"\${d%/}\"; done" || true)
[ -n "$SKIP" ] && done_jobs="$done_jobs
$(cat "$SKIP")"

out="$_HERE/batches/$NAME.txt"
: > "$out"
if [ -n "$AFTER" ]; then
    gate="wait_${NAME}"
    cat > "$_HERE/jobs/$gate.conf" <<EOF
# Queue gate written by resume_batches.sh: wait for $AFTER to say COMPLETE.
JOB_NAME="$gate"
UPLOAD_PATHS=("README.md")
REMOTE_RUN_CMD='until grep -q COMPLETE $AFTER; do sleep 60; done; echo "gate open \$(date -Iseconds)"'
RESULT_PATHS=("logs/\${JOB_NAME}")
EOF
    echo "$gate" >> "$out"
fi
kept=0; skipped=0
for j in $jobs; do
    if grep -qx "${j##*/}" <<< "$done_jobs"; then skipped=$((skipped + 1)); else echo "$j" >> "$out"; kept=$((kept + 1)); fi
done
echo "[resume] $VM: $skipped finished, $kept to run -> batches/$NAME.txt"
[ "$kept" -gt 0 ] && [ "$DRY" = 0 ] || exit 0
"$_HERE/run_batch_vm.sh" --vm "$VM" -f "$out"
