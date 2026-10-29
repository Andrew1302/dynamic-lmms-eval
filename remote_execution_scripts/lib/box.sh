#!/bin/bash
# box_identity <PREFIX>: set VM_USER, VM_HOST and VM_PORT from <PREFIX>_USER, <PREFIX>_HOST and <PREFIX>_PORT, read from
# the shell env or remote_execution_scripts/.env (gitignored), so no profile commits a server's address. An explicit
# VM_USER, VM_HOST or VM_PORT still wins.
box_identity() {
    local env_file field var val
    env_file="$(dirname "${BASH_SOURCE[0]}")/../.env"
    for field in USER HOST PORT; do
        var="VM_$field"
        [ -z "${!var:-}" ] || continue
        var="$1_$field"
        val="${!var:-}"
        if [ -z "$val" ] && [ -f "$env_file" ]; then
            val="$(sed -n "s/^$var=//p" "$env_file" | tail -n 1 | tr -d "\"'\r")"
        fi
        if [ -z "$val" ]; then
            echo "[remote] ERROR: $var is not set. Put it in remote_execution_scripts/.env (see .env.example)." >&2
            exit 1
        fi
        printf -v "VM_$field" '%s' "$val"
    done
}
