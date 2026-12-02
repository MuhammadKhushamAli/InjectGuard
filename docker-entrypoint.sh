#!/bin/sh
set -eu

audit_file="${INJECTGUARD_AUDIT_LOG:-/var/data/audit.jsonl}"
audit_dir="$(dirname "$audit_file")"

mkdir -p "$audit_dir"
chown app:app "$audit_dir"
if [ -e "$audit_file" ]; then
    chown app:app "$audit_file"
fi

exec gosu app "$@"
