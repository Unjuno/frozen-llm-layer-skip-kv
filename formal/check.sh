#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

kv_lean_binary="${KV_LEAN:-lean}"
kv_lean_version="$("$kv_lean_binary" --version)"
case "$kv_lean_version" in
  *"version 4.19.0,"*) ;;
  *) echo "Expected pinned Lean 4.19.0; found: $kv_lean_version" >&2; exit 1 ;;
esac
echo "$kv_lean_version"

"$kv_lean_binary" -DwarningAsError=true -o PooledKV.olean PooledKV.lean
LEAN_PATH=".:${LEAN_PATH:-}" "$kv_lean_binary" -DwarningAsError=true CalibratedProfile.lean
LEAN_PATH=".:${LEAN_PATH:-}" "$kv_lean_binary" -DwarningAsError=true BudgetedProfile.lean
