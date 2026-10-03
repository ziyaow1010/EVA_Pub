#!/usr/bin/env bash
# One-time setup of the official LIBERO benchmark next to SPAR:
#   bash scripts/setup_libero.sh            (uses $LIBERO_ENV, see scripts/libero_env.sh)
# Clones LIBERO into third_party/, installs it without dependencies into the LIBERO env, and writes a
# repo-local LIBERO config (LIBERO otherwise asks for paths with input() on first import and hangs headless).
set -euo pipefail
ROOT="$(dirname "$(dirname "$(readlink -f "$0")")")"
source "$ROOT/scripts/libero_env.sh"
if [ ! -d "$ROOT/third_party/LIBERO" ]; then
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO "$ROOT/third_party/LIBERO"
fi
"$LIBERO_PY" -m pip install -q --no-deps -e "$ROOT/third_party/LIBERO"
B="$ROOT/third_party/LIBERO/libero/libero"
mkdir -p "$ROOT/.libero"
cat > "$ROOT/.libero/config.yaml" <<CFG
benchmark_root: $B
bddl_files: $B/bddl_files
init_states: $B/init_files
datasets: $ROOT/third_party/LIBERO/libero/datasets
assets: $B/assets
CFG
echo "LIBERO ready: $ROOT/.libero/config.yaml"
