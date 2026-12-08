#!/bin/bash
# Copyright 2026 Google LLC

# Build and deploy all example applications and plugins to their respective locations,
# signing them using the Developer ID Application certificate.
#
# Usage: ./scripts/build-all.sh [all|mrt2|jam|collider|a2a]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CMAKE_CMD="$REPO_ROOT/.venv/bin/cmake"
BUILD_DIR="$REPO_ROOT/build"
CORES=$(sysctl -n hw.ncpu 2>/dev/null || echo "4")
MODE="all"

for arg in "$@"; do
  case "$arg" in
    all|mrt2|jam|collider|a2a) MODE="$arg" ;;
    -h|--help) echo "Usage: $0 [all|mrt2|jam|collider|a2a]"; exit 0 ;;
    *) echo "Invalid option: $arg"; echo "Valid options: all, mrt2, jam, collider, a2a"; exit 1 ;;
  esac
done

echo "Building and codesigning MRT project targets..."
echo "Using CMake: $CMAKE_CMD"
echo "Build directory: $BUILD_DIR"
echo "Parallel jobs: $CORES"
echo ""

build_target() {
    local target=$1
    local name=$2
    echo "================================================================================"
    echo "Building $name (target: $target)..."
    echo "================================================================================"
    "$CMAKE_CMD" --build "$BUILD_DIR" --target "$target" -j "$CORES"
    echo "✓ Finished $name"
    echo ""
}

# 1. Standalone / AUv3
if [[ "$MODE" == "all" || "$MODE" == "mrt2" ]]; then
  build_target "deploy_mrt2_au" "AUv3"
  build_target "deploy_mrt2_standalone" "Standalone"
fi

# 2. Jam
if [[ "$MODE" == "all" || "$MODE" == "jam" ]]; then
  build_target "deploy_mrt2_jam" "Jam App"
fi

# 3. Collider
if [[ "$MODE" == "all" || "$MODE" == "collider" ]]; then
  build_target "deploy_mrt2_collider" "Collider App"
fi

# 4. Hello A2A / AUv3
if [[ "$MODE" == "all" || "$MODE" == "a2a" ]]; then
  build_target "deploy_mrt3_hello_a2a_au" "MRT3 - Hello A2A AUv3"
  build_target "deploy_mrt3_hello_a2a" "MRT3 - Hello A2A"
fi

# 5. Audio Host Externals (Max, Pd, SuperCollider)
if [[ "$MODE" == "all" ]]; then
  build_target "deploy_mrt2_max" "Max MSP external (mrt~.mxo)"
  build_target "deploy_mrt2_pd" "Pure Data external (mrt~.pd_darwin)"
  build_target "deploy_mrt2_sc" "SuperCollider UGen (MRT2.scx)"
fi

# 6. CLI examples
if [[ "$MODE" == "all" ]]; then
  build_target "hello_mrt2" "Minimal CLI (hello_mrt2)"
fi

echo "================================================================================"
echo "✓ Selected MRT projects successfully built, codesigned, and deployed!"
echo "================================================================================"
