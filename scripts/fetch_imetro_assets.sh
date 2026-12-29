#!/usr/bin/env bash
set -euo pipefail

# Reproducibly fetch NASA JSC iMETRO MuJoCo assets pinned to exact commit SHA
REPO_URL="https://github.com/NASA-JSC-Robotics/clr_ws.git"
COMMIT_SHA="2623bf02e0c619d5fa76649a984a532b8fcab95a"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${SCRIPT_DIR}/../assets/imetro"
TMP_DIR="$(mktemp -d)"

trap 'rm -rf "$TMP_DIR"' EXIT

echo "[LunArmBench] Cloning NASA-JSC-Robotics/clr_ws @ ${COMMIT_SHA} (sparse)..."
git clone --filter=blob:none --no-checkout "$REPO_URL" "$TMP_DIR"
git -C "$TMP_DIR" sparse-checkout init --no-cone
git -C "$TMP_DIR" sparse-checkout set /LICENSE /src/clr_demos/clr_connector_mating_demo
git -C "$TMP_DIR" checkout "$COMMIT_SHA"

mkdir -p "$TARGET_DIR"
cp "$TMP_DIR/LICENSE" "$TARGET_DIR/LICENSE"
rm -rf "$TARGET_DIR/description" "$TARGET_DIR/meshes"
cp -r "$TMP_DIR/src/clr_demos/clr_connector_mating_demo/description" "$TARGET_DIR/"
cp -r "$TMP_DIR/src/clr_demos/clr_connector_mating_demo/meshes" "$TARGET_DIR/"

echo "[LunArmBench] NASA iMETRO assets staged at: $TARGET_DIR"
