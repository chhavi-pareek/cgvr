#!/bin/bash
# Build the graphics copy of the demo. Never touches unity/Parity3D or its Unity project.
#   unity/Parity3D_gfx/build.sh [output folder inside the Unity project]
set -eu
SRC="$(cd "$(dirname "$0")" && pwd)/Assets"
PROJ="${PARITY_GFX_PROJECT:-/Users/user/UnityProjects/Parity3D_gfx}"
UNITY="${PARITY_UNITY_BIN:-/Applications/Unity/Hub/Editor/6000.6.3f1/Unity.app/Contents/MacOS/Unity}"
OUT="$PROJ/Builds/${1:-gfx}"
LOG="$PROJ/Logs/build_gfx.log"
for d in Scripts Shaders Editor StreamingAssets; do rsync -a --delete --exclude '*.meta' "$SRC/$d/" "$PROJ/Assets/$d/"; done
"$UNITY" -batchmode -quit -projectPath "$PROJ" -executeMethod ParityBuild.Bench -target mac -out "$OUT" -logFile "$LOG" || {
    grep -E "error CS|Shader error|\[ParityBuild\]" "$LOG" | sort -u | head -30; exit 1; }
grep -E "Shader error|Shader warning in 'Parity|\[ParityBuild\]" "$LOG" | sort -u | head -20
