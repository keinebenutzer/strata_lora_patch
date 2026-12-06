#!/usr/bin/env bash
# Die beiden LoRA-Werkzeuge bauen (kein CMake-Ziel dafuer in Strata).
# Usage: ./build_tools.sh [STRATA_TREE]   (Default: ~/strata)
set -Eeuo pipefail
TREE="${1:-$HOME/strata}"
cd "$TREE"
[[ -f engine/src/split/tools/lora_gguf_patch.cpp ]] || { echo "Patch nicht angewendet (tools/lora_gguf_patch.cpp fehlt)." >&2; exit 1; }
mkdir -p engine/build-tools
for t in lora_check lora_gguf_patch; do
  g++ -O2 -std=c++17 -DFNX_27B=0 -I engine/src/split/src \
      "engine/src/split/tools/$t.cpp" engine/src/split/src/gguf.cpp \
      -o "engine/build-tools/$t"
  rc=$?
  [[ $rc -eq 0 ]] || { echo "BUILD FEHLGESCHLAGEN: $t (exit=$rc)" >&2; exit $rc; }
  echo "gebaut: engine/build-tools/$t"
done
