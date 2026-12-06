#!/usr/bin/env bash
# Beweis nach dem Bauen: zwei synthetische Tests, beide müssen RESULT: ALL OK melden.
# Usage: ./run_tests.sh [STRATA_TREE]   (Default: ~/strata)
set -Eeuo pipefail
TREE="${1:-$HOME/strata}"
cd "$TREE"
TOOL="engine/build-tools"
[[ -x "$TOOL/lora_check" && -x "$TOOL/lora_gguf_patch" ]] || { echo "Erst build_tools.sh laufen lassen." >&2; exit 1; }
uv run engine/tests/split/lora_synth.py "$TOOL/lora_check"
uv run engine/tests/split/lora_roundtrip.py "$TOOL/lora_gguf_patch"
uv run engine/tests/split/lora_hardening.py "$TOOL/lora_gguf_patch"
echo "ALLE DREI TESTS BESTANDEN"
