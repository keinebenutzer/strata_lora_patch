#!/usr/bin/env bash
# LoRA-Patch fuer Strata-Split anwenden oder pruefen.
# Usage: ./apply_patch.sh check [STRATA_TREE]   - prueft, aendert nichts
#        ./apply_patch.sh apply [STRATA_TREE]   - wendet an (bricht ab, wenn check fehlt)
# STRATA_TREE Default: ~/strata
set -Eeuo pipefail
MODE="${1:-check}"
TREE="${2:-$HOME/strata}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="$HERE/lora/strata_lora_all.patch"
BASE="$(cat "$HERE/lora/BASE.txt" | cut -d' ' -f1)"

[[ -d "$TREE/.git" || -f "$TREE/.git" ]] || { echo "Kein Git-Baum: $TREE" >&2; exit 1; }
[[ -f "$TREE/engine/src/split/src/gguf.cpp" ]] || { echo "Kein Strata-Split-Baum (engine/src/split fehlt): $TREE" >&2; exit 1; }

cd "$TREE"
echo "Baum:  $(pwd)"
echo "HEAD:  $(git rev-parse --short=10 HEAD)"
echo "Basis: $BASE (Patch geschnitten auf diesem Commit; laeuft auch auf neueren, solange engine/src/split/src/gguf.cpp unveraendert bleibt)"

if ! git apply --check "$PATCH" 2>/tmp/apply_check.err; then
  echo "CHECK FEHLGESCHLAGEN:" >&2
  cat /tmp/apply_check.err >&2
  echo "Upstream hat eine Patch-Datei veraendert. Neu schneiden: im LoRA-Ast 'git diff main...agent/hermes-lora' erneut exportieren." >&2
  exit 1
fi
echo "CHECK OK"
if [[ "$MODE" == "apply" ]]; then
  git apply "$PATCH"
  echo "ANGEWENDT (uncommitted im Working-Tree). Weiter mit build_tools.sh und run_tests.sh."
else
  echo "Nur geprueft; nichts geaendert."
fi
