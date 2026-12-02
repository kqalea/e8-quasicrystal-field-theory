#!/usr/bin/env bash
# Lean 4 verification gate for the Paper-2 formalisation subset.
#
#   1. lake build with 0 error / 0 warning
#   2. no forbidden tokens in the Lean sources (sorry / admit / custom axiom / native_decide)
#   3. every audited theorem's #print axioms output lies inside the whitelist
#      {propext, Classical.choice, Quot.sound}
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORMAL="$ROOT/formal"
LOG_DIR="${TMPDIR:-/tmp}"
BUILD_LOG="$LOG_DIR/verify_lean_build.log"
AUDIT_LOG="$LOG_DIR/verify_lean_audit.log"
FORBIDDEN='\b(sorry|admit|axiom|native_decide|trustCompiler|ofReduceBool)\b'

cd "$FORMAL"

echo "== [1/4] lake build =="
lake build >"$BUILD_LOG" 2>&1
tail -1 "$BUILD_LOG"
err=$(grep -c "^error" "$BUILD_LOG" || true)
warn=$(grep -c "^warning" "$BUILD_LOG" || true)
echo "   build: $err error / $warn warning"
[ "$err" = "0" ] || { echo "FAIL: build errors"; exit 1; }
[ "$warn" = "0" ] || { echo "FAIL: build warnings"; exit 1; }

echo "== [2/4] forbidden tokens =="
bad=$(grep -RInE "$FORBIDDEN" E8Core E8Core.lean --include='*.lean' | grep -v '^[[:space:]]*--' || true)
if [ -n "$bad" ]; then echo "$bad"; echo "FAIL: forbidden tokens"; exit 1; fi
echo "   tokens: none"

echo "== [3/4] #print axioms whitelist =="
lake env lean E8Core/Audit.lean >"$AUDIT_LOG" 2>&1
audited=$(grep -cE "depends on axioms|does not depend on any axioms" "$AUDIT_LOG" || true)
echo "   audited theorems: $audited"
outside=$(grep -oE "\[[^]]*\]" "$AUDIT_LOG" | tr ',' '\n' | tr -d "[]' " \
          | grep -vE "^(propext|Classical.choice|Quot.sound)?$" | sort -u || true)
if [ -n "$outside" ]; then echo "$outside"; echo "FAIL: axioms outside the whitelist"; exit 1; fi
echo "   dependencies: inside {propext, Classical.choice, Quot.sound}"

echo "== [4/4] verdict =="
echo "PASS: Lean 4 formalisation subset verified ($audited theorems)"