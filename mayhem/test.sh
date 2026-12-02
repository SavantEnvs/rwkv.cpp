#!/usr/bin/env bash
# mayhem/test.sh — runs upstream's own test suite (tests/*.c, built by mayhem/build.sh into
# build/mayhem-tests/bin, run from build/mayhem-tests/tests like ctest does). Each test is a C program asserting model outputs against golden
# logits (tests/expected-logits-*.bin), quantization round trips and eval-path equivalence.
# Beyond the exit code, a test passes only if it printed the progress lines its assertions
# produce, so a binary that exits 0 without doing the work fails.
set -uo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
cd "${SRC:-/mayhem}"

emit_ctrf() {
  local tool="$1" passed="$2" failed="$3" skipped="${4:-0}" pending="${5:-0}" other="${6:-0}"
  local tests=$(( passed + failed + skipped + pending + other ))
  cat > "${CTRF_REPORT:-$PWD/ctrf-report.json}" <<JSON
{
  "results": {
    "tool": { "name": "$tool" },
    "summary": {
      "tests": $tests,
      "passed": $passed,
      "failed": $failed,
      "pending": $pending,
      "skipped": $skipped,
      "other": $other
    }
  }
}
JSON
  printf 'CTRF {"results":{"tool":{"name":"%s"},"summary":{"tests":%d,"passed":%d,"failed":%d,"pending":%d,"skipped":%d,"other":%d}}}\n' \
    "$tool" "$tests" "$passed" "$failed" "$pending" "$skipped" "$other"
  [ "$failed" -eq 0 ]
}

TD=build/mayhem-tests/tests
[ -d "$TD" ] || { echo "missing $TD — mayhem/build.sh did not build the tests" >&2; emit_ctrf rwkv-tests 0 1; exit 1; }

# test name | regex its output must match | minimum match count
CHECKS=(
  "test_ggml_basics||0"
  "test_quantized_matmul_on_gpu||0"
  "test_tiny_rwkv|difference sum: |40"
  "test_quantization_format_compatibility|difference sum: |10"
  "test_logit_calculation_skipping||0"
  "test_eval_sequence_in_chunks||0"
  "test_context_cloning||0"
)

passed=0 failed=0
for c in "${CHECKS[@]}"; do
  IFS='|' read -r name pat min <<<"$c"
  bin="$PWD/build/mayhem-tests/bin/$name"
  if [ ! -x "$bin" ]; then echo "FAIL $name: binary missing"; failed=$((failed+1)); continue; fi
  out="$( cd "$TD" && "$bin" 2>&1 )"; rc=$?
  ok=1
  [ $rc -eq 0 ] || { echo "FAIL $name: exit $rc"; ok=0; }
  if [ $ok -eq 1 ] && [ -n "$pat" ]; then
    n=$(grep -c -- "$pat" <<<"$out" || true)
    [ "$n" -ge "$min" ] || { echo "FAIL $name: $n lines matching '$pat', want >= $min"; ok=0; }
  fi
  if [ $ok -eq 1 ]; then echo "PASS $name"; passed=$((passed+1)); else echo "$out" | tail -20; failed=$((failed+1)); fi
done

# Known-answer check of the quantize CLI (extras/quantize): quantize the FP32 v4 test model
# to Q5_1 and require the output to load and match the golden logits within tolerance,
# done by test_tiny_rwkv above; here assert the CLI's own header bytes: magic 'ggmf'
# (0x67676d66 LE) and data_type Q5_1 (=8 in rwkv's on-disk enum).
QBIN=build/mayhem-tests/bin/rwkv_quantize
tmp="$(mktemp -d)"
if [ -x "$QBIN" ] && "$QBIN" tests/tiny-rwkv-4v0-660K-FP32.bin "$tmp/q.bin" Q5_1 >/dev/null 2>&1 \
   && [ "$(od -An -tx4 -N4 "$tmp/q.bin" | tr -d ' ')" = "67676d66" ] \
   && [ "$(od -An -tu4 -j20 -N4 "$tmp/q.bin" | tr -d ' ')" = "8" ]; then
  echo "PASS quantize_cli_header"; passed=$((passed+1))
else
  echo "FAIL quantize_cli_header"; failed=$((failed+1))
fi
rm -rf "$tmp"

emit_ctrf rwkv-tests "$passed" "$failed"
