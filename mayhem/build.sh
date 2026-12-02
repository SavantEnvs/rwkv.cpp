#!/usr/bin/env bash
# mayhem/build.sh — builds rwkv.cpp (+ its ggml submodule) twice:
#   build/mayhem-fuzz : sanitized + SanCov, static librwkv.a, linked into the fuzz harnesses
#   build/mayhem-tests: normal flags, upstream's ctest suite (run by mayhem/test.sh)
# Both build dirs sit under build/, which upstream's .gitignore already ignores.
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH

: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${STANDALONE_FUZZ_MAIN:=/opt/mayhem/StandaloneFuzzTargetMain.c}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
export CC CXX

cd "${SRC:-/mayhem}"
SRCDIR="$PWD"
[ -f ggml/CMakeLists.txt ] || { echo "ggml submodule missing (git submodule update --init --recursive)" >&2; exit 1; }

# Portable CPU code: no -march=native (the image runs on other hosts), and keep the
# ggml CPU backend single-variant and OpenMP-free.
COMMON_CMAKE=(
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
  -DRWKV_BUILD_SHARED_LIBRARY=OFF -DBUILD_SHARED_LIBS=OFF
  -DRWKV_NATIVE=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
  -DRWKV_AVX512=OFF -DGGML_CCACHE=OFF
)

# 1) Sanitized, coverage-instrumented library (rwkv + ggml).
FUZZ_FLAGS="$SANITIZER_FLAGS -fsanitize=fuzzer-no-link $DEBUG_FLAGS"
# Two UBSan checks are relaxed for the C sources (ggml) only, because each halts on every
# model load before any input byte matters:
#  - pointer-overflow: ggml sizes its graph buffers by pointer arithmetic on a NULL base
#    (ggml.c incr_ptr_aligned via ggml_graph_nbytes);
#  - function: ggml-cpu calls its vec_dot kernels (e.g. ggml_vec_dot_f32, which takes
#    float *) through a type_traits pointer typed with void * arguments (ggml-cpu.c).
# ASan and every other UBSan check stay on and halting; the C++ sources keep all checks.
FUZZ_CFLAGS="$FUZZ_FLAGS"
case "$SANITIZER_FLAGS" in *undefined*) FUZZ_CFLAGS="$FUZZ_FLAGS -fno-sanitize=pointer-overflow,function" ;; esac
cmake -S . -B build/mayhem-fuzz -G Ninja "${COMMON_CMAKE[@]}" -DRWKV_STANDALONE=ON \
  -DCMAKE_C_FLAGS="$FUZZ_CFLAGS" -DCMAKE_CXX_FLAGS="$FUZZ_FLAGS" \
  -DCMAKE_C_FLAGS_RELWITHDEBINFO="-O1" -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O1"
cmake --build build/mayhem-fuzz -j"$MAYHEM_JOBS" --target rwkv

B=build/mayhem-fuzz
LIBS=("$B/librwkv.a")
for l in ggml/src/libggml.a ggml/src/libggml-cpu.a ggml/src/libggml-base.a; do
  [ -f "$B/$l" ] && LIBS+=("$B/$l")
done

$CXX $SANITIZER_FLAGS $DEBUG_FLAGS -c mayhem/lsan_off.cc -o "$B/lsan_off.o"
$CC $SANITIZER_FLAGS $DEBUG_FLAGS -c "$STANDALONE_FUZZ_MAIN" -o "$B/standalone_main.o"

for h in load_eval quantize; do
  src="mayhem/harnesses/fuzz_${h}.cpp"
  $CXX $SANITIZER_FLAGS $DEBUG_FLAGS $LIB_FUZZING_ENGINE -I. -Imayhem/harnesses "$src" \
    "$B/lsan_off.o" "${LIBS[@]}" -lpthread -lm -o "$SRCDIR/fuzz_rwkv_${h}"
  $CXX $SANITIZER_FLAGS $DEBUG_FLAGS -I. -Imayhem/harnesses "$src" "$B/standalone_main.o" \
    "$B/lsan_off.o" "${LIBS[@]}" -lpthread -lm -o "$SRCDIR/fuzz_rwkv_${h}-standalone"
done

# 2) Upstream test suite with the project's normal flags (no sanitizers).
cmake -S . -B build/mayhem-tests -G Ninja "${COMMON_CMAKE[@]}" -DRWKV_STANDALONE=OFF \
  -DCMAKE_C_FLAGS="$COVERAGE_FLAGS" -DCMAKE_CXX_FLAGS="$COVERAGE_FLAGS"
cmake --build build/mayhem-tests -j"$MAYHEM_JOBS"
