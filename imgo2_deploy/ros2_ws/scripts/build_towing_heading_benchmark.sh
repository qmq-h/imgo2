#!/usr/bin/env bash
# Build the headless towing heading A/B harness against the deploy static libs.
# Requires an existing cmake_build (compile_commands.json) and the downloaded
# MuJoCo / libtorch runtimes; it does not configure CMake or touch policy files.
set -euo pipefail

WS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD="$WS/cmake_build"
SRC="$WS/scripts/towing_heading_benchmark.cpp"
OUT="$BUILD/bin/towing_heading_benchmark"
OBJ="$BUILD/towing_heading_benchmark.o"
CC=${CXX:-/usr/bin/c++}

if [[ ! -f "$BUILD/compile_commands.json" ]]; then
    echo "missing $BUILD/compile_commands.json; configure/build the MuJoCo target first" >&2
    exit 1
fi

cmake --build "$BUILD" --target rl_sdk -j"$(nproc)"

# Reuse the exact rl_sdk compile flags (includes, definitions, ABI and std).
mapfile -d '' FLAGS < <(python3 - "$BUILD/compile_commands.json" <<'PY'
import json, shlex, sys
cc = json.load(open(sys.argv[1]))
cmd = next(e["command"] for e in cc if e["file"].endswith("rl_sdk.cpp"))
args = shlex.split(cmd)[1:]  # drop the compiler executable
out = []
i = 0
while i < len(args):
    if args[i] == "-o":
        i += 2
        continue
    if args[i] == "-c":
        i += 1
        continue
    if args[i].endswith("rl_sdk.cpp"):
        i += 1
        continue
    out.append(args[i])
    i += 1
for a in out:
    sys.stdout.write(a + "\0")
PY
)
"$CC" "${FLAGS[@]}" -c "$SRC" -o "$OBJ"

TORCH="$WS/library/inference_runtime/libtorch/lib"
ONNX="$WS/library/inference_runtime/onnxruntime/lib"
MUJOCO="$WS/library/mujoco/lib"
"$CC" -O3 -DNDEBUG "$OBJ" -o "$OUT" \
    -L"$MUJOCO" -Wl,-rpath,"$TORCH":"$ONNX":/usr/lib/x86_64-linux-gnu:"$MUJOCO" \
    "$BUILD/lib/librl_sdk.a" "$BUILD/lib/libobservation_buffer.a" -lyaml-cpp -lmujoco \
    "$BUILD/lib/libmotion_loader.a" "$BUILD/lib/libinference_runtime.a" \
    "$TORCH/libtorch.so" -Wl,--no-as-needed,"$TORCH/libtorch_cpu.so" -Wl,--as-needed "$TORCH/libc10.so" \
    -Wl,--no-as-needed,"$TORCH/libtorch.so" -Wl,--as-needed "$TORCH/libc10.so" "$TORCH/libkineto.a" \
    "$ONNX/libonnxruntime.so" /usr/lib/x86_64-linux-gnu/libpython3.10.so \
    /usr/lib/x86_64-linux-gnu/libtbb.so.12.5
echo "built $OUT"
