#!/usr/bin/env bash
# Usage: bash tests/run_main7_r.sh FROZEN_SNAPSHOT [--dry-run]
# MAIN7_PYTHON may override the prior R gate's Torch/XRT interpreter.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ ${2:-} != '' && ${2:-} != --dry-run ]]; then
    echo 'usage: run_main7_r.sh FROZEN_SNAPSHOT [--dry-run]' >&2
    exit 2
fi
cd -- "$1"
snapshot=$PWD
dry=${2:-}
gates=$HOME/.cache/torch-xdna2/gates
budget=$gates/run_budgeted.sh
python=${MAIN7_PYTHON:-$HOME/programovani/magistr/nis/.venv/bin/python}
xrt_python=${MAIN7_XRT_PYTHON:-/usr/bin/python}
[[ $python == /* && $xrt_python == /* && -x $python && -x $xrt_python && -x $budget ]] || {
    echo "Missing interpreter or budget runner: $python / $xrt_python / $budget" >&2; exit 2;
}
for fixture in _main7_cached_native run_dense_linear_hw run_whole_reshape_snapshot_hw \
    run_window_carry_pool_hw run_wide_pool_indices_hw capture_model_crossings; do
    [[ -r tests/$fixture.py ]] || { echo "Missing frozen fixture: $snapshot/tests/$fixture.py" >&2; exit 2; }
done
[[ -r xdna_train/_build.py ]] || { echo "Not a source snapshot: $snapshot" >&2; exit 2; }

# Keep Python/Torch/CXX/XRT, source root and compiler settings constant.
export PYTHONPATH="$snapshot" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 XDNA_STREAMING_LINEAR=1 XDNA_COPY_RECEIPTS=1
export XDNA_BUILD_JOBS=2 MAX_JOBS=4
unset EXPECTED_NATIVE MAIN7_NATIVE_LIBRARY
if [[ $dry ]]; then
    out=$gates/main7_R.DRY-RUN
    export MAIN7_NATIVE_LIBRARY=/dry-run/native.so EXPECTED_NATIVE=native
else
    exec 9>"$gates/npu-serial.lock"
    flock -n 9 || { echo "NPU busy: $gates/npu-serial.lock" >&2; exit 75; }
    out=$(mktemp -d "$gates/main7_R.XXXXXX")
fi
printf 'R snapshot: %s\nLogs: %s\n' "$snapshot" "$out"

expected_total=0 cap_total=0
failures=()
run() {
    local name=$1 estimate=$2 cap=$3 stream_cap=$4 log status=0
    shift 4
    log=$out/$name.log
    expected_total=$((expected_total+estimate))
    cap_total=$((cap_total+cap))
    printf '%-32s expected %4ss, cap %4ss  %s\n' "$name" "$estimate" "$cap" "$log"
    local -a command=(systemd-run --user --scope --quiet -p MemoryMax=16G -p MemorySwapMax=2G -- "$@")
    if [[ $dry ]]; then
        printf '  TOTAL_S=%q CHILD_S=420 STREAM_S=%q' "$cap" "$stream_cap"
        printf ' %q' "$budget" "$log" -- "${command[@]}"
        printf '\n'
        return 0
    fi
    TOTAL_S=$cap CHILD_S=420 STREAM_S=$stream_cap "$budget" "$log" -- "${command[@]}" || status=$?
    # A driver timeout can leave the next hardware context unusable. Check the
    # log even if the fixture caught the exception and exited successfully.
    if grep -Eq 'ERT_CMD_STATE_TIMEOUT|command state TIMEOUT|further NPU dispatches refused|DRM_IOCTL_AMDXDNA_GET_INFO IOCTL failed' "$log"; then
        printf 'NPU gate stopped after %s: dispatch timeout or device unavailable — %s\n' "$name" "$log" >&2
        (( status != 0 )) || status=1
        exit "$status"
    fi
    (( status != 0 )) || return 0
    printf 'FAILED: %s (exit %s) — %s\n' "$name" "$status" "$log" >&2
    # KEEP_GOING=1 collects ordinary failures; device failures above end the run.
    if [[ ${KEEP_GOING:-} == 1 && $name != native ]]; then failures+=("$name"); return 0; fi
    exit "$status"
}

# R try1 measured 261 s to compile native. Registration here does not dispatch.
run native 260 420 60 "$python" -u -c 'from xdna_train import register_xdna_device
register_xdna_device()
from xdna_train.device import _C
print("MAIN7_NATIVE_LIBRARY=" + _C.__file__, flush=True)'
if [[ ! $dry ]]; then
    mapfile -t libraries < <(awk '/^MAIN7_NATIVE_LIBRARY=/{sub(/^MAIN7_NATIVE_LIBRARY=/, ""); print}' "$out/native.log")
    if [[ ${#libraries[@]} != 1 || ! -f ${libraries[0]:-} ]]; then
        printf 'FAILED: missing unique native receipt — %s/native.log\n' "$out" >&2
        exit 1
    fi
    export MAIN7_NATIVE_LIBRARY=${libraries[0]} EXPECTED_NATIVE=${libraries[0]##*/}
    EXPECTED_NATIVE=${EXPECTED_NATIVE%.so}
fi
cached=("$python" -u tests/_main7_cached_native.py)

# H1 c3Hh2G strict two-update recipe; reshape prior cold progress >=186 s.
run h1-two-update-adam 180 480 60 "${cached[@]}" tests/run_dense_linear_hw.py --output "$out/h1.json"
run strict-reshape 240 600 60 "${cached[@]}" tests/run_whole_reshape_snapshot_hw.py

# Explicit cold prepare then strict dispatch for each CASES entry. The
# generic_streams helper can build image+stream in a single invocation, so
# only this build phase uses the image-sized budget for that combined CLI.
window_cases=(vgg-k4-h32 vgg-k8-h16 vgg-k8-h8 vgg-pool-h64 pool-wave-tail)
for case in "${window_cases[@]}"; do
    run "window-$case-build" 120 420 420 "$python" -u tests/run_window_carry_pool_hw.py \
        --case "$case" --out "$out/window" --build-only
    # pyxrt is installed for the system interpreter, not the Torch venv.
    run "window-$case-check" 10 60 60 "$xrt_python" -u tests/run_window_carry_pool_hw.py \
        --case "$case" --out "$out/window" --run-only
done
run wide-pool-indices 180 480 60 "${cached[@]}" tests/run_wide_pool_indices_hw.py \
    --case both --require-backward-resident --require-stripe --output "$out/wide-pool-indices.json"

# Cold estimates, not claimed measured runtimes: R VGG reached ~6 min of
# compiler progress and then failed in warm-up; B4 ResNet already spent
# ~10 min in logged compiler batches. Leave time for both warm-ups and capture.
model_run() {
    local model=$1 expected=$2 cap=$3
    shift 3
    run "zoo-$model" "$expected" "$cap" 60 "${cached[@]}" tests/capture_model_crossings.py \
        "$model" "$out/$model.json" --steps 3 --profile-ops "$@"
}
model_run vgg11_128 900 2400 --require-vgg-steady
model_run resnet18 900 2100
model_run unet 480 1500
model_run conv_autoencoder 180 600
model_run style_net 300 1200

# CPU baselines use the same process cap, model seeds, BF16, steps and profiler.
for model in vgg11_128 resnet18 unet conv_autoencoder style_net; do
    expected=20 cap=120
    if [[ $model == vgg11_128 ]]; then expected=90 cap=360; fi
    run "cpu-$model" "$expected" "$cap" 60 "$python" -u tests/capture_model_crossings.py \
        "$model" "$out/$model.cpu.json" --cpu-only --cpu-bf16 --steps 3 --profile-ops
done
printf 'Expected total %ss; sum of per-phase caps %ss. Logs: %s\n' "$expected_total" "$cap_total" "$out"
if (( ${#failures[@]} )); then
    printf 'FAILED phases: %s\n' "${failures[*]}" >&2
    exit 1
fi
