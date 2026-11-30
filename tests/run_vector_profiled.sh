#!/usr/bin/env bash
# Step-3 profiled B runs: one 8-step run per model with XDNA_PROFILE_MAPPED_CPU=2.
# Run under run_serial_npu_gate.py (single NPU process). Continues past a
# single-model failure; records exit codes in profile.exit.
set -u
GATE="$1"       # e.g. ~/.cache/torch-xdna2/gates/zoo-vector.B1/profile
CONFIG="$2"     # zoo-vector.B1-config.json (uses .B arm)
V=/home/jirka/programovani/magistr/nis/.venv/bin/python
LIB=$(/usr/bin/python3 -c "import json;print(json.load(open('$CONFIG'))['B']['native'])")
declare -A CHECK=( [conv_autoencoder]=4 [resnet18]=4 [style_net]=5 [unet]=4 [vgg11_128]=4 )
: > "$GATE/profile.exit"
for model in conv_autoencoder resnet18 style_net unet vgg11_128; do
  ref=$(/usr/bin/python3 -c "import json;print(json.load(open('$CONFIG'))['models']['$model']['directory'])")
  out="$GATE/$model"
  mkdir -p "$out"
  extra=()
  if [ "$model" = vgg11_128 ]; then extra+=(XDNA_STREAMING_LINEAR=1); fi
  env -u NPU_DISPATCH_TIMEOUT_MS \
    XDNA_LAZY_GRAPH_DEBUG=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    XDNA_PROFILE_MAPPED_CPU=2 \
    MAIN7_NATIVE_LIBRARY="$LIB" EXPECTED_NATIVE="$(basename "$LIB" .so)" \
    "${extra[@]}" \
    $V tests/_main7_cached_native.py tests/run_style_direct_abba.py \
      "$out" "$ref" --model "$model" --check-step "${CHECK[$model]}" --steps 8 --direct \
      > "$out/profile-run.log" 2>&1
  echo "$model exit=$?" | tee -a "$GATE/profile.exit"
done
echo PROFILE_DONE
