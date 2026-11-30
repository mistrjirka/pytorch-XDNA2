#!/usr/bin/env bash
# Step-2 focused vector-kernel gate (single NPU process, run under run_serial_npu_gate.py).
# Phase 1: torch-path float probe (sigmoid/logsigmoid/CE at two sizes + witnesses).
# Phase 2: raw-XRT leaky/copy probe (two sizes; images prebuilt host-only).
# Expected: phase 1 fails ONLY on leaky-a/b (standalone LeakyReLU has no
# device route; HW leaky coverage is phase 2). Anything else is a real failure.
set -u
GATE="$1"
V=/home/jirka/programovani/magistr/nis/.venv/bin/python
export XDNA_LAZY_GRAPH_DEBUG=1
$V tests/float_math_cost_probe.py "$GATE/probe"
P1=$?
# Raw-XRT phase needs pyxrt, which exists only for system python3.14;
# the run phase imports numpy/pyxrt only (no torch). Build phase stays on $V.
/usr/bin/python3 tests/leaky_cost_probe.py "$GATE/leaky" run
P2=$?
echo "VECTOR_PHASES p1=$P1 p2=$P2"
$V - "$GATE/probe/checks.json" "$P1" "$P2" <<'EOF'
import json, sys
gate, p1, p2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
failed = json.load(open(f'{gate}'))['failed']
ok = set(failed) <= {'leaky-a', 'leaky-b'} and p2 == 0
print('VECTOR_GATE', 'pass' if ok else 'FAIL', failed, f'p1={p1} p2={p2}')
sys.exit(0 if ok else 1)
EOF
