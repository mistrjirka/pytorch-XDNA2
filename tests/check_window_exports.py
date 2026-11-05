"""Check run_window_exports_hw.py outputs against the raw tile of each producer.

Training Python (torch). usage: check_window_exports.py IMAGE_DIR RUN_DIR
Oracle per export (mode, first, count): C row r is padded pixel q = r + wp + 1.
A valid pixel (q < total and inside the image) gets f(raw[r, first + t]) in
tile column t < count of its half, everything else is zero. Copy and clamp
must be exact, tanh at most 1 bf16 ULP from torch. conv, narrow and sum take
raw from the plain stream of the same producer on the same image. The
materialize copy takes raw from its input rows (window row r + wp + 1).
A statistics variant (a sum's reduce fragment) must leave C equal to raw and
put the per-channel sums and squares of the valid pixels into S (32 core
slabs as chain_executor read_sums reads them), within fp32 rounding.
"""
from pathlib import Path
import json, os, sys
import numpy as np
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
import torch

image_dir, run_dir = (Path(a) for a in sys.argv[1:3])
cases = json.loads((image_dir / 'cases.json').read_text())
WP, HEIGHT, BATCH = 18, 16, 12
IMAGE = (HEIGHT + 2) * WP
TOTAL = BATCH * IMAGE
LOWER, UPPER = -0.10011, 0.7001


def as_bf16(bits):
    return torch.from_numpy(bits.astype(np.uint16).view(np.int16)).view(torch.bfloat16)


def ordered(a):
    v = a.astype(np.int32)
    return np.where(v & 0x8000, 0x8000 - (v & 0x7fff), 0x8000 + v)


def oracle(raw, mode, first, count, stride, halves):
    """raw: (rows, stride) bf16 bits of the producer tile rows. Returns expected bits."""
    rows = raw.shape[0]
    q = np.arange(rows) + WP + 1
    valid = (q < TOTAL) & ((q % IMAGE) // WP > 0) & ((q % IMAGE) // WP < HEIGHT + 1) & (q % WP > 0) & (q % WP < WP - 1)
    out = np.zeros_like(raw)
    for column in halves:  # each 64-column half of the tile holds its own export columns
        source = as_bf16(raw[:, column + first:column + first + count].copy())
        value = source if mode == 0 else source.tanh() if mode == 1 else source.clamp(LOWER, UPPER)
        bits = value.view(torch.int16).numpy().view(np.uint16)
        out[:, column:column + count] = np.where(valid[:, None], bits, 0)
    return out


failures, records = [], []
for record in (r for r in cases if r['variant'] == 'export'):
    name = record['case']
    data = np.load(run_dir / f'{name}.npz')
    stride = record['shape'][0]
    if name == 'copy':
        x = data['x_x0'].reshape(-1, 64)
        rows = record['extents']['c0'] // stride
        raw = np.zeros((rows, stride), np.uint16)
        raw[:, :64] = x[WP + 1:WP + 1 + rows]
    else:
        raw = data['raw_c0'][:record['extents']['c0']].reshape(-1, stride)
    # A wide tile's export columns sit in each 64-channel half with its own
    # count (packet half headers); a narrow or sum tile is one 64-wide half.
    halves = [0] if stride == 64 else [0, 64]
    for region, (mode, first, count) in enumerate(record['specs']):
        got = data[f'export_c{region}'][:record['extents'][f'c{region}']].reshape(-1, stride)
        if stride == 128:
            # Export (first, count) addresses tile channels; split it over the halves.
            want = np.zeros_like(raw)
            for half in (0, 1):
                lo, hi = max(first, 64 * half), min(first + count, 64 * half + 64)
                if lo < hi:
                    part = oracle(raw, mode, lo, hi - lo, stride, [0])
                    want[:, lo - first:hi - first] = part[:, :hi - lo]
        else:
            want = oracle(raw, mode, first, count, stride, halves)
        distance = np.abs(ordered(got) - ordered(want))
        limit = 1 if mode == 1 else 0
        bad = (distance > limit) | ((want == 0) & (got != 0))
        records.append({'case': name, 'export': region, 'mode': mode, 'max_ulp': int(distance.max()),
                        'mismatches': int(bad.sum()), 'nonzero': int((want != 0).sum())})
        if bad.any():
            where = np.argwhere(bad)[:6]
            failures.append({'case': name, 'export': region,
                             'examples': [(int(r), int(c), int(got[r, c]), int(want[r, c])) for r, c in where]})
def core_sums(bits):
    """S bits -> (sums, squares) over the 32 cores, as read_sums reads them."""
    a, b = np.zeros(128), np.zeros(128)
    for core in range(32):
        slab = bits[core * 64 * 128:(core + 1) * 64 * 128].reshape(64, 128)
        e = np.arange(512)
        v = slab[(e % 64) // 8, (e // 64) * 8 + e % 8].astype(np.uint16).view(np.float32)
        a += v[:128]
        b += v[128:]
    return a, b


for record in (r for r in cases if r['variant'] == 'stats'):
    name = record['case']
    data = np.load(run_dir / f'{name}.npz')
    rows = record['extents']['c0']
    got_c, raw = data['stats_c0'][:rows], data['raw_c0'][:rows]
    q = np.arange(rows // 64) + WP + 1
    valid = (q < TOTAL) & ((q % IMAGE) // WP > 0) & ((q % IMAGE) // WP < HEIGHT + 1) & (q % WP > 0) & (q % WP < WP - 1)
    x = as_bf16(raw.reshape(-1, 64).copy()).double().numpy()[valid]
    want_a, want_b = x.sum(0), (x * x).sum(0)
    a, b = core_sums(data['stats_s0'])
    scale_a, scale_b = np.abs(x).sum(0) + 1, want_b + 1
    error_a, error_b = float((np.abs(a[:64] - want_a) / scale_a).max()), float((np.abs(b[:64] - want_b) / scale_b).max())
    records.append({'case': name, 'stats': True, 'c_mismatches': int((got_c != raw).sum()), 'sum_error': error_a,
                    'square_error': error_b, 'upper': float(np.abs(np.r_[a[64:], b[64:]]).max()), 'pixels': int(valid.sum())})
    if (got_c != raw).any() or error_a > 1e-5 or error_b > 1e-5 or np.abs(np.r_[a[64:], b[64:]]).max() != 0:
        failures.append(records[-1])
for r in records:
    print(json.dumps(r))
if failures:
    print(json.dumps(failures, indent=1))
    raise SystemExit('WINDOW EXPORTS MISMATCH')
print('WINDOW EXPORTS EXACT', len(records), 'checks')
