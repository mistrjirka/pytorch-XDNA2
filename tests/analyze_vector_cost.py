#!/usr/bin/env python3
"""Offline analysis for vector-cost.B1 (host-only; analyzes saved gate files).

- torch-path: strict within() parity per case (inf-aware), FTZ bucket report,
  witness deltas, dispatch totals from run.log (same method applied to the
  A1 run.log for before->after), worker counts from the dispatched programs'
  resources, image sizes.
- leaky raw: bit-exact parity vs the scalar reference (test_halfword_leaky.cpp
  algorithm), A1->B1 medians, worker count from built image resources.
Writes analysis.json + prints a summary.
"""
import json
import math
import pickle
import re
import struct
import sys
from pathlib import Path

import numpy as np
import torch

GATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / '.cache/torch-xdna2/gates/vector-cost.B1'
A1 = Path.home() / '.cache/torch-xdna2/gates/float-cost.A1'
A1_LEAKY = Path.home() / '.cache/torch-xdna2/gates/leaky-cost.A1'
sys.path.insert(0, '/home/jirka/programy/torch-xdna2-packed/tests')
from npu_tolerance import within

WITNESS = [0.0, -0.0, 1e-38, -1e-38, 1e-40, -1e-40, 1.4e-45, -1.4e-45,
           1e-30, -1e-30, 1e-10, -1e-10, 0.5, -0.5, 1.0, -1.0, 10.0, -10.0,
           50.0, -50.0, 80.0, -80.0, 88.7, -88.7, 100.0, -100.0,
           1000.0, -1000.0, -104.0, -103.0, -105.0, float('inf'), float('-inf')]

CASE_ELEMENTS = {  # input elements per torch-path case (for ns/el)
    'sigmoid-a': 8 * 32 * 32 * 32, 'sigmoid-b': 16 * 32 * 32 * 32,
    'logsigmoid-a': 8 * 32 * 32 * 32, 'logsigmoid-b': 16 * 32 * 32 * 32,
    'ce-a': 33 * 512, 'ce-b': 132 * 512, 'ce-w': 5 * 512,
    'sigmoid-w': 8 * 32 * 32 * 32, 'logsigmoid-w': 8 * 32 * 32 * 32,
}
CE_ROWS = {'ce-a': 33, 'ce-b': 132, 'ce-w': 5}


def stream_keys(d):
    return [s['key'] for r in d.get('streams', []) for s in r['streams']]


def within_inf_aware(got, bf16, fp32):
    """within() on finite positions + exact match on inf positions."""
    g, b, f = got.float(), bf16.float(), fp32.float()
    inf = torch.isinf(f)
    ninf = int(inf.sum())
    inf_exact = bool(torch.equal(g[inf], f[inf])) if ninf else None
    fin = ~inf
    if fin.any():
        ok, error, bound = within(g[fin], b[fin], f[fin])
    else:
        ok, error, bound = True, 0.0, 0.0
    return dict(ok=bool(ok and (inf_exact is not False)), error=error, bound=bound,
                n_inf=ninf, inf_exact=inf_exact)


def analyze_torch(tag):
    d = torch.load(GATE / 'probe' / f'{tag}.pt', weights_only=False)
    got, (ref_b, ref_f) = d['got'], d['refs']
    parity = within_inf_aware(got, ref_b, ref_f)
    # FTZ bucket: finite subnormal FP32 ref outputs.
    rb = got.float()  # placeholder to keep dtype ops on CPU
    f32 = ref_f.float().reshape(-1)
    bits = f32.view(torch.int32).abs()
    sub = ((bits & 0x7f800000) == 0) & (bits != 0) & torch.isfinite(f32)
    nsub = int(sub.sum())
    ftz = None
    if nsub:
        g = got.float().reshape(-1)[sub]
        r = f32[sub]
        pos = torch.nonzero(sub.reshape(-1), as_tuple=False).flatten().tolist()
        ftz = dict(n=nsub, max_abs_delta=float((g - r).abs().max()),
                   npu_min=float(g.abs().min()), ref_max=float(r.abs().max()),
                   positions=pos[:8])
    wit = None
    if tag in ('sigmoid-w', 'logsigmoid-w'):
        n = f32.numel()
        step = n // (len(WITNESS) + 1)
        gf = got.float().reshape(-1)
        wit = [dict(input=v, pos=(i + 1) * step, got=float(gf[(i + 1) * step]),
                    ref=float(f32[(i + 1) * step])) for i, v in enumerate(WITNESS)]
        for w in wit:
            w['delta'] = abs(w['got'] - w['ref'])
    return dict(tag=tag, elements=CASE_ELEMENTS[tag], parity=parity,
                n_subnormal_ref=nsub, ftz=ftz, witnesses=wit, keys=stream_keys(d))


def dispatch_totals(runlog):
    """Total dispatch ms per case: dispatches between consecutive markers."""
    lines = runlog.read_text().splitlines()
    per, acc, order = {}, [], []
    for line in lines:
        m = re.search(r'lazy dispatch .*? ([\d.]+) ms', line)
        if m:
            acc.append(float(m.group(1)))
        m2 = re.match(r'COST_SAVED (\S+)', line)
        if m2:
            per[m2.group(1)] = acc
            order.append(m2.group(1))
            acc = []
    if order and acc:
        pass  # trailing acc belongs to no case (leaky failures emit none)
    return per


def leaky_reference(bf, slope_f32):
    x = struct.unpack('<f', struct.pack('<I', int(bf) << 16))[0]
    y = x if x > 0.0 else x * slope_f32
    bits = struct.unpack('<I', struct.pack('<f', y))[0]
    if (bits & 0x7fffffff) > 0x7f800000:
        return 0x7fc0
    top, tail = bits >> 16, bits & 0xffff
    return int(top + (tail > 32768 or (tail == 32768 and (top & 1)))) & 0xffff


def analyze_leaky():
    sys.path.insert(0, '/home/jirka/programy/torch-xdna2-packed/xdna_train/_designs')
    from affine_word_copy import AffineWords
    out = {}
    for name in ['copy-a', 'copy-b', 'leaky-a', 'leaky-b']:
        r = pickle.load(open(GATE / 'leaky' / name / 'result.pkl', 'rb'))
        desc = r['descriptor']
        slope = int(desc.split(',')[1]) if desc.startswith('l,') else None
        slope_f = struct.unpack('<f', struct.pack('<I', slope))[0] if slope else None
        spec = __import__('leaky_cost_probe').spec_for(slope, 2 if name.endswith('-a') else 8)
        entries = __import__('leaky_cost_probe').walk_entries(spec)
        src = np.frombuffer(bytes(r['src_u16']), dtype=np.uint16).astype(int)
        other = np.frombuffer(bytes(r['other_u16']), dtype=np.uint16).astype(int)
        dst = np.frombuffer(bytes(r['dst_u16']), dtype=np.uint16).astype(int)
        # Empirical lane rule: entry (c,(s0,s1)); s<0 untouched (init 0x7667).
        # Determine src/other selection by testing both against the reference.
        mism, checked, untouched_ok, touched = 0, 0, 0, 0
        written = set()
        for (c, (s0, s1)) in entries:
            for half, s in ((0, s0), (1, s1)):
                got = int(dst[2 * c + half])
                if s < 0:
                    if got == 0x7667:
                        untouched_ok += 1
                    else:
                        mism += 1
                    continue
                written.add(2 * c + half)
                # candidate inputs from both BOs at the walked halfword index
                cands = []
                if s < len(src):
                    cands.append(int(src[s]))
                if s < len(other):
                    cands.append(int(other[s]))
                if slope is None:
                    # copy: dst lane must equal one candidate exactly
                    if got in cands:
                        checked += 1
                    else:
                        mism += 1
                else:
                    refs = set(leaky_reference(v, slope_f) for v in cands)
                    if got in refs:
                        checked += 1
                    else:
                        mism += 1
        # Full-array gap check: every non-written halfword keeps init 0x7667.
        gap_mism = sum(1 for i in range(len(dst)) if i not in written and int(dst[i]) != 0x7667)
        out[name] = dict(ms_median=round(r['ms_median'], 3),
                         ms_min=round(r['ms_min'], 3),
                         walked=r['walked_words'],
                         ns_per_word=round(r['ms_median'] * 1e6 / r['walked_words'], 1),
                         exact_mismatches=mism, exact_checked=checked,
                         untouched_ok=untouched_ok, gap_mismatches=gap_mism)
    return out


def main():
    torch_tags = ['sigmoid-a', 'sigmoid-b', 'logsigmoid-a', 'logsigmoid-b',
                  'ce-a', 'ce-b', 'sigmoid-w', 'logsigmoid-w', 'ce-w']
    summary = {t: analyze_torch(t) for t in torch_tags}
    b1 = dispatch_totals(GATE / 'run.log')
    a1 = dispatch_totals(A1 / 'run.log')
    timing = {}
    for t in torch_tags:
        row = {}
        for arm, per in (('A1', a1), ('B1', b1)):
            ms = per.get(t, [])
            if ms:
                tot = sum(ms)
                row[arm] = dict(n=len(ms), total_ms=round(tot, 3),
                                ns_per_el=round(tot * 1e6 / CASE_ELEMENTS[t], 2))
                if t in CE_ROWS:
                    row[arm]['us_per_row'] = round(tot * 1000 / CE_ROWS[t], 2)
        timing[t] = row
    leaky = analyze_leaky()
    # A1 leaky medians from the leaky-cost receipt run.log
    a1leaky = {}
    for m in re.finditer(r'LEAKY_RUN (\S+) median_ms=([\d.]+) words=(\d+)',
                         (A1_LEAKY / 'run.log').read_text()):
        a1leaky[m.group(1)] = dict(ms_median=float(m.group(2)), words=int(m.group(3)))
    out = dict(torch=summary, timing=timing, leaky=leaky, leaky_a1=a1leaky)
    (GATE / 'analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    for t, r in summary.items():
        p = r['parity']
        tm = timing.get(t, {})
        print(f"{t}: el={r['elements']} parity={'pass' if p['ok'] else 'FAIL'} "
              f"err={p['error']:.6f}/b={p['bound']:.6f} ninf={p['n_inf']} inf_exact={p['inf_exact']} "
              f"nsub={r['n_subnormal_ref']} ftz={r['ftz']}")
        for arm in ('A1', 'B1'):
            if arm in tm:
                d = tm[arm]
                print(f"   {arm}: n={d['n_dispatch'] if 'n_dispatch' in d else d['n']} total={d['total_ms']}ms "
                      f"ns/el={d['ns_per_el']}" + (f" us/row={d['us_per_row']}" if 'us_per_row' in d else ''))
        if r['witnesses']:
            bad = [w for w in r['witnesses'] if not math.isfinite(w['delta'])]
            worst = max(r['witnesses'], key=lambda w: w['delta'] if math.isfinite(w['delta']) else -1)
            print(f"   worst finite witness delta: input={worst['input']} got={worst['got']} "
                  f"ref={worst['ref']} delta={worst['delta']:.3e}")
            if bad:
                print(f"   NON-FINITE witness deltas: {bad}")
    for name, r in leaky.items():
        a = a1leaky.get(name, {})
        print(f"{name}: B1 median={r['ms_median']}ms (A1 {a.get('ms_median')}) "
              f"ns/word={r['ns_per_word']} exact_mismatch={r['exact_mismatches']}/{r['exact_checked']} "
              f"untouched_ok={r['untouched_ok']} gap_mismatch={r['gap_mismatches']}")


if __name__ == '__main__':
    main()
