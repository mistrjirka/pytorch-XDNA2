#!/usr/bin/env python3
"""Hardware check of conv3x3w_dw (weight gradient) against an FP32 reference.

System python with pyxrt.  usage: run_conv3x3w_dw_hw.py ART_DIR [B,H,W,Cin,Cout[,g] ...] [--combined]
ART_DIR holds conv3x3w_dw.xclbin and the per-pass streams
(xdna_train/_designs/conv3x3w_dw.py stream_key).  A shape ending in ",g"
runs the --g-state streams: every pass writes into one optimizer state
buffer (adam.py's chunk order, G slots), read back from there; the other
slots must stay untouched.  ",sg": the stride-2 streams (--s2 1 --g-state
1; B, H, W the input's) into the state, from the input's 2x2 phases (the
filler after the real chunks may be written).

Bounded primitive mode (no backend): --dense-contraction --cpu-only or
--describe; root runs --dense-contraction --directory PREBUILT_DW_PROGRAM.
Add --bfp-stress for explicit transposed-contraction quantization evidence,
not exact frontend/dense coverage. This mode keeps canonical j-major columns;
PixelFlat q<->j projection and physical inverse mapping remain OPEN by default.
--q-order adds actual Layout-based CPU transport and raw-HW-output inverse
reconstruction; production device gathers/publication still remain OPEN.
Only --q-order compiles a temporary header-only CPU mapping helper. No backend,
image or stream compilation is performed by this mode.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train" / "_designs"))
import conv3x3w_host as h  # noqa: E402

ACC = 3 * 64 * 32


def dw_ref(x, dy):
    B, C, H, W = x.shape
    xp = np.zeros((B, C, H + 2, W + 2), np.float32)
    xp[:, :, 1:-1, 1:-1] = x
    out = np.zeros((dy.shape[1], C, 3, 3), np.float32)
    for ky in range(3):
        for kx in range(3):
            out[:, :, ky, kx] = np.einsum("bohw,bihw->oi", dy, xp[:, :, ky:ky + H, kx:kx + W],
                                          optimize=True)
    return out


def dw_ref_s2(x, dy):
    """dW of a 3x3 stride-2 pad-1 conv: dy[o][i][j] meets x at (2 i + ky - 1, 2 j + kx - 1)."""
    B, C, H, W = x.shape
    xp = np.zeros((B, C, H + 2, W + 2), np.float32)
    xp[:, :, 1:-1, 1:-1] = x
    Ho, Wo = dy.shape[2], dy.shape[3]
    out = np.zeros((dy.shape[1], C, 3, 3), np.float32)
    for ky in range(3):
        for kx in range(3):
            out[:, :, ky, kx] = np.einsum("bohw,bihw->oi", dy, xp[:, :, ky:ky + 2 * Ho:2, kx:kx + 2 * Wo:2],
                                          optimize=True)
    return out


def unpack_pass(c, dw, ci_pass, co_pass, Cin, Cout):
    """C [6 col][4 row][3 dx][8 ci blk][4 co blk][8 ci][8 co] -> dW slice."""
    t = c.reshape(2, 3, 4, 3, 8, 4, 8, 8)  # chunk_l, dy, row, dx, cib, cob, ci, co
    for cl in range(2):
        for row in range(4):
            ci0 = (2 * ci_pass + cl) * 64
            co0 = (2 * co_pass + row // 2) * 64 + (row % 2) * 32
            if ci0 >= Cin or co0 >= Cout:
                continue
            blk = t[cl, :, row]  # dy, dx, cib, cob, ci, co
            blk = blk.transpose(0, 1, 2, 4, 3, 5).reshape(3, 3, 64, 32)  # dy dx ci co
            nci, nco = min(64, Cin - ci0), min(32, Cout - co0)
            dw[co0:co0 + nco, ci0:ci0 + nci] = blk[:, :, :nci, :nco].transpose(3, 2, 0, 1)


def dense_q_columns():
    """Run the real header-only Layout; never instantiate an oversized Matrix.

    This temporary standalone CPU executable has no Torch/backend/AIE linkage.
    Its two mappings are checked against an independently enumerated j oracle.
    """
    import subprocess
    import tempfile
    header = Path(h.__file__).parents[0].parent / '_native' / 'pixel_columns.h'
    source = '#include "' + str(header) + '"\n' + r'''
#include <iostream>
int main() {
  const pixel_columns::Layout columns(512,49);
  for(int64_t q=0;q<columns.physical_columns();++q) {
    const auto j=columns.original_column(q);
    if(!j) return 2;
    std::cout << q << ' ' << *j << ' ' << columns.physical_column(*j) << '\n';
  }
}
'''
    with tempfile.TemporaryDirectory(prefix='dense-q-layout-') as temporary:
        cpp, executable = Path(temporary) / 'layout.cpp', Path(temporary) / 'layout'
        cpp.write_text(source)
        subprocess.run(['c++', '-std=c++17', '-O2', str(cpp), '-o', str(executable)], check=True)
        output = subprocess.run([str(executable)], check=True, capture_output=True, text=True).stdout
    authority = np.asarray([list(map(int, line.split())) for line in output.splitlines()], dtype=np.int64)
    q_to_j = authority[:, 1]
    # Independent original channel-major tensor coordinates, not an inverse
    # computed from the authority's own forward output.
    independent = np.arange(512 * 49).reshape(512, 49).T.ravel()
    np.testing.assert_array_equal(authority[:, 0], np.arange(512 * 49))
    np.testing.assert_array_equal(q_to_j, independent)
    np.testing.assert_array_equal(authority[:, 2], np.arange(512 * 49))
    np.testing.assert_array_equal(np.sort(q_to_j), np.arange(512 * 49))
    return q_to_j


def dense_contraction():
    """Primitive arithmetic only: no frontend, ownership or optimizer claim.

    --cpu-only checks the production packed layout against independent matmul.
    --describe emits recipes; root builds them with program_streams.py.
    --directory consumes those prebuilt streams on the current completed-P ABI.
    All transposed-contraction tiles use one stream, not a key per tile.
    Default order: j = channel*P + pixel, P=49; no physical inverse-map claim.
    --q-order uses actual pixel_columns::Layout q = pixel*padded_C + channel,
    checks its bijection independently, and reconstructs j values from raw HW
    tile outputs. Production device gathers and row publication remain OPEN.
    """
    import argparse
    import ast
    import json
    from program_catalogue import DwRequest, ProgramRequest

    parser = argparse.ArgumentParser(description=dense_contraction.__doc__)
    parser.add_argument('--dense-contraction', action='store_true')
    parser.add_argument('--q-order', action='store_true',
                        help='use actual pixel_columns::Layout q order and reconstruct j-major dX from tile outputs')
    parser.add_argument('--bfp-stress', action='store_true',
                        help='same weights for FWD/transposed contraction, with intentional BFP rounding; not physical inverse-map coverage')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cpu-only', action='store_true')
    mode.add_argument('--describe', action='store_true')
    mode.add_argument('--directory', type=Path)
    args = parser.parse_args()
    # Use the actual compiler key function without importing its AIE compiler.
    source = Path(h.__file__).with_name('conv3x3w_dw.py')
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'stream_key')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    request = ProgramRequest((DwRequest(),))
    recipes = {}
    for name, height, width, outputs in (('fwd', 392, 64, 64), ('dx', 1, 64, 128)):
        wp, _, groups = h.geometry(1, height, width)
        options = dict(groups=groups, wp=wp, chunks=1, cochunks=outputs // 64,
                       ci_pass=0, co_pass=0)
        bare = namespace['stream_key'](**options)
        recipes[name] = dict(family='conv3x3w_dw', key='dw:' + bare,
                             compiler_key='dw_' + bare, options=options,
                             request=request.to_dict(), directory_identity=request.identity)
    if args.describe:
        print(json.dumps(recipes, indent=2))
        return

    k = 512 * 7 * 7
    index = np.arange(k, dtype=np.int64)
    output = np.arange(64, dtype=np.int64)[:, None]
    # Exact bfp16 values along the kernel's reduction/pixel axis, but very
    # different exponents across channels: channel-axis quantization is wrong.
    x = (((index * 11 + 3) % 15) - 7).astype(np.float32) / 8
    weights = ((((index[None, :] * (2 * output + 3) + output * 7) % 15) - 7)
               * np.exp2((output % (8 if args.bfp_stress else 4)) - 4) / 8).astype(np.float32)
    gradient = (((np.arange(64) * 5 + 2) % 15) - 7).astype(np.float32) / 8
    expected_fwd = (weights.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
    ideal_dx = (gradient.astype(np.float64) @ weights.astype(np.float64)).astype(np.float32)
    original_weights = weights if args.q_order else None
    q_to_j = dense_q_columns() if args.q_order else None
    if args.q_order:
        # Only transport operands change order; expected_fwd remains the
        # independent original j-major matmul computed above.
        x = x[q_to_j]
        weights = weights[:, q_to_j]
        ideal_dx = ideal_dx[q_to_j]

    def packed(a, height, width):
        return h.pack_input(a.T.reshape(1, a.shape[1], height, width), (a.shape[1] + 63) // 64)

    def center_rows(bits, wp):
        # Decode the real group/halo layout independently of logical NCHW.
        groups, chunks, rows, channels = bits.shape
        return h.bf16_value(bits.transpose(0, 2, 1, 3).reshape(groups, rows, chunks * channels)
                            [:, wp + 1:wp + 1 + h.GROUP_OUT_ROWS]).reshape(-1, chunks * channels)

    def quantize_pixel_blocks(a):
        blocks = a.T.reshape(a.shape[1], -1, 8).astype(np.float64)
        exponent = np.frexp(np.abs(blocks).max(axis=-1, keepdims=True))[1] - 7
        exponent += (np.rint(np.ldexp(blocks, -exponent)) > 127).any(axis=-1, keepdims=True)
        return np.ldexp(np.rint(np.ldexp(blocks, -exponent)), exponent).reshape(a.shape[1], -1).T

    # Independent logical matmul oracle: dX reduction is o, not flattened
    # c,h,w. Pixel blocks in its packed 1x64 grid start at logical o=0.
    expected_dx = (quantize_pixel_blocks(gradient[:, None]).T
                   @ quantize_pixel_blocks(weights)).ravel().astype(np.float32)
    if not args.bfp_stress:
        np.testing.assert_array_equal(expected_dx, ideal_dx)
    else:
        assert not np.array_equal(expected_dx, ideal_dx)
        print('BFP stress transposed-contraction ideal-matmul relative RMS',
              float(np.linalg.norm(expected_dx - ideal_dx) / np.linalg.norm(ideal_dx)),
              '(primitive quantization evidence, not dense acceptance)', flush=True)

    def operands(name, column=0):
        if name == 'fwd':
            return packed(x[:, None], 392, 64), packed(weights.T, 392, 64)
        return packed(gradient[:, None], 1, 64), packed(weights[:, column:column + 128], 1, 64)

    def oracle(name, xb, db):
        wp = recipes[name]['options']['wp']
        a, b = center_rows(xb, wp), center_rows(db, wp)
        aq, bq = quantize_pixel_blocks(a), quantize_pixel_blocks(b)
        np.testing.assert_array_equal(aq, a)
        if not args.bfp_stress or name == 'fwd':
            np.testing.assert_array_equal(bq, b)
        # This product is independent of raw dW output decoding and uses the
        # kernel's actual BFP orientation, including every zero-padded pixel.
        return (bq.T @ aq).astype(np.float32), a, b

    xb, db = operands('fwd')
    reference, a, b = oracle('fwd', xb, db)
    np.testing.assert_array_equal(reference[:64, 0], expected_fwd)
    assert not np.any(reference[:, 1:]), 'padded input channels contribute'
    # Counter-oracles discriminate BF16 inter-group rounding and accidental
    # accumulator reset at a group boundary. The real kernel zeroes only once.
    partials = [b[start:start + 2048].astype(np.float64).T @ a[start:start + 2048].astype(np.float64)
                for start in range(0, len(a), 2048)]
    rounded = np.zeros_like(reference)
    for partial in partials:
        rounded = h.bf16_value(h.bf16_bits(rounded + partial.astype(np.float32)))
    assert not np.array_equal(rounded, reference), 'fixture does not discriminate BF16 accumulation'
    assert not np.array_equal(partials[-1], reference), 'fixture does not discriminate group reset'
    # Quantizing over channels, instead of pixels, demonstrably changes these
    # operands; this prevents an accidentally channel-oriented BFP oracle.
    if args.bfp_stress:
        assert not np.array_equal(quantize_pixel_blocks(b.T).T, b)
    if args.q_order:
        original_expected_dx = (quantize_pixel_blocks(gradient[:, None]).T
                                @ quantize_pixel_blocks(original_weights)).ravel().astype(np.float32)
        cpu_reconstructed = np.full(k, np.nan, np.float32)
        cpu_coverage = np.zeros(k, np.int64)
    for column in range(0, k, 128):
        xx, dd = operands('dx', column)
        result, _, _ = oracle('dx', xx, dd)
        np.testing.assert_array_equal(result[:128, 0], expected_dx[column:column + 128])
        assert not np.any(result[:, 1:])
        if args.q_order:
            destinations = q_to_j[column:column + 128]
            assert not np.any(cpu_coverage[destinations]), 'overlapping q tile inverse scatter'
            cpu_reconstructed[destinations] = result[:128, 0]
            cpu_coverage[destinations] += 1
    if args.q_order:
        np.testing.assert_array_equal(cpu_coverage, np.ones(k, np.int64))
        np.testing.assert_array_equal(cpu_reconstructed, original_expected_dx)
        original_ideal_dx = (gradient.astype(np.float64) @ original_weights.astype(np.float64)).astype(np.float32)
        print('CPU q-order: actual Layout bijection, disjoint 196-tile inverse scatter to j PASS; '
              'BFP-aware versus ideal j-major matmul relative RMS FWD',
              float(np.linalg.norm(reference[:64, 0] - expected_fwd) / np.linalg.norm(expected_fwd)),
              'dX', float(np.linalg.norm(cpu_reconstructed - original_ideal_dx) / np.linalg.norm(original_ideal_dx)),
              '; production device gathers/row publication remain OPEN', flush=True)
    if not args.q_order:
        print('CPU dense primitive oracles: K25088, 13-group FP32 FWD, all 196 j-major '
          'transposed-contraction tiles, zero padding, pixel-axis BFP and cancellation '
          'counter-oracles PASS; physical q<->j inverse mapping OPEN', flush=True)
    if args.cpu_only:
        return

    from generic_streams import Session, Stream
    streams = {name: Stream(args.directory, r['compiler_key']) for name, r in recipes.items()}
    for stream in streams.values():
        if not stream.path.is_file():
            raise FileNotFoundError(f'prepare exact recipe first: {stream.path}')
    session = Session(streams)
    for name, tiles in (('fwd', (0,)), ('dx', range(0, k, 128))):
        program = session.program(name)
        if args.q_order and name == 'dx':
            hw_reconstructed = np.full(k, np.nan, np.float32)
            hw_coverage = np.zeros(k, np.int64)
        for column in tiles:
            xx, dd = operands(name, column)
            # Raw C retains all nine taps and both padded 64-channel chunks.
            # Decode the existing raw layout, then select exactly ky=kx=1.
            xbo, dbo = session.bo(program, xx), session.bo(program, dd)
            guard = 64
            values = 6 * 4 * ACC
            sentinel = np.float32(-12345.5)
            cbo = session.bo(program, np.full(values + 2 * guard, sentinel, np.float32))
            unused = session.bo(program, np.zeros(128, np.uint8))
            targets = {0: [(xbo, 0)], 1: [(dbo, 0)], 2: [(cbo, guard * 4)],
                       3: [(unused, 0)], 4: [(unused, 0)]}
            session.run(name, targets)
            raw = program.get(cbo, values + 2 * guard, np.float32)
            np.testing.assert_array_equal(raw[:guard], sentinel)
            np.testing.assert_array_equal(raw[-guard:], sentinel)
            full = np.zeros((128, 128, 3, 3), np.float32)
            unpack_pass(raw[guard:-guard], full, 0, 0, 128, 128)
            expected = expected_fwd if name == 'fwd' else expected_dx[column:column + 128]
            want = np.zeros((len(expected), 64), np.float32)
            want[:, 0] = expected
            # The production stream aliases a missing physical X chunk to
            # chunk 0, and discards missing dY chunks. Only declared chunks
            # have value semantics; logical channels 1..63 ARE real zero pad.
            np.testing.assert_array_equal(full[:len(expected), :64, 1, 1], want)
            np.testing.assert_array_equal(program.get(xbo, xx.size, np.uint16), xx.ravel())
            np.testing.assert_array_equal(program.get(dbo, dd.size, np.uint16), dd.ravel())
            if args.q_order and name == 'dx':
                destinations = q_to_j[column:column + 128]
                assert not np.any(hw_coverage[destinations]), 'overlapping hardware q tile inverse scatter'
                # Reconstruct ONLY from actual raw NUP tile outputs, not from
                # a reshaped reference or the expected per-tile values.
                hw_reconstructed[destinations] = full[:128, 0, 1, 1]
                hw_coverage[destinations] += 1
        if args.q_order:
            if name == 'dx':
                np.testing.assert_array_equal(hw_coverage, np.ones(k, np.int64))
                np.testing.assert_array_equal(hw_reconstructed, original_expected_dx)
            print(name, 'q-order raw NUP results, guards and unchanged sources EXACT PASS; '
                  'dX disjoint inverse reconstruction to j checked; production device mapping OPEN', flush=True)
        else:
            print(name, 'j-major raw center output order, full reduction, guards and unchanged sources '
              'EXACT PASS; physical q<->j inverse mapping OPEN', flush=True)


def main():
    if "--dense-contraction" in sys.argv:
        dense_contraction()
        return
    import pyxrt
    # --combined: the streams of weight_update.py (dW, Adam and packs in one image).
    combined = "--combined" in sys.argv
    argv = [a for a in sys.argv if a != "--combined"]
    art = Path(argv[1])
    shapes = [tuple(s.split(",")) for s in argv[2:]] or [("40", "36", "36", "256", "128")]
    dev = pyxrt.device(0)
    xclbin = pyxrt.xclbin(str(art / ("weight_update.xclbin" if combined else "conv3x3w_dw.xclbin")))
    dev.register_xclbin(xclbin)
    ctx = pyxrt.hw_context(dev, xclbin.get_uuid())
    kern = pyxrt.kernel(ctx, "MLIR_AIE")
    rng = np.random.default_rng(0)
    ok = True
    for shape in shapes:
        B, H, W, Cin, Cout = (int(v) for v in shape[:5])
        mode = shape[5] if len(shape) > 5 else ""
        g_state, s2 = "g" in mode, "s" in mode
        Ho, Wo = (H // 2, W // 2) if s2 else (H, W)
        wp, _, groups = h.geometry(B, Ho, Wo)
        chunks, cochunks = -(-Cin // 64), -(-Cout // 64)
        x = rng.standard_normal((B, Cin, H, W), dtype=np.float32)
        dy = rng.standard_normal((B, Cout, Ho, Wo), dtype=np.float32)
        xb, db = h.bf16_value(h.bf16_bits(x)), h.bf16_value(h.bf16_bits(dy))
        if s2:  # phase (a, b) of x at channels (2 a + b) Cin on the half grid
            xs = h.pack_input(np.concatenate([xb[:, :, a::2, b::2] for a in range(2) for b in range(2)], 1), 4 * chunks)
        else:
            xs = h.pack_input(xb, chunks)
        ds = h.pack_input(db, cochunks)
        bo_x = pyxrt.bo(dev, xs.nbytes, pyxrt.bo.host_only, kern.group_id(3))
        bo_d = pyxrt.bo(dev, ds.nbytes, pyxrt.bo.host_only, kern.group_id(4))
        n_state = (-(-(Cout // 128 * Cin // 64 * 72 + 1) // 32) * 32) * 2560  # floats (conv3x3w_dw.state_chunks)
        c_bytes = n_state * 4 if g_state else 6 * 4 * ACC * 4
        bo_c = pyxrt.bo(dev, c_bytes, pyxrt.bo.host_only, kern.group_id(5))
        if g_state:  # every non-G slot holds a sentinel
            bo_c.write(np.full(c_bytes, 0x5A, np.uint8).tobytes(), 0)
            bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        bo_x.write(xs.tobytes(), 0)
        bo_d.write(ds.tobytes(), 0)
        for bo in (bo_x, bo_d):
            bo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        dw = np.zeros((Cout, Cin, 3, 3), np.float32)
        total = 0.0
        state = None
        for p in range(chunks if s2 else -(-chunks // 2)):
            for q in range(-(-cochunks // 2)):
                key = (("dw_" if combined else "") + f"g{groups}_w{wp}_c{4 * chunks if s2 else chunks}_d{cochunks}_p{p}_q{q}"
                       + ("_s" if s2 else "") + ("_g" if g_state else ""))
                instr = np.fromfile(art / f"{key}.bin", dtype=np.uint32)
                bo_i = pyxrt.bo(dev, instr.nbytes, pyxrt.bo.cacheable, kern.group_id(1))
                bo_i.write(instr.tobytes(), 0)
                bo_i.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
                times = []
                for _ in range(int(__import__("os").environ.get("DW_REPS", "4"))):
                    t0 = time.perf_counter()
                    state = kern(3, bo_i, len(instr), bo_x, bo_d, bo_c).wait()
                    times.append(time.perf_counter() - t0)
                total += np.median(times[1:] if len(times) > 1 else times)
                if g_state:
                    continue
                bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
                c = np.frombuffer(bo_c.read(6 * 4 * ACC * 4, 0), dtype=np.float32)
                unpack_pass(c, dw, p, q, Cin, Cout)
        kept = True
        if g_state:
            bo_c.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
            st = np.frombuffer(bo_c.read(c_bytes, 0), np.uint8).reshape(-1, 10240)
            real = Cout // 128 * Cin // 64 * 72
            g = st[:real, :4096].copy().view(np.float32).reshape(Cout // 128, Cin // 64, 9, 4, 2, 4, 4, 8, 8)
            # ob ch t rowc half cib cob a e -> co (ob rowc cob e), ci (ch half cib a), t
            dw = g.transpose(0, 3, 6, 8, 1, 4, 5, 7, 2).reshape(Cout, Cin, 3, 3)
            kept = bool(np.all(st[:real, 4096:] == 0x5A) and (s2 or np.all(st[real:] == 0x5A)))
        ref = dw_ref_s2(xb, db) if s2 else dw_ref(xb, db)
        err = np.sqrt(((dw - ref) ** 2).mean() / (ref ** 2).mean())
        good = state == pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED and err < 2e-2 and kept  # bfp16 operands: ~9.4e-3 on this data
        ok &= good
        gf = 2 * B * Ho * Wo * 9 * Cin * Cout / 1e9
        print(f"dW B{B} {H}x{W} Cin{Cin} Cout{Cout}: {1e3 * total:.2f} ms "
              f"({gf / total / 1e3:.2f} TF/s useful) rel RMS {err:.2e}{' state' if g_state else ''}"
              f"{'' if kept else ' OTHER SLOTS WRITTEN'} {'OK' if good else 'FAIL'}",
              flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
