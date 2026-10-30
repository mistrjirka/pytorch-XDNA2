"""adam: an Adam / AdamW step of one conv weight's state on XDNA2, and the
pack of the new weights into the conv's weight objects (plan step 5, the
optimizer engine).

State: chunks of 1024 values [G fp32 | P bf16 | M bf16 | V bf16] (10 KB):
the step's gradient, the parameter, the two moments.  A chunk is 32 input x
32 output channels of one tap, inside [4 ci blk][4 co blk][8 ci][8 co] (a
slice of the dW core's tile); chunk index ((ob nch + ch) 9 + t) 8 + 2 rowc
+ half for output block ob (128), input chunk ch (64), tap t, co slice rowc
(32), ci half.  Adam is elementwise, so this order (the dW producer's,
grouped by the conv's weight objects) needs no layout change on either side;
in it a half weight object (forward or dX) is 4 consecutive chunks.

Adam stage: the chunks dealt round-robin (round r: core (col, row) gets
chunk 32 r + 4 col + row), P, M, V written back in place (the backend
passes one buffer as S and O).  Each core's first object of the dispatch is
the step's scalars (adam_kernel.cc PRM_*: data, not stream, so a replayed
stream takes new ones; copies at the start of P, one per row).

Pack stage (after the Adam stage's drains): the updated P quantized to the
conv's bfp16 weight objects for the parameter's forward (F) and dX (D)
weight buffers, in the layout the chain streams read: per 128-output block
of `f_obs` (`d_obs`) objects, per input chunk 10 objects (its prologue
object, untouched, then its 9 taps).  dX objects are W'[ci][co][8 - t];
with d_slot 9 the dX buffer has no prologue slots (the 9 taps of each
chunk back to back: a dX stage whose dY needs no prologue).  It
reuses the Adam stage's FIFOs (a memtile has 6 MM2S + 6 S2MM channels: a
second split / join pair does not fit): a core packs a half object (4608 B)
from 4 state chunks read as one Adam object (a 5th chunk of filler), into
an Adam output object (6144 B), drained in plain order to a staging region
of P; a DMA-only copy FIFO (shim -> memtile -> shim) then moves each half
object to its slot.  A core packs one (block, chunk) pair at a time (9
taps x 2 halves), a column's 4 rows 4 consecutive pairs (pairs padded to a
multiple of 4: padded rows read chunk 0 and are not copied).
Scope: cin, cout multiples of 128.

A stride-2 conv's B buffers hold the same objects in other places
(s2_fwd_slots, s2_dx_slots): --f-s2 MODE (bit 0: the forward B in tap
class order, bit 1: a prologue object before each chunk's taps, bit 2: a
bias chunk after phase (0, 0)'s chunks) and --d-s2 N (the dX B as the 4
phase convs of FromDx2, N - 1 extra objects after phase (0, 0)'s: the 1x1
shortcut's).  Those pack per tap (the pair scheme needs a pair's 9 taps
in consecutive objects).

Every stream uses every FIFO of every column: the shim DMA channels a
stream's compile assigns follow the FIFOs its runtime uses, and all streams
share one xclbin (a stream packing in columns its xclbin's stream left
idle hung: ERT timeout).  So each stream ends with a copy of the scalars'
first object onto itself in every column (the same bytes).

Build: python adam.py --out DIR --chunks N --cin I --cout O --f-obs F --d-obs D [--f-s2 M] [--d-s2 N]
(writes DIR/adam.xclbin + DIR/<key>.bin)
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from aie.helpers.taplib import TensorAccessPattern

import aie.iron as iron
from aie.iron import (Buffer, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program,
                      Runtime, Worker, WorkerRuntimeBarrier)
from aie.iron.controlflow import range_
from aie.iron.device import Tile

KERNEL_SRC = Path(__file__).resolve().parent / "adam_kernel.cc"

COLS, ROWS = 8, 4
CORES = COLS * ROWS
CHUNK = 1024             # values per chunk
IN_OBJ = 5 * CHUNK       # bf16 elements: G (fp32: 2 CHUNK) + P + M + V
OUT_OBJ = 3 * CHUNK      # P + M + V
PRM = 8                  # float scalars (adam_kernel.cc PRM_*)
OBJ = 9216               # bytes of a conv weight object (conv3x3w kObj)
HALF = OBJ // 2          # bytes of a pack unit (copied as 2 runs of HALF // 2)
SLOT = 10                # objects per input chunk in a B buffer (prologue + 9 taps)
MAX_ITER = 64            # shim BD iteration counter limit
RTP_LEN = 4


# The stride-2 conv's tap classes 1-4 (conv3x3w.TAPS; the backend's
# kStride2Taps): phase (a, b) = class 1 + 2 a + b, half-grid tap (ty, tx)
# is kernel (S2_KERNEL[a][ty], S2_KERNEL[b][tx]).
S2_TAPS = [[(1, 1)], [(1, 0), (1, 1)], [(0, 1), (1, 1)], [(0, 0), (0, 1), (1, 0), (1, 1)]]
S2_KERNEL = [[-1, 1], [0, 2]]


def stream_key(chunks, cin, cout, f_obs, d_obs, d_slot=SLOT, f_s2=0, d_s2=0):
    return (f"n{chunks}_i{cin}_o{cout}_f{f_obs}_d{d_obs}" + ("" if d_slot == SLOT else f"_s{d_slot}")
            + (f"_fs{f_s2}" if f_s2 else "") + (f"_ds{d_s2}" if d_s2 else ""))


def s2_fwd_slots(nch, mode):
    """--f-s2: {(chunk, kernel tap): object in a 128-output block's region},
    objects used.  Per phase its chunks, each [prologue,] its class taps;
    the bias chunk's objects (host-written) after phase (0, 0)'s."""
    pro, nb = (mode >> 1) & 1, (mode >> 2) & 1
    at, base = {}, 0
    for ph, taps in enumerate(S2_TAPS):
        a, b = divmod(ph, 2)
        for ch in range(nch):
            for j, (ty, tx) in enumerate(taps):
                at[ch, 3 * S2_KERNEL[a][ty] + S2_KERNEL[b][tx]] = base + ch * (pro + len(taps)) + pro + j
        base += (nch + (nb if ph == 0 else 0)) * (pro + len(taps))
    return at, base


def s2_dx_slots(ncho, extra):
    """--d-s2: {(dY chunk, forward kernel tap): object in a 128-input block's
    region}, objects used.  Per phase (FromDx2's phase conv of dY) its dY
    chunks, each [prologue, its class taps]: phase (a, b)'s tap (cy, cx) is
    the forward tap (S2_KERNEL[a][2 - a - cy], S2_KERNEL[b][2 - b - cx]);
    `extra` objects (host-written) after phase (0, 0)'s."""
    at, base = {}, 0
    for ph, taps in enumerate(S2_TAPS):
        a, b = divmod(ph, 2)
        for ch in range(ncho):
            for j, (cy, cx) in enumerate(taps):
                at[ch, 3 * S2_KERNEL[a][2 - a - cy] + S2_KERNEL[b][2 - b - cx]] = base + ch * (1 + len(taps)) + 1 + j
        base += ncho * (1 + len(taps)) + (extra if ph == 0 else 0)
    return at, base


def cdiv(a, b):
    return -(-a // b)


def pack_steps(pairs):
    """Steps per column of a pack stage over `pairs` (block, chunk) pairs:
    (pair scheme, tap scheme), see pack_rows.  The backend sizes P from it."""
    return 18 * cdiv(cdiv(pairs, ROWS), COLS), 2 * cdiv(3 * pairs, COLS)


def pack_rows(cin, cout, f_obs, d_obs, d_slot=SLOT, f_s2=0, d_s2=0):
    """Per pack stage (fwd, dx): the 4-row groups.  A group: rows (state
    chunk or None for a padded row, byte offset of its first object in F /
    D), nt, and offs[h][j]: the state chunk offset of step (h, j) from a
    row's chunk (the step's half object goes to the row's offset + h HALF
    + j OBJ).  Two schemes, the one with fewer steps per column:
      pairs: a row = one (block, chunk) pair, its 9 taps x 2 halves as 18
        steps; fwd pair p = ob nch + ch, dx pair p = ch' nob' + ob' (ob'
        fastest: consecutive rows read state 144 chunks apart);
      taps (few pairs: a small weight would keep most cores idle): a row =
        one tap of a pair, its 2 halves as 2 steps; a group = 4 taps of one
        pair (dx rows in descending object tap: state chunks ascend).
    A dx object tap t' is the state's tap 8 - t'.  A stride-2 layout (f_s2,
    d_s2) packs per tap, a group = state taps 4 i .. 4 i + 3 of a pair
    (state chunks ascend), each row to its slot."""
    nch, nob = cin // 64, cout // 128
    s2_at = {"fwd": s2_fwd_slots(nch, f_s2)[0] if f_s2 else None,
             "dx": s2_dx_slots(cout // 64, d_s2 - 1)[0] if d_s2 else None}
    out = {}
    for kind in ("fwd", "dx"):
        na, nb, obs = (nob, nch, f_obs) if kind == "fwd" else (cin // 128, cout // 64, d_obs)
        slot = SLOT if kind == "fwd" else d_slot  # objects per chunk; the taps after a prologue slot if 10
        real = na * nb
        pairs = []  # (state chunk of tap 0 half 0, offset of object tap 0)
        for q in range(real):
            if kind == "fwd":
                ob, ch = divmod(q, nch)
                pairs.append(((ob * nch + ch) * 72, ob * obs * OBJ + (ch * slot + slot - 9) * OBJ))
            else:
                chp, obp = divmod(q, na)  # dX object (ob', ch'): co slices 2 (ch' % 2) + {0, 1} of block ch' / 2
                pairs.append((((chp // 2) * nch + 2 * obp) * 72 + 4 * (chp % 2), obp * obs * OBJ + (chp * slot + slot - 9) * OBJ))
        hstep = 4 if kind == "fwd" else 72  # fwd: co slices 2h, 2h + 1 (chunks 4h ..); dx: input chunk + h
        groups = []
        if s2_at[kind] is not None:
            for q in range(real):
                if kind == "fwd":
                    ob, ch = divmod(q, nch)
                    b, region, key = (ob * nch + ch) * 72, ob * obs * OBJ, ch
                else:
                    chp, obp = divmod(q, na)
                    b, region, key = ((chp // 2) * nch + 2 * obp) * 72 + 4 * (chp % 2), obp * obs * OBJ, chp
                for i in range(3):
                    rows = [(b + 8 * t, region + s2_at[kind][key, t] * OBJ) if t < 9 else (None, 0)
                            for t in range(4 * i, 4 * i + 4)]
                    groups.append({"rows": rows, "nt": 1, "offs": [[hstep * h] for h in range(2)]})
        elif pack_steps(real)[1] < pack_steps(real)[0]:
            for b, addr in pairs:
                for i in range(3):
                    rows = []
                    for r in range(ROWS):
                        if kind == "fwd":
                            t = 4 * i + r
                            rows.append((b + 8 * t, addr + t * OBJ) if t < 9 else (None, 0))
                        else:
                            tp = 4 * i + 3 - r
                            rows.append((b + 8 * (8 - tp), addr + tp * OBJ) if tp < 9 else (None, 0))
                    groups.append({"rows": rows, "nt": 1, "offs": [[hstep * h] for h in range(2)]})
        else:
            padded = pairs + [(None, 0)] * (-len(pairs) % 4)
            offs = [[hstep * h + 8 * (t if kind == "fwd" else 8 - t) for t in range(9)] for h in range(2)]
            for g in range(0, len(padded), 4):
                groups.append({"rows": padded[g:g + 4], "nt": 9, "offs": offs})
        out[kind] = groups
    out["F"], out["D"] = nob * f_obs * OBJ, (cin // 128) * d_obs * OBJ
    return out


def state_chunks(cin, cout):
    """State chunks of a cin x cout 3x3 weight: real ones, then filler for the
    pack's 5th-chunk reads, rounded to whole rounds."""
    real = cout // 128 * cin // 64 * 72
    return -(-(real + 1) // CORES) * CORES


def default_aie_kernels():
    import aie
    return str(Path(aie.__file__).resolve().parents[2] / "include" / "aie_kernels")


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def adam(S: In, P: In, O: Out, F: Out, D: Out, *, chunks: CompileTime[int] = 608, cin: CompileTime[int] = 256,
         cout: CompileTime[int] = 256, f_obs: CompileTime[int] = 41, d_obs: CompileTime[int] = 41,
         d_slot: CompileTime[int] = SLOT, f_s2: CompileTime[int] = 0, d_s2: CompileTime[int] = 0,
         aie_kernels: CompileTime[str] = ""):
    assert chunks % CORES == 0 and cin > 0 and cout > 0 and cin % 128 == 0 and cout % 128 == 0
    assert d_slot in (9, SLOT) and f_s2 in (0, 1, 3, 5, 7) and d_s2 >= 0
    f_need = s2_fwd_slots(cin // 64, f_s2)[1] if f_s2 else SLOT * cin // 64
    d_need = s2_dx_slots(cout // 64, d_s2 - 1)[1] if d_s2 else d_slot * cout // 64
    assert chunks >= state_chunks(cin, cout) and f_obs >= f_need and d_obs >= d_need
    rounds = chunks // CORES
    plan = pack_rows(cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    groups = {kind: [plan[kind][c::COLS] for c in range(COLS)] for kind in ("fwd", "dx")}  # per column
    col_steps = {kind: [sum(2 * g["nt"] for g in groups[kind][c]) for c in range(COLS)] for kind in groups}
    steps = {kind: max(col_steps[kind]) for kind in groups}  # per column, at most
    STAGE = COLS * max(steps.values(), default=0) * ROWS * OUT_OBJ  # staging elements after the scalars

    in_l2_ty = np.ndarray[(ROWS * IN_OBJ,), np.dtype[bfloat16]]
    in_l1_ty = np.ndarray[(IN_OBJ,), np.dtype[bfloat16]]
    out_l2_ty = np.ndarray[(ROWS * OUT_OBJ,), np.dtype[bfloat16]]
    out_l1_ty = np.ndarray[(OUT_OBJ,), np.dtype[bfloat16]]
    cp_ty = np.ndarray[(HALF,), np.dtype[np.uint8]]
    prm_ty = np.ndarray[(PRM,), np.dtype[np.float32]]
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]

    flags = [f"-I{aie_kernels}"]
    step = ExternalFunction("adam_chunk", source_file=str(KERNEL_SRC), arg_types=[in_l1_ty, out_l1_ty, prm_ty],
                            compile_flags=flags + ["-DADAM_ONLY"], use_chess=False)
    params = ExternalFunction("adam_params", source_file=str(KERNEL_SRC), arg_types=[in_l1_ty, prm_ty],
                              compile_flags=flags + ["-DPARAMS_ONLY"], use_chess=False)
    pack = ExternalFunction("pack_half", source_file=str(KERNEL_SRC), arg_types=[in_l1_ty, out_l1_ty, np.int32],
                            compile_flags=flags + ["-DPACK_ONLY"], use_chess=False)

    s_l3, s_l1, o_l3, o_l1, c_in, c_out = [], [], [], [], [], []
    for col in range(COLS):
        f = ObjectFifo(in_l2_ty, name=f"S_L3L2_{col}", depth=2)
        s_l3.append(f)
        s_l1.append(f.cons().split(tile=Tile(col, 1), offsets=[row * IN_OBJ for row in range(ROWS)],
                                   obj_types=[in_l1_ty] * ROWS, names=[f"S_L2L1_{col}_{row}" for row in range(ROWS)],
                                   depths=[2] * ROWS))
        f = ObjectFifo(out_l2_ty, name=f"O_L2L3_{col}", depth=2)
        o_l3.append(f)
        o_l1.append(f.prod().join([row * OUT_OBJ for row in range(ROWS)], tile=Tile(col, 1),
                                  obj_types=[out_l1_ty] * ROWS, names=[f"O_L1L2_{col}_{row}" for row in range(ROWS)],
                                  depths=[2] * ROWS))
        f = ObjectFifo(cp_ty, name=f"C_L3L2_{col}", depth=2)  # the copy: no core
        c_in.append(f.prod())
        c_out.append(f.cons().forward(tile=Tile(col, 1), obj_type=cp_ty, name=f"C_L2L3_{col}", depth=2).cons())

    rtps = [[Buffer(rtp_ty, name=f"rtp_{col}_{row}", initial_value=np.zeros(RTP_LEN, np.int32),
                    use_write_rtp=True) for row in range(ROWS)] for col in range(COLS)]
    prms = [[Buffer(prm_ty, name=f"prm_{col}_{row}") for row in range(ROWS)] for col in range(COLS)]
    barriers = [[WorkerRuntimeBarrier() for _ in range(ROWS)] for _ in range(COLS)]

    def core_fn(in_s, out_o, step_k, params_k, pack_k, rtp, prm, barrier):
        # wait_for_value leaves the lock set: release so the next dispatch
        # waits for its own parameters.
        barrier.wait_for_value(1)
        n, n_fwd, n_dx = rtp[0], rtp[1], rtp[2]
        barrier.release_with_value(1)
        a = in_s.acquire(1)
        params_k(a, prm)
        in_s.release(1)
        for _ in range_(n):
            a = in_s.acquire(1)
            o = out_o.acquire(1)
            step_k(a, o, prm)
            in_s.release(1)
            out_o.release(1)
        for _ in range_(n_fwd):
            a = in_s.acquire(1)
            o = out_o.acquire(1)
            pack_k(a, o, 0)
            in_s.release(1)
            out_o.release(1)
        for _ in range_(n_dx):
            a = in_s.acquire(1)
            o = out_o.acquire(1)
            pack_k(a, o, 1)
            in_s.release(1)
            out_o.release(1)

    # The inline float math spills: 0xA00 overflowed into the objects.
    workers = [Worker(core_fn, [s_l1[col][row].cons(), o_l1[col][row].prod(), step, params, pack, rtps[col][row],
                                prms[col][row], barriers[col][row]],
                      tile=Tile(col, 2 + row), stack_size=0x2000)
               for col in range(COLS) for row in range(ROWS)]

    s_elems = chunks * IN_OBJ
    p_elems = ROWS * IN_OBJ + STAGE
    S_ty = np.ndarray[(s_elems,), np.dtype[bfloat16]]
    P_ty = np.ndarray[(p_elems,), np.dtype[bfloat16]]
    F_ty = np.ndarray[(plan["F"],), np.dtype[np.uint8]]
    D_ty = np.ndarray[(plan["D"],), np.dtype[np.uint8]]

    def write_params(*bufs):
        for i, buf in enumerate(bufs):  # rtps order: [col][row]
            col = i // ROWS
            buf[0] = rounds
            buf[1] = col_steps["fwd"][col]
            buf[2] = col_steps["dx"][col]

    def affine(vals):
        if None in vals:
            return False, 0
        d = vals[1] - vals[0]
        return d > 0 and all(vals[i + 1] - vals[i] == d for i in range(len(vals) - 1)), d

    rt = Runtime()
    with rt.sequence(S_ty, P_ty, S_ty, F_ty, D_ty) as (s, p, o, f, d):
        rt.start(*workers)
        rt.inline_ops(write_params, [b for col in rtps for b in col])
        for col in barriers:
            for bar in col:
                rt.set_barrier(bar, 1)
        # Adam stage.
        tg = rt.task_group()
        for col in range(COLS):
            rt.fill(s_l3[col].prod(), p, tap=TensorAccessPattern((p_elems,), 0, [1, 1, 1, ROWS * IN_OBJ], [0, 0, 0, 1]),
                    task_group=tg, wait=False, tile=Tile(col, 0))
        prev = None
        for r0 in range(0, rounds, MAX_ITER):
            nr = min(MAX_ITER, rounds - r0)
            if prev is not None:
                tg = rt.task_group()
            for col in range(COLS):
                base = (r0 * CORES + col * ROWS) * IN_OBJ
                rt.fill(s_l3[col].prod(), s, tap=TensorAccessPattern(
                    (s_elems,), base, [1, nr, ROWS * IN_OBJ // CHUNK, CHUNK], [0, CORES * IN_OBJ, CHUNK, 1]),
                    task_group=tg, wait=False, tile=Tile(col, 0))
                rt.drain(o_l3[col].cons(), o, tap=TensorAccessPattern(
                    (s_elems,), base + 2 * CHUNK, [nr, ROWS, OUT_OBJ // CHUNK, CHUNK],
                    [CORES * IN_OBJ, IN_OBJ, CHUNK, 1]), task_group=tg, wait=True, tile=Tile(col, 0))
            if prev is not None:
                rt.finish_task_group(prev)
            prev = tg
        rt.finish_task_group(prev)

        # Pack stage, per kind and group: the staging drain (per column the
        # group's 2 nt steps x 4 rows of Adam output objects, in order)
        # first, then step (h, j) gives each row the 4 chunks of its half
        # object (+ 1 filler chunk, pack_rows offs); then the copy of each
        # real row's 2 nt halves to its objects.  dx steps run in object tap
        # order, so staging holds every row's halves in object order (no
        # negative strides).  A shim queue holds 4 tasks: per-row fills keep
        # one step in flight.
        P0 = 2 * CHUNK  # P inside a chunk
        per_col = max(steps.values(), default=0)

        def staging(col, kind, gi):
            before = sum(2 * g["nt"] for g in groups[kind][col][:gi])
            return ROWS * IN_OBJ + (col * per_col + before) * ROWS * OUT_OBJ

        for kind, buf, n_buf in (("fwd", f, plan["F"]), ("dx", d, plan["D"])):
            for gi in range(max((len(g) for g in groups[kind]), default=0)):
                cols = [col for col in range(COLS) if gi < len(groups[kind][col])]
                aff = {col: affine([b for b, _ in groups[kind][col][gi]["rows"]]) for col in cols}
                nt = groups[kind][cols[0]][gi]["nt"]  # one scheme per kind
                tg_out = rt.task_group()
                for col in cols:
                    rt.drain(o_l3[col].cons(), p, tap=TensorAccessPattern(
                        (p_elems,), staging(col, kind, gi), [1, 2 * nt, ROWS * OUT_OBJ // CHUNK, CHUNK],
                        [0, ROWS * OUT_OBJ, CHUNK, 1]), task_group=tg_out, wait=True, tile=Tile(col, 0))
                one = any(not aff[col][0] for col in cols)  # per-row fills: one step in flight
                prev = None
                for h in range(2):
                    for j in range(nt):
                        if prev is not None and one:
                            rt.finish_task_group(prev)
                            prev = None
                        tg = rt.task_group()
                        for col in cols:
                            grp = groups[kind][col][gi]
                            step_off = grp["offs"][h][j]
                            fa, fs = aff[col]
                            if fa:
                                rt.fill(s_l3[col].prod(), s, tap=TensorAccessPattern(
                                    (s_elems,), (grp["rows"][0][0] + step_off) * IN_OBJ + P0, [1, ROWS, 5, CHUNK],
                                    [0, fs * IN_OBJ, IN_OBJ, 1]), task_group=tg, wait=True, tile=Tile(col, 0))
                                continue
                            for b, _ in grp["rows"]:
                                off = 0 if b is None else (b + step_off) * IN_OBJ
                                rt.fill(s_l3[col].prod(), s, tap=TensorAccessPattern(
                                    (s_elems,), off + P0, [1, 1, 5, CHUNK], [0, 0, IN_OBJ, 1]),
                                    task_group=tg, wait=True, tile=Tile(col, 0))
                        if prev is not None:
                            rt.finish_task_group(prev)
                        prev = tg
                rt.finish_task_group(prev)
                rt.finish_task_group(tg_out)
                # The copy: staging [h][j][row][6144 B] (4608 used) -> half h
                # of the row's objects j ([h][j][2][2304 B]: the inner run
                # must stay below 1024 words).
                tg = rt.task_group()
                for col in cols:
                    for row, (b, addr) in enumerate(groups[kind][col][gi]["rows"]):
                        if b is None:
                            continue
                        rt.fill(c_in[col], p, tap=TensorAccessPattern(
                            (p_elems,), staging(col, kind, gi) + row * OUT_OBJ, [2, nt, 2, HALF // 4],
                            [nt * ROWS * OUT_OBJ, ROWS * OUT_OBJ, HALF // 4, 1]), task_group=tg, wait=False,
                            tile=Tile(col, 0))
                        rt.drain(c_out[col], buf, tap=TensorAccessPattern(
                            (n_buf,), addr, [2, nt, 2, HALF // 2], [HALF, OBJ, HALF // 2, 1]),
                            task_group=tg, wait=True, tile=Tile(col, 0))
                rt.finish_task_group(tg)
        tg = rt.task_group()
        for col in range(COLS):  # every column's copy FIFO (see the docstring)
            rt.fill(c_in[col], p, tap=TensorAccessPattern((p_elems,), 0, [1, 1, 2, HALF // 4], [0, 0, HALF // 4, 1]),
                    task_group=tg, wait=False, tile=Tile(col, 0))
            rt.drain(c_out[col], p, tap=TensorAccessPattern((p_elems,), 0, [1, 1, 2, HALF // 4], [0, 0, HALF // 4, 1]),
                     task_group=tg, wait=True, tile=Tile(col, 0))
        rt.finish_task_group(tg)

    return Program(iron.get_current_device(), rt).resolve_program()


def build(out_dir, chunks, cin, cout, f_obs, d_obs, aie_kernels=None, keep_prj=False, d_slot=SLOT, f_s2=0, d_s2=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = stream_key(chunks, cin, cout, f_obs, d_obs, d_slot, f_s2, d_s2)
    tmp_x = out / f".{key}.xclbin.tmp"
    tmp_i = out / f".{key}.bin.tmp"
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device
    set_current_device(from_name("npu2", n_cols=None))
    adam.specialize(chunks=chunks, cin=cin, cout=cout, f_obs=f_obs, d_obs=d_obs, d_slot=d_slot, f_s2=f_s2, d_s2=d_s2,
                    aie_kernels=aie_kernels or default_aie_kernels()).compile(
        xclbin_path=str(tmp_x), inst_path=str(tmp_i))
    shared = out / "adam.xclbin"
    if not shared.exists():
        tmp_x.replace(shared)
    else:
        tmp_x.unlink()
    if not keep_prj:
        shutil.rmtree(out / f".{key}.xclbin.prj", ignore_errors=True)
    tmp_i.replace(out / f"{key}.bin")
    return key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, required=True)
    for name in ("cin", "cout", "f-obs", "d-obs"):
        ap.add_argument(f"--{name}", type=int, required=True)
    ap.add_argument("--d-slot", type=int, default=SLOT)
    ap.add_argument("--f-s2", type=int, default=0)
    ap.add_argument("--d-s2", type=int, default=0)
    ap.add_argument("--aie-kernels", default=None)
    ap.add_argument("--keep-prj", action="store_true")
    a = ap.parse_args()
    print(build(a.out, a.chunks, a.cin, a.cout, a.f_obs, a.d_obs, a.aie_kernels, a.keep_prj, a.d_slot, a.f_s2, a.d_s2))


if __name__ == "__main__":
    main()
