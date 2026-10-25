"""conv3x3w: 3x3 stride-1 pad-1 convolution family on the full XDNA2 array.

One core program serves every shape up to the family limits; a shape only
changes the instruction stream.  Each dispatch writes, per core, a runtime
parameter block [groups, chunks per tap class, tap row offsets] and releases a
barrier, so switching layers costs no hardware-context switch.

Tap classes: the input chunks arrive grouped by class, and every chunk of
class c is read with TAPS[c] taps.  Class 0 is the dense 3x3.  Classes 1-4 run
a stride-2 conv as a stride-1 conv on the half grid: the input is split into
its four 2x2 phases (space to depth), and phase (a, b) only meets 1, 2, 2 or 4
of the half-grid taps, so no zero tap is computed (9 taps per input channel,
as the stride-2 conv itself).

Data flow (bf16 activations x bfp16ebs8 weights -> bf16, BF16 running sum):
  * Output rows are padded-grid pixels: row p of image b is the window whose
    top-left input pixel is p, so tap (dy, dx) is row offset dy*(W+2)+dx.
  * Each of the 32 cores owns M = 64 consecutive output rows and all N = 128
    output channels, as two 64-channel halves (NH) of its output object.  A
    narrow stream (--narrow 1, cout <= 64) instead fills the halves with 64
    channels of two consecutive groups, so neither the core nor the DMA moves
    an unused half: its output rows are 64 channels wide (one core program
    for both).  Per (group, 64-channel chunk) a column's shim streams its
    4 cores' input windows (64 + halo rows x 64 channels) through the memtile;
    each core keeps its window in L1 and reads the 9 taps by pointer offset.
  * Weights (K ordered (chunk, dy, dx, c)) are read once per group and
    broadcast to all cores.

Two hardware rules this design depends on (each one hung the array):
  * WorkerRuntimeBarrier.wait_for_value is an acquire-equal that leaves the
    lock set; the core must release_with_value afterwards or every later
    dispatch runs with the previous dispatch's runtime parameters.
  * A shim DMA channel queues at most 4 tasks; a 5th push is dropped.  Each
    group therefore issues one task per channel and at most 4 are in flight.

Host layouts (see xdna_train conv packing):
  X: [groups][chunks][GROUP_ROWS][64] bf16, GROUP_ROWS = 2048 + WIN_ROWS - 64 = 2182,
     padded NHWC rows with each group's halo duplicated
  B: [K/64 * N/8 ... ] bfp16ebs8 in AMD's ATB 1x2/8x8 shuffle, K = 576 * chunks
  C: [groups * 2048][128] bf16 padded-grid rows ([64] for a narrow stream,
     whose groups are even)

Build (mlir-aie IRON environment):
  python conv3x3w.py --out DIR --groups G --wp W+2 --chunks C
  (or --batch B --height H --width W instead of --groups/--wp)
writes DIR/conv3x3w.xclbin (shape independent) and DIR/<stream key>.bin.
A stream depends only on (groups, padded width, channel chunks), so shapes
with the same three values share it.  --in-cin R builds the variant that reads
its input directly from NHWC rows of R channels (stage 6).

--prologue 1 (stage 7, stream key suffix _p): each dense chunk's window becomes
act(x * scale + shift) on the core before its taps, and its padding rows are
zeroed again, so a conv reads a lazy BatchNorm/activation of another conv's
output straight from that output's rows (no host pack).  The core has only
two input DMA channels, so the parameters travel in B: one extra (k, N/8)
object before each dense chunk's taps (layout: conv3x3w_kernel.cc).  Stride-2
classes have no prologue.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.aiex import v8bfp16ebs8
from aie.helpers.taplib import TensorAccessPattern, TensorTiler2D

import aie.iron as iron
from aie.iron import (Buffer, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program,
                      Runtime, Worker, WorkerRuntimeBarrier)
from aie.iron.controlflow import range_
from aie.iron.device import Tile

KERNEL_SRC = Path(__file__).resolve().parent / "conv3x3w_kernel.cc"

# Family constants (the core program depends only on these).
COLS, ROWS = 8, 4
M_CORE = 64          # output rows per core
N = 128              # output channels per pass (the weight objects' width)
NH = 64              # channels per half of a core's output object
K_STEP = 64          # channels per window chunk / K step
# Widest supported image (window rows = 64 + 2*(W+2) + 2).  64 makes the
# window 198 x 64 bf16 (24.75 KB); with B (2 x 9 KB), C (16 KB), the stack and
# the matmul's bfp16 scratch (1.1 KB) the 64 KB core memory is full.  Wider
# images run as strips.
MAX_WIDTH = 64
WIN_ROWS = M_CORE + 2 * (MAX_WIDTH + 2) + 2
GROUP_OUT_ROWS = M_CORE * ROWS * COLS
GROUP_ROWS = GROUP_OUT_ROWS + WIN_ROWS - M_CORE
RTP_LEN = 40
# Tap classes: every input chunk of class c is read with TAPS[c] taps (their
# row offsets in the RTP).  Class 0 is the dense 3x3; classes 1-4 are the four
# input phases of a stride-2 conv run on the half grid (1, 2, 2, 4 taps).
TAPS = (9, 1, 2, 2, 4)
RTP_COUNTS = 1                      # rtp[1 + c]: chunks of class c
RTP_OFFS = [6 + sum(TAPS[:c]) for c in range(len(TAPS))]  # rtp[RTP_OFFS[c] + t]
RTP_PRO = RTP_OFFS[-1] + TAPS[-1]   # 1: a prologue object precedes each dense chunk's taps in B
RTP_MODE = RTP_PRO + 1              # first group pass: 2 both halves (128 channels), 0 the first
RTP_EXTRA = RTP_PRO + 2             # 1 (narrow): a second group pass fills the second half
RTP_EPI = RTP_PRO + 3               # 1: stage 9 epilogue after each group (see conv3x3w())
RTP_CORE = RTP_PRO + 4              # the core's first output row within a group
# dW mode (--dwu, see dw_sequence): 1 = run the dW loop; full A objects (3
# steps each); a tail object (0/1) with 1 or 2 (RTP_DWT2 = 1) real steps; a pad
# object (0/1, no compute) so the memtile ring ends where it started; the
# core's first dY channel | dY row stride in the B object << 16.
RTP_DW, RTP_DWN, RTP_DWT, RTP_DWT2, RTP_DWP, RTP_DWCO = range(RTP_CORE + 1, RTP_CORE + 7)


def stream_key(groups, wp, chunks, in_cin=0, classes="", prologue=0, narrow=0, epilogue=0,
               dwu=None):
    """dwu: (cochunks, ci_pass, co_chunk, x_rs, d_rs) of a dW-mode stream."""
    if dwu:
        d, ci, co, x_rs, d_rs = dwu
        return (f"g{groups}_w{wp}_c{chunks}_dw{d}_{ci}_{co}" + (f"_xr{x_rs}" if x_rs else "")
                + (f"_dr{d_rs}" if d_rs else ""))
    return (f"g{groups}_w{wp}_c{chunks}" + (f"_i{in_cin}" if in_cin else "")
            + (f"_t{classes.replace(',', '-')}" if classes else "") + ("_p" if prologue else "")
            + ("_n" if narrow else "") + (f"_e{epilogue}" if epilogue else ""))


def default_aie_kernels():
    import aie
    inc = Path(aie.__file__).resolve().parents[2] / "include" / "aie_kernels"
    return str(inc)


def geometry(batch, height, width):
    wp = width + 2
    m_total = batch * (height + 2) * wp
    groups = -(-m_total // GROUP_OUT_ROWS)
    return wp, m_total, groups


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def conv3x3w(
    X: In,
    Bw: In,
    C: Out,
    Xe: In,
    S: Out,
    *,
    groups: CompileTime[int] = 29,
    wp: CompileTime[int] = 38,
    chunks: CompileTime[int] = 4,
    aie_kernels: CompileTime[str] = "",
    b_l1_depth: CompileTime[int] = 2,
    slots: CompileTime[int] = 2,
    in_cin: CompileTime[int] = 0,
    classes: CompileTime[str] = "",
    prologue: CompileTime[int] = 0,
    narrow: CompileTime[int] = 0,
    epilogue: CompileTime[int] = 0,
    dwu: CompileTime[int] = 0,
    dw_cochunks: CompileTime[int] = 1,
    dw_ci_pass: CompileTime[int] = 0,
    dw_co_chunk: CompileTime[int] = 0,
    dw_x_rs: CompileTime[int] = 0,
    dw_d_rs: CompileTime[int] = 0,
    dw_regs: CompileTime[str] = "",
):
    # classes "n0,n1,n2,n3,n4": chunks per tap class (default all dense); tap
    # offsets of the stride-2 classes come from wp of the half grid.
    counts = [int(v) for v in classes.split(",")] if classes else [chunks, 0, 0, 0, 0]
    assert len(counts) == len(TAPS) and sum(counts) == chunks
    assert 3 <= wp <= MAX_WIDTH + 2 and groups >= 1 and chunks >= 1
    assert not narrow or groups % 2 == 0
    out_w = NH if narrow else N  # channels per host output row
    r, s, t = 8, 8, 8
    k = K_STEP
    K = k * sum(n * t for n, t in zip(counts, TAPS))
    # B holds one extra (k, N/8) object per dense chunk when the prologue is on.
    K_B = K + (k * counts[0] if prologue else 0)
    # Stage 9 epilogue (a dX whose gradient feeds a LeakyReLU/ReLU backward
    # over a BatchNorm of the forward conv output x): epilogue = row stride
    # of x's direct rows.  Per group, one more A window (both 64-channel
    # halves of x, 99 rows each) and one more B object (scale, shift, slope
    # per half) follow; the core turns dz into g = dz * (z > 0 ? 1 : slope),
    # z = bf16(x*scale+shift), and sums g and g*x per channel over the real
    # pixels.  At the end each core emits its sums as one more C object,
    # drained into S.  x cannot have its own input: a core has two input
    # DMA channels (A and B).
    n_ep = 1 if epilogue else 0
    assert not (epilogue and narrow)  # TODO: narrow epilogue (halves are two groups)
    K_B += k * n_ep

    A_l2_ty = np.ndarray[(ROWS * WIN_ROWS, k), np.dtype[bfloat16]]
    A_l1_ty = np.ndarray[(WIN_ROWS, k), np.dtype[bfloat16]]
    B_ty_l = np.ndarray[(k, N // 8), np.dtype[v8bfp16ebs8]]
    C_l2_ty = np.ndarray[(ROWS * M_CORE, N), np.dtype[bfloat16]]
    C_l1_ty = np.ndarray[(M_CORE, N), np.dtype[bfloat16]]
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]

    flags = [f"-DDIM_M={M_CORE}", f"-DDIM_K={k}", f"-DDIM_N={NH}", f"-I{aie_kernels}"]
    zero_kernel = ExternalFunction("zero_kernel_bf16", source_file=str(KERNEL_SRC),
                                   arg_types=[C_l1_ty], compile_flags=flags + ["-DZERO_ONLY"],
                                   use_chess=False)
    matmul_kernel = ExternalFunction("matmul_window", source_file=str(KERNEL_SRC),
                                     arg_types=[A_l1_ty, B_ty_l, C_l1_ty, np.int32, np.int32],
                                     compile_flags=flags + ["-DWINDOW_ONLY", f"-DWIN_R={WIN_ROWS}"],
                                     use_chess=False)
    state_ty = np.ndarray[(4,), np.dtype[np.int32]]
    pro_flags = flags + ["-DPROLOGUE_ONLY", f"-DWIN_R={WIN_ROWS}", f"-DGROUP_OUT={GROUP_OUT_ROWS}",
                         f"-DRTP_CORE={RTP_CORE}"]
    pro_begin = ExternalFunction("prologue_begin", source_file=str(KERNEL_SRC), arg_types=[state_ty],
                                 compile_flags=pro_flags + ["-DPROLOGUE_BEGIN"], use_chess=False)
    est_ty = np.ndarray[(4 + 256,), np.dtype[np.int32]]
    epi_flags = flags + ["-DEPILOGUE_ONLY", f"-DWIN_R={WIN_ROWS}", f"-DGROUP_OUT={GROUP_OUT_ROWS}",
                         f"-DRTP_CORE={RTP_CORE}"]
    epi_kernel = ExternalFunction("epilogue_half", source_file=str(KERNEL_SRC),
                                  arg_types=[A_l1_ty, B_ty_l, C_l1_ty, np.int32, np.int32, rtp_ty, est_ty],
                                  compile_flags=epi_flags, use_chess=False)
    epi_begin = ExternalFunction("epilogue_begin", source_file=str(KERNEL_SRC), arg_types=[est_ty],
                                 compile_flags=epi_flags + ["-DEPI_BEGIN"], use_chess=False)
    epi_emit = ExternalFunction("epilogue_emit", source_file=str(KERNEL_SRC), arg_types=[C_l1_ty, est_ty],
                                compile_flags=epi_flags + ["-DEPI_EMIT"], use_chess=False)
    dw_kernel = ExternalFunction("dw_union", source_file=str(KERNEL_SRC),
                                 arg_types=[A_l1_ty, B_ty_l, C_l1_ty, np.int32, np.int32],
                                 compile_flags=flags + ["-DDWU_ONLY", f"-DWIN_R={WIN_ROWS}"],
                                 use_chess=False)
    pro_kernel = ExternalFunction("prologue_window", source_file=str(KERNEL_SRC),
                                  arg_types=[A_l1_ty, B_ty_l, rtp_ty, state_ty],
                                  compile_flags=pro_flags, use_chess=False)

    # Core receive: rows arrive row-major (WIN_ROWS x 64); store 8-channel
    # blocked [8][WIN_ROWS][8] so every 8x8 A block is contiguous.
    a_l1_dims = [(WIN_ROWS, 8), (k // 8, WIN_ROWS * 8), (8, 1)]
    # A core's object is two 64x64 halves, each 8-blocked [z][j][r][t]; the
    # outer dimension runs on through both halves and all 4 cores, so the
    # stream is (core, half) slabs of 64 rows x 64 channels, row-major.
    c_l2l3_dims = [(M_CORE // r, r * NH), (r, t), (NH // t, r * t), (t, 1)]

    A_l3l2, A_l2l1, C_l2l3 = [], [], []
    C_l1l2 = [[None] * COLS for _ in range(ROWS)]
    for col in range(COLS):
        a = ObjectFifo(A_l2_ty, name=f"A_L3L2_{col}", depth=2)
        A_l3l2.append(a)
        A_l2l1.append(a.cons().split(
            tile=Tile(col, 1),
            offsets=[row * WIN_ROWS * k for row in range(ROWS)],
            obj_types=[A_l1_ty] * ROWS,
            names=[f"A_L2L1_{col}_{row}" for row in range(ROWS)],
            depths=[1] * ROWS,
            dims_from_stream=[a_l1_dims] * ROWS,
        ))
        c = ObjectFifo(C_l2_ty, name=f"C_L2L3_{col}", depth=2, dims_to_stream=c_l2l3_dims)
        C_l2l3.append(c)
        subs = c.prod().join([M_CORE * N * row for row in range(ROWS)], tile=Tile(col, 1),
                             obj_types=[C_l1_ty] * ROWS,
                             names=[f"C_L1L2_{col}_{row}" for row in range(ROWS)],
                             depths=[1] * ROWS)
        for row in range(ROWS):
            C_l1l2[row][col] = subs[row]
    B_l3l2 = ObjectFifo(B_ty_l, name="B_L3L2", depth=2)
    B_l2l1 = B_l3l2.cons().forward(tile=Tile(0, 1), obj_type=B_ty_l, name="B_L2L1",
                                   depth=b_l1_depth)

    rtps = [[Buffer(rtp_ty, name=f"rtp_{col}_{row}", initial_value=np.zeros(RTP_LEN, np.int32),
                    use_write_rtp=True) for col in range(COLS)] for row in range(ROWS)]
    barriers = [[WorkerRuntimeBarrier() for _ in range(COLS)] for _ in range(ROWS)]
    ests = [[Buffer(est_ty, name=f"est_{col}_{row}", initial_value=np.zeros(260, np.int32))
             for col in range(COLS)] for row in range(ROWS)]
    states = [[Buffer(state_ty, name=f"pst_{col}_{row}", initial_value=np.zeros(4, np.int32))
               for col in range(COLS)] for row in range(ROWS)]

    def core_fn(in_a, in_b, out_c, zero, matmul, pro, pro0, epi, epi0, epi_out, dwk, rtp, state, est,
                barrier):
        barrier.wait_for_value(1)
        n_groups = rtp[0]
        n_class = [rtp[RTP_COUNTS + c] for c in range(len(TAPS))]
        offs = [[rtp[RTP_OFFS[c] + t] for t in range(TAPS[c])] for c in range(len(TAPS))]
        n_pro = rtp[RTP_PRO]
        mode0 = rtp[RTP_MODE]
        n_extra = rtp[RTP_EXTRA]
        n_epi = rtp[RTP_EPI]
        n_dw, n_dwn, n_dwt, n_dwt2, n_dwp = (rtp[RTP_DW], rtp[RTP_DWN], rtp[RTP_DWT], rtp[RTP_DWT2],
                                             rtp[RTP_DWP])
        dw_co = rtp[RTP_DWCO]
        # wait_for_value is an acquire-equal and leaves the lock at 1; move it
        # to 2 so the next dispatch blocks until its own set_barrier(1).
        # Releasing here, after the parameters are in registers, rather than
        # at the end of the dispatch avoids racing the next set_barrier.
        barrier.release_with_value(1)
        pro0(state)
        epi0(est)

        def group_pass(elem, mode):
            # One group's windows and weights into elem (matmul_window: mode 2
            # both halves, 0/1 channels 0-63 into that half).
            for c in range(len(TAPS)):
                for _ in range_(n_class[c]):
                    win = in_a.acquire(1)
                    if c == 0:
                        for _ in range_(n_pro):
                            es = in_b.acquire(1)
                            pro(win, es, rtp, state)
                            in_b.release(1)
                    for tap in range(TAPS[c]):
                        eb = in_b.acquire(1)
                        matmul(win, eb, elem, offs[c][tap], mode)
                        in_b.release(1)
                    in_a.release(1)

        # IRON has no runtime branch: the narrow second group is a loop that
        # runs 0 or 1 times (its mode, half 1, is that count).  n_groups counts
        # dispatch iterations (pairs when narrow).  A 2-deep L1 fifo of halves
        # would not fit: the lowering allocates depth + 1 buffers.
        for _ in range_(n_groups):
            elem_out = out_c.acquire(1)
            zero(elem_out)
            group_pass(elem_out, mode0)
            for _ in range_(n_extra):
                group_pass(elem_out, n_extra)
            for _ in range_(n_epi):
                win = in_a.acquire(1)
                es = in_b.acquire(1)
                epi(win, es, elem_out, 0, 0, rtp, est)
                epi(win, es, elem_out, 1, WIN_ROWS // 2, rtp, est)
                in_b.release(1)
                in_a.release(1)
            out_c.release(1)
        for _ in range_(n_epi):
            elem_out = out_c.acquire(1)
            epi_out(elem_out, est)
            out_c.release(1)
        # dW mode: one C object is the fp32 accumulator of the whole dispatch.
        for _ in range_(n_dw):
            acc = out_c.acquire(1)
            zero(acc)
            for _ in range_(n_dwn):
                win = in_a.acquire(1)
                for st in range(3):
                    eb = in_b.acquire(1)
                    dwk(win, eb, acc, st, dw_co)
                    in_b.release(1)
                in_a.release(1)
            for _ in range_(n_dwt):
                win = in_a.acquire(1)
                eb = in_b.acquire(1)
                dwk(win, eb, acc, 0, dw_co)
                in_b.release(1)
                for _ in range_(n_dwt2):
                    eb = in_b.acquire(1)
                    dwk(win, eb, acc, 1, dw_co)
                    in_b.release(1)
                in_a.release(1)
            for _ in range_(n_dwp):
                in_a.acquire(1)
                in_a.release(1)
            out_c.release(1)

    workers = Worker.grid(ROWS, COLS, lambda row, col: Worker(
        core_fn,
        [A_l2l1[col][row].cons(), B_l2l1.cons(), C_l1l2[row][col].prod(),
         zero_kernel, matmul_kernel, pro_kernel, pro_begin, epi_kernel, epi_begin, epi_emit, dw_kernel,
         rtps[row][col], states[row][col], ests[row][col], barriers[row][col]],
        tile=Tile(col, 2 + row),
        # Measured frames (-fstack-usage, objdump of main): main 320 B, deepest
        # kernel chain (matmul_window + scratch, prologue, epilogue) <= 384 B.
        # 0xB00 keeps ~2 KB margin; its former 512 B went to the matmul scratch.
        stack_size=0xB00,
    ))

    # in_cin > 0 (stage 6, direct input): X is NHWC rows with in_cin channels
    # per row where buffer row q is padded-grid input row q, so windows overlap
    # in place instead of each group carrying its own halo copy.  The host
    # keeps every padding position zero.
    x_elems = (groups * GROUP_OUT_ROWS + WIN_ROWS) * in_cin if in_cin else \
        groups * chunks * GROUP_ROWS * k
    X_ty = np.ndarray[(x_elems,), np.dtype[bfloat16]]
    xe_elems = (groups * GROUP_OUT_ROWS + WIN_ROWS) * max(epilogue, 1)
    if dwu:  # X and Xe carry the dW's X and dY (packed, or rows of dw_x_rs / dw_d_rs channels)
        x_elems = ((groups * GROUP_OUT_ROWS + WIN_ROWS) * dw_x_rs if dw_x_rs
                   else groups * chunks * GROUP_ROWS * k)
        xe_elems = ((groups * GROUP_OUT_ROWS + WIN_ROWS) * dw_d_rs if dw_d_rs
                    else groups * dw_cochunks * GROUP_ROWS * k)
    Xe_ty = np.ndarray[(xe_elems,), np.dtype[bfloat16]]
    s_elems = GROUP_OUT_ROWS * N  # one output object per core
    S_ty = np.ndarray[(s_elems,), np.dtype[bfloat16]]
    B_ty = np.ndarray[(K_B * N // 8,), np.dtype[v8bfp16ebs8]]
    c_elems = groups * GROUP_OUT_ROWS * out_w
    C_ty = np.ndarray[(c_elems,), np.dtype[bfloat16]]
    B_tap = TensorTiler2D.group_tiler((1, K_B * N // 8), (1, K_B * N // 8), (1, 1))[0]

    def c_tap(it, col):
        # The column's object of iteration it, streamed as (core, half) slabs
        # of 64 rows x 64 channels; the leading entry iterates the cores.
        if narrow:  # half h = group 2it + h, rows 64 channels wide
            base = (2 * it * GROUP_OUT_ROWS + col * ROWS * M_CORE) * NH
            return TensorAccessPattern((c_elems,), base, [ROWS, 2, M_CORE, NH],
                                       [M_CORE * NH, GROUP_OUT_ROWS * NH, NH, 1])
        base = (it * GROUP_OUT_ROWS + col * ROWS * M_CORE) * N  # half h = channels 64h..
        return TensorAccessPattern((c_elems,), base, [ROWS, 2, M_CORE, NH],
                                   [M_CORE * N, NH, N, 1])

    def a_tap(grp, col):
        # One descriptor per (group, column) for all channel chunks: the
        # leading entry is the shim BD iteration counter.  Always pass 4
        # entries; with 3 the compiler moves the core dimension into the
        # iteration slot (wrong data).  One task per group keeps the shim
        # channel's task queue (depth 4) from overflowing.
        if in_cin:
            base = (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE) * in_cin
            return TensorAccessPattern((x_elems,), base, [chunks, ROWS, WIN_ROWS, k],
                                       [k, M_CORE * in_cin, in_cin, 1])
        base = grp * chunks * GROUP_ROWS * k + col * ROWS * M_CORE * k
        return TensorAccessPattern((x_elems,), base, [chunks, ROWS, WIN_ROWS, k],
                                   [GROUP_ROWS * k, M_CORE * k, k, 1])

    def e_tap(grp, col):
        # C row r is padded pixel r + wp + 1 (direct rows: buffer row = padded
        # grid row).  Per core: half 0's rows, then half 1's.
        base = (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE + wp + 1) * epilogue
        return TensorAccessPattern((xe_elems,), base, [ROWS, 2, WIN_ROWS // 2, k],
                                   [M_CORE * epilogue, k, epilogue, 1])

    def s_tap(col):
        return TensorAccessPattern((s_elems,), col * ROWS * M_CORE * N, [ROWS, 2, M_CORE, NH],
                                   [M_CORE * N, NH, N, 1])

    half = [(1, 1)], [(1, 0), (1, 1)], [(0, 1), (1, 1)], [(0, 0), (0, 1), (1, 0), (1, 1)]
    taps = [[(dy, dx) for dy in range(3) for dx in range(3)]] + list(half)
    params = ([groups // 2 if narrow else groups] + counts + [ty * wp + tx for tl in taps for ty, tx in tl]
              + [1 if prologue else 0, 0 if narrow else 2, 1 if narrow else 0, n_ep])
    assert len(params) == RTP_CORE and RTP_CORE < RTP_LEN

    def write_params(*bufs):
        # bufs in rtps order: row-major over (core row, column).
        for n, buf in enumerate(bufs):
            for i, v in enumerate(params):
                buf[i] = v
            buf[RTP_CORE] = (n % COLS) * ROWS * M_CORE + (n // COLS) * M_CORE
            for i in range(RTP_DW, RTP_DWCO + 1):
                buf[i] = 0

    # Groups in flight.  Each group queues one task per shim channel, and a
    # shim channel's task queue holds 4: more silently drops tasks (hang).
    # The epilogue's x window is a second task per group on the A channel.
    assert 1 <= slots <= 4 and (not narrow or slots <= 2) and (not epilogue or slots <= 2)
    slots_n = slots
    if dwu:
        return dw_sequence(locals())
    rt = Runtime()
    with rt.sequence(X_ty, B_ty, C_ty, Xe_ty, S_ty) as (x, b, c, xe, sm):
        rt.start(*[w for row in workers for w in row])
        rt.inline_ops(write_params, [buf for row in rtps for buf in row])
        for row in barriers:
            for bar in row:
                rt.set_barrier(bar, 1)
        tgs = [None] * slots_n
        open_slots = set()

        def finish(si):
            if si in open_slots:
                rt.finish_task_group(tgs[si])
                open_slots.discard(si)

        # One task group per iteration (a narrow one reads two groups: two
        # tasks per input channel, so with 2 slots its queues hold 4).
        per_it = 2 if narrow else 1
        iters = groups // per_it
        for it in range(iters):
            si = it % slots_n
            finish(si)
            tg = rt.task_group()
            tgs[si] = tg
            open_slots.add(si)
            for grp in range(it * per_it, (it + 1) * per_it):
                rt.fill(B_l3l2.prod(), b, tap=B_tap, task_group=tg, wait=False, tile=Tile(0, 0))
                for col in range(COLS):
                    rt.fill(A_l3l2[col].prod(), x, tap=a_tap(grp, col), task_group=tg,
                            wait=False, tile=Tile(col, 0))
                    if n_ep:
                        rt.fill(A_l3l2[col].prod(), xe, tap=e_tap(grp, col), task_group=tg,
                                wait=False, tile=Tile(col, 0))
            for col in range(COLS):
                rt.drain(C_l2l3[col].cons(), c, tap=c_tap(it, col), task_group=tg,
                         wait=True, tile=Tile(col, 0))
        for i in range(1, slots_n + 1):
            finish((iters + i - 1) % slots_n)
        if n_ep:
            tg = rt.task_group()
            for col in range(COLS):
                rt.drain(C_l2l3[col].cons(), sm, tap=s_tap(col), task_group=tg,
                         wait=True, tile=Tile(col, 0))
            rt.finish_task_group(tg)

    return Program(iron.get_current_device(), rt).resolve_program()


def dw_sequence(L):
    """dW mode: the weight gradient of a conv on the conv program, so dW runs in
    the same hardware context as the dX chain (no ~2.6 ms program switch).

    dW[co][ci][dy][dx] = sum_p X[p + dy*wp + dx][ci] * dY[p][co].  Column
    3*c + dy (c < 2) owns input chunk 2*dw_ci_pass + c and kernel row dy, core
    row q owns input channels 32(q % 2).. of that chunk and channels 32(q // 2)..
    of output chunk dw_co_chunk; each core keeps its (3 dx, 32 ci, 32 co) fp32
    tile in its C object and drains it once.  32 x 32 rather than 64 x 16 (the
    same 12 KB) makes each converted X block feed 4 MACs: 15.1 -> 12.0 ms on
    B64 32x32 256->128.
    X windows reach a column's 4 cores as one broadcast: for this dispatch only,
    register writes (dw_regs, read from the compiled CDO by dw_regs_of) point
    the memtile A ring at slot 0 and route its 4 core ports from MM2S 0.  Rules
    (hardware, spike 10): a DMA channel loads its next BD when the previous
    transfer ends, so the BDs pending at a dispatch boundary (ring entries 0
    and 4) are never rewritten, and a dispatch moves an even number of A objects
    so the ring ends where it started.  dY is one global B broadcast: every core
    takes every object, so columns 6-7 repeat columns 0-1.
    TODO: columns 6-7 do duplicate work, and 2 passes per 128 output channels
    (the accumulator fits 12 KB per core) make dW ~2x the separate dW program
    (12.0 vs 6.0 ms, B64 32x32 256->128): the no-compute floor is 8.9 ms, so
    the pass count, not the kernel, sets it.  Upgrade: 66-row core A objects in
    this mode (core BD rewrite, a full pad object on entry, a 66 + 132-row exit
    with two C drains as syncs) free the A tail for a 24 KB accumulator, which
    halves the passes.  Revisit when dW-mode pieces no longer fit the backward
    NPU gaps."""
    import json
    groups, wp, chunks, k = L["groups"], L["wp"], L["chunks"], L["k"]
    x_elems, xe_elems = L["x_elems"], L["xe_elems"]
    cochunks, co_chunk, ci_pass = L["dw_cochunks"], L["dw_co_chunk"], L["dw_ci_pass"]
    x_rs, d_rs = L["dw_x_rs"], L["dw_d_rs"]
    workers, rtps, barriers = L["workers"], L["rtps"], L["barriers"]
    A_l3l2, B_l3l2, C_l2l3, c_tap = L["A_l3l2"], L["B_l3l2"], L["C_l2l3"], L["c_tap"]
    steps = groups * (GROUP_OUT_ROWS // 64)
    n_full, rem = divmod(steps, 3)
    n_obj = n_full + (1 if rem else 0)
    pad = n_obj % 2
    regs = json.loads(Path(L["dw_regs"]).read_text())
    from aie.dialects.aiex import npu_write32

    def write_regs(key):
        for col, pairs in regs.items():
            for a, v in pairs[key]:
                npu_write32(address=a, value=v, column=int(col), row=1)

    def write_params(*bufs):
        for n, buf in enumerate(bufs):
            for i in range(RTP_LEN):
                buf[i] = 0
            buf[RTP_DW] = 1  # every core takes every broadcast dY object
            buf[RTP_DWN] = n_full
            buf[RTP_DWT] = 1 if rem else 0
            buf[RTP_DWT2] = 1 if rem == 2 else 0
            buf[RTP_DWP] = pad
            q = n // COLS  # core row: input-channel blocks 4(q % 2).., channels 32(q // 2)..
            buf[RTP_DWCO] = 32 * (q // 2) + (4 * (q % 2) << 8) + ((72 if d_rs else 64) << 16)

    def x_chunk(col):
        chunk = 2 * ci_pass + (col % 6) // 3
        return chunk if chunk < chunks else 0  # read but dropped by the host

    def x_tap(col, g0, ng):
        dy = (col % 6) % 3
        if x_rs:
            base = (g0 * GROUP_OUT_ROWS + dy * wp) * x_rs + x_chunk(col) * k
            return TensorAccessPattern((x_elems,), base, [ng, GROUP_OUT_ROWS // 64, 66, k],
                                       [GROUP_OUT_ROWS * x_rs, 64 * x_rs, x_rs, 1])
        base = ((g0 * chunks + x_chunk(col)) * GROUP_ROWS + dy * wp) * k
        return TensorAccessPattern((x_elems,), base, [ng, GROUP_OUT_ROWS // 64, 66, k],
                                   [chunks * GROUP_ROWS * k, 64 * k, k, 1])

    def pad_tap(col, n):
        # Windows that fill the last A objects: any readable rows (no dY meets them).
        return TensorAccessPattern((x_elems,), 0, [1, 1, n * 66, k], [0, 0, x_rs or k, 1])

    # A B object is 9216 B.  dY output pixel p is padded-grid row p + wp + 1.
    # Packed (pack_input layout): one contiguous 72-row slab, the core reads
    # rows 0..63 at stride 64.  Rows of d_rs channels: 64 rows x 72 channels
    # at stride d_rs (channels 64..71 unused).
    def d_tap(g0, ng):
        if d_rs:
            return TensorAccessPattern((xe_elems,), (g0 * GROUP_OUT_ROWS + wp + 1) * d_rs + co_chunk * k,
                                       [ng, GROUP_OUT_ROWS // 64, 64, 72],
                                       [GROUP_OUT_ROWS * d_rs, 64 * d_rs, d_rs, 1])
        return TensorAccessPattern((xe_elems,), ((g0 * cochunks + co_chunk) * GROUP_ROWS + wp + 1) * k,
                                   [ng, GROUP_OUT_ROWS // 64, 72, k],
                                   [cochunks * GROUP_ROWS * k, 64 * k, k, 1])

    X_ty, B_ty, C_ty, Xe_ty, S_ty = L["X_ty"], L["B_ty"], L["C_ty"], L["Xe_ty"], L["S_ty"]
    MAX_ITER = 64  # shim BD iteration counter
    rt = Runtime()
    with rt.sequence(X_ty, B_ty, C_ty, Xe_ty, S_ty) as (x, b, c, xe, sm):
        rt.start(*[w for row in workers for w in row])
        rt.inline_ops(write_params, [buf for row in rtps for buf in row])
        rt.inline_ops(write_regs, ["on"])
        for row in barriers:
            for bar in row:
                rt.set_barrier(bar, 1)
        # One fill task per channel per <= 64 groups; awaited so that at most 2
        # are queued per channel (a shim task queue holds 4).
        prev = None
        for g0 in range(0, groups, MAX_ITER):
            ng = min(MAX_ITER, groups - g0)
            tg = rt.task_group()
            rt.fill(B_l3l2.prod(), xe, tap=d_tap(g0, ng), task_group=tg, wait=True, tile=Tile(0, 0))
            for col in range(COLS):
                rt.fill(A_l3l2[col].prod(), x, tap=x_tap(col, g0, ng), task_group=tg, wait=True,
                        tile=Tile(col, 0))
            if prev is not None:
                rt.finish_task_group(prev)
            prev = tg
        extra = 3 * (n_obj + pad) - steps
        tg = rt.task_group()
        for col in range(COLS):
            if extra:
                rt.fill(A_l3l2[col].prod(), x, tap=pad_tap(col, extra), task_group=tg, wait=True,
                        tile=Tile(col, 0))
            rt.drain(C_l2l3[col].cons(), c, tap=c_tap(0, col), task_group=tg, wait=True,
                     tile=Tile(col, 0))
        rt.finish_task_group(prev)
        rt.finish_task_group(tg)
        rt.inline_ops(write_regs, ["off"])
    return Program(iron.get_current_device(), rt).resolve_program()


def dw_regs_of(prj, cols=COLS):
    """The dW-mode register writes per column ({"on": [[addr, value]...], "off":
    [...]}) from a compiled prj of this program (input_with_addresses.mlir and
    main_aie_cdo_init.bin).  Memtile A ring: S2MM BDs b0s0 b0s1 b0s2 b0s3 b1s0
    .. (one lock pair per slot) and one MM2S per slot.  "on" rewrites b0s1 as
    b1s0 with next = b0s0 and b1s1 as b0s0 with next = b1s0 (the ring then
    alternates slot 0 of both buffers whichever of b0s0 / b1s0 is pending), and
    points the memtile masters of slots 1-3 at the slave of slot 0's MM2S."""
    import re
    import struct
    prj = Path(prj)
    mlir = (prj / "input_with_addresses.mlir").read_text()
    d = (prj / "main_aie_cdo_init.bin").read_bytes()
    w = struct.unpack("<%dI" % (len(d) // 4), d)

    def bd_words(col, bd):
        a = (col << 25) | (1 << 20) | (0xA0000 + bd * 0x20)
        for i in range(len(w) - 9):
            if w[i] == a and (w[i + 8] >> 31):  # BD block write, valid bit
                return list(w[i + 1:i + 9])
        raise RuntimeError(f"memtile BD {bd} of column {col} not in the CDO")

    def reg(col, off):
        a = (col << 25) | (1 << 20) | off
        vals = [w[i + 1] for i in range(len(w) - 1) if w[i] == a]
        return vals[-1] if vals else None

    res = {}
    for col in range(cols):
        m = re.search(r"aie\.memtile_dma\(%mem_tile_" + str(col) + r"_1\) \{(.*?)\n    \}", mlir, re.S)
        s2mm, mm2s = None, {}
        for ch in re.split(r"aie\.dma_start\(", m.group(1))[1:]:
            kind, num = re.match(r"(S2MM|MM2S), (\d+)", ch).groups()
            bds = [(int(bf), int(o), int(i)) for bf, o, i in re.findall(
                r"aie\.dma_bd\(%A_L3L2_" + str(col) + r"_cons_buff_(\d) : [^,]+, (\d+), \d+\) \{bd_id = (\d+)", ch)]
            if bds and kind == "S2MM":
                s2mm = bds
            elif bds:
                mm2s[int(num)] = bds
        assert s2mm and len(s2mm) == 2 * ROWS, (col, s2mm)
        slot = {o: n for n, o in enumerate(sorted({o for _, o, _ in s2mm}))}
        by = {(bf, slot[o]): i for bf, o, i in s2mm}
        ch_of_slot = {slot[bds[0][1]]: ch for ch, bds in mm2s.items()}
        i0, i1, i4, i5 = by[(0, 0)], by[(0, 1)], by[(1, 0)], by[(1, 1)]
        assert (bd_words(col, i0)[1] >> 20) & 63 == i1 and (bd_words(col, i4)[1] >> 20) & 63 == i5
        on, off = [], []
        for dst, src, nxt in ((i1, i4, i0), (i5, i0, i4)):
            words = bd_words(col, src)
            words[1] = (words[1] & ~(63 << 20)) | (nxt << 20)
            orig = bd_words(col, dst)
            for j in range(8):
                if words[j] != orig[j]:
                    on.append([0xA0000 + dst * 0x20 + 4 * j, words[j]])
                    off.append([0xA0000 + dst * 0x20 + 4 * j, orig[j]])
        masters = {o: reg(col, o) for o in range(0xB002C, 0xB0044, 4)}  # NORTH0..5
        for r in range(1, ROWS):
            hits = [o for o, v in masters.items() if v == (0x80000000 | ch_of_slot[r])]
            assert len(hits) == 1, (col, r, masters)
            on.append([hits[0], 0x80000000 | ch_of_slot[0]])
            off.append([hits[0], 0x80000000 | ch_of_slot[r]])
        res[str(col)] = {"on": on, "off": off}
    return res


def ensure_dw_regs(out, aie_kernels):
    """The program's dW-mode registers (out/conv3x3w_dwregs.json), read once
    from a small compiled stream; parallel builds wait on a lock file."""
    import fcntl
    import json
    path = out / "conv3x3w_dwregs.json"
    with open(out / ".dwregs.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            key = build(out, 1, 18, 1, aie_kernels, keep_prj=True)
            regs = dw_regs_of(out / f".{key}.xclbin.prj")
            shutil.rmtree(out / f".{key}.xclbin.prj", ignore_errors=True)
            tmp = out / "conv3x3w_dwregs.json.tmp"
            tmp.write_text(json.dumps(regs))
            tmp.replace(path)
    return path


def build(out_dir, groups, wp, chunks, aie_kernels=None, b_l1_depth=2,
          slots=2, keep_prj=False, in_cin=0, classes="", prologue=0, narrow=0, epilogue=0,
          dwu=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = stream_key(groups, wp, chunks, in_cin, classes, prologue, narrow, epilogue, dwu)
    aie_kernels = aie_kernels or default_aie_kernels()
    dw_args = {}
    if dwu:
        regs = ensure_dw_regs(out, aie_kernels)
        d, ci, co, x_rs, d_rs = dwu
        dw_args = dict(dwu=1, dw_cochunks=d, dw_ci_pass=ci, dw_co_chunk=co, dw_x_rs=x_rs,
                       dw_d_rs=d_rs, dw_regs=str(regs))
        keep_prj = True  # checked below against the registers it was built with
    tmp_x = out / f".{key}.xclbin.tmp"
    tmp_i = out / f".{key}.bin.tmp"
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device
    set_current_device(from_name("npu2", n_cols=None))
    conv3x3w.specialize(groups=groups, wp=wp, chunks=chunks, aie_kernels=aie_kernels,
                        b_l1_depth=b_l1_depth, slots=slots, in_cin=in_cin,
                        classes=classes, prologue=prologue, narrow=narrow, epilogue=epilogue,
                        **dw_args).compile(xclbin_path=str(tmp_x), inst_path=str(tmp_i))
    if dwu:
        import json
        prj = out / f".{key}.xclbin.prj"
        same = dw_regs_of(prj) == json.loads(Path(dw_args["dw_regs"]).read_text())
        shutil.rmtree(prj, ignore_errors=True)
        if not same:  # the program changed under a stale registers file
            tmp_x.unlink(missing_ok=True)
            tmp_i.unlink(missing_ok=True)
            raise RuntimeError(f"{key}: dW-mode registers differ from {dw_args['dw_regs']}")
    shared = out / "conv3x3w.xclbin"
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
    ap.add_argument("--groups", type=int)
    ap.add_argument("--wp", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--chunks", type=int, required=True)
    ap.add_argument("--aie-kernels", default=None)
    ap.add_argument("--keep-prj", action="store_true")
    ap.add_argument("--b-l1-depth", type=int, default=2)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--in-cin", type=int, default=0)
    ap.add_argument("--classes", default="")
    ap.add_argument("--prologue", type=int, default=0)
    ap.add_argument("--narrow", type=int, default=0)
    ap.add_argument("--epilogue", type=int, default=0)
    ap.add_argument("--dw", default="", help="dW mode: COCHUNKS,CI_PASS,CO_CHUNK,X_RS,D_RS")
    a = ap.parse_args()
    if a.groups is None:
        a.wp, _, a.groups = geometry(a.batch, a.height, a.width)
    print(build(a.out, a.groups, a.wp, a.chunks, a.aie_kernels,
                a.b_l1_depth, a.slots, a.keep_prj, a.in_cin, a.classes, a.prologue, a.narrow, a.epilogue,
                tuple(int(v) for v in a.dw.split(",")) if a.dw else None))


if __name__ == "__main__":
    main()
