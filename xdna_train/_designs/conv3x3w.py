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

from aie.dialects.aiex import v8bfp16ebs8, dma_configure_task_for, shim_dma_bd
from aie.dialects._aiex_ops_gen import dma_start_task
from aie.dialects.aie import bds, next_bd, EndOp
from aie.iron.runtime.dmatask import DMATask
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
# Materialize mode (--mat, see conv3x3w()): groups to run (0 = off), 1 if a
# second chunk fills the C object's second half, the window row of the core's
# first output pixel (wp + 1).
RTP_MAT, RTP_MAT2, RTP_MATR = range(RTP_CORE + 1, RTP_CORE + 4)
RTP_BN, RTP_BN_PAIRS = RTP_MATR + 1, RTP_MATR + 2
assert RTP_BN_PAIRS < RTP_LEN


class ChainFill(DMATask):
    """One shim task whose BDs read `taps` in order (one per input chunk, from
    several sources): a group's input stays one task on the A channel, so any
    number of sources keeps the groups in flight."""

    def __init__(self, fifo, rt_data, taps, task_group):
        DMATask.__init__(self, fifo, rt_data, taps[0], task_group)
        self._taps = taps

    def resolve(self, loc=None, ip=None):
        self._task = dma_configure_task_for(self._object_fifo.op, repeat_count=self._taps[0].sizes[0] - 1, issue_token=self._wait)
        with bds(self._task) as bd:
            for i, tap in enumerate(self._taps):
                with bd[i]:
                    shim_dma_bd(self._rt_data.op, tap=tap)
                    if i + 1 < len(self._taps):
                        next_bd(bd[i + 1])
                    else:
                        EndOp()
        dma_start_task(self._task)


def stream_key(groups, wp, chunks, in_cin=0, classes="", prologue=0, narrow=0, epilogue=0,
               mat=0, srcs="", out_rs=0):
    return (f"g{groups}_w{wp}_c{chunks}" + (f"_i{in_cin}" if in_cin else "")
            + ("_s" + srcs.replace(":", "x").replace(",", "-") if srcs else "")
            + (f"_t{classes.replace(',', '-')}" if classes else "") + ("_p" if prologue else "")
            + ("_n" if narrow else "") + (f"_e{epilogue}" if epilogue else "") + ("_m" if mat else "")
            + (f"_o{out_rs}" if out_rs else ""))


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
    mat: CompileTime[int] = 0,
    srcs: CompileTime[str] = "",
    out_rs: CompileTime[int] = 0,
    bn_rs: CompileTime[int] = 0,
):
    # classes "n0,n1,n2,n3,n4": chunks per tap class (default all dense); tap
    # offsets of the stride-2 classes come from wp of the half grid.
    counts = [0] * len(TAPS) if bn_rs else ([int(v) for v in classes.split(",")] if classes else [chunks, 0, 0, 0, 0])
    assert len(counts) == len(TAPS) and (bn_rs or sum(counts) == chunks)
    assert not bn_rs or (in_cin and not (classes or prologue or narrow or mat or srcs))
    assert 3 <= wp <= MAX_WIDTH + 2 and groups >= 1 and chunks >= 1
    assert not narrow or groups % 2 == 0
    out_w = NH if narrow else N  # channels per host output row
    r, s, t = 8, 8, 8
    k = K_STEP
    # Materialize mode (stage P1): no taps, B carries only the chunks'
    # prologue objects, and each group's act(x * scale + shift) leaves through
    # C as rows: the separate dW program's X without a host pack.
    assert not mat or (prologue and chunks <= 2 and not classes and not narrow and not epilogue)
    # out_rs (materialize only): row stride of the output rows, so the chunk
    # pairs of a wider input land side by side in one buffer (the host points
    # C at the pair's channel offset).
    assert not out_rs or (mat and out_rs % N == 0)
    K = 0 if mat else k * sum(n * t for n, t in zip(counts, TAPS))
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
    if bn_rs:
        K_B = chunks * 5 * k + k * n_ep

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
    # Program memory (16 KB) is the limit for more bricks: .text 14.1 KB
    # with this one (2026-10-25); dW mode (dw_union, ~2.2 KB) was removed for it.
    mat_kernel = ExternalFunction("materialize_half", source_file=str(KERNEL_SRC),
                                  arg_types=[A_l1_ty, C_l1_ty, np.int32, np.int32],
                                  compile_flags=flags + ["-DMATERIALIZE_ONLY", f"-DWIN_R={WIN_ROWS}"],
                                  use_chess=False)
    pro_kernel = ExternalFunction("prologue_window", source_file=str(KERNEL_SRC),
                                  arg_types=[A_l1_ty, B_ty_l, rtp_ty, state_ty],
                                  compile_flags=pro_flags, use_chess=False)

    bn_kernel = ExternalFunction("bn_backward_window", source_file=str(KERNEL_SRC),
                                 arg_types=[A_l1_ty, B_ty_l, rtp_ty, state_ty],
                                 compile_flags=flags + ["-DBN_PROLOGUE_ONLY", f"-DWIN_R={WIN_ROWS}",
                                 f"-DGROUP_OUT={GROUP_OUT_ROWS}", f"-DRTP_CORE={RTP_CORE}", f"-DRTP_BN={RTP_BN}"],
                                 use_chess=False)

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

    def core_fn(in_a, in_b, out_c, zero, matmul, pro, pro0, epi, epi0, epi_out, matk, bnp, rtp, state,
                est, barrier):
        barrier.wait_for_value(1)
        n_groups = rtp[0]
        n_class = [rtp[RTP_COUNTS + c] for c in range(len(TAPS))]
        offs = [[rtp[RTP_OFFS[c] + t] for t in range(TAPS[c])] for c in range(len(TAPS))]
        n_pro = rtp[RTP_PRO]
        mode0 = rtp[RTP_MODE]
        n_extra = rtp[RTP_EXTRA]
        n_epi = rtp[RTP_EPI]
        n_bn = rtp[RTP_BN]
        n_bn_pairs = rtp[RTP_BN_PAIRS]
        n_mat, n_mat2, mat_r = rtp[RTP_MAT], rtp[RTP_MAT2], rtp[RTP_MATR]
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

            for _ in range_(n_bn):
                win = in_a.acquire(1)
                eb = in_b.acquire(1)
                bnp(win, eb, rtp, state)
                matmul(win, eb, elem, offs[0][0], mode + 12)
                in_b.release(1)
                for pair in range_(n_bn_pairs):
                    eb = in_b.acquire(1)
                    matmul(win, eb, elem, rtp[RTP_OFFS[0] + 2 * pair + 1], mode + 4)
                    matmul(win, eb, elem, rtp[RTP_OFFS[0] + 2 * pair + 2], mode + 12)
                    in_b.release(1)
                in_a.release(1)

        # IRON has no runtime branch: the narrow second group is a loop that
        # runs 0 or 1 times (its mode, half 1, is that count).  n_groups counts
        # dispatch iterations (pairs when narrow).  A 2-deep L1 fifo of halves
        # would not fit: the lowering allocates depth + 1 buffers.
        for _ in range_(n_groups):
            elem_out = out_c.acquire(1)
            zero(elem_out)
            # The adjacent MODE/EXTRA RTPs already hold modes 0,1 for a
            # narrow pair, or mode 2 for one wide group. Emit one group body.
            for half in range_(n_extra + 1):
                group_pass(elem_out, rtp[RTP_MODE + half])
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
        # Materialize mode: a group's chunks (1 or 2) through the prologue,
        # their central rows into the halves of one C object.
        for _ in range_(n_mat):
            elem = out_c.acquire(1)
            win = in_a.acquire(1)
            es = in_b.acquire(1)
            pro(win, es, rtp, state)
            in_b.release(1)
            matk(win, elem, 0, mat_r)
            in_a.release(1)
            for _ in range_(n_mat2):
                win = in_a.acquire(1)
                es = in_b.acquire(1)
                pro(win, es, rtp, state)
                in_b.release(1)
                matk(win, elem, 1, mat_r)
                in_a.release(1)
            out_c.release(1)

    workers = Worker.grid(ROWS, COLS, lambda row, col: Worker(
        core_fn,
        [A_l2l1[col][row].cons(), B_l2l1.cons(), C_l1l2[row][col].prod(),
         zero_kernel, matmul_kernel, pro_kernel, pro_begin, epi_kernel, epi_begin, epi_emit, mat_kernel, bn_kernel,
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
    # srcs "n0:rs0,n1:rs1,..": the input chunks come from several direct-rows
    # tensors (a channel cat), source j's n_j chunks from rows of rs_j
    # channels.  Source j's fills address region j of X (SRC_REGION elements
    # each); the host moves each region's address patches to its tensor.
    src_list = [tuple(int(v) for v in s.split(":")) for s in srcs.split(",")] if srcs else []
    assert not srcs or (not in_cin and sum(n for n, _ in src_list) == chunks)
    SRC_REGION = 1 << 27
    if bn_rs:
        x_elems = SRC_REGION * 2
    if srcs:
        x_elems = SRC_REGION * len(src_list)
    X_ty = np.ndarray[(x_elems,), np.dtype[bfloat16]]
    xe_elems = (groups * GROUP_OUT_ROWS + WIN_ROWS) * max(epilogue, 1)
    Xe_ty = np.ndarray[(xe_elems,), np.dtype[bfloat16]]
    s_elems = GROUP_OUT_ROWS * N  # one output object per core
    S_ty = np.ndarray[(s_elems,), np.dtype[bfloat16]]
    B_ty = np.ndarray[(K_B * N // 8,), np.dtype[v8bfp16ebs8]]
    c_rs = out_rs or N
    c_elems = groups * GROUP_OUT_ROWS * (out_rs or out_w)
    C_ty = np.ndarray[(c_elems,), np.dtype[bfloat16]]
    B_tap = TensorTiler2D.group_tiler((1, K_B * N // 8), (1, K_B * N // 8), (1, 1))[0]

    def c_tap(it, col):
        # The column's object of iteration it, streamed as (core, half) slabs
        # of 64 rows x 64 channels; the leading entry iterates the cores.
        if narrow:  # half h = group 2it + h, rows 64 channels wide
            base = (2 * it * GROUP_OUT_ROWS + col * ROWS * M_CORE) * NH
            return TensorAccessPattern((c_elems,), base, [ROWS, 2, M_CORE, NH],
                                       [M_CORE * NH, GROUP_OUT_ROWS * NH, NH, 1])
        base = (it * GROUP_OUT_ROWS + col * ROWS * M_CORE) * c_rs  # half h = channels 64h..
        return TensorAccessPattern((c_elems,), base, [ROWS, 2, M_CORE, NH],
                                   [M_CORE * c_rs, NH, c_rs, 1])

    def a_taps(grp, col):
        # One BD per input chunk, chained in one task (ChainFill).  A BD
        # per source with its 4th dimension over the chunks hangs.
        taps = []
        for j, (n, rs) in enumerate(src_list):
            for c in range(n):
                base = SRC_REGION * j + (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE) * rs + c * k
                taps.append(TensorAccessPattern((x_elems,), base, [1, ROWS, WIN_ROWS, k],
                                                [0, M_CORE * rs, rs, 1]))
        return taps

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
    params = ([0 if mat else groups // 2 if narrow else groups] + counts + [ty * wp + tx for tl in taps for ty, tx in tl]
              + [1 if prologue else 0, 0 if narrow else 2, 1 if narrow else 0, n_ep])
    assert len(params) == RTP_CORE and RTP_CORE < RTP_LEN

    def write_params(*bufs):
        # bufs in rtps order: row-major over (core row, column).
        for n, buf in enumerate(bufs):
            for i, v in enumerate(params):
                buf[i] = v
            buf[RTP_CORE] = (n % COLS) * ROWS * M_CORE + (n // COLS) * M_CORE
            buf[RTP_MAT] = groups if mat else 0
            buf[RTP_MAT2] = 1 if mat and chunks == 2 else 0
            buf[RTP_MATR] = wp + 1
            buf[RTP_BN] = chunks if bn_rs else 0
            buf[RTP_BN_PAIRS] = 4 if bn_rs else 0

    # Groups in flight.  Each group queues one task per shim channel, and a
    # shim channel's task queue holds 4: more silently drops tasks (hang).
    # The epilogue's x window is a second task per group on the A channel.
    assert 1 <= slots <= 4 and (not narrow or slots <= 2) and (not epilogue or slots <= 2)
    slots_n = slots
    # Multi-source: a group's chunks are one chained task (ChainFill), so the
    # groups stay in flight (B16 64x64 256->128, 3 sources: 3.6 ms, the same
    # as one source; a task per source overflowed the queue at 1 slot, 5.1).
    # But each chunk takes one of a shim tile's 16 BDs: a narrow iteration
    # chains 2 groups, so 4 chunks fit one slot only (cout 64, 3 sources:
    # 3.19 vs 2.97 ms single source).
    if srcs and narrow and 2 * 2 * chunks > 12:
        slots_n = 1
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
        if bn_rs:
            # One group in flight. Per column, one chain holds each core's g
            # and saved-x window and repeats over the K32 chunks (8 BDs), then
            # the epilogue x window follows on the same channel. B holds the
            # chunk objects, then the epilogue object.
            for grp in range(groups):
                tg = rt.task_group()
                rt.fill(B_l3l2.prod(), b, tap=B_tap, task_group=tg, wait=False, tile=Tile(0, 0))
                for col in range(COLS):
                    taps_bn = []
                    for row in range(ROWS):
                        q = grp * GROUP_OUT_ROWS + (col * ROWS + row) * M_CORE
                        for source, rs in ((0, in_cin), (1, bn_rs)):
                            taps_bn.append(TensorAccessPattern((x_elems,), source * SRC_REGION + q * rs,
                                [chunks, 1, WIN_ROWS, 32], [32, 0, rs, 1]))
                    rt.fill(A_l3l2[col].prod(), x, tap=taps_bn[0], task_group=tg,
                            wait=False, tile=Tile(col, 0))
                    f = rt._tasks[-1]
                    rt._tasks[-1] = ChainFill(f.fifo, f._rt_data, taps_bn, tg)
                    if n_ep:
                        rt.fill(A_l3l2[col].prod(), xe, tap=e_tap(grp, col), task_group=tg,
                                wait=False, tile=Tile(col, 0))
                for col in range(COLS):
                    rt.drain(C_l2l3[col].cons(), c, tap=c_tap(grp, col), task_group=tg,
                             wait=True, tile=Tile(col, 0))
                rt.finish_task_group(tg)

        for it in range(0 if bn_rs else iters):
            si = it % slots_n
            finish(si)
            tg = rt.task_group()
            tgs[si] = tg
            open_slots.add(si)
            for grp in range(it * per_it, (it + 1) * per_it):
                rt.fill(B_l3l2.prod(), b, tap=B_tap, task_group=tg, wait=False, tile=Tile(0, 0))
                for col in range(COLS):
                    if srcs:
                        # Runtime has no chained fill: fill registers the fifo's
                        # shim endpoint, then its task becomes the chain.
                        taps = a_taps(grp, col)
                        rt.fill(A_l3l2[col].prod(), x, tap=taps[0], task_group=tg,
                                wait=False, tile=Tile(col, 0))
                        f = rt._tasks[-1]
                        rt._tasks[-1] = ChainFill(f.fifo, f._rt_data, taps, tg)
                    else:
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


def build(out_dir, groups, wp, chunks, aie_kernels=None, b_l1_depth=2,
          slots=2, keep_prj=False, in_cin=0, classes="", prologue=0, narrow=0, epilogue=0,
          mat=0, srcs="", out_rs=0, bn_rs=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = stream_key(groups, wp, chunks, in_cin, classes, prologue, narrow, epilogue, mat, srcs, out_rs)
    if bn_rs:
        key += f"_bn{bn_rs}"
    aie_kernels = aie_kernels or default_aie_kernels()
    tmp_x = out / f".{key}.xclbin.tmp"
    tmp_i = out / f".{key}.bin.tmp"
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device
    set_current_device(from_name("npu2", n_cols=None))
    conv3x3w.specialize(groups=groups, wp=wp, chunks=chunks, aie_kernels=aie_kernels,
                        b_l1_depth=b_l1_depth, slots=slots, in_cin=in_cin,
                        classes=classes, prologue=prologue, narrow=narrow, epilogue=epilogue,
                        mat=mat, srcs=srcs, out_rs=out_rs, bn_rs=bn_rs).compile(xclbin_path=str(tmp_x), inst_path=str(tmp_i))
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
    ap.add_argument("--mat", type=int, default=0, help="materialize mode (needs --prologue 1)")
    ap.add_argument("--srcs", default="", help="multi-source input: CHUNKS:ROW_STRIDE,...")
    ap.add_argument("--out-rs", type=int, default=0, help="materialize output row stride")
    ap.add_argument("--bn-rs", type=int, default=0)
    a = ap.parse_args()
    if a.groups is None:
        a.wp, _, a.groups = geometry(a.batch, a.height, a.width)
    print(build(a.out, a.groups, a.wp, a.chunks, a.aie_kernels,
                a.b_l1_depth, a.slots, a.keep_prj, a.in_cin, a.classes, a.prologue, a.narrow, a.epilogue,
                a.mat, a.srcs, a.out_rs, a.bn_rs))


if __name__ == "__main__":
    main()
