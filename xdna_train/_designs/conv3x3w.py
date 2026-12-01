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
object before each dense chunk's taps (layout: conv3x3w_kernel.cc).
--prologue M (M > 1, _pM): a class bitmask instead, bit c = class c's chunks
get the prologue (the stride-2 dX phases: the identity prologue zeroes the
padding rows of a dY that holds border values).

Engines on the same routing, for multi-stage programs (several streams joined
into one submission, each stage reading the previous stage's buffers):
  --add N (_aN): sum of N direct-rows sources; with --prologue each source
     window goes through its own prologue first (BatchNorm backward apply,
     residual add with the activation of the skip input).
  --stats 1 (_b): BatchNorm statistics (sum z, z*z per channel) of the conv
     output, per-core partials into S.
  --coef N (_kN): BatchNorm coefficients of N chunks from those partials,
     written straight into the consumer's B buffer; --coef-bwd 1 (_kbN): the
     backward coefficients from a dX epilogue's sums.
  --epi-dot R (_dR): a second epilogue phase that sums the gradient against
     another tensor (residual block: mask from s, product with BN2's input).
  --phase H (_xH): space to depth for a stride-2 consumer (--groups = batch,
     --in-cin = input row stride): the full grid's 2x2 phases as standard
     half-grid rows of 4 * cin channels (phase 2a + b at channels
     (2a + b) * cin), with a prologue (the producer's BatchNorm / activation).
     With --out-rs R: rows of R channels, phase 2a + b at (2a + b) * R / 4
     (one run per 128-channel input block; the host offsets C by the block's
     channels, so the blocks of one phase sit side by side).
  --pool H (_vH): 2x2 stride-2 max pool for a half-grid consumer (--groups
     = batch, --wp = W + 2 of the full grid, --in-cin = input row stride,
     --chunks = cin / 64), with the producer's prologue before the max: rows
     of 2 cin channels on the standard half grid, the max at channels
     0..cin, the first max's index (0-3 in torch's scan order, as bf16) at
     cin..2 cin (the backward's select mask, see the epilogue's eq mode);
     padding positions 0.
  --merge H (_yH): depth to space of a stride-2 dX (--groups = batch, --wp =
     W + 2 of the full grid, --chunks = cin / 64): the 4 phase convs' outputs
     (source regions 0-3, half-grid conv output rows, phase (a, b) at row
     offset a (W/2 + 2) + b) into full-grid conv output rows.  DMA only (shim
     -> memtile -> shim, columns 1-4, no core code); padding rows unwritten.
  --split H (_uH): space to depth of a full-grid tensor for a nearest 2x
     upsample's backward (--groups = batch, --wp = W + 2 of the full grid,
     --in-cin = input row stride, --chunks = channels / 64): conv output rows
     (row r = padded pixel r + wp + 1) -> its 4 phases as half-grid rows of 4
     chunks * 64 channels, phase (a, b) at channel (2a + b) chunks * 64, row r
     = padded half-grid pixel r + W/2 + 3 (the identity conv summing the
     phases reads them as direct rows).  The merge's FIFOs and inverse
     patterns: DMA only; padding rows unwritten.  Also a stride-2 conv's
     input (the conv applies the producer's prologue, masking those pads),
     in every program, so no phase-run program switch; with --out-rs R: rows
     of R channels, phase (a, b) at (2a + b) R / 4 (as --phase).
  --kernel 4 (_f4): the tap table of a 4x4 stride-2 pad-1 conv on its
     input's phases (TAPS4: classes 1-4 four taps each, class 0 the centre
     tap for a bias chunk).  Stream only: the core reads tap counts and
     offsets from the RTP.
  --kernel 2 (_f2): one centre tap per class (a 2x2 stride-2 window on the
     phases: the max mode's 2x2 pool).
  --max 1 (_r, fragment "max"): a max pool as a window reduce over the
     stream's taps instead of the matmul: output half 0 the max, half 1 the
     window index (ky K + kx, from each tap's B object), a prologue first
     (its pad value: -inf).  Stride 2: classes 1-4 on the split's phase rows
     (3x3: the stride-2 conv's taps; --kernel 2 / 4: 2x2 / 4x4), stride 1:
     class 0.  One 64-channel chunk per class; --out-rs 2 c for c > 64.
  --fold H (_hH): a global pool's space to depth (--groups = batch, --wp
     = W + 2 of the full grid, --in-cin = input row stride, --chunks =
     channels / 64 of this block, --out-rs = output row stride): full-grid
     conv output rows (sample b's pixel (y, x) at row b (H + 2) wp + y wp +
     x) -> one row per sample on a grid of 1 x 1 images (padded pixel 9 b +
     4: direct rows, wp 3), the pixel's channels at (y W + x) out_rs / (H W)
     (the host offsets C by the block's channels).  Then a 1x1 conv over
     the samples is any Linear of the pooled features (avgpool + fc: W /
     (H W) per pixel group).  DMA only (the merge's FIFOs), stream order (y,
     x, b, c).
  --unfold H (_jH): the inverse broadcast (the pool + Linear backward): a
     sample's conv output row on the 1 x 1 grid (row 9 b, --in-cin) into
     every pixel of its full-grid conv output rows (--out-rs), one fill /
     drain pair per pixel, 4 at a time (one per merge column).
  --engines conv+sum+...: an explicit engine set in catalogue order. Core
     loops and kernels not selected are absent, not stubs. --program names
     attached fragments (prologue, stats, epilogue), or none; intrinsic engine
     bodies such as max and coef are included by their engine selection.
     Empty --engines keeps the existing shared-worker program contract.
     Selected programs and their streams have separate identities.
  --program: which compatibility program's xclbin a build writes (the
     fragments it keeps, program_keeps), or the explicit engine set's attached
     fragments. A full build also writes a .resources.json code-size report.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.aiex import v8bfp16ebs8
from aie.iron.runtime.endpoint import RuntimeEndpoint
from aie.helpers.taplib import TensorAccessPattern, TensorTiler2D

import aie.iron as iron
from aie.iron import (Buffer, CompileTime, In, Out, Program,
                      Runtime, Worker, WorkerRuntimeBarrier)
from aie.iron.device import Tile

from dma_tasks import ChainDrain, ChainFill
from engine_catalogue import select_window_program, window_stream_requirements
from window_worker import WORKER_KERNELS, create_window_worker
from program_build import build_stream
from window_dataflow import create_window_data_path
from window_kernels import declare_window_kernels
from window_program import FRAGMENTS, program_keeps, xclbin_name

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
# images (direct input only; the per-op path runs them as strips) read the
# same 198 rows as 3 segments of SEG_ROWS (the rows above, at and below the
# core's 64 output rows: tap (dy, dx) of output row i at dy * SEG_ROWS + i +
# dx, as in a 66-wide window), cut by the shim pattern; see `wide`.
MAX_WIDTH = 64
WIN_ROWS = M_CORE + 2 * (MAX_WIDTH + 2) + 2
SEG_ROWS = WIN_ROWS // 3
GROUP_OUT_ROWS = M_CORE * ROWS * COLS
GROUP_ROWS = GROUP_OUT_ROWS + WIN_ROWS - M_CORE
RTP_LEN = 64
# Tap classes: every input chunk of class c is read with TAPS[c] taps (their
# row offsets in the RTP).  Class 0 is the dense 3x3; classes 1-4 are the four
# input phases of a stride-2 conv run on the half grid (1, 2, 2, 4 taps).
from window_taps import TAPS, TAPS4, R4, tap_table
RTP_COUNTS = 1                      # rtp[1 + c]: chunks of class c
RTP_OFFS = [6 + sum(TAPS[:c]) for c in range(len(TAPS))]  # rtp[RTP_OFFS[c] + t]
RTP_PRO = RTP_OFFS[-1] + TAPS[-1]   # 1: a prologue object precedes each dense chunk's taps in B
RTP_MODE = RTP_PRO + 1              # first group pass: 2 both halves (128 channels), 0 the first
RTP_EXTRA = RTP_PRO + 2             # mode of the second group pass (narrow: 1, the second half)
RTP_EPI = RTP_PRO + 3               # 1: stage 9 epilogue after each group (see conv3x3w())
RTP_CORE = RTP_PRO + 4              # the core's first output row within a group
# Materialize mode (--mat, see conv3x3w()): groups to run (0 = off), 1 if a
# second chunk fills the C object's second half, the window row of the core's
# first output pixel (wp + 1).
RTP_MAT, RTP_MAT2, RTP_MATR = range(RTP_CORE + 1, RTP_CORE + 4)
# Per class c: its tap count, its prologue objects per chunk and the RTP index
# of its first tap offset, so the core walks all classes and taps in runtime
# loops.  Python-unrolled taps (36 matmul call sites, each with its own lock
# acquire/release) made the control code 8.1 of the program's 14.2 KB; the
# loops cut the program to 8.8 KB at the same speed, room for more engines.
RTP_NTAPS = RTP_MATR + 1
RTP_NPRO = RTP_NTAPS + len(TAPS)
RTP_TBASE = RTP_NPRO + len(TAPS)
RTP_NPASS = RTP_TBASE + len(TAPS)   # group passes (2 when narrow); pass p's mode is rtp[RTP_MODE + p]
# Materialize / sum mode: windows per output half (1, or n sources summed);
# prologue objects per window are rtp[RTP_PRO] (materialize 1, sum 0).
RTP_MSRC = RTP_NPASS + 1
# B objects the core drops at the end: a sum has no B data, but the sequence
# needs a B producer (the routing is the conv's), so it sends one object.
RTP_BDROP = RTP_MSRC + 1
# Output halves filled from one window: materialize 1 (a half per chunk), sum 2
# (rows r0.. and r0 + 64.. of one 64-channel plane, so a core uses 128 of its
# 198 window rows instead of 64: 1.55x read traffic instead of 3.1x).
RTP_MINNER = RTP_BDROP + 1
# 1: BatchNorm statistics of the output (stats mode, see conv3x3w()).
RTP_STAT = RTP_MINNER + 1
# Coefficient mode (see conv3x3w()): windows the core turns into prologue
# objects, B parameter objects it reads (1 each, every core).
RTP_COEF = RTP_STAT + 1
RTP_COEFB = RTP_COEF + 1
# Prologue group step in rows (2048 for a conv; 4096 for a sum, whose group is
# 4096 rows).
RTP_PSTEP = RTP_COEFB + 1
# 1: epilogue dot phase (see conv3x3w(), --epi-dot).
RTP_EPID = RTP_PSTEP + 1
# Phase mode (see conv3x3w(), --phase): chunks (0 = off), units per core and
# chunk, input windows per unit, units per row phase.
RTP_PCH, RTP_PIT, RTP_PNW, RTP_PU = range(RTP_EPID + 1, RTP_EPID + 5)
# Prologue windows per group (the prologue's group counter steps after them).
RTP_PWIN = RTP_PU + 1
# Wide grid: the window's segment stride in grid rows (wp), 0 = one window.
RTP_SEG = RTP_PWIN + 1
# Pool mode (see conv3x3w(), --pool): 1 = on; it runs the phase mode's loop
# (RTP_PCH chunks, RTP_PIT units, RTP_PNW windows).
RTP_QCH = RTP_SEG + 1
COMPACT_EXPORT_CHANNELS = 4
# Replay: positive tap iterations per block, negative transform/coef block
# count, zero for one unreplayed worker invocation. rtp[0] counts only taps.
RTP_BLOCK_GROUPS = RTP_QCH + 1
assert RTP_BLOCK_GROUPS < RTP_LEN and RTP_MATR < RTP_LEN
# Combine engine (--combine, see conv3x3w()): per-source operations, byte j for
# source j (combine_half in the kernel). The block's 63 words are taken, and a
# window transform runs no taps (rtp[0] = 0), so it reuses class 0's first tap
# offset word.
RTP_COMB = RTP_OFFS[0]
# Merge mode's object (shim -> memtile -> shim): the xclbin is shared by all
# streams, so a fixed size; a merge's phase transfer must be a multiple.
MERGE_OBJ = 256
MERGE_COLS = (1, 2, 3, 4)  # column 0's memtile channels are all in use (B)



def stream_key(groups, wp, chunks, in_cin=0, classes="", prologue=0, narrow=0, epilogue=0,
               mat=0, srcs="", out_rs=0, add=0, stats=0, coef=0, coef_bwd=0, coef_slot=10, epi_dot=0, phase=0,
               merge=0, pool=0, split=0, kernel=0, maxp=0, fold=0, unfold=0, exports=0, tanh=0, sigmoid=0,
               clamp=0, tanh_backward=0, sigmoid_backward=0, clamp_backward=0, saved=0, combine=0, abs=0, sgn=0,
               divide=0, channel_sum=0, log_sigmoid=0, channel_layout=0, pixel_stride=0,
               log_sigmoid_backward=0, saved_buffer=0, pool_compact=0, epi_phases=0, block_replay=0, bn_dx=0):
    return (f"g{groups}_w{wp}_c{chunks}" + (f"_i{in_cin}" if in_cin else "")
            + ("_s" + srcs.replace(":", "x").replace(",", "-") if srcs else "")
            + (f"_t{classes.replace(',', '-')}" if classes else "") + ("_p" if prologue == 1 else f"_p{prologue}" if prologue else "")
            + ("_n" if narrow else "") + (f"_e{epilogue}" if epilogue else "") + ("_m" if mat else "")
            + (f"_o{out_rs}" if out_rs else "") + (f"_a{add}" if add else "") + ("_b" if stats else "") + (f"_k{'v' if coef_bwd == 2 else 'b' if coef_bwd else ''}{coef}" if coef else "") + (f"s{coef_slot}" if coef and coef_slot != 10 else "")
            + (f"_d{epi_dot}" if epi_dot else "") + (f"_x{phase}" if phase else "") + (f"_y{merge}" if merge else "") + (f"_v{pool}" if pool else "")
            + (f"_V{pool_compact}" if pool_compact else "") + ("_E" if epi_phases else "")
            + (f"_u{split}" if split else "") + (f"_f{kernel}" if kernel else "") + ("_r" if maxp else "")
            + (f"_h{fold}" if fold else "") + (f"_j{unfold}" if unfold else "") + (f"_J{pixel_stride}" if pixel_stride else "")
            + (f"_z{exports}" + "t" * bool(tanh) + "s" * bool(sigmoid) + "c" * bool(clamp) + "T" * bool(tanh_backward)
               + "S" * bool(sigmoid_backward) + "C" * bool(clamp_backward) + "a" * bool(abs) + "g" * bool(sgn) + "R" * bool(channel_sum)
               + "L" * bool(log_sigmoid) + "P" * bool(channel_layout) + "G" * bool(log_sigmoid_backward)
               if exports else "")
            + (f"_q{saved}" if saved else "") + (f"_Q{saved_buffer}" if saved_buffer else "")
            + (f"_l{combine}" if combine else "") + ("_D" if divide else "") + ("_bn_dx" if bn_dx else "")
            + (f"_R{block_replay}" if block_replay else ""))


def phase_plan(batch, height, wp):
    """Phase mode's units: (U units per row phase, a multiple of 32; input
    base row of each unit of row phase a; windows per unit).  A unit is 64
    consecutive positions of the standard half grid; its base is the full
    grid row of its first half row (phase_unit in the kernel computes the
    same), and its real positions lie in [base, base + windows * WIN_ROWS)."""
    width = wp-2
    hh, wph = (height+1)//2, (width+1)//2+2
    ip = (height + 2) * wp
    per = (hh + 2) * wph
    units = -(-batch * per // 64)
    U = -(-units // 32) * 32
    bases, span = {}, 0
    for a in range(2):
        for j in range(U):
            q0 = j * 64
            b0, rem = divmod(q0, per)
            yh0 = rem // wph
            # A padded unit (past the last image) writes only pads: row 0.
            base = b0 * ip + max(0, 2 * yh0 - 1 + a) * wp if b0 < batch else 0
            bases[a, j] = base
            for m in range(64):
                b, rem = divmod(q0 + m, per)
                yh, xh = divmod(rem, wph)
                if b < batch and 0 < yh < hh + 1 and 0 < xh < wph - 1:
                    y, x = 2*(yh-1)+a, 2*(xh-1)
                    if y<height and x<width:
                        span=max(span,b*ip+(y+1)*wp+min(x+1,width-1)+2-base)
    return U, bases, -(-span // WIN_ROWS)


def pool_stride(wp):
    """Pool mode: grid rows between a unit's windows, whole row pairs (the
    pooled rows 2 yh - 1, 2 yh of each half row), so a real position's 4
    pixels p, p + 1, p + wp, p + wp + 1 lie in the window that holds p
    (pool_unit computes the same)."""
    assert 2 * wp <= WIN_ROWS, "pool: TODO wide grids (W > 96): segment windows"
    return 2 * wp * (WIN_ROWS // (2 * wp))


def pool_plan(batch, height, wp):
    """Pool mode's units: (units, a multiple of 32; per unit the read start of
    each window; windows per unit).  A unit is 64 consecutive positions of
    the standard half grid; window w of unit j starts at its base (the row of
    its first real position's top-left pixel) + w * pool_stride.  A window a
    unit does not need re-reads its base (pool_unit copies nothing from it),
    so no read passes the last real pixel + WIN_ROWS (the host's buffers)."""
    hh, wph = height // 2, (wp - 2) // 2 + 2
    ip, per, S = (height + 2) * wp, (hh + 2) * wph, pool_stride(wp)
    units = -(-(-(-batch * per // 64)) // 32) * 32
    first, last = {}, {}
    for j in range(units):
        for m in range(64):
            b, rem = divmod(j * 64 + m, per)
            yh, xh = divmod(rem, wph)
            if b < batch and 0 < yh < hh + 1 and 0 < xh < wph - 1:
                p = b * ip + (2 * yh - 1) * wp + 2 * xh - 1
                first.setdefault(j, b * ip + (2 * yh - 1) * wp)
                last[j] = p
    nwin = max(-(-(last[j] - first[j] + 1) // S) for j in first)
    starts = {}
    for j in range(units):
        base = first.get(j, 0)
        for w in range(nwin):
            lo = base + w * S
            starts[j, w] = lo if j in first and lo <= last[j] else base
    return units, starts, nwin


def default_aie_kernels():
    import aie
    inc = Path(aie.__file__).resolve().parents[2] / "include" / "aie_kernels"
    return str(inc)


def geometry(batch, height, width):
    wp = width + 2
    m_total = batch * (height + 2) * wp
    groups = -(-m_total // GROUP_OUT_ROWS)
    return wp, m_total, groups




@dataclass(frozen=True)
class StreamSchedule:
    X_ty: object
    B_ty: object
    C_ty: object
    Xe_ty: object
    S_ty: object
    kept: object
    selection: object
    # Per core (row-major over (core row, column)): (RTP index, value) in order.
    params: list
    # ScheduleOp in call order.
    ops: list
    interleave_c: bool = False
    sum_second_ingress: bool = False
    epi_resident_objects: int = 0
    pool_raster: object = None
    pool_slabs: dict = None
    wide_pair: bool = False


@dataclass
class ScheduleOp:
    """One schedule step: a task group opened or finished, or a shim fill or
    drain of a FIFO end (("A" | "C" | "M_IN" | "M_OUT", column) or ("B", 0)).
    `chain` replaces the task by one chained task, as ChainFill / ChainDrain."""
    kind: str
    group: int = None
    fifo: tuple = None
    _rt_data: str = None
    tap: object = None
    wait: bool = False
    tile: object = None
    chain: object = None
    taps: list = None
    parts: list = None


class _Tasks(list):
    # `rt._tasks[-1] = chain_fill(...)` attaches the chain to the last task.
    def __setitem__(self, i, chain):
        list.__getitem__(self, i).chain = chain


class ScheduleRecorder:
    """Records the calls the stream emitters make on IRON's Runtime."""

    def __init__(self):
        self.ops = _Tasks()
        self._groups = 0

    @property
    def _tasks(self):
        return self.ops

    def task_group(self):
        self._groups += 1
        self.ops.append(ScheduleOp("group", self._groups))
        return self._groups

    def finish_task_group(self, group):
        self.ops.append(ScheduleOp("finish", group))

    def fill(self, fifo, data, tap=None, task_group=None, wait=False, tile=None):
        self.ops.append(ScheduleOp("fill", task_group, fifo, data, tap, wait, tile))

    def drain(self, fifo, data, tap=None, task_group=None, wait=False, tile=None):
        self.ops.append(ScheduleOp("drain", task_group, fifo, data, tap, wait, tile))


def chain_fill(fifo, data, taps, task_group, wait=False):
    return ScheduleOp("chain", task_group, fifo, data, wait=wait, taps=list(taps))


def chain_drain(fifo, parts, task_group):
    return ScheduleOp("chain", task_group, fifo, parts=list(parts))


class CoreWrites:
    def __init__(self):
        self.writes = []

    def __setitem__(self, index, value):
        self.writes.append((index, value))


def replay_schedule(rt, schedule, handles, tensors):
    """Emit a schedule's shim tasks on IRON's Runtime (the compatibility FIFOs)."""
    groups = {}
    for op in schedule.ops:
        if op.kind == "group":
            groups[op.group] = rt.task_group()
        elif op.kind == "finish":
            rt.finish_task_group(groups[op.group])
        else:
            emit = rt.fill if op.kind == "fill" else rt.drain
            emit(handles[op.fifo](), tensors[op._rt_data], tap=op.tap, task_group=groups[op.group],
                 wait=op.wait, tile=op.tile)
            if op.chain is not None:
                f = rt._tasks[-1]
                chain = op.chain
                if chain.parts is not None:
                    rt._tasks[-1] = ChainDrain(f.fifo, [(tensors[t], tap) for t, tap in chain.parts], groups[chain.group])
                else:
                    rt._tasks[-1] = ChainFill(f.fifo, f._rt_data, chain.taps, groups[chain.group], wait=chain.wait)


def stream_schedule(*,
    groups: int = 29,
    wp: int = 38,
    chunks: int = 4,
    slots: int = 2,
    in_cin: int = 0,
    classes: str = "",
    prologue: int = 0,
    narrow: int = 0,
    epilogue: int = 0,
    mat: int = 0,
    add: int = 0,
    stats: int = 0,
    coef: int = 0,
    coef_bwd: int = 0,
    coef_slot: int = 10,
    program: str = "base",
    epi_dot: int = 0,
    phase: int = 0,
    merge: int = 0,
    pool: int = 0,
    split: int = 0,
    kernel: int = 0,
    maxp: int = 0,
    fold: int = 0,
    unfold: int = 0,
    pixel_stride: int = 0,
    engines: str = "",
    srcs: str = "",
    out_rs: int = 0,
    exports: int = 0,
    tanh: int = 0,
    sigmoid: int = 0,
    clamp: int = 0,
    tanh_backward: int = 0,
    sigmoid_backward: int = 0,
    clamp_backward: int = 0,
    saved: int = 0,
    combine: int = 0,
    abs: int = 0,  # noqa: A002 - the selector's name (no builtin abs below)
    sgn: int = 0,
    channel_sum: int = 0,
    log_sigmoid: int = 0,
    channel_layout: int = 0,
    log_sigmoid_backward: int = 0,
    saved_buffer: int = 0,
    divide: int = 0,
    shared_transport: int = 0,
    pool_compact: int = 0,
    epi_phases: int = 0,
    block_replay: int = 0,
    bn_dx: int = 0,
    epi_carry: int = 0,  # internal phase: bit 0 restores, bit 1 saves raw C
):
    """The stream's stage parameters and shim transfers, without IRON objects.

    Every data path (the compatibility FIFOs, the shared broadcast/split
    profile) replays the same schedule: per core its runtime-parameter
    writes in order, then the shim fills and drains with their task groups.
    """
    # classes "n0,n1,n2,n3,n4": chunks per tap class (default all dense); tap
    # offsets of the stride-2 classes come from wp of the half grid.
    counts = [int(v) for v in classes.split(",")] if classes else [chunks, 0, 0, 0, 0]
    assert len(counts) == len(TAPS) and sum(counts) == chunks
    assert kernel in (0, 2, 4)
    ntaps, tbase, tap_lists = tap_table(kernel)
    assert sum(ntaps) <= RTP_PRO - RTP_OFFS[0]
    assert 3 <= wp and groups >= 1 and chunks >= 1
    # Wide tap windows use 3 segments, one shim BD per core and chunk.
    # A detached, direct-input export has no taps or prologue. Read one
    # contiguous window from its first output pixel; C and the export mask
    # keep their own existing padded-grid origins.
    wide_mat = wp > MAX_WIDTH + 2 and mat and not add and in_cin and exports and not prologue and not phase
    mat_shift = wp + 1 if wide_mat else 0
    # The phase gather has its own bounds and does not use segmented MAC
    # windows. Its full grid may be wider than the half-grid convolution.
    if phase and wp > 162:
        raise ValueError('phase input exceeds the bounded half-grid width')
    wide = wp > MAX_WIDTH + 2 and not (wide_mat or phase or add or merge or pool or split or fold or unfold)
    assert not wide or ((in_cin or srcs) and not mat), "wide grid: direct-input convs only"
    # A sum reads 128 rows of each window from the core's first output pixel,
    # window row wp + 1: past the 198 rows when wide, so its windows start at
    # that pixel instead (RTP_MATR 0, the prologue's rows from RTP_CORE + wp + 1).
    add_shift = wp + 1 if add and wp > MAX_WIDTH + 2 else 0
    # Rows a window spans past its first row (the buffers' tail after the groups;
    # the host's conv_win_span).
    win_span = max(2 * wp + SEG_ROWS, wp + 1 + WIN_ROWS) if wp > MAX_WIDTH + 2 else WIN_ROWS
    assert not narrow or groups % 2 == 0
    out_w = NH if narrow else N  # channels per host output row
    k = K_STEP
    # Materialize mode (stage P1): no taps, B carries only the chunks'
    # prologue objects, and each group's act(x * scale + shift) leaves through
    # C as rows: the separate dW program's X without a host pack.
    # Sum mode (add = n >= 2): materialize without prologue, n sources (srcs,
    # each with all `chunks` 64-channel planes) summed: an elementwise engine
    # (gradient add) on the same routing as the conv.  An iteration is one
    # (group of 4096 rows, plane): each core sums 128 rows of 64 channels.
    # groups counts 4096-row groups here.
    # prologue: each source window goes through the prologue first (its own
    # object per source and plane), e.g. the BatchNorm backward
    # dz = (A g + Cg) + (Bx x + Cx) with per-channel A, Bx, Cg, Cx.
    if add:
        assert add >= 2 and srcs
        mat = 1
    # Phase mode (stage 4 step 5, stride 2): groups = batch, phase = H (even),
    # wp = W + 2 (W even), in_cin = the input rows' stride, chunks = cin / 64.
    # Per chunk one B object (its prologue), then per iteration 32 units (one
    # per core, all of one row phase), each read as `pnw` windows (a chained
    # fill of one BD per core: the bases differ) and drained as one 4-D BD
    # per column into rows of 4 cin channels.  One slot: 4 BDs per window
    # round and column.
    if phase:
        assert in_cin and in_cin % k == 0 and chunks * k <= in_cin
        assert not (stats or coef or epilogue or mat or add or narrow or classes or srcs or prologue)
        p_batch = groups
        p_units, p_bases, p_nwin = phase_plan(p_batch, phase, wp)
        if wp > 2 * MAX_WIDTH + 2 and p_nwin > 3:
            raise ValueError('wide stride-two phase row bands exceed three resident windows')
    # Pool mode (2x2 stride-2 max pool): as phase mode (groups = batch, wp =
    # W + 2, in_cin = the input rows' stride, a chunk's prologue object, an
    # iteration of 32 units), but a unit is 64 positions of both row phases,
    # read as `q_nwin` windows (pool_plan), and drains as rows of 2 cin
    # channels (max, then index).
    raster = None
    if pool:
        assert pool % 2 == 0 and wp % 2 == 0 and in_cin and in_cin % k == 0 and chunks * k <= in_cin
        assert not (stats or coef or epilogue or mat or add or narrow or classes or srcs or prologue or phase)
        if pool_compact:
            from window_pool_raster import PoolRaster
            raster = PoolRaster(groups, pool, wp, WIN_ROWS, in_cin)
            if not shared_transport or chunks not in (1, 2) or in_cin != k*chunks or not raster.admits():
                raise ValueError('compact pool requires one direct K64/K128 block and legal slab/BD limits')
        else:
            q_units, q_starts, q_nwin = pool_plan(groups, pool, wp)
        # A window per task on each column's A channel, one iteration in flight.
        assert raster or q_nwin <= 4, "pool: more windows per unit than a shim queue holds"
    if merge:
        assert chunks and merge>=2 and wp>=4
        assert not (stats or coef or epilogue or mat or add or narrow or classes or srcs or prologue or phase or pool)
        m_c, m_hh, m_wh = chunks*k, (merge+1)//2, (wp-1)//2
        m_wph, m_ip = m_wh+2, (merge+2)*wp
        m_per = (m_hh+2)*m_wph
    if split:
        assert split % 2 == 0 and wp % 2 == 0 and chunks and in_cin >= chunks * k
        assert not (stats or coef or epilogue or mat or add or narrow or classes or srcs or prologue or phase or pool
                    or merge)
        u_c, u_hh, u_wh = chunks * k, split // 2, (wp - 2) // 2
        u_wph, u_ip = u_wh + 2, (split + 2) * wp
        u_per = (u_hh + 2) * u_wph
        assert groups * u_hh * u_wh * u_c % MERGE_OBJ == 0, "split: phase size not a multiple of MERGE_OBJ"
    assert pixel_stride >= 0 and (not pixel_stride or unfold), "inverse pixel fold requires an unfold stage"
    fu = fold or unfold
    if fu:
        assert not (fold and unfold) and wp >= 3 and chunks and in_cin >= chunks * k and out_rs >= chunks * k
        assert not (stats or coef or epilogue or mat or add or narrow or classes or srcs or prologue or phase or pool
                    or merge or split or maxp)
        f_h, f_w = fu, wp - 2
        f_ip, f_c = (fu + 2) * wp, chunks * k  # full-grid rows per sample, channels moved
        assert f_h <= 64, "fold: H is the outer (iteration) dimension"
        assert groups * f_c % MERGE_OBJ == 0, "fold: a pixel's transfer not a multiple of MERGE_OBJ"
        assert not fold or (out_rs % (f_h * f_w) == 0 and out_rs // (f_h * f_w) >= f_c)
        assert not pixel_stride or (pixel_stride % k == 0 and pixel_stride >= f_c
                                    and in_cin >= f_h * f_w * pixel_stride), "inverse pixel fold has inconsistent pixel groups"
    # A plain copy is a DMA-only stage. Materialize without a prologue is the
    # producer of a standalone unary export (rows -> tanh/sigmoid/clamp -> rows).
    assert not mat or ((prologue or add or exports) and chunks <= 2 and not classes and not narrow and not epilogue)
    # out_rs (materialize, phase): row stride of the output rows, so the chunk
    # pairs (phase: input blocks) of a wider input land side by side in one
    # buffer (the host points C at their channel offset).
    compact_sigmoid = bool(sigmoid_backward and exports == 1 and narrow and out_rs == COMPACT_EXPORT_CHANNELS)
    if compact_sigmoid and (not shared_transport or groups % 2 or not (prologue == 2 and chunks == 1 and classes == '0,1,0,0,0')
                            or not srcs or saved != NH or block_replay or
                            any((sigmoid, clamp, abs, sgn, channel_sum, log_sigmoid, channel_layout,
                                 tanh, tanh_backward, clamp_backward, log_sigmoid_backward))):
        raise ValueError('compact sigmoid requires the narrow identity producer and one saved block')
    assert not out_rs or compact_sigmoid or (mat and out_rs % N == 0) or ((phase or split) and out_rs % 4 == 0 and out_rs >= 4 * chunks * k) \
        or maxp or fold or unfold
    assert not kernel or not (mat or add or phase or pool or merge or split), "--kernel: a conv's taps"
    # Max mode (--max 1, _r): a max pool as a window reduce over the taps
    # (stride 2 on the split's phase rows, classes 1-4; stride 1 class 0),
    # one 64-channel chunk per class: output half 0 the max, half 1 the window
    # index (conv3x3w_kernel.cc max_window; each tap's B object carries it).
    # --out-rs R: rows of R = 2 c channels (max at 0.., index at R / 2..: the
    # host offsets C by the chunk's channels).
    assert not maxp or (all(n <= 1 for n in counts) and not (narrow or epilogue or mat or add or stats or coef or phase
                                                              or pool or merge or split))
    assert not (maxp and out_rs) or out_rs % 128 == 0
    K = 0 if mat else k * sum(n * t for n, t in zip(counts, ntaps))
    # B holds one extra (k, N/8) object per dense chunk when the prologue is on.
    # Prologue windows per group: the chunks of the classes that have one.
    p_win = sum(n for c, n in enumerate(counts) if prologue >> c & 1)
    K_B = K + k * p_win
    # Stage 9 epilogue (a dX whose gradient feeds a LeakyReLU/ReLU backward
    # over a BatchNorm of the forward conv output x): epilogue = row stride
    # of x's direct rows.  Per group, one more A window (both 64-channel
    # halves of x, 99 rows each) and one more B object (scale, shift, slope
    # per half) follow; the core turns dz into g = dz * (z > 0 ? 1 : slope),
    # z = bf16(x*scale+shift), and sums g and g*x per channel over the real
    # pixels.  At the end each core emits its sums as one more C object,
    # drained into S.  x cannot have its own input: a core has two input
    # DMA channels (A and B).
    n_ep = int(bool(epilogue) and not (epi_carry & 2))
    # Tagged exports: per producer tile one more B object (the tag-7 packet,
    # unary_export_packet.h) follows the tile's other objects, and the tile
    # leaves as `exports` projected tiles, export j into C region j. The raw
    # tile itself is not drained (a Copy export writes it when needed).
    # At most 4: each iteration queues one C drain per export, and a shim
    # channel's queue holds 4.
    # saved (the row stride of direct rows): the backwards' saved window, one
    # more A window per iteration beside the tile like the epilogue's x (e_tap),
    # which the controller acquires after the packet.
    n_ex = 1 if exports else 0
    backward = tanh_backward or sigmoid_backward or clamp_backward or log_sigmoid_backward
    assert 0 <= exports <= 4 and all(v in (0, 1) for v in (tanh, sigmoid, clamp, abs, sgn, channel_sum, log_sigmoid, channel_layout, log_sigmoid_backward, *(
        tanh_backward, sigmoid_backward, clamp_backward))) and \
        bool(exports) == bool(tanh or sigmoid or clamp or abs or sgn or channel_sum or log_sigmoid or channel_layout or backward), "exports name at least one unary operation"
    assert (not backward or saved) and (not saved or backward or channel_layout) and saved >= 0, \
        "a saved window requires backward exports or a channel-layout source"
    assert not saved or saved % 8 == 0, "saved rows hold whole 8-channel blocks"
    assert saved_buffer >= 0 and bool(saved_buffer) == bool(log_sigmoid_backward), "log-sigmoid backward needs its actual saved buffer"
    assert not saved_buffer or saved_buffer % 8 == 0, "saved buffer rows hold whole 8-channel blocks"
    assert not log_sigmoid_backward or not (tanh_backward or sigmoid_backward or clamp_backward), "incompatible saved-window roles"
    assert not exports or not (stats or coef or epilogue or phase or pool or merge or split or fold or unfold
                               or maxp), "exports attach to plain conv, materialize or sum"
    # epi_dot (row stride of x2's direct rows): per group one more A window,
    # x2 = Xe region 1 (x stays region 0), for the epilogue's phase 1: the
    # product sums use x2 (a residual block's BN2 input) while the mask
    # comes from x.  3 A tasks per group: one group in flight.
    assert not epi_dot or epilogue
    selection = select_window_program(engines, program)
    assert not exports or selection is not None, "exports need a selected program with their unary fragments"
    # Combine: byte j of `combine` is source j's operation (bits 0-1: 0 add,
    # 1 multiply, 2 subtract; source 0 copies) and broadcast count (bits 2-5, <= 8).
    assert not combine or (add >= 2 and selection is not None and 0 < combine < 1 << 32), \
        "combine is a selected sum of at least two sources"
    assert all((combine >> 8 * j & 3) < 3 and (combine >> 8 * j + 2 & 15) <= 8 and combine >> 8 * j + 6 & 3 == 0
               for j in range(4)), "combine: operation 0 / 1 / 2, broadcast count <= 8 per source"
    assert not combine >> 8 * min(add, 4), "combine names only the stream's sources"
    # divide: the stream's prologue objects may request the exact x / c mode
    # (header flag; the image compiles it). No transfer changes.
    assert bn_dx in (0, 1) and not (bn_dx and (add != 2 or prologue != 1 or combine or exports or divide))
    assert divide in (0, 1) and not (divide and not (prologue and (add or mat))), \
        "divide is a sum or materialization prologue mode"
    kept = program_keeps(program) if selection is None else selection.bodies
    if selection is not None:
        stage_engine, attachments = window_stream_requirements({
            "merge": merge, "split": split, "fold": fold, "unfold": unfold, "coef": coef, "phase": phase,
            # A sum's statistics are the reduce fragment.
            "pool": pool, "add": add, "mat": mat, "maxp": maxp, "prologue": prologue, "stats": stats and not add,
            "reduce": stats if add and not bn_dx else 0, "bn_bias": stats if bn_dx else 0,
            "combine": combine, "epilogue": epilogue, "tanh": tanh, "sigmoid": sigmoid, "clamp": clamp,
            "tanh_backward": tanh_backward, "sigmoid_backward": sigmoid_backward, "clamp_backward": clamp_backward,
            "abs": abs, "sgn": sgn, "divide": divide, "bn_dx": bn_dx, "channel_sum": channel_sum, "log_sigmoid": log_sigmoid,
            "channel_layout": channel_layout, "log_sigmoid_backward": log_sigmoid_backward,
            "dense": 0, "sample_stream": 0, "fold_worker": 0})
        selection.require(stage_engine, attachments)
    drops = tuple(f for f in FRAGMENTS if f not in kept)
    assert not (phase and "phase" in drops), f"program {program} leaves out the phase fragment"
    assert not (maxp and "max" in drops), f"program {program} leaves out the max fragment"
    assert not (pool and "pool" in drops), f"program {program} leaves out the pool fragment"
    assert not (epilogue and "epilogue" in drops or stats and not add and "stats" in drops or coef and "coef" in drops), \
        f"program {program} leaves out a fragment this stream needs"
    # Stats mode (BatchNorm forward statistics in the producer): after each
    # group the core sums z and z*z per channel over its valid output pixels
    # (z = the bf16 output object) into est, emitted per core into S at the
    # end like the epilogue's sums.  The pixel geometry (wp, (H+2)*wp,
    # m_total, row0) is shape data, not stream data: one B object before the
    # first group carries it (prologue object header layout).
    # Narrow (halves are two groups of the same 64 channels): both halves sum
    # into channels 0-63, each with its own group's valid pixels.
    # TODO: the epilogue/stats combination; revisit when a dX chain needs stats.
    assert not stats or not (epilogue or (mat and not add))  # a sum sets mat: its tiles are sums
    # Statistics of a sum (a loss reduction): one or two 64-channel planes
    # (sums into channels 64 * plane) through their prologues. Wide sums
    # use the shifted direct source geometry; admit one plane there.
    sum_stats_grid = wp <= MAX_WIDTH + 2 or (srcs and chunks == 1)
    assert not (stats and add) or (prologue and chunks <= 2 and sum_stats_grid and selection is not None), \
        "sum statistics need a selected reduce program with at most two narrow or one direct wide prologue planes"
    # Coefficient mode (coef = n chunks, 1 or 2: one 128-channel stats block;
    # BatchNorm between a --stats producer and a --prologue consumer, all on
    # the NPU).  X = the producer's S (+ one core region of slack), B = one
    # parameter object (float gamma[256] at 0, beta[256] at 1024, int32
    # {1/count, eps} (float bits) at 2048, the consumer's prologue header at 3072),
    # C = the consumer's B buffer (chunk c's prologue object at c * 10
    # objects), Xe = scratch.  Core (col, row) makes chunk col * 4 + row's
    # object from the 32 partials (A window: per producer core 8 rows x 48
    # channels holding its sums of the chunk's half, see coef_chunk); cores past `coef` chunks compute a dummy into scratch (a
    # core whose fifo is never filled would need its own routing).
    # TODO: C > 128 (several stats blocks); revisit with the backend.
    assert not coef or (coef in (1, 2) and not (stats or mat or epilogue or narrow or prologue))
    # Each core's C object (stream order, see coef_chunk) is cut by a chained
    # drain.  Forward: [0, 2048) the consumer's prologue object -> C region 0
    # (chunk c's slot at c * coef_slot objects: 10 for a conv consumer, 2 for
    # a sum's first source), [2048, 4096) the same again -> C
    # region 1 (the backward dX epilogue's object, half c at c * 4096 B),
    # [4096, 4352) mean, invstd -> S (the backward param object, byte
    # 1024 + 512 c).  coef_bwd: X = the dX epilogue's S, B = the backward
    # param object, [0, 2048) and [2048, 4352) (with dgamma, dbeta at byte
    # 4096) -> the sum stream's B slots 2c and 2c + 1.  The rest -> scratch.
    # Column 0 holds 4 drain BDs per real core + 4 fill + 1 B of its 16.
    assert coef_bwd in (0, 1, 2) and (not coef_bwd or coef)
    # Narrow epilogue: x is 64 channels wide, half h = group 2it + h (its own
    # valid pixels), both halves use the parameters at 0 and sum into
    # channels 0-63; the iteration's x window (and the B object) follow its
    # second group.
    K_B += k * (n_ep or n_ex)
    # B objects per group (0 for a sum: its B carries one dummy object, which
    # the BO type and the sequence's B producer need).
    if add and prologue:
        # Per iteration (group, plane): one object per source, then the
        # exports' packet (the wrapper acquires it at the tile's release,
        # after the transform read every source's prologue object).
        K_B = k * (add + n_ex)
    n_b = K_B

    # in_cin > 0 (stage 6, direct input): X is NHWC rows with in_cin channels
    # per row where buffer row q is padded-grid input row q, so windows overlap
    # in place instead of each group carrying its own halo copy.  The host
    # keeps every padding position zero.
    x_elems = (groups * GROUP_OUT_ROWS + win_span) * in_cin if in_cin else \
        groups * chunks * GROUP_ROWS * k
    # srcs "n0:rs0,n1:rs1,..": the input chunks come from several direct-rows
    # tensors (a channel cat), source j's n_j chunks from rows of rs_j
    # channels.  Source j's fills address region j of X (SRC_REGION elements
    # each); the host moves each region's address patches to its tensor.
    src_list = [tuple(int(v) for v in s.split(":")) for s in srcs.split(",")] if srcs else []
    assert not srcs or (not in_cin and (sum(n for n, _ in src_list) == chunks or
                                         (add == len(src_list) and all(n == chunks for n, _ in src_list))))
    SRC_REGION = 1 << 27
    if srcs:
        x_elems = SRC_REGION * len(src_list)
    if coef:
        x_elems = (GROUP_OUT_ROWS + M_CORE) * N   # S + one core region (the 33rd gather row)
    if phase:
        x_elems = (max(p_bases.values()) + p_nwin * WIN_ROWS) * in_cin
    if pool:
        x_elems = (raster.batch*raster.input_sample if raster else max(q_starts.values()) + WIN_ROWS) * in_cin
    if merge:
        x_elems = 4 * SRC_REGION
    if split:
        x_elems = groups * u_ip * in_cin
    if fold:
        x_elems = groups * f_ip * in_cin
    if unfold:
        x_elems = groups * 9 * in_cin
    X_ty = np.ndarray[(x_elems,), np.dtype[bfloat16]]
    xe_elems = (groups * GROUP_OUT_ROWS + win_span) * max(epilogue, saved, 1)
    XE_REGION = 1 << 27  # epi_dot: x2's patches (region 1) go to its own buffer (host)
    if epi_dot or saved_buffer:
        if saved_buffer:
            source_rows=(groups * (2 if add else 1) * GROUP_OUT_ROWS + win_span)
            assert source_rows * max(saved, saved_buffer) <= XE_REGION, "saved input views need bounded region bindings"
        xe_elems = 2 * XE_REGION
    Xe_ty = np.ndarray[(xe_elems,), np.dtype[bfloat16]]
    s_elems = GROUP_OUT_ROWS * N  # one output object per core
    S_ty = np.ndarray[(s_elems,), np.dtype[bfloat16]]
    b_elems = (max(n_b, k) + (k if stats and not bn_dx else 0)) * N // 8   # + the stats geometry object
    if phase or pool:  # chunk c's prologue object at c objects
        b_elems = chunks * k * N // 8
    if add and prologue:  # plane c's objects (one per source) at c * add objects, then the geometry object
        b_elems = (chunks * n_b + (k if stats and not bn_dx else 0)) * N // 8
    B_ty = np.ndarray[(b_elems,), np.dtype[v8bfp16ebs8]]
    B_stat_tap = TensorAccessPattern((b_elems,), (chunks * n_b if add and prologue else max(n_b, k)) * N // 8,
                                     [1, 1, 1, k * N // 8], [0, 0, 0, 1]) if stats and not bn_dx else None
    c_rs = out_rs or N
    c_elems = groups * GROUP_OUT_ROWS * (out_rs or out_w)
    if add:  # rows of the sources' width, 4096 per group
        # out_rs: wider output rows, so a one-plane copy lands at its channel
        # offset (the host points C there) in rows of a whole block: a narrow
        # cat part's dW copy (chain_executor InputCopy).
        assert not out_rs or out_rs >= NH * chunks, "sum output rows hold every plane"
        c_rs = out_rs or NH * chunks
        c_elems = groups * 2 * GROUP_OUT_ROWS * c_rs
    OBJ = k * N // 8 * 9 // 2               # one B object in bf16 elements (9216 B)
    C_REGION = 1 << 27   # forward coef / exports: C region j's patches go to its own buffer (host)
    if coef:
        c_elems = coef * 64 if coef_bwd == 2 else coef * 2 * OBJ if coef_bwd else 2 * C_REGION
        xe_elems = max(xe_elems, ROWS * M_CORE * N)
        Xe_ty = np.ndarray[(xe_elems,), np.dtype[bfloat16]]
    p_rs = out_rs or 4 * chunks * k  # phase: output row stride
    if phase:  # rows of p_rs (4 cin) channels, U * 64 half-grid positions
        c_elems = p_units * M_CORE * p_rs
    q_rs = 2 * chunks * k  # pool: output row stride (max, index)
    if pool:
        c_elems = (raster.batch*raster.output_sample + pool_compact*GROUP_OUT_ROWS if raster else q_units*M_CORE) * q_rs
    if merge:
        c_elems = groups * m_ip * m_c
    if split:  # rows of p_rs (4 channels) channels
        c_elems = groups * u_per * p_rs
    if fold:  # 9 rows per sample (a 1 x 1 image, wp 3)
        c_elems = groups * 9 * out_rs
    if unfold:
        c_elems = groups * f_ip * out_rs
    if exports:
        assert c_elems <= C_REGION, "an export output exceeds its C region"
        c_elems = exports * C_REGION
    C_ty = np.ndarray[(c_elems,), np.dtype[bfloat16]]
    B_tap = TensorTiler2D.group_tiler((1, max(n_b, k) * N // 8), (1, max(n_b, k) * N // 8), (1, 1))[0]

    # Two independent affine shim sources. Memtile egress re-interleaves
    # them before the core, keeping the exact original operand order.
    sum_wave = (shared_transport and selection is not None and not selection.output_mask and
                "sum" in selection.engines and "combine" not in selection.engines and
                add == 2 and chunks == 1 and not
                (prologue or exports or stats or combine) and
                max(c_rs, *(rs for _, rs in src_list)) * (2 * GROUP_OUT_ROWS) // 2 < 1 << 20)

    # With one input chunk the empty A iteration dimension can walk groups.
    # Interleave the output halves during memory-tile egress, so C likewise
    # has a free outer dimension and a row-major destination.
    conv_wave = (shared_transport and selection is not None and chunks == 1 and in_cin and
                 not (wide or mat or add or srcs or maxp or narrow or epilogue or
                      coef or phase or merge or pool or split or fu or
                      exports or saved or saved_buffer or epi_dot) and c_rs >= N and
                 GROUP_OUT_ROWS * max(in_cin, c_rs) // 2 < 1 << 20)
    # The epilogue wave packs one block's transfers, including one BPRE
    # preload of that block's prologue objects. A replayed stream keeps the
    # epilogue wave: every block replays the same template with patched
    # addresses, so the BPRE preload is banked per block through the usual
    # replay remap and each byte is read once (plain waves re-read X/B).
    epi_wave = (shared_transport and selection is not None and "epilogue" in selection.fragments and
                epilogue and (epi_carry and 1 <= chunks <= 2 and in_cin >= chunks*k and not narrow or
                              chunks == 1 and in_cin and not narrow and c_rs >= N or
                              chunks in (2, 3) and in_cin == chunks*k and not narrow and c_rs >= N and n_b//k <= (28 if chunks == 3 else 21) or
                              narrow and chunks == 1 and in_cin == epilogue == k) and
                not (wide or srcs or maxp or mat or add or stats or coef or phase or pool or
                     merge or split or fu or exports or saved or saved_buffer or epi_dot) and
                GROUP_OUT_ROWS * (2 if narrow else 1) * max(in_cin, c_rs if not narrow else k, epilogue) // 2 < 1 << 20)
    slab_rows = (ROWS-1)*M_CORE + 2*wp + SEG_ROWS
    wide_pair = bool(shared_transport and wide and narrow and src_list == [(1,k),(1,k)]
                     and n_b and not (stats or epilogue or exports or saved or saved_buffer or maxp)
                     and slab_rows <= ROWS*WIN_ROWS and GROUP_OUT_ROWS*k//2 < 1 << 20)
    epi_pair = bool(epi_wave and narrow)
    epi_wide_k = bool(epi_wave and (chunks > 1 or epi_carry))
    if epi_carry and not epi_wave:
        raise ValueError('unsupported phase-carry epilogue geometry')

    def c_tap(it, col, region=0):
        # The column's object of iteration it, streamed as (core, half) slabs
        # of 64 rows x 64 channels; the leading entry iterates the cores.
        # An export tile has the raw tile's layout, in C region `region`.
        if region:
            raw = c_tap(it, col)
            return TensorAccessPattern((c_elems,), raw.offset + region * C_REGION, raw.sizes, raw.strides)
        if add:  # iteration (group, plane): a core's 128 rows, half h = rows 64h..
            g, pl = divmod(it, chunks)
            base = (g * 2 * GROUP_OUT_ROWS + col * ROWS * 2 * M_CORE) * c_rs + pl * NH
            return TensorAccessPattern((c_elems,), base, [ROWS, 2, M_CORE, NH],
                                       [2 * M_CORE * c_rs, M_CORE * c_rs, c_rs, 1])
        if narrow:  # half h = group 2it + h, rows 64 channels wide
            width = COMPACT_EXPORT_CHANNELS if compact_sigmoid else NH
            base = (2 * it * GROUP_OUT_ROWS + col * ROWS * M_CORE) * width
            return TensorAccessPattern((c_elems,), base, [ROWS, 2, M_CORE, width],
                                       [M_CORE * width, GROUP_OUT_ROWS * width, width, 1])
        base = (it * GROUP_OUT_ROWS + col * ROWS * M_CORE) * c_rs  # half h = channels 64h..
        return TensorAccessPattern((c_elems,), base, [ROWS, 2, M_CORE, NH],
                                   [M_CORE * c_rs, c_rs // 2 if maxp and out_rs else NH, c_rs, 1])

    def a_taps(grp, col, wave=1):
        # One BD per input chunk, chained in one task (ChainFill).  A BD
        # per source with its 4th dimension over the chunks hangs.
        if in_cin:  # wide, one source in chunk parts: a BD per chunk and core
            return a_chain(grp, col)
        def one(j, c):
            rs = src_list[j][1]
            base = SRC_REGION * j + (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE) * rs + c * k
            return TensorAccessPattern((x_elems,), base, [1, ROWS, WIN_ROWS, k], [0, M_CORE * rs, rs, 1])

        def segs(j, c):  # wide: a BD per core (chained BDs cannot iterate)
            rs = src_list[j][1]
            base = SRC_REGION * j + (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE) * rs + c * k
            return [TensorAccessPattern((x_elems,), base + row * M_CORE * rs, [1, 3, SEG_ROWS, k], [0, wp * rs, rs, 1])
                    for row in range(ROWS)]
        if add:  # iteration grp = (4096-row group, plane): one window per source
            g, c = divmod(grp, chunks)
            return [TensorAccessPattern((x_elems,), SRC_REGION * j + (g * 2 * GROUP_OUT_ROWS + col * ROWS * 2 * M_CORE
                                                                      + add_shift) * rs
                                        + c * k, [wave, ROWS, WIN_ROWS, k],
                                        [2 * GROUP_OUT_ROWS * rs, 2 * M_CORE * rs, rs, 1])
                    for j, (_, rs) in enumerate(src_list)]
        if wide:
            return [t for j, (n, _) in enumerate(src_list) for c in range(n) for t in segs(j, c)]
        return [one(j, c) for j, (n, _) in enumerate(src_list) for c in range(n)]

    def a_tap(grp, col):
        # One descriptor per (group, column) for all channel chunks: the
        # leading entry is the shim BD iteration counter.  Always pass 4
        # entries; with 3 the compiler moves the core dimension into the
        # iteration slot (wrong data).  One task per group keeps the shim
        # channel's task queue (depth 4) from overflowing.
        if in_cin and wide:  # per chunk: the cores as the BD iteration, the 3 segments
            base = (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE) * in_cin
            return [TensorAccessPattern((x_elems,), base + c * k, [ROWS, 3, SEG_ROWS, k],
                                        [M_CORE * in_cin, wp * in_cin, in_cin, 1]) for c in range(chunks)]
        if in_cin:
            base = (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE) * in_cin
            return TensorAccessPattern((x_elems,), base + mat_shift * in_cin, [chunks, ROWS, WIN_ROWS, k],
                                       [k, M_CORE * in_cin, in_cin, 1])
        base = grp * chunks * GROUP_ROWS * k + col * ROWS * M_CORE * k
        return TensorAccessPattern((x_elems,), base, [chunks, ROWS, WIN_ROWS, k],
                                   [GROUP_ROWS * k, M_CORE * k, k, 1])

    def a_chain(grp, col):  # wide, one source, chained: a BD per chunk and core
        base = (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE) * in_cin
        return [TensorAccessPattern((x_elems,), base + c * k + row * M_CORE * in_cin, [1, 3, SEG_ROWS, k],
                                    [0, wp * in_cin, in_cin, 1]) for c in range(chunks) for row in range(ROWS)]

    def e_tap(grp, col, region=0, rs=epilogue):
        # C row r is padded pixel r + wp + 1 (direct rows: buffer row = padded
        # grid row).  Per core: half 0's rows, then half 1's (wide: channels
        # 64.. of the same rows; narrow: grp is the iteration's first group,
        # half 1 the next group's rows).
        if add:
            group,plane=divmod(grp,chunks)
            base=region+(group*2*GROUP_OUT_ROWS+col*ROWS*2*M_CORE+wp+1)*rs+plane*k
            return TensorAccessPattern((xe_elems,),base,[ROWS,2,WIN_ROWS//2,k],
                                       [2*M_CORE*rs,M_CORE*rs,rs,1])
        base = region + (grp * GROUP_OUT_ROWS + col * ROWS * M_CORE + wp + 1) * rs
        return TensorAccessPattern((xe_elems,), base, [ROWS, 2, WIN_ROWS // 2, k],
                                   [M_CORE * rs, GROUP_OUT_ROWS * rs if narrow else k, rs, 1])

    def e2_tap(grp, col):
        return e_tap(grp, col, XE_REGION, epi_dot)

    def s_tap(col):
        if epi_pair:
            return TensorAccessPattern((s_elems,), col*ROWS*M_CORE*N, [1, 2, ROWS*M_CORE, NH], [0, NH, N, 1])
        if conv_wave or epi_wave:
            return TensorAccessPattern((s_elems,), col * ROWS * M_CORE * N,
                                       [1, 1, ROWS * M_CORE, N], [0, 0, N, 1])
        return TensorAccessPattern((s_elems,), col * ROWS * M_CORE * N, [ROWS, 2, M_CORE, NH],
                                   [M_CORE * N, NH, N, 1])

    offs = [ty * (SEG_ROWS if wide else wp) + tx for tl in tap_lists for ty, tx in tl]
    params = ([0 if mat else groups // 2 if narrow else groups] + counts
              + offs + [0] * (RTP_PRO - RTP_OFFS[0] - len(offs))
              + [1 if prologue else 0, 0 if narrow else 3 if maxp else 2, 1 if narrow else 0, n_ep or n_ex])
    assert len(params) == RTP_CORE and RTP_CORE < RTP_LEN

    def write_params(*bufs):
        # bufs in rtps order: row-major over (core row, column).
        for n, buf in enumerate(bufs):
            for i, v in enumerate(params):
                buf[i] = v
            buf[RTP_CORE] = (n % COLS) * ROWS * M_CORE + (n // COLS) * M_CORE
            buf[RTP_MAT] = groups * chunks if add else groups if mat else 0   # iterations
            buf[RTP_MAT2] = 1 if add else chunks if mat else 0   # windows per source and iteration
            buf[RTP_MINNER] = 2 if add else 1
            buf[RTP_STAT] = 1 if stats else 0
            buf[RTP_COEF] = 1 if coef else 0
            buf[RTP_COEFB] = 1 if coef else 0
            if coef:
                buf[0] = 0
            buf[RTP_MSRC] = add or 1
            buf[RTP_PSTEP] = GROUP_OUT_ROWS
            buf[RTP_EPID] = 1 if epi_dot else 0
            buf[RTP_BDROP] = 0 if n_b or sum_wave else 1
            buf[RTP_MATR] = wp + 1 - add_shift - mat_shift
            if combine or bn_dx or coef_bwd == 2:
                # Above the two bytes of ordinary combine operators.
                buf[RTP_COMB] = (2 << 16) if coef_bwd == 2 else (1 << 16) if bn_dx else combine
            for c in range(len(TAPS)):
                buf[RTP_NTAPS + c] = ntaps[c]
                buf[RTP_NPRO + c] = prologue >> c & 1
                buf[RTP_TBASE + c] = tbase[c]
            buf[RTP_NPASS] = 2 if narrow else 1
            buf[RTP_PWIN] = p_win
            buf[RTP_SEG] = wp if wide else 0
            buf[RTP_BLOCK_GROUPS] = 0
            if merge or split or fu:
                buf[0] = 0
                buf[RTP_BDROP] = 0
            buf[RTP_PCH] = chunks if phase else int(compact_sigmoid)
            if selection is not None and 'epilogue' in selection.fragments:
                buf[RTP_PU] = epi_carry & 1

            if phase:
                buf[0] = 0
                buf[RTP_PIT] = 2 * p_units // 32
                buf[RTP_PNW] = p_nwin
                buf[RTP_PU] = p_units
                buf[RTP_BDROP] = 0
            buf[RTP_QCH] = -raster.batch if raster else int(bool(pool))
            if pool:
                buf[0] = 0
                buf[RTP_PCH] = chunks
                buf[RTP_PIT] = raster.batch*raster.bands + pool_compact if raster else q_units // 32
                buf[RTP_PNW] = 1 if raster else q_nwin
                buf[RTP_BDROP] = 0
            if add and prologue:
                # The prologue finds a window's padding rows from row0 +
                # group * rtp[RTP_PSTEP] + rtp[RTP_CORE], its group counter
                # stepping every rtp[RTP_PWIN] windows.  A sum core's window starts
                # at row 4096 g + 512 col + 128 row, and group g runs
                # chunks * add windows (planes outer, sources inner).
                buf[RTP_CORE] = (n % COLS) * ROWS * 2 * M_CORE + (n // COLS) * 2 * M_CORE + add_shift
                buf[RTP_PWIN] = chunks * add
                buf[RTP_PSTEP] = 2 * GROUP_OUT_ROWS
            if block_replay:
                if add or mat or coef:
                    buf[RTP_BLOCK_GROUPS] = -block_replay
                elif not (phase or pool or merge or split or fu):
                    # Narrow tap walks consume two grid groups per iteration.
                    buf[RTP_BLOCK_GROUPS] = params[0]
                    buf[0] = params[0] * block_replay
                else:
                    # Skip the worker's block body for phase/pool and DMA-only
                    # replay. Their work is outside that loop.
                    buf[RTP_BLOCK_GROUPS] = groups

    # Groups in flight.  Each group queues one task per shim channel, and a
    # shim channel's task queue holds 4: more silently drops tasks (hang).
    # The epilogue's x window is a second task per group on the A channel.
    assert 1 <= slots <= 4 and (not narrow or slots <= 2) and (not (epilogue or saved) or slots <= 2)
    slots_n = slots
    # Multi-source: a group's chunks are one chained task (ChainFill), so the
    # groups stay in flight (B16 64x64 256->128, 3 sources: 3.6 ms, the same
    # as one source; a task per source overflowed the queue at 1 slot, 5.1).
    # But each chunk takes one of a shim tile's 16 BDs (a narrow iteration
    # chains 2 groups: 2 per chunk), so at most 4 per slot keep 2 slots
    # (cout 64, 3 sources: 3.19 vs 2.97 ms single source); 3 narrow chunks or
    # 8 wide ones (C 512 as 4 blocks) in 2 slots exhausted the BDs.
    if srcs and 2 * (2 if narrow else 1) * chunks * (ROWS if wide else 1) > 8:
        slots_n = 1
    # Wide, one source: a task per chunk (the cores as its BD iteration) while
    # a slot's A tasks fit the queue, else a chain of a BD per core and chunk.
    n_ep_tasks = (1 + (1 if epi_dot else 0)) if n_ep else (1 + bool(saved_buffer)) if saved else 0
    wide_tasks = wide and not srcs and (2 if narrow else 1) * chunks + n_ep_tasks <= 4
    # Narrow wide chains (a BD per core and chunk, 2 groups per iteration)
    # beyond 8 BDs: see gtg below.
    # More chunks than A_PART (C 512 + its 1x1 shortcut's dY, 8 sources, 16
    # chunks: 16 chained BDs + C exhaust a shim tile): the group's chunks go
    # in parts, each but the last its own task group of B objects and A
    # chains awaited before the next part reuses their BDs.
    from dma_resources import DmaChannel, DmaDirection

    bpc = ROWS if wide else 1  # BDs per chunk
    shim_bds = len(DmaChannel(0, 0, DmaDirection.MM2S, 0).descriptor_bank)
    # Reserve half the shared shim bank for B/C and the other half of a
    # staged load. A wide input chunk consumes one descriptor per core row.
    A_PART = shim_bds // (2 * bpc)
    # Wide, one source, chained (not wide_tasks): its chain of a BD per core
    # and chunk takes the same parts beyond A_PART chunks (B4 584x564 195 ->
    # 64: 4 narrow chunks, 16 BDs; the deleted full-frame conv11's shape).
    chained_wide = wide and in_cin and not wide_tasks
    a_parts = ([(c, min(c + A_PART, chunks)) for c in range(0, chunks, A_PART)]
               if (srcs or chained_wide) and not add else [(0, chunks)])
    # A group's chained chunks at once: one part's (multi-source), else all.
    part_chunks = max(c1 - c0 for c0, c1 in a_parts)
    split_grp = wide and narrow and not wide_tasks and 2 * part_chunks * ROWS > 8
    assert not split_grp or part_chunks * ROWS <= 8, "wide grid: too many chunks per group"
    if split_grp:
        slots_n = 1
    if wide and not srcs:
        if wide_tasks:
            slots_n = min(slots_n, 4 // ((2 if narrow else 1) * chunks + n_ep_tasks))
        else:
            slots_n = 1
            assert part_chunks * ROWS <= 8, "wide grid: too many chunks per group"
    # The core never sees the parts (it reads the same B objects and windows
    # in the same order), so an epilogue only needs its object in the last
    # part's B fill and its x window beside the last part (resnet layer4's
    # dX: 8 dY chunks + 2 skip chunks).
    # Narrow and stats streams with parts (unet's decoder: a 96-wide cat of
    # 3 x 64 channels into 64): the statistics geometry object is a fill of
    # its own before group 0's parts; a narrow iteration's first group leaves
    # the epilogue / packet object to the second's last part.
    # B objects before chunk c (class order; a chunk's prologue object, then its taps).
    cls_of = [cl for cl, n in enumerate(counts) for _ in range(n)]
    b_before = [0]
    for cl in cls_of:
        b_before.append(b_before[-1] + ntaps[cl] + (prologue >> cl & 1))
    if epi_dot or saved_buffer:
        slots_n = 1
    # A narrow epilogue iteration queues 3 (with epi_dot 4) A tasks.
    if narrow and (n_ep or saved):
        slots_n = 1
    if exports:
        slots_n = max(1, min(slots_n, 4 // exports))
    rt = ScheduleRecorder()
    writes = [CoreWrites() for _ in range(ROWS * COLS)]
    write_params(*writes)
    x, b, c, xe, sm = "x", "b", "c", "xe", "s"
    if coef:
        tg = rt.task_group()
        rt.fill(("B", 0), b, tap=TensorAccessPattern((b_elems,), 0, [1, 1, 1, k * N // 8], [0, 0, 0, 1]),
                task_group=tg, wait=False, tile=Tile(0, 0))
        # Core r: producer core p's sums of half h = chunk % coef sit in
        # its S region's rows 0..7, channels 16 h.. (sums) and 32 + 16 h..
        # (squares): 48 channels from 16 h cover both; 33 x 8 x 48 = one
        # window (the 33rd region is filler).  3 dimensions: a chained BD
        # with an iteration count > 1 hangs (see a_taps).
        for col in range(COLS):
            taps = [TensorAccessPattern((x_elems,), 16 * ((col * ROWS + r) % coef), [1, 33, 8, 48],
                                        [0, M_CORE * N, N, 1]) for r in range(ROWS)]
            rt.fill(("A", col), x, tap=taps[0], task_group=tg, wait=False, tile=Tile(col, 0))
            f = rt._tasks[-1]
            rt._tasks[-1] = chain_fill(f.fifo, f._rt_data, taps, tg)
        # Per core: the object's first 9216 B into the consumer's B slot
        # (scratch for cores past coef), the rest into scratch.
        def seg(buf, total, base, n):
            return buf, TensorAccessPattern((total,), base, [1, 1, 1, n], [0, 0, 0, 1])
        parts = []
        for r in range(ROWS):
            if r >= coef:
                parts.append(seg(xe, xe_elems, 0, 2 * M_CORE * NH))
            elif coef_bwd == 2:
                parts += [seg(c, c_elems, r * 64, 64)]
            elif coef_bwd:
                parts += [seg(c, c_elems, 2 * r * OBJ, 2048), seg(c, c_elems, (2 * r + 1) * OBJ, 2304)]
            else:
                parts += [seg(c, c_elems, r * coef_slot * OBJ, 2048), seg(c, c_elems, C_REGION + r * 2048, 2048),
                          seg(sm, s_elems, 512 + 256 * r, 256)]
            if r < coef:
                used = 64 if coef_bwd == 2 else 4352
                parts.append(seg(xe, xe_elems, 0, 2 * M_CORE * NH - used))
        rt.drain(("C", 0), c, tap=parts[0][1], task_group=tg, wait=True, tile=Tile(0, 0))
        f = rt._tasks[-1]
        rt._tasks[-1] = chain_drain(f.fifo, parts, tg)
        for col in range(1, COLS):
            rt.drain(("C", col), xe, tap=TensorAccessPattern(
                (xe_elems,), 0, [1, 1, 1, ROWS * 2 * M_CORE * NH], [0, 0, 0, 1]),
                task_group=tg, wait=True, tile=Tile(col, 0))
        rt.finish_task_group(tg)
    if merge:
        tg = rt.task_group()
        for ph, (pa, pb) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            col = MERGE_COLS[ph]
            nh,nw=(merge+1-pa)//2,(wp-1-pb)//2
            assert groups*nh*nw*m_c % MERGE_OBJ == 0, 'merge: ragged phase is not a multiple of MERGE_OBJ'
            rt.fill(("M_IN", col), x, tap=TensorAccessPattern(
                (x_elems,), SRC_REGION * ph + (pa * m_wph + pb) * m_c, [groups, nh, nw, m_c],
                [m_per * m_c, m_wph * m_c, m_c, 1]), task_group=tg, wait=False, tile=Tile(col, 0))
            rt.drain(("M_OUT", col), c, tap=TensorAccessPattern(
                (c_elems,), (pa * wp + pb) * m_c, [groups, nh, nw, m_c],
                [m_ip * m_c, 2 * wp * m_c, 2 * m_c, 1]), task_group=tg, wait=True, tile=Tile(col, 0))
        rt.finish_task_group(tg)
    if split:
        # Phase (a, b): full-grid pixel (2y + a, 2x + b) -> half-grid
        # pixel (y, x) of its channel group.
        tg = rt.task_group()
        for ph, (pa, pb) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            col = MERGE_COLS[ph]
            rt.fill(("M_IN", col), x, tap=TensorAccessPattern(
                (x_elems,), (pa * wp + pb) * in_cin, [groups, u_hh, u_wh, u_c],
                [u_ip * in_cin, 2 * wp * in_cin, 2 * in_cin, 1]), task_group=tg, wait=False, tile=Tile(col, 0))
            rt.drain(("M_OUT", col), c, tap=TensorAccessPattern(
                (c_elems,), ph * (p_rs // 4), [groups, u_hh, u_wh, u_c],
                [u_per * p_rs, u_wph * p_rs, p_rs, 1]), task_group=tg, wait=True, tile=Tile(col, 0))
        rt.finish_task_group(tg)
    if fold:
        tg = rt.task_group()
        col = MERGE_COLS[0]
        g = out_rs // (f_h * f_w)  # a pixel's channel group
        rt.fill(("M_IN", col), x, tap=TensorAccessPattern(
            (x_elems,), 0, [f_h, f_w, groups, f_c], [wp * in_cin, in_cin, f_ip * in_cin, 1]),
            task_group=tg, wait=False, tile=Tile(col, 0))
        rt.drain(("M_OUT", col), c, tap=TensorAccessPattern(
            (c_elems,), 4 * out_rs, [f_h, f_w, groups, f_c], [f_w * g, g, 9 * out_rs, 1]),
            task_group=tg, wait=True, tile=Tile(col, 0))
        rt.finish_task_group(tg)
    if unfold:
        pix = [(y, xx) for y in range(f_h) for xx in range(f_w)]
        for w0 in range(0, len(pix), len(MERGE_COLS)):
            tg = rt.task_group()
            for col, (y, xx) in zip(MERGE_COLS, pix[w0:w0 + len(MERGE_COLS)]):
                rt.fill(("M_IN", col), x, tap=TensorAccessPattern(
                    (x_elems,), (y * f_w + xx) * pixel_stride, [1, 1, groups, f_c], [0, 0, 9 * in_cin, 1]),
                    task_group=tg, wait=False, tile=Tile(col, 0))
                rt.drain(("M_OUT", col), c, tap=TensorAccessPattern(
                    (c_elems,), (y * wp + xx) * out_rs, [1, 1, groups, f_c], [0, 0, f_ip * out_rs, 1]),
                    task_group=tg, wait=True, tile=Tile(col, 0))
            rt.finish_task_group(tg)
    if phase:
        for ch in range(chunks):
            for it in range(2 * p_units // 32):
                tg = rt.task_group()
                if it == 0:
                    rt.fill(("B", 0), b, tap=TensorAccessPattern((b_elems,), ch * k * N // 8, [1, 1, 1, k * N // 8],
                                                                      [0, 0, 0, 1]),
                            task_group=tg, wait=False, tile=Tile(0, 0))
                a_ph, j_it = divmod(it * 32, p_units)
                for w in range(p_nwin):
                    for col in range(COLS):
                        taps = [TensorAccessPattern((x_elems,), (p_bases[a_ph, j_it + col * ROWS + r] + w * WIN_ROWS)
                                                    * in_cin + ch * k, [1, 1, WIN_ROWS, k], [0, 0, in_cin, 1])
                                for r in range(ROWS)]
                        rt.fill(("A", col), x, tap=taps[0], task_group=tg, wait=False, tile=Tile(col, 0))
                        f = rt._tasks[-1]
                        rt._tasks[-1] = chain_fill(f.fifo, f._rt_data, taps, tg)
                for col in range(COLS):
                    base = (j_it + col * ROWS) * M_CORE * p_rs + 2 * a_ph * (p_rs // 4) + ch * k
                    rt.drain(("C", col), c, tap=TensorAccessPattern(
                        (c_elems,), base, [ROWS, 2, M_CORE, k], [M_CORE * p_rs, p_rs // 4, p_rs, 1]),
                        task_group=tg, wait=True, tile=Tile(col, 0))
                rt.finish_task_group(tg)
    slabs = {}
    if wide_pair:
        # Two narrow groups per C tile; the A/B shim iteration field allows 64 groups.
        for first in range(0,groups,64):
            n = min(64,groups-first)
            tg = rt.task_group()
            rt.fill(('B',0), b, tap=TensorAccessPattern((b_elems,), B_tap.offset,
                    [n,*B_tap.sizes[1:]], [0,*B_tap.strides[1:]]), task_group=tg, wait=False, tile=Tile(0,0))
            for col in range(COLS):
                slabs[tg,col] = slab_rows, tuple(row*M_CORE for row in range(ROWS))
                base = (first*GROUP_OUT_ROWS+col*ROWS*M_CORE)*k
                taps = [TensorAccessPattern((x_elems,), base+src*SRC_REGION, [n,1,slab_rows,k],
                        [GROUP_OUT_ROWS*k,0,k,1]) for src in range(2)]
                rt.fill(('PA',col), x, tap=taps[0], task_group=tg, wait=False, tile=Tile(col,0))
                rt._tasks[-1] = chain_fill(('PA',col),x,taps,tg)
                rt.drain(('C',col), c, tap=TensorAccessPattern((c_elems,), c_tap(first//2,col).offset,
                         [n//2,2,ROWS*M_CORE,NH],[2*GROUP_OUT_ROWS*NH,GROUP_OUT_ROWS*NH,NH,1]),
                         task_group=tg, wait=True, tile=Tile(col,0))
            rt.finish_task_group(tg)
    if raster:
        def pool_sink(tg, ch, col, base, n, rows, step, kind):
            # With two chunks stream the four cores' max planes, then
            # their index planes. The shim scatters each into [max][index].
            shape, stride = ([n, ROWS, rows, q_rs], [step*q_rs, rows*q_rs, q_rs, 1]) if chunks == 1 else (
                [n, 2, ROWS*rows, k], [step*q_rs, chunks*k, q_rs, 1])
            rt.drain((kind, col), c, tap=TensorAccessPattern((c_elems,), base*q_rs+ch*k, shape, stride),
                     task_group=tg, wait=True, tile=Tile(col, 0))

        for ch in range(chunks):
            for band in range(raster.bands):
                for sample in range(0, raster.batch, 64):
                    n = min(64, raster.batch-sample)
                    tg = rt.task_group()
                    if band == sample == 0:
                        bt = TensorAccessPattern((b_elems,), ch*k*N//8, B_tap.sizes, B_tap.strides)
                        rt.fill(('B', 0), b, tap=bt, task_group=tg, wait=False, tile=Tile(0, 0))
                    for col in range(COLS):
                        y, lo, length, offsets = raster.band(band, col)
                        slabs[tg, col] = length, offsets
                        rt.fill(('PA', col), x, tap=TensorAccessPattern((x_elems,),
                                (sample*raster.input_sample+lo)*in_cin+ch*k, [n, 1, length, k],
                                [raster.input_sample*in_cin, 0, in_cin, 1]), task_group=tg, wait=False, tile=Tile(col, 0))
                        pool_sink(tg, ch, col, sample*raster.output_sample+y*raster.half_pitch, n,
                                  raster.half_pitch, raster.output_sample, 'C')
                    rt.finish_task_group(tg)
            # Legacy flat readers may stream into the zero suffix.
            for suffix in range(0, pool_compact, 64):
                n = min(64, pool_compact-suffix)
                tg = rt.task_group()
                for col in range(COLS):
                    slabs[tg, col] = WIN_ROWS, (0,)*ROWS
                    rt.fill(('PA', col), x, tap=TensorAccessPattern((x_elems,), ch*k,
                            [n, 1, WIN_ROWS, k], [0, 0, in_cin, 1]), task_group=tg, wait=False, tile=Tile(col, 0))
                    base = raster.batch*raster.output_sample + suffix*GROUP_OUT_ROWS + col*ROWS*M_CORE
                    pool_sink(tg, ch, col, base, n, M_CORE, GROUP_OUT_ROWS, 'PC')
                rt.finish_task_group(tg)
    elif pool:
        for ch in range(chunks):
            for it in range(q_units // 32):
                tg = rt.task_group()
                if it == 0:
                    rt.fill(("B", 0), b, tap=TensorAccessPattern((b_elems,), ch * k * N // 8, [1, 1, 1, k * N // 8],
                                                                      [0, 0, 0, 1]),
                            task_group=tg, wait=False, tile=Tile(0, 0))
                # Preserve [window, core] on each FIFO; fuse starts as
                # long as the chain leaves room for both B and C in the
                # 16-descriptor shim bank of column zero.
                windows_per_chain = min(q_nwin, (16 - 2) // ROWS) if shared_transport else 1
                for first in range(0, q_nwin, windows_per_chain):
                    for col in range(COLS):
                        taps = [TensorAccessPattern((x_elems,), q_starts[it * 32 + col * ROWS + r, w] * in_cin + ch * k,
                                                    [1, 1, WIN_ROWS, k], [0, 0, in_cin, 1])
                                for w in range(first, min(first + windows_per_chain, q_nwin)) for r in range(ROWS)]
                        rt.fill(("A", col), x, tap=taps[0], task_group=tg, wait=False, tile=Tile(col, 0))
                        f = rt._tasks[-1]
                        rt._tasks[-1] = chain_fill(f.fifo, f._rt_data, taps, tg)
                for col in range(COLS):
                    base = (it * 32 + col * ROWS) * M_CORE * q_rs + ch * k
                    rt.drain(("C", col), c, tap=TensorAccessPattern(
                        (c_elems,), base, [ROWS, 2, M_CORE, k], [M_CORE * q_rs, chunks * k, q_rs, 1]),
                        task_group=tg, wait=True, tile=Tile(col, 0))
                rt.finish_task_group(tg)
    if sum_wave:
        for first in range(0, groups, 64):
            wave = min(64, groups - first)
            tg = rt.task_group()
            for col in range(COLS):
                for end, tap in zip(('A', 'A1'), a_taps(first, col, wave), strict=True):
                    rt.fill((end, col), x, tap=tap, task_group=tg, wait=False, tile=Tile(col, 0))
                base = c_tap(first, col).offset
                rt.drain(("C", col), c, tap=TensorAccessPattern(
                    (c_elems,), base, [wave, 1, ROWS * 2 * M_CORE, NH],
                    [2 * GROUP_OUT_ROWS * c_rs, 0, c_rs, 1]), task_group=tg, wait=True, tile=Tile(col, 0))
            rt.finish_task_group(tg)
    if conv_wave or epi_wave:
        # The shim's six-bit iteration field and core C's four 256-entry
        # queue runs at PARTS=16 repeats/group both cap a wave at 64 groups.
        step = 2 if epi_pair else 1
        for first in range(0, groups, 64*step):
            wave = min(64, (groups-first)//step)
            tg = rt.task_group()
            if first == 0 and B_stat_tap is not None:
                rt.fill(("B", 0), b, tap=B_stat_tap, task_group=tg, wait=False, tile=Tile(0, 0))
            bt = TensorAccessPattern((b_elems,), B_tap.offset, [wave, *B_tap.sizes[1:]],
                                     [0, *B_tap.strides[1:]])
            if epi_wave:
                if first == 0 and chunks != 3:
                    rt.fill(('BPRE', 0), b, tap=B_tap, task_group=tg, wait=False, tile=Tile(0, 0))
            else:
                rt.fill(("B", 0), b, tap=bt, task_group=tg, wait=False, tile=Tile(0, 0))
            for col in range(COLS):
                at = a_tap(first, col)
                a_shape, a_stride = [wave, *at.sizes[1:]], [GROUP_OUT_ROWS*in_cin, *at.strides[1:]]
                if epi_wide_k:
                    a_shape = [wave, 1, WIN_ROWS+(ROWS-1)*M_CORE, chunks*k]
                    a_stride = [GROUP_OUT_ROWS*in_cin, 0, in_cin, 1]
                if epi_pair:
                    a_shape = [wave, 2, WIN_ROWS+(ROWS-1)*M_CORE, k]
                    a_stride = [2*GROUP_OUT_ROWS*k, GROUP_OUT_ROWS*k, k, 1]
                rt.fill(('A', col), x, tap=TensorAccessPattern((x_elems,), at.offset, a_shape, a_stride),
                        task_group=tg, wait=False, tile=Tile(col, 0))
                if epi_carry & 1:
                    raw = TensorAccessPattern((c_elems,), (first*COLS+col)*ROWS*M_CORE*N,
                        [wave, 1, ROWS*M_CORE, N], [GROUP_OUT_ROWS*N, 0, N, 1])
                    rt.fill(('CR', col), 'carry', tap=raw, task_group=tg, wait=False, tile=Tile(col, 0))
                if epi_wave and n_ep:
                    et = e_tap(first, col)
                    eshape = [wave, 2, WIN_ROWS//2+(ROWS-1)*M_CORE, k] if epi_pair else [wave, ROWS, WIN_ROWS//2, N]
                    estride = [2*GROUP_OUT_ROWS*k, GROUP_OUT_ROWS*k, k, 1] if epi_pair else [GROUP_OUT_ROWS*epilogue, M_CORE*epilogue, epilogue, 1]
                    et = TensorAccessPattern((xe_elems,), et.offset, eshape, estride)
                    rt.fill(('XE', col), xe, tap=et, task_group=tg, wait=False, tile=Tile(col, 0))
                    if chunks == 3 and col == 0:
                        rt._tasks[-1] = chain_drain(('XE', 0), [('b', bt), ('xe', et)], tg)
                    if epi_carry & 1:
                        last = rt._tasks.pop()
                        rt._tasks[-1] = chain_drain(('CR', col), [('carry', raw), ('xe', last.tap)], tg)
                cs = [wave, 2, ROWS*M_CORE, NH] if epi_pair else [wave, 1, ROWS*M_CORE, N]
                ct = [2*GROUP_OUT_ROWS*NH, GROUP_OUT_ROWS*NH, NH, 1] if epi_pair else [GROUP_OUT_ROWS*c_rs, 0, c_rs, 1]
                base = ((first*COLS+col)*ROWS*M_CORE*N if epi_carry & 2 else c_tap(first//step, col).offset)
                if epi_carry & 2:
                    ct = [GROUP_OUT_ROWS*N, 0, N, 1]
                rt.drain(('C', col), c, tap=TensorAccessPattern((c_elems,), base, cs, ct),
                         task_group=tg, wait=True, tile=Tile(col, 0))
            rt.finish_task_group(tg)
    tgs = [None] * slots_n
    open_slots = set()

    def finish(si):
        if si in open_slots:
            rt.finish_task_group(tgs[si])
            open_slots.discard(si)

    # One task group per iteration (a narrow one reads two groups: two
    # tasks per input channel, so with 2 slots its queues hold 4).
    per_it = 2 if narrow else 1
    iters = (0 if coef or phase or merge or pool or split or fu or sum_wave or conv_wave or epi_wave or wide_pair else
             groups * chunks if add else groups // per_it)
    for it in range(iters):
        si = it % slots_n
        finish(si)
        tg = rt.task_group()
        tgs[si] = tg
        open_slots.add(si)
        for grp in range(it * per_it, (it + 1) * per_it):
            last = grp == (it + 1) * per_it - 1
            # Split groups: the iteration's first group in an awaited task
            # group of its own (its BDs free before the second group's).
            gtg, gw = (rt.task_group(), True) if split_grp and not last else (tg, False)
            if B_stat_tap is not None and grp == 0 and len(a_parts) > 1:
                # The shared emitter issues groups in finish order. The
                # geometry must precede every part, not sit in gtg (which
                # finishes after the early parts' input-only groups).
                geometry = rt.task_group()
                rt.fill(("B", 0), b, tap=B_stat_tap, task_group=geometry, wait=True, tile=Tile(0, 0))
                rt.finish_task_group(geometry)
            elif B_stat_tap is not None and grp == 0 and not narrow:
                rt.fill(("B", 0), b, tap=B_stat_tap, task_group=gtg, wait=gw, tile=Tile(0, 0))
            if (n_b or grp == 0) and len(a_parts) == 1:
                bt = B_tap
                if add and prologue:
                    bt = TensorAccessPattern((b_elems,), (grp % chunks) * n_b * N // 8,
                                             [1, 1, 1, n_b * N // 8], [0, 0, 0, 1])
                if narrow and (n_ep or n_ex) and not last:  # the epilogue/packet object follows the second group
                    bt = TensorAccessPattern((b_elems,), 0, [1, 1, 1, (n_b - k) * N // 8], [0, 0, 0, 1])
                rt.fill(("B", 0), b, tap=bt, task_group=gtg, wait=gw, tile=Tile(0, 0))
                if B_stat_tap is not None and grp == 0 and narrow:
                    # A narrow iteration queues 2 B tasks per slot: the
                    # geometry object chains into the first (queue depth 4).
                    f = rt._tasks[-1]
                    rt._tasks[-1] = chain_fill(f.fifo, f._rt_data, [B_stat_tap, bt], gtg, wait=gw)
            if len(a_parts) > 1:
                # Parts but the last: B objects and A chains awaited; then
                # the last part's B objects and A chains in the group.
                for c0, c1 in a_parts[:-1]:
                    tp = rt.task_group()
                    rt.fill(("B", 0), b, tap=TensorAccessPattern(
                        (b_elems,), b_before[c0] * k * N // 8, [1, 1, 1, (b_before[c1] - b_before[c0]) * k * N // 8],
                        [0, 0, 0, 1]), task_group=tp, wait=True, tile=Tile(0, 0))
                    for col in range(COLS):
                        taps = a_taps(grp, col)[c0 * bpc:c1 * bpc]
                        rt.fill(("A", col), x, tap=taps[0], task_group=tp, wait=True, tile=Tile(col, 0))
                        f = rt._tasks[-1]
                        rt._tasks[-1] = chain_fill(f.fifo, f._rt_data, taps, tp, wait=True)
                    rt.finish_task_group(tp)
                c0 = a_parts[-1][0]  # its B fill ends with the epilogue object (n_b)
                n_last = n_b - (k if narrow and (n_ep or n_ex) and not last else 0)
                rt.fill(("B", 0), b, tap=TensorAccessPattern(
                    (b_elems,), b_before[c0] * k * N // 8, [1, 1, 1, (n_last - b_before[c0] * k) * N // 8],
                    [0, 0, 0, 1]), task_group=gtg, wait=gw, tile=Tile(0, 0))
            for col in range(COLS):
                if srcs or chained_wide:
                    # Runtime has no chained fill: fill registers the fifo's
                    # shim endpoint, then its task becomes the chain.
                    taps = a_taps(grp, col)[a_parts[-1][0] * bpc:]
                    rt.fill(("A", col), x, tap=taps[0], task_group=gtg,
                            wait=gw, tile=Tile(col, 0))
                    f = rt._tasks[-1]
                    rt._tasks[-1] = chain_fill(f.fifo, f._rt_data, taps, gtg, wait=gw)
                elif wide_tasks:  # a task per chunk
                    for t in a_tap(grp, col):
                        rt.fill(("A", col), x, tap=t, task_group=gtg, wait=gw, tile=Tile(col, 0))
                else:
                    rt.fill(("A", col), x, tap=a_tap(grp, col), task_group=gtg,
                            wait=gw, tile=Tile(col, 0))
                first = it * per_it
                if (n_ep or saved) and last:
                    rt.fill(("A", col), xe, tap=e_tap(first, col, rs=epilogue or saved), task_group=tg,
                            wait=False, tile=Tile(col, 0))
                if saved_buffer and last:
                    rt.fill(("A", col), xe, tap=e_tap(first, col, XE_REGION, saved_buffer), task_group=tg,
                            wait=False, tile=Tile(col, 0))
                if epi_dot and last:
                    rt.fill(("A", col), xe, tap=e2_tap(first, col), task_group=tg,
                            wait=False, tile=Tile(col, 0))
            if gtg is not tg:
                rt.finish_task_group(gtg)
        for col in range(COLS):
            for region in range(exports or 1):
                rt.drain(("C", col), c, tap=c_tap(it, col, region), task_group=tg,
                         wait=True, tile=Tile(col, 0))
    for i in range(1, slots_n + 1):
        finish((iters + i - 1) % slots_n)
    if n_ep or stats:
        tg = rt.task_group()
        for col in range(COLS):
            rt.drain(("C", col), sm, tap=s_tap(col), task_group=tg,
                     wait=True, tile=Tile(col, 0))
        rt.finish_task_group(tg)
    return StreamSchedule(X_ty, B_ty, C_ty, Xe_ty, S_ty, kept, selection,
                          [w.writes for w in writes], rt.ops, interleave_c=bool(conv_wave or epi_wave),
                          sum_second_ingress=bool(sum_wave), epi_resident_objects=n_b // k if epi_wave else 0,
                          pool_raster=raster, pool_slabs=slabs, wide_pair=wide_pair)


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
    add: CompileTime[int] = 0,
    stats: CompileTime[int] = 0,
    coef: CompileTime[int] = 0,
    coef_bwd: CompileTime[int] = 0,
    coef_slot: CompileTime[int] = 10,
    program: CompileTime[str] = "base",
    epi_dot: CompileTime[int] = 0,
    phase: CompileTime[int] = 0,
    merge: CompileTime[int] = 0,
    pool: CompileTime[int] = 0,
    split: CompileTime[int] = 0,
    kernel: CompileTime[int] = 0,
    maxp: CompileTime[int] = 0,
    fold: CompileTime[int] = 0,
    unfold: CompileTime[int] = 0,
    engines: CompileTime[str] = "",
    srcs: CompileTime[str] = "",
    out_rs: CompileTime[int] = 0,
):
    s = stream_schedule(groups=groups, wp=wp, chunks=chunks, slots=slots, in_cin=in_cin, classes=classes, prologue=prologue, narrow=narrow, epilogue=epilogue, mat=mat, add=add, stats=stats, coef=coef, coef_bwd=coef_bwd, coef_slot=coef_slot, program=program, epi_dot=epi_dot, phase=phase, merge=merge, pool=pool, split=split, kernel=kernel, maxp=maxp, fold=fold, unfold=unfold, engines=engines, srcs=srcs, out_rs=out_rs)
    k = K_STEP
    kept, selection = s.kept, s.selection

    A_l2_ty = np.ndarray[(ROWS * WIN_ROWS, k), np.dtype[bfloat16]]
    A_l1_ty = np.ndarray[(WIN_ROWS, k), np.dtype[bfloat16]]
    B_ty_l = np.ndarray[(k, N // 8), np.dtype[v8bfp16ebs8]]
    C_l2_ty = np.ndarray[(ROWS * M_CORE, N), np.dtype[bfloat16]]
    C_l1_ty = np.ndarray[(M_CORE, N), np.dtype[bfloat16]]
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]

    state_ty = np.ndarray[(8,), np.dtype[np.int32]]
    est_ty = np.ndarray[(4 + 256,), np.dtype[np.int32]]
    geo_ty = np.ndarray[(4,), np.dtype[np.int32]]
    kernels = declare_window_kernels(
        KERNEL_SRC,
        {"a": A_l1_ty, "b": B_ty_l, "c": C_l1_ty, "rtp": rtp_ty, "state": state_ty,
         "est": est_ty, "geo": geo_ty, "i32": np.int32},
        {"DIM_M": M_CORE, "DIM_K": k, "DIM_N": NH, "include": aie_kernels, "WIN_R": WIN_ROWS,
         "GROUP_OUT": GROUP_OUT_ROWS, "RTP_CORE": RTP_CORE, "RTP_PSTEP": RTP_PSTEP, "RTP_PWIN": RTP_PWIN,
         "RTP_SEG": RTP_SEG, "RTP_EPID": RTP_EPID, "RTP_NPASS": RTP_NPASS, "RTP_PU": RTP_PU,
         "RTP_PNW": RTP_PNW, "RTP_PIT": RTP_PIT, "RTP_QCH": RTP_QCH, "RTP_MINNER": RTP_MINNER,
         "RTP_BLOCK_GROUPS": RTP_BLOCK_GROUPS,
         "RTP_MSRC": RTP_MSRC, "RTP_MODE": RTP_MODE, "RTP_MATR": RTP_MATR},
        kept, selection)

    data_path = create_window_data_path(
        A_l2_ty, A_l1_ty, B_ty_l, C_l2_ty, C_l1_ty, columns=COLS, rows=ROWS, window_rows=WIN_ROWS,
        channels=k, output_rows=M_CORE, output_channels=N, half_channels=NH, b_depth=b_l1_depth,
        copy_elements=MERGE_OBJ, copy_columns=MERGE_COLS)
    A_l3l2, A_l2l1 = data_path.a_inputs, data_path.a_windows
    C_l2l3, C_l1l2 = data_path.c_outputs, data_path.c_tiles
    m_in, m_out = data_path.copy_inputs, data_path.copy_outputs
    B_l3l2, B_l2l1 = data_path.b_input, data_path.b_broadcast

    rtps = [[Buffer(rtp_ty, name=f"rtp_{col}_{row}", initial_value=np.zeros(RTP_LEN, np.int32),
                    use_write_rtp=True) for col in range(COLS)] for row in range(ROWS)]
    barriers = [[WorkerRuntimeBarrier() for _ in range(COLS)] for _ in range(ROWS)]
    ests = [[Buffer(est_ty, name=f"est_{col}_{row}", initial_value=np.zeros(260, np.int32))
             for col in range(COLS)] for row in range(ROWS)]
    states = [[Buffer(state_ty, name=f"pst_{col}_{row}", initial_value=np.zeros(8, np.int32))
               for col in range(COLS)] for row in range(ROWS)]
    geos = [[Buffer(geo_ty, name=f"geo_{col}_{row}", initial_value=np.zeros(4, np.int32))
             for col in range(COLS)] for row in range(ROWS)]

    core_fn = create_window_worker({
        "EPI": RTP_EPI, "MAT": RTP_MAT, "MAT2": RTP_MAT2, "MATR": RTP_MATR,
        "STAT": RTP_STAT, "COEFB": RTP_COEFB, "COEF": RTP_COEF, "COUNTS": RTP_COUNTS,
        "NPRO": RTP_NPRO, "NTAPS": RTP_NTAPS, "TBASE": RTP_TBASE, "NPASS": RTP_NPASS,
        "MODE": RTP_MODE, "EPID": RTP_EPID, "MSRC": RTP_MSRC, "PRO": RTP_PRO,
        "MINNER": RTP_MINNER, "BDROP": RTP_BDROP, "PCH": RTP_PCH, "PIT": RTP_PIT,
        "PNW": RTP_PNW, "COMB": RTP_COMB, "BLOCK": RTP_BLOCK_GROUPS,
    }, WIN_ROWS, len(TAPS), selection)

    workers = Worker.grid(ROWS, COLS, lambda row, col: Worker(
        core_fn,
        [A_l2l1[col][row].cons(), B_l2l1.cons(), C_l1l2[row][col].prod(),
         *[kernels.get(symbol) for symbol in WORKER_KERNELS],
         rtps[row][col], states[row][col], ests[row][col], geos[row][col], barriers[row][col]],
        tile=Tile(col, 2 + row),
        # Measured frames (-fstack-usage, objdump of main): main 320 B, deepest
        # kernel chain (matmul_window + scratch, prologue, epilogue) <= 384 B.
        # 0xA00 keeps ~1.8 KB margin; 512 B went to the matmul scratch and
        # 256 B to the larger RTP block (data memory is full).
        stack_size=0xA00,
    ))

    def write_core_params(*bufs):
        for buf, writes in zip(bufs, s.params):
            for index, value in writes:
                buf[index] = value

    rt = Runtime()
    with rt.sequence(s.X_ty, s.B_ty, s.C_ty, s.Xe_ty, s.S_ty) as (x, b, c, xe, sm):
        rt.start(*[w for row in workers for w in row])
        # Every FIFO's shim end, also where no task of this stream uses it
        # (merge streams use none of A, B, C; most streams no merge FIFO).
        ends = [(B_l3l2.prod(), 0)] + [(A_l3l2[col].prod(), col) for col in range(COLS)]
        ends += [(C_l2l3[col].cons(), col) for col in range(COLS)]
        ends += [(h, col) for col in MERGE_COLS for h in (m_in[col], m_out[col])]
        for h, col in ends:
            h.endpoint = RuntimeEndpoint(Tile(col, 0))
            rt._fifos.add(h)
        rt.inline_ops(write_core_params, [buf for row in rtps for buf in row])
        for row in barriers:
            for bar in row:
                rt.set_barrier(bar, 1)
        # Ends are made at each use, as the emitters did: a consumer end
        # made but never used would be left without an endpoint.
        handles = {("B", 0): B_l3l2.prod}
        for col in range(COLS):
            handles["A", col], handles["C", col] = A_l3l2[col].prod, C_l2l3[col].cons
        for col in MERGE_COLS:
            handles["M_IN", col], handles["M_OUT", col] = (lambda h=m_in[col]: h), (lambda h=m_out[col]: h)
        replay_schedule(rt, s, handles, {"x": x, "b": b, "c": c, "xe": xe, "s": sm})

    return Program(iron.get_current_device(), rt).resolve_program()


def build(out_dir, groups, wp, chunks, aie_kernels=None, b_l1_depth=2,
          slots=2, keep_prj=False, in_cin=0, classes="", prologue=0, narrow=0, epilogue=0,
          mat=0, srcs="", out_rs=0, add=0, stats=0, coef=0, coef_bwd=0, coef_slot=10, epi_dot=0, program="base",
          phase=0, merge=0, pool=0, split=0, kernel=0, maxp=0, fold=0, unfold=0, engines=""):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = stream_key(groups, wp, chunks, in_cin, classes, prologue, narrow, epilogue, mat, srcs, out_rs, add, stats, coef, coef_bwd, coef_slot, epi_dot, phase, merge, pool, split, kernel, maxp, fold, unfold)
    selection = select_window_program(engines, program)
    if selection is not None:
        key += "__" + selection.identity
    aie_kernels = aie_kernels or default_aie_kernels()
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device
    set_current_device(from_name("npu2", n_cols=None))
    design = conv3x3w.specialize(groups=groups, wp=wp, chunks=chunks, aie_kernels=aie_kernels,
                                 b_l1_depth=b_l1_depth, slots=slots, in_cin=in_cin,
                                 classes=classes, prologue=prologue, narrow=narrow, epilogue=epilogue,
                                 mat=mat, srcs=srcs, out_rs=out_rs, add=add, stats=stats, coef=coef, coef_bwd=coef_bwd,
                                 coef_slot=coef_slot, epi_dot=epi_dot, program=program, phase=phase, merge=merge, pool=pool,
                                 split=split, kernel=kernel, maxp=maxp, fold=fold, unfold=unfold, engines=engines)
    image = xclbin_name(program) if selection is None else f"conv3x3w-{selection.identity}.xclbin"
    return build_stream(design, out, key, image, keep_prj=keep_prj, selection=selection)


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
    ap.add_argument("--add", type=int, default=0, help="sum mode: number of sources")
    ap.add_argument("--stats", type=int, default=0, help="BatchNorm statistics of the output")
    ap.add_argument("--coef", type=int, default=0, help="BatchNorm coefficients: chunks")
    ap.add_argument("--coef-bwd", type=int, default=0, help="--coef for the BatchNorm backward")
    ap.add_argument("--coef-slot", type=int, default=10, help="--coef: consumer objects per chunk")
    ap.add_argument("--epi-dot", type=int, default=0, help="epilogue product sums against a second tensor")
    ap.add_argument("--phase", type=int, default=0, help="space to depth (stride 2): image height")
    ap.add_argument("--merge", type=int, default=0, help="depth to space of a stride-2 dX: image height")
    ap.add_argument("--pool", type=int, default=0, help="2x2 stride-2 max pool: image height")
    ap.add_argument("--split", type=int, default=0, help="space to depth for an upsample backward: image height")
    ap.add_argument("--kernel", type=int, default=0, help="4: the 4x4 stride-2 tap table (TAPS4); 2: 2x2 stride 2")
    ap.add_argument("--max", type=int, default=0, help="max mode: a max pool over the taps (fragment max)")
    ap.add_argument("--fold", type=int, default=0, help="global pool space to depth: image height")
    ap.add_argument("--unfold", type=int, default=0, help="its inverse broadcast: image height")
    ap.add_argument("--engines", default="", help="explicit engine set in catalogue order, joined by +")
    ap.add_argument("--program", default="base",
                    help="base, none, or the kept fragments joined by + (program_keeps)")
    a = ap.parse_args()
    if a.groups is None:
        a.wp, _, a.groups = geometry(a.batch, a.height, a.width)
    print(build(a.out, a.groups, a.wp, a.chunks, a.aie_kernels,
                a.b_l1_depth, a.slots, a.keep_prj, a.in_cin, a.classes, a.prologue, a.narrow, a.epilogue,
                a.mat, a.srcs, a.out_rs, a.add, a.stats, a.coef, a.coef_bwd, a.coef_slot, a.epi_dot, a.program,
                a.phase, a.merge, a.pool, a.split, a.kernel, a.max, a.fold, a.unfold, a.engines))


if __name__ == "__main__":
    main()
