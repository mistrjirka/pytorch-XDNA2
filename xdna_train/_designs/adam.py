"""adam: an Adam / AdamW step of one parameter's state on XDNA2 (plan step 5,
the optimizer engine).

A parameter's state lives on the NPU in chunks of 1024 values, each chunk
[G fp32 | P bf16 | M bf16 | V bf16] (10 KB): the step's gradient, the
parameter, the two moments.  Elementwise, so the order of the values inside
the state is the producer's (the dW program's tile order): no layout change
between the dW and the optimizer.  The step reads every chunk and writes
P, M, V back in place (the backend passes the same buffer as S and O).

The chunks are dealt round-robin: round r gives core (col, row) chunk
32 r + 4 col + row.  Per column one fill task per <= 64 rounds (shim
iteration limit) streams 4 consecutive chunks per round to its memtile,
split to the 4 cores; the outputs join back the same way.  The step's
scalars (adam_kernel.cc PRM_*) are a 32-byte object read once per dispatch
and broadcast to every core: they change every step (bias corrections,
schedules), so they are data, not part of the instruction stream.

Build: python adam.py --out DIR --chunks N   (N a multiple of 32; writes
DIR/adam.xclbin + DIR/<key>.bin)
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
MAX_ITER = 64            # shim BD iteration counter limit
RTP_LEN = 4


def stream_key(chunks):
    return f"n{chunks}"


def default_aie_kernels():
    import aie
    return str(Path(aie.__file__).resolve().parents[2] / "include" / "aie_kernels")


@iron.jit(aiecc_flags=["--dynamic-objFifos", "--alloc-scheme=basic-sequential"])
def adam(S: In, P: In, O: Out, *, chunks: CompileTime[int] = 32, aie_kernels: CompileTime[str] = ""):
    assert chunks % CORES == 0 and chunks > 0
    rounds = chunks // CORES

    in_l2_ty = np.ndarray[(ROWS * IN_OBJ,), np.dtype[bfloat16]]
    in_l1_ty = np.ndarray[(IN_OBJ,), np.dtype[bfloat16]]
    out_l2_ty = np.ndarray[(ROWS * OUT_OBJ,), np.dtype[bfloat16]]
    out_l1_ty = np.ndarray[(OUT_OBJ,), np.dtype[bfloat16]]
    prm_ty = np.ndarray[(PRM,), np.dtype[np.float32]]
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]

    step = ExternalFunction("adam_chunk", source_file=str(KERNEL_SRC),
                            arg_types=[in_l1_ty, out_l1_ty, prm_ty],
                            compile_flags=[f"-I{aie_kernels}"], use_chess=False)

    s_l3, s_l1, o_l3, o_l1 = [], [], [], []
    for col in range(COLS):
        s = ObjectFifo(in_l2_ty, name=f"S_L3L2_{col}", depth=2)
        s_l3.append(s)
        s_l1.append(s.cons().split(tile=Tile(col, 1), offsets=[row * IN_OBJ for row in range(ROWS)],
                                   obj_types=[in_l1_ty] * ROWS, names=[f"S_L2L1_{col}_{row}" for row in range(ROWS)],
                                   depths=[2] * ROWS))
        o = ObjectFifo(out_l2_ty, name=f"O_L2L3_{col}", depth=2)
        o_l3.append(o)
        o_l1.append(o.prod().join([row * OUT_OBJ for row in range(ROWS)], tile=Tile(col, 1),
                                  obj_types=[out_l1_ty] * ROWS, names=[f"O_L1L2_{col}_{row}" for row in range(ROWS)],
                                  depths=[2] * ROWS))
    p_l3 = ObjectFifo(prm_ty, name="P_L3L2", depth=1)
    p_l1 = p_l3.cons().forward(tile=Tile(0, 1), obj_type=prm_ty, name="P_L2L1", depth=1)

    rtps = [[Buffer(rtp_ty, name=f"rtp_{col}_{row}", initial_value=np.zeros(RTP_LEN, np.int32),
                    use_write_rtp=True) for row in range(ROWS)] for col in range(COLS)]
    barriers = [[WorkerRuntimeBarrier() for _ in range(ROWS)] for _ in range(COLS)]

    def core_fn(in_s, out_o, in_p, step_k, rtp, barrier):
        # wait_for_value leaves the lock set: release so the next dispatch
        # waits for its own parameters.
        barrier.wait_for_value(1)
        n = rtp[0]
        barrier.release_with_value(1)
        prm = in_p.acquire(1)
        for _ in range_(n):
            a = in_s.acquire(1)
            o = out_o.acquire(1)
            step_k(a, o, prm)
            in_s.release(1)
            out_o.release(1)
        in_p.release(1)

    workers = [Worker(core_fn, [s_l1[col][row].cons(), o_l1[col][row].prod(), p_l1.cons(), step,
                                rtps[col][row], barriers[col][row]],
                      tile=Tile(col, 2 + row), stack_size=0x2000)  # the inline float math spills (0xA00 overflowed into the objects)
               for col in range(COLS) for row in range(ROWS)]

    s_elems = chunks * IN_OBJ
    S_ty = np.ndarray[(s_elems,), np.dtype[bfloat16]]
    P_ty = np.ndarray[(PRM,), np.dtype[np.float32]]

    def write_params(*bufs):
        for buf in bufs:
            buf[0] = rounds

    rt = Runtime()
    with rt.sequence(S_ty, P_ty, S_ty) as (s, p, o):
        rt.start(*workers)
        rt.inline_ops(write_params, [b for col in rtps for b in col])
        for col in barriers:
            for bar in col:
                rt.set_barrier(bar, 1)
        tg = rt.task_group()
        rt.fill(p_l3.prod(), p, tap=TensorAccessPattern((PRM,), 0, [1, 1, 1, PRM], [0, 0, 0, 1]),
                task_group=tg, wait=False, tile=Tile(0, 0))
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

    return Program(iron.get_current_device(), rt).resolve_program()


def build(out_dir, chunks, aie_kernels=None, keep_prj=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key = stream_key(chunks)
    tmp_x = out / f".{key}.xclbin.tmp"
    tmp_i = out / f".{key}.bin.tmp"
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device
    set_current_device(from_name("npu2", n_cols=None))
    adam.specialize(chunks=chunks, aie_kernels=aie_kernels or default_aie_kernels()).compile(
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
    ap.add_argument("--aie-kernels", default=None)
    ap.add_argument("--keep-prj", action="store_true")
    a = ap.parse_args()
    print(build(a.out, a.chunks, a.aie_kernels, a.keep_prj))


if __name__ == "__main__":
    main()
