"""Assemble the window data path's worker from selected engines.

The conditionals below run in Python while generating the program. An omitted
engine contributes neither its loop nor its kernel calls to core code. Runtime
parameters still configure stages and shapes inside the selected engines.
"""
from aie.iron.controlflow import range_
from aie.dialects.arith import index_cast
from aie.ir import IndexType, IntegerType


# Worker argument order is retained for the compatibility builder.
WORKER_KERNELS = (
    "zero_kernel_bf16", "matmul_window", "prologue_window", "prologue_begin", "epilogue_half",
    "epilogue_begin", "epilogue_emit", "materialize_half", "stats_group", "stats_begin",
    "coef_chunk", "phase_unit", "pool_unit",
)


def create_window_worker(indices, window_rows, tap_classes, selection=None):
    def engine(name):
        return selection is None or name in selection.engines

    def fragment(name):
        return selection is None or name in selection.fragments

    tap_walk = engine("conv") or engine("max")
    transform = engine("sum") or engine("materialize")
    phase_pool = engine("phase") or engine("pool")

    def core_fn(in_a, in_b, out_c, zero, matmul, pro, pro0, epi, epi0, epi_out, matk, stat, stat0,
                coefk, phk, poolk, rtp, state, est, geo, barrier):
        barrier.wait_for_value(1)
        n_groups = rtp[0]
        n_epi = rtp[indices["EPI"]]
        n_mat, n_mat2, mat_r = rtp[indices["MAT"]], rtp[indices["MAT2"]], rtp[indices["MATR"]]
        # Leave the acquire-equal barrier ready for the next dispatch only
        # after loading this stage's parameters, matching the existing worker.
        barrier.release_with_value(1)
        if fragment("prologue") or phase_pool:
            pro0(state)
        if fragment("epilogue") or fragment("stats"):
            epi0(est)
        if fragment("stats"):
            for _ in range_(rtp[indices["STAT"]]):
                es = in_b.acquire(1)
                stat0(es, geo)
                in_b.release(1)
        if engine("coef"):
            for _ in range_(rtp[indices["COEFB"]]):
                es = in_b.acquire(1)
                for _ in range_(rtp[indices["COEF"]]):
                    elem = out_c.acquire(1)
                    win = in_a.acquire(1)
                    coefk(win, es, elem, rtp)
                    in_a.release(1)
                    out_c.release(1)
                in_b.release(1)

        def group_pass(elem, mode):
            for c in range_(tap_classes):
                for _ in range_(rtp[indices["COUNTS"] + c]):
                    win = in_a.acquire(1)
                    if fragment("prologue"):
                        for _ in range_(rtp[indices["NPRO"] + c]):
                            es = in_b.acquire(1)
                            pro(win, es, rtp, state)
                            in_b.release(1)
                    for tap in range_(rtp[indices["NTAPS"] + c]):
                        eb = in_b.acquire(1)
                        matmul(win, eb, elem, rtp[index_cast(IndexType.get(), rtp[indices["TBASE"] + c]) + tap], mode)
                        in_b.release(1)
                    in_a.release(1)

        if tap_walk:
            for _ in range_(n_groups):
                elem_out = out_c.acquire(1)
                zero(elem_out)
                for ps in range_(rtp[indices["NPASS"]]):
                    group_pass(elem_out, rtp[indices["MODE"] + ps])
                if fragment("epilogue"):
                    for _ in range_(n_epi):
                        win = in_a.acquire(1)
                        es = in_b.acquire(1)
                        epi(win, es, elem_out, 0, 0, 0, rtp, est)
                        epi(win, es, elem_out, 1, window_rows // 2, 0, rtp, est)
                        in_a.release(1)
                        for _ in range_(rtp[indices["EPID"]]):
                            wz = in_a.acquire(1)
                            epi(wz, es, elem_out, 0, 0, 1, rtp, est)
                            epi(wz, es, elem_out, 1, window_rows // 2, 1, rtp, est)
                            in_a.release(1)
                        in_b.release(1)
                if fragment("stats"):
                    for _ in range_(rtp[indices["STAT"]]):
                        stat(elem_out, rtp, est, geo)
                out_c.release(1)
        if fragment("epilogue"):
            for _ in range_(n_epi):
                elem_out = out_c.acquire(1)
                epi_out(elem_out, est)
                out_c.release(1)
        if fragment("stats"):
            for _ in range_(rtp[indices["STAT"]]):
                elem_out = out_c.acquire(1)
                epi_out(elem_out, est)
                out_c.release(1)
        if transform:
            for _ in range_(n_mat):
                elem = out_c.acquire(1)
                for hh in range_(n_mat2):
                    for sj in range_(rtp[indices["MSRC"]]):
                        win = in_a.acquire(1)
                        if fragment("prologue"):
                            for _ in range_(rtp[indices["PRO"]]):
                                es = in_b.acquire(1)
                                pro(win, es, rtp, state)
                                in_b.release(1)
                        matk(win, elem, index_cast(IntegerType.get_signless(32), hh), mat_r,
                             index_cast(IntegerType.get_signless(32), sj), rtp[indices["MINNER"]])
                        in_a.release(1)
                out_c.release(1)
        if tap_walk or transform or engine("coef") or phase_pool:
            # A sum without a prologue drops one dummy B object: the static
            # broadcast routing still needs a producer in that stream.
            for _ in range_(rtp[indices["BDROP"]]):
                in_b.acquire(1)
                in_b.release(1)
        if phase_pool:
            for _ in range_(rtp[indices["PCH"]]):
                es = in_b.acquire(1)
                for _ in range_(rtp[indices["PIT"]]):
                    elem = out_c.acquire(1)
                    for wi in range_(rtp[indices["PNW"]]):
                        win = in_a.acquire(1)
                        w32 = index_cast(IntegerType.get_signless(32), wi)
                        if engine("phase"):
                            phk(win, es, elem, rtp, state, w32)
                        if engine("pool"):
                            poolk(win, es, elem, rtp, state, w32)
                        in_a.release(1)
                    out_c.release(1)
                in_b.release(1)

    return core_fn
