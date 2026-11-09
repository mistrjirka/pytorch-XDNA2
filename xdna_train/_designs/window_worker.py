"""Assemble the window data path's worker from selected engines and fragments.

The conditionals below run in Python while generating the program. An omitted
engine contributes neither its loop nor its kernel calls to core code. Runtime
parameters still configure stages and shapes inside the selected engines.
Stage order is the instruction order of the existing worker.
"""
from dataclasses import replace

from window_fragments import InputPrologue, OutputStatistics, TileEpilogue, WindowPorts


# Worker argument order is retained for the compatibility builder.
WORKER_KERNELS = (
    "zero_kernel_bf16", "matmul_window", "prologue_window", "prologue_begin", "epilogue_half",
    "epilogue_begin", "epilogue_emit", "materialize_half", "stats_group", "stats_begin",
    "coef_chunk", "phase_unit", "pool_unit", "combine_half", "max_mask",
)


def emit_coefficients(ports, coefficients):
    """BatchNorm coefficients from gathered sums into consumer B objects."""
    from aie.iron.controlflow import range_

    for _ in range_(ports.field("COEFB")):
        params = ports.objects.acquire(1)
        for _ in range_(ports.field("COEF")):
            tile = ports.tiles.acquire(1)
            window = ports.windows.acquire(1)
            coefficients(window, params, tile, ports.rtp)
            ports.windows.release(1)
            ports.tiles.release(1)
        ports.objects.release(1)


def emit_tap_walk(ports, zero, matmul, groups, tap_classes, prologue=None, epilogue=None,
                  epilogue_count=None, statistics=None, finish=None):
    """Convolution (or max) over tap classes, per output tile."""
    from aie.dialects.arith import index_cast
    from aie.iron.controlflow import range_
    from aie.ir import IndexType

    def tap_pass(tile, mode):
        for c in range_(tap_classes):
            for _ in range_(ports.field("COUNTS", c)):
                window = ports.windows.acquire(1)
                if prologue is not None:
                    prologue.apply(window, ports.field("NPRO", c))
                for tap in range_(ports.field("NTAPS", c)):
                    weights = ports.objects.acquire(1)
                    offset = ports.rtp[index_cast(IndexType.get(), ports.field("TBASE", c)) + tap]
                    matmul(window, weights, tile, offset, mode)
                    ports.objects.release(1)
                ports.windows.release(1)

    for _ in range_(groups):
        tile = ports.tiles.acquire(1)
        zero(tile)
        for ps in range_(ports.field("NPASS")):
            tap_pass(tile, ports.field("MODE", ps))
        if finish is not None:
            finish(tile)
        if epilogue is not None:
            epilogue.apply(tile, epilogue_count)
        if statistics is not None:
            statistics.apply(tile)
        ports.tiles.release(1)


def emit_window_transform(ports, materialize, tiles, halves, row, prologue=None, combine=False, statistics=None):
    """Sum, combine or materialize source windows into output tiles. With
    `combine` the kernel is combine_half and takes the sources' operations.
    `statistics` sums each finished tile (a loss reduction) unless the tile
    outputs wrapper (exports) does that at its release."""
    from aie.dialects.arith import index_cast
    from aie.iron.controlflow import range_
    from aie.ir import IntegerType

    i32 = IntegerType.get_signless(32)
    for _ in range_(tiles):
        tile = ports.tiles.acquire(1)
        for hh in range_(halves):
            for sj in range_(ports.field("MSRC")):
                window = ports.windows.acquire(1)
                if prologue is not None:
                    prologue.apply(window, ports.field("PRO"))
                operations = (ports.field("COMB"),) if combine else ()
                materialize(window, tile, index_cast(i32, hh), row, index_cast(i32, sj), ports.field("MINNER"),
                            *operations)
                ports.windows.release(1)
        if statistics is not None:
            statistics.apply(tile)
        ports.tiles.release(1)


def emit_dummy_objects(ports):
    # A sum without a prologue drops one dummy B object: the static
    # broadcast routing still needs a producer in that stream.
    from aie.iron.controlflow import range_

    for _ in range_(ports.field("BDROP")):
        ports.objects.acquire(1)
        ports.objects.release(1)


def emit_phase_units(ports, state, phase=None, pool=None):
    """Older fallback engines with affine/activation built in."""
    from aie.dialects.arith import index_cast
    from aie.iron.controlflow import range_
    from aie.ir import IntegerType

    for _ in range_(ports.field("PCH")):
        params = ports.objects.acquire(1)
        for _ in range_(ports.field("PIT")):
            tile = ports.tiles.acquire(1)
            for wi in range_(ports.field("PNW")):
                window = ports.windows.acquire(1)
                w32 = index_cast(IntegerType.get_signless(32), wi)
                if phase is not None:
                    phase(window, params, tile, ports.rtp, state, w32)
                if pool is not None:
                    pool(window, params, tile, ports.rtp, state, w32)
                ports.windows.release(1)
            ports.tiles.release(1)
        ports.objects.release(1)


def create_window_worker(indices, window_rows, tap_classes, selection=None):
    def engine(name):
        return selection is None or name in selection.engines

    def fragment(name):
        return selection is None or name in selection.fragments

    tap_walk = engine("conv") or engine("max")
    transform = engine("sum") or engine("materialize") or engine("combine")
    # Compatibility programs (no selection) keep materialize_half.
    combine = selection is not None and "combine" in selection.engines
    phase_pool = engine("phase") or engine("pool")

    def core_fn(in_a, in_b, out_c, zero, matmul, pro, pro0, epi, epi0, epi_out, matk, stat, stat0,
                coefk, phk, poolk, combk, maskk, rtp, state, est, geo, barrier, outputs=None):
        # `outputs` (window_output.OutputAttachment) wraps only the producer
        # tile ports. Sum tails, coefficients, dummy objects and phase/pool
        # keep the raw ports, so they never consume an export parameter object.
        # Without it the generated code is unchanged.
        ports = WindowPorts(in_a, in_b, out_c, rtp, indices)
        prologue = InputPrologue(ports, pro, state) if fragment("prologue") else None
        epilogue = TileEpilogue(ports, epi, epi_out, est, window_rows) if fragment("epilogue") else None
        # Conv statistics (stats) and sum statistics (reduce, selected
        # programs only) share one accumulator; each engine loop calls it only
        # with its own fragment, so an image without a mean keeps its code.
        reduce = selection is not None and "reduce" in selection.fragments
        statistics = OutputStatistics(ports, stat0, stat, epi_out, est, geo) if fragment("stats") or reduce else None
        tap_statistics = statistics if fragment("stats") else None
        sum_statistics = statistics if reduce else None

        barrier.wait_for_value(1)
        n_groups = rtp[0]
        n_epi = ports.field("EPI")
        n_mat, n_mat2, mat_r = ports.field("MAT"), ports.field("MAT2"), ports.field("MATR")
        # Leave the acquire-equal barrier ready for the next dispatch only
        # after loading this stage's parameters, matching the existing worker.
        barrier.release_with_value(1)
        # Prologue and phase/pool engines share one state initializer, and
        # epilogue and statistics share one sum buffer.
        if prologue is not None or phase_pool:
            pro0(state)
        # Max tiles: zero the padding rows (geometry from the prologue).
        # Selected programs only (compatibility programs keep their code).
        masked = selection is not None and "max" in selection.engines and prologue is not None
        finish = (lambda tile: maskk(tile, rtp, state)) if masked else None
        if epilogue is not None or statistics is not None:
            epi0(est)
        if statistics is not None:
            statistics.load()
        if outputs is not None:
            outputs.initialize()
        if engine("coef"):
            emit_coefficients(ports, coefk)
        tap_outputs = None
        if tap_walk and outputs is not None:
            # The wrapper applies the legacy epilogue and statistics itself,
            # after it decodes the tile's parameter object.
            tap_outputs = outputs.producer(ports, epilogue, tap_statistics)
            emit_tap_walk(replace(ports, tiles=tap_outputs), zero, matmul, n_groups, tap_classes, prologue, finish=finish)
        elif tap_walk:
            emit_tap_walk(ports, zero, matmul, n_groups, tap_classes, prologue, epilogue, n_epi, tap_statistics, finish)
        if epilogue is not None:
            # Exports leave no channel sums. The wrapper drains only after a
            # legacy action, which the host keeps uniform within one stage.
            if tap_outputs is not None:
                tap_outputs.drain_epilogue(n_epi)
            else:
                epilogue.drain(n_epi)
        if statistics is not None and not reduce:
            statistics.drain()
        if transform:
            # The tile outputs wrapper sums a tile at its release; a plain
            # transform sums it itself.
            transform_ports = ports if outputs is None else replace(ports, tiles=outputs.producer(ports, None, sum_statistics))
            emit_window_transform(transform_ports, combk if combine else matk, n_mat, n_mat2, mat_r, prologue,
                                  combine, sum_statistics if outputs is None else None)
        if statistics is not None and reduce:
            # After both engines: a conv stream runs no transform tiles, a
            # sum stream no tap groups. Without reduce the drain stays before
            # the transform (those images keep their code).
            statistics.drain()
        if tap_walk or transform or engine("coef") or phase_pool:
            emit_dummy_objects(ports)
        if phase_pool:
            emit_phase_units(ports, state, phk if engine("phase") else None, poolk if engine("pool") else None)

    return core_fn
