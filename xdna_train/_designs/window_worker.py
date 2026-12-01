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
    "coef_chunk", "phase_unit", "pool_unit", "combine_half", "max_mask", "bn_dx_tile",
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


def emit_spatial_windows(windows, weights, tiles, kernels, rtp):
    from aie.dialects.arith import index_cast
    from aie.iron.controlflow import range_
    from aie.ir import IntegerType

    i32 = IntegerType.get_signless(32)
    biased='spatial_window_bias' in kernels
    zero=kernels['zero_spatial_bias_tile' if biased else 'zero_spatial_tile']
    mac=kernels['spatial_window_bias_mac' if biased else 'spatial_window_mac']
    for band in range_(rtp[0]):
        tile = tiles.acquire(1)
        window = windows.acquire(1)
        zero(tile)
        for tap in range_(rtp[10]*rtp[10]):
            coefficient = weights.acquire(1)
            mac(window, coefficient, tile, index_cast(i32,tap), rtp, index_cast(i32,band))
            weights.release(1)
        if 'spatial_window_bias' in kernels:
            bias = weights.acquire(1)
            kernels['spatial_window_bias'](window,bias,tile,rtp)
            weights.release(1)
        windows.release(1)
        tiles.release(1)


def emit_tap_walk(ports, zero, matmul, groups, tap_classes, prologue=None, epilogue=None,
                  epilogue_count=None, statistics=None, finish=None, *, carry=None,
                  count_override=None, ordinary_count=None, release=None):
    """Convolution (or max) over tap classes, per output tile."""
    from aie.dialects.arith import index_cast, select
    from aie.iron.controlflow import range_
    from aie.ir import IndexType

    def tap_pass(tile, mode):
        for c in range_(tap_classes):
            count = ports.field("COUNTS", c)
            if count_override is not None:
                phased, phase_count = count_override
                count = select(phased, phase_count, count)
            for _ in range_(count):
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
        if carry is not None:
            from aie.dialects import scf
            from aie.ir import InsertionPoint
            branch = scf.IfOp(carry, has_else=True)
            with InsertionPoint(branch.then_block):
                old = ports.windows.acquire(1)
                for row in range_(64):
                    for channel in range_(64):
                        tile[row, channel] = old[2*row, channel]
                        tile[row, channel+64] = old[2*row+1, channel]
                ports.windows.release(1)
                scf.yield_([])
            with InsertionPoint(branch.else_block):
                zero(tile)
                scf.yield_([])
        else:
            zero(tile)
        for ps in range_(ports.field("NPASS")):
            tap_pass(tile, ports.field("MODE", ps))
        if finish is not None:
            if ordinary_count is None:
                finish(tile)
            else:
                for _ in range_(ordinary_count):
                    finish(tile)
        if epilogue is not None:
            epilogue.apply(tile, epilogue_count)
        if statistics is not None:
            if ordinary_count is None:
                statistics.apply(tile)
            else:
                for _ in range_(ordinary_count):
                    statistics.apply(tile)
        if release is None:
            ports.tiles.release(1)
        else:
            release(tile)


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
                coefk, phk, poolk, combk, maskk, bn_dx, rtp, state, est, geo, barrier, outputs=None):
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
        bias_tail = selection is not None and "bn_bias" in selection.fragments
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
        # Block-major replay: one template walks every output block,
        # resetting the core state and draining per block. A non-replayed
        # stream runs one identical iteration, in the same order.
        # Max tiles: zero the padding rows (geometry from the prologue).
        # Selected programs only (compatibility programs keep their code).
        masked = selection is not None and "max" in selection.engines and prologue is not None
        finish = (lambda tile: maskk(tile, rtp, state)) if masked else None
        def ordinary_taps(groups):
            if outputs is None:
                emit_tap_walk(ports, zero, matmul, groups, tap_classes, prologue, epilogue, n_epi,
                              tap_statistics, finish)
                if epilogue is not None:
                    epilogue.drain(n_epi)
            else:
                # Only the ordinary dispatch decodes tile attachment parameters.
                tap_outputs = outputs.producer(ports, epilogue, tap_statistics)
                emit_tap_walk(replace(ports, tiles=tap_outputs), zero, matmul, groups, tap_classes, prologue,
                              finish=finish)
                tap_outputs.drain_epilogue(n_epi)

        def tap_hardware_phases(groups):
            # Hardware phases are fed by the three role templates; SRAM C is
            # restored verbatim only from phase 1 onward.
            from aie.dialects import arith, scf
            from aie.extras.dialects.arith import constant, index_cast
            from aie.ir import InsertionPoint, IntegerType
            from aie.iron.controlflow import range_

            i32 = IntegerType.get_signless(32)
            zero_i, one = constant(0,i32), constant(1,i32)
            phases = ports.field('PHASES')
            phased = arith.cmpi(arith.CmpIPredicate.sgt, phases, one)
            phase_count = arith.select(phased, phases, one)
            classes = arith.select(phased, one, constant(tap_classes, i32))
            ordinary = arith.select(phased, zero_i, one)
            phase_reset = arith.select(phased, one, zero_i)
            tap_outputs = None if outputs is None else outputs.producer(ports, epilogue, tap_statistics)

            def release(tile):
                # Both routes acquire C in the same place. Only the tagged
                # ordinary route consumes a control B before a saved A.
                branch = scf.IfOp(phased, has_else=True)
                with InsertionPoint(branch.then_block):
                    ports.tiles.release(1)
                    scf.yield_([])
                with InsertionPoint(branch.else_block):
                    tap_outputs.tile = tile
                    tap_outputs.release(1)
                    scf.yield_([])

            for phase in range_(phase_count):
                if prologue is not None:
                    for _ in range_(phase_reset):
                        pro0(state)
                p = index_cast(phase, to=i32)
                final = arith.cmpi(arith.CmpIPredicate.eq, p+one, phase_count)
                restore = arith.cmpi(arith.CmpIPredicate.ne, p, zero_i)
                epi_count = arith.select(final, n_epi, zero_i)
                if tap_outputs is not None:
                    epi_count = arith.select(phased, epi_count, zero_i)
                count = arith.select(final, ports.field('CARRY'), ports.field('COUNTS', 0))
                emit_tap_walk(ports, zero, matmul, groups, classes, prologue, epilogue, epi_count,
                              statistics=tap_statistics if tap_outputs is None else None, finish=finish,
                              carry=restore, count_override=(phased, count), ordinary_count=ordinary,
                              release=release if tap_outputs is not None else None)
            drain_count = n_epi
            if tap_outputs is not None:
                tagged_legacy = arith.cmpi(arith.CmpIPredicate.ne, tap_outputs.control[0], zero_i)
                drain_count = arith.select(arith.ori(phased, tagged_legacy), n_epi, zero_i)
            epilogue.drain(drain_count)
        def ordinary_statistics(action):
            if bn_dx is None:
                action()
                return
            from aie.dialects import arith, scf
            from aie.extras.dialects.arith import constant
            from aie.ir import InsertionPoint, IntegerType
            plain = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, ports.field('COMB'),
                                       constant(1 << 16, IntegerType.get_signless(32))),has_else=False)
            with InsertionPoint(plain.then_block):
                action()
                scf.yield_([])

        # One block's passes in issue order. A non-replayed stream calls
        # this once with every group; a replayed est stream calls it per
        # block (same order, reset state, per-block drains).
        def block_body(groups):
            # Prologue and phase/pool engines share one state initializer,
            # and epilogue and statistics share one sum buffer.
            if prologue is not None or phase_pool:
                pro0(state)
            if epilogue is not None or statistics is not None or bias_tail:
                epi0(est)
            if statistics is not None:
                ordinary_statistics(statistics.load)
            if engine("coef"):
                emit_coefficients(ports, coefk)
            tap_phase(groups)
            if transform:
                # The tile outputs wrapper sums a tile at its release; a plain
                # transform sums it itself.
                transform_ports = ports if outputs is None else replace(ports, tiles=outputs.producer(ports, None, sum_statistics))
                def ordinary_transform():
                    emit_window_transform(transform_ports, combk if combine else matk, n_mat, n_mat2, mat_r, prologue,
                                          combine, sum_statistics if outputs is None else None)

                if bn_dx is None:
                    ordinary_transform()
                else:
                    # Same two A/B feeds and C drain as the identity sum.
                    # C temporarily holds the first, already-BF16 operand.
                    from aie.dialects import arith, scf
                    from aie.extras.dialects.arith import constant
                    from aie.ir import InsertionPoint, IntegerType
                    from aie.iron.controlflow import range_
                    i32 = IntegerType.get_signless(32)
                    stable = arith.cmpi(arith.CmpIPredicate.eq, ports.field('COMB'), constant(1 << 16, i32))
                    branch = scf.IfOp(stable, has_else=True)
                    with InsertionPoint(branch.then_block):
                        collect = ports.field('STAT') if bias_tail else zero_i
                        for index in range_(n_mat):
                            tile = ports.tiles.acquire(1)
                            for source in range_(2):
                                window = ports.windows.acquire(1)
                                params = ports.objects.acquire(1)
                                bn_dx(window, params, tile, rtp, arith.index_cast(i32, index), arith.index_cast(i32, source), est, collect)
                                ports.objects.release(1)
                                ports.windows.release(1)
                            ports.tiles.release(1)
                        if bias_tail:
                            from window_fragments import _drain_sums
                            _drain_sums(ports, epi_out, est, collect)
                        scf.yield_([])
                    with InsertionPoint(branch.else_block):
                        ordinary_transform()
                        scf.yield_([])
            if statistics is not None and reduce:
                # After both engines: a conv stream runs no transform tiles, a
                # sum stream no tap groups. Without reduce the drain stays before
                # the transform (those images keep their code).
                ordinary_statistics(statistics.drain)
            if tap_walk or transform or engine("coef") or phase_pool:
                emit_dummy_objects(ports)
        def tap_phase(groups):
            if tap_walk:
                if selection is not None and epilogue is not None and 'PHASES' in indices:
                    tap_hardware_phases(groups)
                else:
                    ordinary_taps(groups)
            elif epilogue is not None:
                epilogue.drain(n_epi)
            if statistics is not None and not reduce:
                ordinary_statistics(statistics.drain)
        if phase_pool:
            phase_body = lambda: emit_phase_units(ports, state, phk if engine("phase") else None, poolk if engine("pool") else None)
        else:
            phase_body = lambda: None
        if outputs is not None:
            outputs.initialize()
        # Compatibility programs (selection None) keep their exact code
        # (no replay there: RTP_BLOCK_GROUPS stays 0).
        if selection is None:
            block_body(n_groups)
        else:
            # Replay mode belongs to the stream, not the selected image:
            # both tap and transform loops can be compiled into one worker.
            # A positive BLOCK is a tap loop stride, a negative BLOCK
            # encodes a transform/coef block count with zero tap work.
            from aie.dialects import arith
            from aie.extras.dialects.arith import constant
            from aie.ir import IntegerType
            from aie.iron.controlflow import range_
            i32 = IntegerType.get_signless(32)
            zero_i, one_i = constant(0, i32), constant(1, i32)
            block = ports.field("BLOCK")
            tap_replay = arith.cmpi(arith.CmpIPredicate.sgt, block, zero_i)
            transform_replay = arith.cmpi(arith.CmpIPredicate.slt, block, zero_i)
            total = arith.select(tap_replay, n_groups,
                                 arith.select(transform_replay, arith.subi(zero_i, block), one_i))
            step = arith.select(tap_replay, block, one_i)
            per = arith.select(tap_replay, block, n_groups)
            for _ in range_(0, total, step):
                block_body(per)
        phase_body()

    return core_fn
