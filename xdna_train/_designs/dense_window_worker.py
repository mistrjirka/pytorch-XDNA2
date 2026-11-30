"""Counted dense mode of the window core (same A/B/C ports and arena).

RTP[0] is -1 for dense (legacy group counts are nonnegative); RTP[1:6]
are groups, output blocks, reduction chunks, bias (0/1), and the core's
valid row count in the last group. Every other group owns 32 valid rows.
"""
from dense_window_layout import M


def emit_dense_window(x, weights, output, fixed_a, kernels, rtp):
    from aie.dialects import arith
    from aie.iron.controlflow import range_
    from aie.ir import IntegerType

    i32 = IntegerType.get_signless(32)
    zero, one, full = (arith.constant(i32, n) for n in (0, 1, M))
    groups, blocks, chunks, bias, tail = (rtp[i] for i in range(1, 6))
    last = arith.subi(groups, one)
    for _ in range_(blocks):
        for group in range_(groups):
            valid = arith.select(arith.cmpi(arith.CmpIPredicate.eq, arith.index_cast(i32, group), last), tail, full)
            c = output.acquire(1)
            kernels['dense_window_zero'](c)
            for _ in range_(chunks):
                a = x.acquire(1)
                b = weights.acquire(1)
                kernels['dense_window_mac'](a, b, c, zero)
                weights.release(1)
                x.release(1)
            for _ in range_(bias):
                b = weights.acquire(1)
                # ones=1 synthesizes its entire A operand. Pass the fixed
                # window address, but consume no frame or lock from the X FIFO.
                kernels['dense_window_mac'](fixed_a, b, c, one)
                weights.release(1)
            kernels['dense_window_narrow'](c, valid)
            output.release(1)


def dispatch_window_mode(rtp, dense, ordinary):
    """Only mixed images need a runtime branch. Ordinary RTP words alias
    dense fields, so do not even enter the inactive mode's setup code."""
    from aie.dialects import arith, scf
    from aie.ir import InsertionPoint, IntegerType

    cond = arith.cmpi(arith.CmpIPredicate.eq, rtp[0], arith.constant(IntegerType.get_signless(32), -1))
    branch = scf.IfOp(cond, has_else=True)
    with InsertionPoint(branch.then_block):
        dense()
        scf.yield_([])
    with InsertionPoint(branch.else_block):
        ordinary()
        scf.yield_([])
