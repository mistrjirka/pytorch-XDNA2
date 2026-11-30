"""Raw FP32 dW panels to one private, word-expanded logical array.

Each panel has affine ci and co axes. The word axis makes a strided co
or tap scatter legal without an unaligned or read-modify-write BF16 store.
The copy mover chains up to eight paired BDs per hardware command epoch.
"""
from copy_engine import CopyBlock, MAX_DIM, MAX_STEP, emit_copy_blocks
from dma_program import DmaFrame


def raw_blocks(src, target, panels):
    for s, d, co, ci, sx, dx, dy in panels:
        if not (0 < co <= 8 and 0 < ci <= MAX_DIM and s >= 0 and d >= 0 and min(sx, dx, dy) > 0):
            raise ValueError('invalid raw dW affine panel')
        # The outer stride may exceed the 20-bit field. Fall back to slices
        # only on that hardware bound; no per-element source records exist.
        cs = co if dy * 4 < MAX_STEP else 1
        xs = ci if max(sx, dx) * 4 < MAX_STEP else 1
        # Use a common row-major order for both axes of the wire.
        for c0 in range(0, co, cs):
            nco = min(cs, co-c0)
            for i0 in range(0, ci, xs):
                nci = min(xs, ci-i0)
                size = nci*nco*4
                rd = DmaFrame(src, size, 4*(s+i0*sx+c0), dimensions=((nci, 4*sx if nci>1 else 4), (4*nco, 1)))
                wr = DmaFrame(target, size, 4*(d+i0*dx+c0*dy), dimensions=(
                    (nci, 4*dx if nci>1 else 4), (nco, 4*dy if nco>1 else 4), (4, 1)))
                yield CopyBlock((rd,), (wr,), size)


def emit_raw_projection(program, dma, source, scratch, panels):
    # No worker or graph-wide source completion: the copy mover's final
    # S2MM token proves that this immutable scratch is fully written.
    emit_copy_blocks(program, dma, raw_blocks(source, scratch, panels), stage='copy')
