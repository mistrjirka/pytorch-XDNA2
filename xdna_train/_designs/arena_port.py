"""Typed, bounded core views over shared byte storage.

The DMA descriptors and the core cursor must start at slot zero together.
Do not admit the next stage's inputs or output acquires until the previous
stage fully drains. Cursor resets alone do not provide that barrier.
When depths change, also restore free-lock counts before starting the next input.
Gate a new dispatch before any output acquire: an engine can acquire output
before input and overwrite the previous dispatch's still-draining storage.
"""
from stage_storage import FramePlacement, StorageType


def validate_arena_frame(arena, placement):
    if len(arena.type.shape) != 1 or str(arena.type.element_type) != "i8":
        raise ValueError("a frame arena must be a one-dimensional byte buffer")
    if placement.end > arena.type.shape[0]:
        raise ValueError("frame extends past its arena")


def frame_view(arena, placement: FramePlacement, slot=0):
    from aie.dialects.memref import ViewOp
    from aie.extras.dialects.arith import constant, index_cast
    from aie.extras.dialects import memref  # registers typed memref value wrappers
    from aie.ir import IndexType, MemRefType, Type

    validate_arena_frame(arena, placement)
    frame = placement.frame
    if type(slot) is int:
        offset = constant(placement.slot_offset(slot), index=True)
    else:
        offset = index_cast(slot * frame.stride + placement.offset, to=IndexType.get())
    if frame.dtype == StorageType.BFP8:
        from aie.dialects.aiex import v8bfp16ebs8
        element = v8bfp16ebs8.get()
    else:
        element = Type.parse(frame.dtype.value[0])
    return ViewOp(MemRefType.get(frame.shape, element), arena.result, offset, []).result


class ArenaPort:
    def __init__(self, arena, placement: FramePlacement, acquire_lock, release_lock, cursor, cursor_index, *, depth=None):
        validate_arena_frame(arena, placement)
        if placement.frame.frame_bytes % 4 or placement.frame.frame_bytes < 4:
            raise ValueError("DMA frames must contain a whole number of 32-bit words")
        if len(cursor.type.shape) != 1 or str(cursor.type.element_type) != "i32":
            raise ValueError("frame cursors must be a one-dimensional i32 buffer")
        if type(cursor_index) is not int or not 0 <= cursor_index < cursor.type.shape[0]:
            raise ValueError("frame cursor is outside its buffer")
        self.arena, self.placement = arena, placement
        self.acquire_lock, self.release_lock = acquire_lock, release_lock
        self.cursor, self.cursor_index = cursor, cursor_index
        self.depth = placement.frame.depth if depth is None else depth

    def reset(self):
        self.cursor[self.cursor_index] = 0

    def acquire(self, count):
        if type(count) is not int or count != 1:
            raise ValueError("arena ports acquire one frame at a time")
        self.wait()
        return self.current()

    def wait(self):
        """Take the next frame's lock without a view, for a conditional acquire
        whose view is used by one call site after the condition."""
        from aie.dialects.aie import LockAction, use_lock
        use_lock(self.acquire_lock, LockAction.AcquireGreaterEqual, value=1)

    def current(self):
        """The cursor's frame. Unlocked unless wait() or acquire() ran for it."""
        return frame_view(self.arena, self.placement, self.cursor[self.cursor_index])

    def release(self, count):
        from aie.dialects.aie import LockAction, use_lock
        if type(count) is not int or count != 1:
            raise ValueError("arena ports release one frame at a time")
        from aie.dialects.arith import select
        from aie.extras.dialects.arith import constant
        from aie.ir import IntegerType
        # Compare and reset, not `% depth`: Peano lowers the remainder to a
        # __modsi3 call at every release site, and core code is the limit.
        following = self.cursor[self.cursor_index] + 1
        self.cursor[self.cursor_index] = select(following < self.depth, following,
                                                constant(0, IntegerType.get_signless(32)))
        use_lock(self.release_lock, LockAction.Release, value=1)
