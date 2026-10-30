"""Runtime DMA tasks with explicit XDNA2 resource ownership.

The caller supplies terminal shim drains covering every retired task. Queue
accounting and ownership do not prove that dataflow dependency by themselves.
One instance must own every DMA descriptor in its program. Do not mix it
with independently allocated static FIFO chains. All numerical kernels and
their buffer layouts remain outside this module.
"""
from dataclasses import dataclass
from math import prod

from dma_resources import (DmaChannel, DmaDirection, DmaLease, DmaOverflow,
                           DmaResources, memtile_queue_command, queue_command)
from stage_storage import require_integer


@dataclass(frozen=True)
class DmaLocks:
    acquire: object
    release: object
    acquire_value: int = 1
    release_value: int = 1

    def __post_init__(self):
        # The pinned lowering encodes >= by negating the count, so a zero
        # acquire stays enabled as "wait until the lock equals zero". That
        # deadlocks once a producer is one frame ahead. The lowering also needs
        # both lock operations, so count locks in parts instead of skipping one.
        require_integer(self.acquire_value, "lock acquire count")
        require_integer(self.release_value, "lock release count", minimum=0)
        if max(self.acquire_value, self.release_value) > 63:
            raise ValueError("DMA lock count exceeds its field")


@dataclass(frozen=True)
class DmaFrame:
    data: object
    length: int
    offset: int = 0
    packet: tuple[int, int] | None = None
    locks: DmaLocks | None = None
    dimensions: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        require_integer(self.length, "transfer length")
        require_integer(self.offset, "transfer offset", minimum=0)
        if self.dimensions is not None:
            if not 1 <= len(self.dimensions) <= 4:
                raise ValueError("DMA patterns need one to four dimensions")
            for size, stride in self.dimensions:
                require_integer(size, "dimension size")
                require_integer(stride, "dimension stride", minimum=0)
            # Dimension four moves/repeats the whole BD, not its per-run length.
            if prod(size for size, _ in self.dimensions[-3:]) != self.length:
                raise ValueError("DMA dimensions do not cover the transfer length")
            # Hardware stores stride - 1. Only the iteration dimension treats
            # zero as "repeat in place"; elsewhere it would wrap to -1.
            if any(size > 1 and stride == 0 for size, stride in self.dimensions[-3:]):
                raise ValueError("a counted DMA dimension needs a positive stride")
        if self.packet is not None:
            kind, packet_id = self.packet
            require_integer(kind, "packet type", minimum=0)
            require_integer(packet_id, "packet ID", minimum=0)
            if kind > 7 or packet_id > 31:
                raise ValueError("DMA packet header exceeds its fields")


@dataclass(frozen=True)
class ScheduledDma:
    lease: DmaLease
    operation: object
    repeat_count: int
    issue_token: bool


@dataclass
class _RingState:
    queued: int = 0  # passes queued since configuration
    ends: list = None  # cumulative pass count at the end of each open entry

    def __post_init__(self):
        self.ends = []


class DmaCapacityError(RuntimeError):
    def __init__(self, overflow):
        self.overflow = overflow
        super().__init__(f"DMA {overflow.resource} exhausted on {overflow.channel}: "
                         f"need {overflow.requested}, available {overflow.available}")


class ProgramDma:
    def __init__(self):
        self.resources = DmaResources()
        self._rings = {}

    def configure(self, tile, direction, channel, frames, *, repeat_count=0, issue_token=False):
        from aie.dialects.aie import DMAChannelDir, EndOp, LockAction, dma_bd, next_bd, use_lock
        from aie.dialects.aiex import bds, dma_configure_task

        directions = {DMAChannelDir.S2MM: DmaDirection.S2MM, DMAChannelDir.MM2S: DmaDirection.MM2S}
        if not isinstance(direction, DMAChannelDir) or direction not in directions:
            raise ValueError("unknown DMA direction")
        endpoint = DmaChannel(tile.col.value, tile.row.value, directions[direction], channel)
        require_integer(repeat_count, "repeat count", minimum=0)
        if repeat_count > 255 or type(issue_token) is not bool:
            raise ValueError("invalid DMA queue command")
        # Internal tokens also need controller-ID setup. Until that is needed,
        # use the terminal shim drains for complete stage barriers.
        if endpoint.row != 0 and issue_token:
            raise ValueError("completion tokens require a shim endpoint")
        frames = tuple(frames)
        lease = self.resources.reserve(endpoint, len(frames))
        if isinstance(lease, DmaOverflow):
            raise DmaCapacityError(lease)
        task = dma_configure_task(tile, direction, channel, issue_token=issue_token, repeat_count=repeat_count)
        with bds(task) as blocks:
            for i, frame in enumerate(frames):
                with blocks[i]:
                    if frame.locks is not None:
                        use_lock(frame.locks.acquire, LockAction.AcquireGreaterEqual, value=frame.locks.acquire_value)
                    # The pinned attribute builder converts lists of tuples,
                    # but interprets a tuple of tuples as already-built attributes.
                    dimensions = list(frame.dimensions) if frame.dimensions is not None else None
                    dma_bd(frame.data, offset=frame.offset, len=frame.length, packet=frame.packet,
                           dimensions=dimensions, bd_id=lease.descriptors[i])
                    if frame.locks is not None:
                        use_lock(frame.locks.release, LockAction.Release, value=frame.locks.release_value)
                    if i + 1 < len(frames):
                        next_bd(blocks[i + 1])
                    else:
                        EndOp()
        return ScheduledDma(lease, task, repeat_count, issue_token)

    def configure_ring(self, tile, direction, channel, frames):
        """A core or memory-tile ring of frames, started by `queue_ring`.

        Long stages exceed one task's 255 repeats and the queue's four tasks.
        One standing chain started several times avoids reconfiguring BDs that
        a running entry still uses. Every start begins at the ring's first slot.
        """
        ring = self.configure(tile, direction, channel, frames)
        if ring.lease.channel.row == 0:
            raise ValueError("shim rings need address patches: use one task per start")
        self.resources.stand(ring.lease)
        self._rings[id(ring)] = _RingState()
        return ring

    def queue_ring(self, ring, passes):
        """Queue `passes` more runs of the whole ring, at most 256 per entry."""
        from aie.dialects.aiex import npu_write32

        require_integer(passes, "ring passes")
        state = self._rings[id(ring)]
        runs = [min(256, passes - start) for start in range(0, passes, 256)]
        overflow = self.resources.queue_entries(ring.lease, len(runs))
        if isinstance(overflow, DmaOverflow):
            raise DmaCapacityError(overflow)
        for run in runs:
            address, value = queue_command(ring.lease.channel, ring.lease.descriptors[0], run - 1)
            npu_write32(address=address, value=value)
            state.queued += run
            state.ends.append(state.queued)

    def ring_progress(self, ring, passes):
        """The caller proves the ring's first `passes` runs complete.

        Frees the queue slots of entries that end within them.
        """
        state = self._rings[id(ring)]
        done = 0
        while state.ends and state.ends[0] <= passes:
            state.ends.pop(0)
            done += 1
        self.resources.complete_entries(ring.lease, done)

    def start(self, *tasks):
        from aie.dialects.aiex import dma_start_task, npu_write32

        overflow = self.resources.activate(tuple(task.lease for task in tasks))
        if isinstance(overflow, DmaOverflow):
            raise DmaCapacityError(overflow)
        for task in tasks:
            if task.lease.channel.row == 1:
                address, value = memtile_queue_command(task.lease.channel, task.lease.descriptors[0], task.repeat_count)
                npu_write32(address=address, value=value)
            else:
                dma_start_task(task.operation)

    def retire_drained(self, tasks, drains):
        from aie.dialects.aiex import dma_await_task, dma_free_task

        tasks, drains = tuple(tasks), tuple(drains)
        self.resources.require_active(tuple(task.lease for task in tasks))
        task_ids = {id(task) for task in tasks}
        if not drains or len({id(task) for task in drains}) != len(drains):
            raise ValueError("DMA retirement needs distinct terminal drains")
        for drain in drains:
            channel = drain.lease.channel
            if (id(drain) not in task_ids or not drain.issue_token or channel.row != 0
                    or channel.direction != DmaDirection.S2MM):
                raise ValueError("terminal drain must be an active shim output with a token")
        for drain in drains:
            dma_await_task(drain.operation)
        dma_free_task(*(task.operation for task in tasks))
        self.resources.release_after_drain(tuple(task.lease for task in tasks))
        for task in tasks:
            self._rings.pop(id(task), None)

    def retire_sources(self, tasks):
        """Await shim input tasks with tokens and free only their descriptors.

        A finished read proves nothing about the data downstream, so this
        retires the awaited tasks alone. Use it to bound shim tasks in flight.
        """
        from aie.dialects.aiex import dma_await_task, dma_free_task

        tasks = tuple(tasks)
        if not tasks or len({id(task) for task in tasks}) != len(tasks):
            raise ValueError("source retirement needs distinct tasks")
        self.resources.require_active(tuple(task.lease for task in tasks))
        for task in tasks:
            channel = task.lease.channel
            if not task.issue_token or channel.row != 0 or channel.direction != DmaDirection.MM2S:
                raise ValueError("a retired source must be an active shim input with a token")
        for task in tasks:
            dma_await_task(task.operation)
        dma_free_task(*(task.operation for task in tasks))
        self.resources.release_after_drain(tuple(task.lease for task in tasks))
