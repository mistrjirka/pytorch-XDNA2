"""XDNA2 descriptor ownership and bounded task queues, without IRON.

Descriptor banks belong to a tile, not to an individual channel or direction.
Release reservations only after the caller establishes a complete drain.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from stage_storage import require_integer


DMA_QUEUE_MAX_PASSES = 1 << 8  # queue repeat encodes passes minus one


def reserve_descriptor_ids(used, channel: DmaChannel, count: int) -> tuple[int, ...] | DmaOverflow:
    require_integer(count, "descriptor count")
    available = tuple(i for i in channel.descriptor_bank if i not in used)
    if len(available) < count:
        return DmaOverflow("descriptors", channel, count, len(available))
    return available[:count]


class DmaDirection(Enum):
    S2MM = "s2mm"
    MM2S = "mm2s"


@dataclass(frozen=True)
class DmaChannel:
    column: int
    row: int
    direction: DmaDirection
    index: int

    def __post_init__(self):
        for value, label in ((self.column, "column"), (self.row, "row"), (self.index, "channel")):
            require_integer(value, label, minimum=0)
        if self.column >= 8 or self.row >= 6 or self.index >= (6 if self.row == 1 else 2):
            raise ValueError("DMA channel is outside the npu2 array")
        if not isinstance(self.direction, DmaDirection):
            raise ValueError("unknown DMA direction")

    @property
    def descriptor_bank(self):
        if self.row == 1:
            return range(24, 48) if self.index % 2 else range(24)
        return range(16)


@dataclass(frozen=True)
class DmaOverflow:
    resource: str
    channel: DmaChannel
    requested: int
    available: int


@dataclass(frozen=True)
class DmaLease:
    channel: DmaChannel
    descriptors: tuple[int, ...]


def queue_command(channel: DmaChannel, descriptor: int, repeat_count: int):
    """Raw task-queue write for a core or memory-tile channel.

    Restarting a standing descriptor ring needs it: the compiler's queue
    lowering takes its repeat count from the configured task.
    """
    if channel.row == 1:
        return memtile_queue_command(channel, descriptor, repeat_count)
    if channel.row < 2 or descriptor not in channel.descriptor_bank:
        raise ValueError("core queue start needs a core descriptor")
    require_integer(repeat_count, "repeat count", minimum=0)
    if repeat_count >= DMA_QUEUE_MAX_PASSES:
        raise ValueError("DMA repeat count exceeds its eight-bit field")
    direction_offset = 0x10 if channel.direction == DmaDirection.MM2S else 0
    address = (channel.column << 25) | (channel.row << 20) | (0x1DE04 + 8 * channel.index + direction_offset)
    return address, descriptor | (repeat_count << 16)


def memtile_queue_command(channel: DmaChannel, descriptor: int, repeat_count: int):
    if channel.row != 1 or descriptor not in channel.descriptor_bank:
        raise ValueError("memtile queue start needs a descriptor from its channel's bank")
    require_integer(descriptor, "descriptor ID", minimum=0)
    require_integer(repeat_count, "repeat count", minimum=0)
    if repeat_count >= DMA_QUEUE_MAX_PASSES:
        raise ValueError("DMA repeat count exceeds its eight-bit field")
    # Pinned v1.3.4 masks queue IDs with 0xF. Memtile IDs need six bits.
    direction_offset = 0x30 if channel.direction == DmaDirection.MM2S else 0
    address = (channel.column << 25) | (channel.row << 20) | (0xA0604 + 8 * channel.index + direction_offset)
    return address, descriptor | (repeat_count << 16)


class DmaResources:
    def __init__(self):
        self._used = {}
        self._leases = {}
        self._active = set()
        # Standing rings: configured once, started by any number of queue
        # entries. Each entry holds a queue slot until proven complete.
        self._standing = set()
        self._entries = Counter()
        self._lease_entries = Counter()
        # Started finite tasks per channel, kept in step with _active: a
        # queue check then reads one channel instead of recounting every
        # task (quadratic in a long stream's task count).
        self._active_on = Counter()

    def reserve(self, channel: DmaChannel, count: int):
        tile = channel.column, channel.row
        used = self._used.get(tile, set())
        descriptors = reserve_descriptor_ids(used, channel, count)
        if isinstance(descriptors, DmaOverflow):
            return descriptors
        lease = DmaLease(channel, descriptors)
        self._used.setdefault(tile, set()).update(descriptors)
        self._leases[id(lease)] = lease
        return lease

    def reserved_channels(self):
        return (lease.channel for lease in self._leases.values())

    def _require_owned(self, leases):
        if len({id(lease) for lease in leases}) != len(leases):
            raise ValueError("duplicate DMA reservation")
        if any(self._leases.get(id(lease)) is not lease for lease in leases):
            raise ValueError("foreign or retired DMA reservation")

    def activate(self, leases):
        leases = tuple(leases)
        self._require_owned(leases)
        if any(id(lease) in self._active or id(lease) in self._standing for lease in leases):
            raise ValueError("DMA task was already started")
        requested = Counter(lease.channel for lease in leases)
        for channel, count in requested.items():
            if self._occupied(channel) + count > 4:
                return DmaOverflow("queue", channel, count, 4 - self._occupied(channel))
        self._active.update(id(lease) for lease in leases)
        self._active_on.update(requested)

    def _occupied(self, channel):
        return self._active_on[channel] + self._entries[channel]

    def park_synced(self, leases):
        """A terminal fence completed these tasks; keep their descriptor banks."""
        self._require_owned(leases)
        if any(id(lease) not in self._active for lease in leases):
            raise ValueError('only an active, fenced DMA task can be parked')
        for lease in leases:
            self._active.remove(id(lease))
            self._active_on[lease.channel]-=1
            self._standing.add(id(lease))

    def stand(self, lease):
        """Mark a configured ring as startable many times."""
        self._require_owned((lease,))
        if id(lease) in self._active or id(lease) in self._standing:
            raise ValueError("DMA ring is already started")
        self._standing.add(id(lease))

    def queue_entries(self, lease, count):
        """Account for `count` queued starts of a standing ring, all or none."""
        self._require_owned((lease,))
        require_integer(count, "queue entries")
        if id(lease) not in self._standing:
            raise ValueError("DMA ring is not standing")
        room = 4 - self._occupied(lease.channel)
        if count > room:
            return DmaOverflow("queue", lease.channel, count, room)
        self._entries[lease.channel] += count
        self._lease_entries[id(lease)] += count

    def complete_entries(self, lease, count):
        """The caller has proven `count` more of this ring's entries complete."""
        require_integer(count, "completed entries", minimum=0)
        if self._lease_entries[id(lease)] < count:
            raise ValueError("more DMA ring entries completed than queued")
        self._lease_entries[id(lease)] -= count
        self._entries[lease.channel] -= count

    def require_active(self, leases):
        leases = tuple(leases)
        self._require_owned(leases)
        if any(id(lease) not in self._active and id(lease) not in self._standing for lease in leases):
            raise ValueError("DMA task has not started")

    def release_after_drain(self, leases):
        leases = tuple(leases)
        self.require_active(leases)
        for lease in leases:
            self._used[lease.channel.column, lease.channel.row].difference_update(lease.descriptors)
            if id(lease) in self._active:
                self._active.remove(id(lease))
                self._active_on[lease.channel] -= 1
            if id(lease) in self._standing:
                # The drain proves every remaining entry complete as well.
                self._standing.remove(id(lease))
                self._entries[lease.channel] -= self._lease_entries.pop(id(lease), 0)
            del self._leases[id(lease)]
