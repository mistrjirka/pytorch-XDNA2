"""XDNA2 descriptor ownership and bounded task queues, without IRON.

Descriptor banks belong to a tile, not to an individual channel or direction.
Release reservations only after the caller establishes a complete drain.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from stage_storage import require_integer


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


def memtile_queue_command(channel: DmaChannel, descriptor: int, repeat_count: int):
    if channel.row != 1 or descriptor not in channel.descriptor_bank:
        raise ValueError("memtile queue start needs a descriptor from its channel's bank")
    require_integer(descriptor, "descriptor ID", minimum=0)
    require_integer(repeat_count, "repeat count", minimum=0)
    if repeat_count > 255:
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

    def _require_owned(self, leases):
        if len({id(lease) for lease in leases}) != len(leases):
            raise ValueError("duplicate DMA reservation")
        if any(self._leases.get(id(lease)) is not lease for lease in leases):
            raise ValueError("foreign or retired DMA reservation")

    def activate(self, leases):
        leases = tuple(leases)
        self._require_owned(leases)
        if any(id(lease) in self._active for lease in leases):
            raise ValueError("DMA task was already started")
        occupied = Counter(self._leases[key].channel for key in self._active)
        requested = Counter(lease.channel for lease in leases)
        for channel, count in requested.items():
            if occupied[channel] + count > 4:
                return DmaOverflow("queue", channel, count, 4 - occupied[channel])
        self._active.update(id(lease) for lease in leases)

    def require_active(self, leases):
        leases = tuple(leases)
        self._require_owned(leases)
        if any(id(lease) not in self._active for lease in leases):
            raise ValueError("DMA task has not started")

    def release_after_drain(self, leases):
        leases = tuple(leases)
        self.require_active(leases)
        for lease in leases:
            self._used[lease.channel.column, lease.channel.row].difference_update(lease.descriptors)
            self._active.remove(id(lease))
            del self._leases[id(lease)]
