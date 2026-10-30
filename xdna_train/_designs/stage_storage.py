"""Storage proposals for stages separated by a full drain barrier.

Slots inside a stage never overlap. Different stages reuse the same arena.
Linked kernel globals and stack usage still need compiler verification.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from math import prod


def plan_stage_storage(stages: tuple[StageStorage, ...], *, persistent_bytes: int,
                       capacity_bytes: int = 65536) -> StoragePlan | StorageOverflow:
    require_integer(persistent_bytes, "persistent bytes", minimum=0)
    require_integer(capacity_bytes, "storage capacity")
    if not stages or len({s.name for s in stages}) != len(stages):
        raise ValueError("storage stages must be nonempty and uniquely named")
    layouts = []
    for stage in stages:
        offset, slots = 0, []
        for frame in stage.frames:
            offset = align_up(offset, frame.alignment)
            slots.append(FramePlacement(frame, offset))
            offset += frame.stride * frame.depth
        layouts.append(StageLayout(stage.name, tuple(slots), align_up(offset, 64)))
    arena_bytes = max(layout.arena_bytes for layout in layouts)
    stack_bytes = align_up(max(stage.stack_bytes for stage in stages), 64)
    fixed_bytes = align_up(persistent_bytes, 64)
    arena_alignment = max((frame.alignment for stage in stages for frame in stage.frames), default=64)
    arena_offset = align_up(stack_bytes + fixed_bytes, arena_alignment)
    required = arena_offset + arena_bytes
    if required > capacity_bytes:
        return StorageOverflow(required, capacity_bytes)
    return StoragePlan(tuple(layouts), arena_bytes, stack_bytes, fixed_bytes, arena_offset)


def require_integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


class StorageType(Enum):
    BYTE = ("i8", 1)
    I32 = ("i32", 4)
    F32 = ("f32", 4)
    BF16 = ("bf16", 2)
    # Eight mantissas and their shared exponent occupy nine bytes.
    BFP8 = ("v8bfp16ebs8", 9)

    @property
    def bytes(self):
        return self.value[1]


@dataclass(frozen=True)
class FrameStorage:
    name: str
    shape: tuple[int, ...]
    dtype: StorageType
    depth: int = 1
    alignment: int = 64

    def __post_init__(self):
        if not self.name or not self.shape:
            raise ValueError("a storage frame needs a name and shape")
        if not isinstance(self.dtype, StorageType):
            raise ValueError("unknown frame storage type")
        for extent in self.shape:
            require_integer(extent, "frame extent")
        require_integer(self.depth, "frame depth")
        require_integer(self.alignment, "frame alignment")
        if self.alignment & (self.alignment - 1):
            raise ValueError("frame alignment must be a power of two")
        if self.alignment % self.dtype.bytes and self.dtype != StorageType.BFP8:
            raise ValueError("frame alignment must preserve its element alignment")

    @property
    def frame_bytes(self):
        return prod(self.shape) * self.dtype.bytes

    @property
    def stride(self):
        return align_up(self.frame_bytes, self.alignment)


@dataclass(frozen=True)
class StageStorage:
    name: str
    frames: tuple[FrameStorage, ...]
    stack_bytes: int

    def __post_init__(self):
        if not self.name or len({frame.name for frame in self.frames}) != len(self.frames):
            raise ValueError("storage frame names must be unique within a named stage")
        require_integer(self.stack_bytes, "stage stack bytes", minimum=0)


@dataclass(frozen=True)
class FramePlacement:
    frame: FrameStorage
    offset: int

    def __post_init__(self):
        require_integer(self.offset, "frame offset", minimum=0)
        if self.offset % self.frame.alignment:
            raise ValueError("frame offset does not meet its alignment")

    def slot_offset(self, slot: int):
        if type(slot) is not int or not 0 <= slot < self.frame.depth:
            raise ValueError("frame slot is outside its depth")
        return self.offset + slot * self.frame.stride

    @property
    def end(self):
        return self.offset + self.frame.depth * self.frame.stride


@dataclass(frozen=True)
class StageLayout:
    name: str
    frames: tuple[FramePlacement, ...]
    arena_bytes: int

    def frame(self, name):
        return next(frame for frame in self.frames if frame.frame.name == name)


@dataclass(frozen=True)
class StoragePlan:
    stages: tuple[StageLayout, ...]
    arena_bytes: int
    stack_bytes: int
    persistent_bytes: int
    arena_offset: int

    @property
    def required_bytes(self):
        return self.arena_offset + self.arena_bytes

    def stage(self, name):
        return next(stage for stage in self.stages if stage.name == name)


@dataclass(frozen=True)
class StorageOverflow:
    required_bytes: int
    capacity_bytes: int
