"""Bounded image-Linear gather/extraction frames on the existing pack engine.

Controls contain indices only. Raw FP32 pairs and logical BF16 bias payloads
are populated by separately declared device transfers, never CPU controls.
"""
from dataclasses import dataclass

from flat_weight_pack import INPUT_WORDS
from parameter_pack import run_parameter_frames
from stage_storage import require_integer


@dataclass(frozen=True)
class LinearFrames:
    linear_frames: int
    linear_raw: int = 0
    linear_bias: int = 0

    def __post_init__(self):
        require_integer(self.linear_frames, 'linear frame count')
        if self.linear_frames > 32 or type(self.linear_raw) is not int or self.linear_raw not in (0, 1):
            raise ValueError('linear extraction exceeds its pack frame window')
        if type(self.linear_bias) is not int or self.linear_bias not in (0, 1) or self.linear_bias and not self.linear_raw:
            raise ValueError('linear bias requires raw FP32 extraction')

    @property
    def key(self):
        return f'parameter_pack_linear_n{self.linear_frames}_r{self.linear_raw}_b{self.linear_bias}'

    @property
    def input_bytes(self):
        # Existing pack dispatcher addresses frames 1..32, leaving frame 0
        # reserved. Stage directly into that layout; a full 32-frame copy
        # would exceed the memtile route's bounded frame capacity.
        return 33 * INPUT_WORDS * 2

    @property
    def output_bytes(self):
        return 512

    @property
    def result_bytes(self):
        return 32 * self.output_bytes

    @property
    def objects(self):
        return False


def emit_linear_frames(program, dma, frames, output, spec):
    # Unused workers have explicit absent-lane controls, and emit zeros.
    run_parameter_frames(program, dma, output, frames, spec)
