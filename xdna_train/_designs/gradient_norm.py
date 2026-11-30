"""Device-only L2 sumsq reduction of a private contiguous BF16 value image.

Each dispatch writes at most 32 FP32 partials. Fold dispatches use the same
bounded frame protocol until exactly one scalar remains; no partial is a host
result. A singleton preserves Torch's abs fast path (no square overflow).
"""
from dataclasses import dataclass
from functools import cached_property
import struct

from flat_weight_pack import INPUT_WORDS
from parameter_pack import ParameterSourceView, copy_spans, initialize_parameter_frames, run_parameter_frames
from stage_storage import require_integer

VALUES = 256
WORKERS = 32


@dataclass(frozen=True)
class GradientNorm:
    norm_values: int
    norm_phase: str = 'square'
    first: int = 0
    count: int = 32
    norm_field: int = -1

    def __post_init__(self):
        require_integer(self.norm_values, 'norm values')
        require_integer(self.first, 'first norm tile', minimum=0)
        require_integer(self.count, 'norm tile count')
        if type(self.norm_field) is not int or self.norm_field not in (-1, 0, 1, 2):
            raise ValueError('norm input field is not contiguous or P/M/V')
        if self.norm_phase == 'fold' and self.norm_field != -1:
            raise ValueError('FP32 partials are contiguous, not BF16 fields')
        if self.norm_phase not in ('square', 'fold', 'singleton'):
            raise ValueError('unknown norm reduction phase')
        if self.norm_phase == 'singleton' and self.norm_values != 1:
            raise ValueError('singleton norm needs exactly one value')
        if (self.norm_values >= ((1 << 63) - 1) // 4 or self.first % WORKERS or
                self.count > WORKERS or self.first >= self.tiles or self.count > self.tiles - self.first):
            raise ValueError('norm reduction window exceeds its values')

    @property
    def tiles(self):
        return (self.norm_values + VALUES - 1) // VALUES

    @property
    def element_bytes(self):
        return 4 if self.norm_phase == 'fold' else 2

    @property
    def source_view(self):
        start = self.first * VALUES
        end = min((self.first + self.count) * VALUES, self.norm_values)
        low = self.source_offset(start)
        high = self.source_offset(end - 1) + self.element_bytes
        if high >= 1 << 63:
            raise ValueError('norm physical source exceeds checked byte offsets')
        return ParameterSourceView(low, (high - low + 3) // 4 * 4)

    def source_offset(self, ordinal):
        if self.norm_field == -1:
            return ordinal * self.element_bytes
        # Reuse the packed Adam P/M/V field geometry; 256-value tiles never
        # cross a 1024-value field chunk. No second formatter is required.
        from flat_weight_pack import CHUNK, STATE_WORDS
        chunk, lane = divmod(ordinal, CHUNK)
        return (chunk * STATE_WORDS + (2 + self.norm_field) * CHUNK + lane) * 2

    @property
    def output_bytes(self):
        return 4

    @property
    def result_bytes(self):
        return WORKERS * self.output_bytes

    @property
    def scratch_bytes(self):
        return (WORKERS + 1) * INPUT_WORDS * 2

    @property
    def control_bytes(self):
        return 64

    @property
    def objects(self):
        return False

    @property
    def key(self):
        return f'parameter_pack_norm_v{self.norm_values}_{self.norm_phase}_i{self.first}_n{self.count}_f{self.norm_field}'

    def headers(self):
        mode = 6 if self.norm_phase == 'fold' else 5
        result = []
        for tile in range(WORKERS):
            values = max(0, min(VALUES, self.norm_values - (self.first + tile) * VALUES)) if tile < self.count else 0
            result.append(struct.pack('<16i', values, int(self.norm_phase == 'singleton'), *([0] * 12), mode, 0))
        return b''.join(result)


from bf16_gradient import GradientGather


@dataclass(frozen=True)
class RawNormGather(GradientGather):
    # Keep raw source authority independent of the private BF16 destination.
    norm_raw_source: str
    first: int = 0
    count: int = 32
    norm_raw_phase: str = 'finish'
    norm_raw_window: int = 0
    gradient_read_view: str = ''

    def __post_init__(self):
        self.validate_window()

    @cached_property
    def root(self):
        from raw_gradient import RawSource
        return RawSource(self.norm_raw_source)

    @property
    def root_values(self):return self.root.values
    @property
    def native_cin(self):return 0
    @property
    def native_cout(self):return 0
    @property
    def destination_field(self):return 0
    @property
    def phase_name(self):return self.norm_raw_phase
    @property
    def window_index(self):return self.norm_raw_window
    @property
    def source_bytes(self):return self.root.bytes
    def source_word(self, logical):return self.root.word(logical)

    def headers(self):
        result=bytearray(super().headers())
        for tile in range(WORKERS):
            struct.pack_into('<i',result,tile*self.control_bytes+56,4)
        return bytes(result)

    @property
    def key(self):
        from mapped_weight_pack import compact_key
        identity=self.norm_raw_source+'|'+self.gradient_read_view
        return (f'parameter_pack_norm_raw_a{compact_key(identity)}_i{self.first}_n{self.count}'
                f'_{self.phase_name}{self.window_index}')


def emit_gradient_norm(program, dma, source, headers, output, scratch, spec):
    initialize_parameter_frames(program, dma, headers, scratch, spec)
    def spans():
        for tile in range(spec.count):
            remaining = spec.norm_values - (spec.first + tile) * VALUES
            length = (min(VALUES, remaining) * spec.element_bytes + 3) // 4 * 4
            yield (source,scratch,length,spec.source_offset((spec.first+tile)*VALUES)-spec.source_view.offset,
                   (tile+1)*INPUT_WORDS*2+spec.control_bytes)
    copy_spans(program,dma,spans())
    run_parameter_frames(program, dma, output, scratch, spec)
