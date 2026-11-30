"""Move owned raw dW into flat G through the existing state-image copy route."""
from dataclasses import dataclass, replace

from dw_flat_output import FlatOutput
from stage_storage import require_integer


@dataclass(frozen=True)
class RawFlatCopy:
    cin: int
    cout: int
    kernel: int = 3
    ci_pass: int = 0
    co_pass: int = 0
    s2: int = 0
    phase_stride: int = 0
    stem_stride: int = 0
    stem_padding: int = 0
    pixel_channels: int = 0
    pixels: int = 0

    def __post_init__(self):
        FlatOutput(self.cin, self.cout, self.kernel, self.phase_stride, self.stem_stride, self.stem_padding,
                   self.pixel_channels, self.pixels).effective_channels(self.s2)
        for name, value in [('ci_pass', self.ci_pass), ('co_pass', self.co_pass), ('s2', self.s2)]:
            require_integer(value, name, minimum=0)
        if self.s2 not in (0, 1):
            raise ValueError('raw flat copy stride-two flag must be zero or one')

    @property
    def key(self):
        return (f'adam_raw_c{self.cin}_o{self.cout}_k{self.kernel}_p{self.ci_pass}_q{self.co_pass}_s{self.s2}' +
                (f'_r{self.phase_stride}' if self.phase_stride else '') +
                (f'_t{self.stem_stride}_b{self.stem_padding}' if self.stem_stride else '') +
                (f'_X{self.pixel_channels}P{self.pixels}' if self.pixel_channels else ''))

    def drains(self, *, s2_columns, chunk=1024, object_words=2560):
        spec = FlatOutput(self.cin, self.cout, self.kernel, self.phase_stride, self.stem_stride, self.stem_padding,
                   self.pixel_channels, self.pixels)
        chunks = (spec.effective_channels(self.s2) + 63) // 64
        for drain in spec.drains(chunks=chunks, cochunks=(self.cout + 63) // 64,
                                 ci_pass=self.ci_pass, co_pass=self.co_pass, chunk=chunk, object_words=object_words,
                                 s2=self.s2, s2_columns=s2_columns):
            # Source and sink share the shim's16 BDs. Split the co block into
            # groups of four so one source plus up to8 sinks always fits.
            count = drain.length // 4
            sinks = iter(drain.sinks)
            for first in range(0, drain.dimensions[0][0], 4):
                outputs = min(4, drain.dimensions[0][0] - first)
                selected, values = [], 0
                while values < outputs * count:
                    part = next(sinks)
                    selected.append(part)
                    values += part.values
                if values != outputs * count or len(selected) > 8:
                    raise ValueError('raw flat copy splits an output channel')
                yield replace(drain, offset=drain.offset + first * 4,
                              dimensions=((outputs, 4), *drain.dimensions[1:]), sinks=tuple(selected))


def emit_raw_flat_copy(program, dma, raw, state, spec, *, s2_columns):
    from copy_engine import CopyBlock, emit_copy_blocks
    from dma_program import DmaFrame

    def blocks():
        for drain in spec.drains(s2_columns=s2_columns):
            co, chunks, lanes, _ = drain.dimensions
            values = co[0] * chunks[0] * lanes[0]
            source = DmaFrame(raw, values, drain.column * 4 * 6144 + drain.offset // 4,
                              dimensions=((co[0],1),(chunks[0],256),(lanes[0],8)))
            sinks = tuple(DmaFrame(state, part.values, part.offset, dimensions=((part.values,part.stride),))
                          for part in drain.sinks)
            yield CopyBlock((source,),sinks,values*4)

    # Raw dW and state G are separate allocations and the drain recipe
    # assigns each G value exactly once, so epoch order is immaterial.
    emit_copy_blocks(program,dma,blocks(),stage='state',replay_disjoint=True)
