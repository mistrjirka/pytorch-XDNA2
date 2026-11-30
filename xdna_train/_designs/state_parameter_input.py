"""Supply a native Adam stage's P input from another live state context."""
from dataclasses import dataclass
from stage_storage import require_integer


@dataclass(frozen=True)
class ParameterInput:
    chunks: int
    chunk: int = 1024
    object_words: int = 5120
    region_bytes: int = 1 << 28

    def __post_init__(self):
        for name in ('chunks', 'chunk', 'object_words', 'region_bytes'):
            require_integer(getattr(self, name), 'parameter input ' + name)
        if self.chunk != 1024 or self.object_words != 5*self.chunk or self.region_bytes != 1 << 28:
            raise ValueError('parameter input requires the interleaved native state ABI')
        if self.chunks*self.object_words*2 > self.region_bytes:
            raise ValueError('parameter input needs a bounded source view')

    @property
    def argument_words(self):
        return self.region_bytes//2 + self.chunks*self.object_words

    def waves(self, frame_bytes):
        require_integer(frame_bytes, 'parameter input frame bytes')
        count=min(16, frame_bytes//(self.chunk*2))
        if not count:
            raise ValueError('parameter input frame cannot hold one P chunk')
        for first in range(0,self.chunks,count):
            yield first,min(count,self.chunks-first)


def emit_parameter_fields(program,dma,destination,source,spec,*,source_words=0):
    from split_transfers import frame
    from state_input_copy import copy_state_inputs

    temporary=program.placement.memory.stage('state').frame('in')
    def waves():
        for first,count in spec.waves(temporary.frame.frame_bytes):
            values=count*spec.chunk
            offset=first*spec.object_words+2*spec.chunk
            dimensions=((count,spec.object_words),(spec.chunk,1))
            yield (frame(source,values,source_words+offset,dims=dimensions),
                   frame(destination,values,offset,dims=dimensions),values*2)
    copy_state_inputs(program,dma,waves())


def emit_parameter_input(program,dma,state,spec):
    # Region0 is the destination state, region1 the explicit source context.
    # Finish its DMA prologue before Adam reads G/P/M/V. No worker dispatch.
    emit_parameter_fields(program,dma,state,state,spec,source_words=spec.region_bytes//2)
