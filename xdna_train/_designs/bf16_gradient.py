"""BF16 gather with exact G widening or bit-preserving P/M/V destinations."""
from dataclasses import dataclass
from functools import cached_property
import struct
import re

from flat_weight_pack import CHUNK,INPUT_WORDS,STATE_WORDS,gather_bf16_words
from mapped_weight_pack import logical_state_index,compact_key
from parameter_pack import ParameterSourceView,copy_spans,run_parameter_frames
from stage_storage import require_integer
from state_rows import VALUES,REGION,Initialize,Gather,Finish,RowTile,FieldView,gather_windows,emit_state_rows


@dataclass(frozen=True)
class Widen:
    output_bytes: int=VALUES*4
    objects: bool=False


class GradientGather:
    @cached_property
    def read_view(self):
        text=self.gradient_read_view
        if text=='':return None
        if not isinstance(text,str):
            raise ValueError('gradient read needs a logical-view descriptor')
        if text.startswith('r'):
            if not re.fullmatch(r'r[0-9]+(?:,[0-9]+)+',text):
                raise ValueError('gradient read needs rank, offset, sizes and strides')
            rank_text,*numbers=text.split(',')
            rank=int(rank_text[1:])
            if len(numbers)!=1+2*rank:
                raise ValueError('gradient read descriptor rank differs from its axes')
        else:
            if not re.fullmatch(r'[0-9]+(?:,[0-9]+){8}',text):
                raise ValueError('gradient read needs offset, four sizes and four strides')
            rank=4
            numbers=text.split(',')
        offset,*parts=map(int,numbers)
        return FieldView(self.root_values,offset,tuple(parts[:rank]),tuple(parts[rank:]))

    @property
    def values(self):return self.read_view.values if self.read_view else self.root_values
    @property
    def read_key(self):
        view=self.read_view
        if view is None:return ''
        parts=(view.offset,*view.sizes,*view.strides)
        if len(view.sizes)==4:return '_j'+'-'.join(map(str,parts))
        descriptor=f'r{len(view.sizes)},'+','.join(map(str,parts))
        return '_jh'+compact_key(descriptor)

    @property
    def destination_field(self):return getattr(self,'gradient_field_destination',-1)
    @property
    def destination_key(self):return '' if self.destination_field<0 else f'_b{self.destination_field}'

    def validate_window(self):
        require_integer(self.destination_field,'destination field',minimum=-1)
        if self.destination_field>2:raise ValueError('BF16 field destination is not P/M/V')
        for name,value in (('first tile',self.first),('native input channels',self.native_cin),
                           ('native output channels',self.native_cout),('source window',self.window_index)):
            require_integer(value,name,minimum=0)
        require_integer(self.count,'gradient gather tiles')
        # Bound: one tile per AIE core per dispatch (adam_layout::kCores).
        if (self.values<=0 or self.values>=(1<<63) or self.first%32 or self.count>32 or
                self.first>=self.tile_count or self.count>self.tile_count-self.first):
            raise ValueError('gradient gather window exceeds its values')
        if bool(self.native_cin)!=bool(self.native_cout) or self.native_cin and (
                self.native_cin%128 or self.native_cout%128 or self.native_cin*self.native_cout*9!=self.values):
            raise ValueError('gradient gather differs from its native destination')
        if self.phase_name not in ('init','gather','finish') or self.phase_name!='gather' and self.window_index:
            raise ValueError('unknown gradient gather phase')
        if self.phase_name=='gather' and self.window_index>=len(self.gathers):
            raise ValueError('gradient gather source window is missing')
        if self.target_view.offset+self.target_view.bytes>=(1<<63):
            raise ValueError('gradient gather destination exceeds checked state offsets')

    @property
    def tile_count(self):return (self.values+VALUES-1)//VALUES

    @cached_property
    def tiles(self):
        result=[]
        for tile in range(self.first,self.first+self.count):
            words=[]
            for lane in range(VALUES):
                ordinal=tile*VALUES+lane
                if ordinal>=self.values:words.append(None);continue
                logical=logical_state_index(ordinal,self.native_cin,self.native_cout,3,1) if self.native_cin else ordinal
                words.append(self.source_word(self.read_view.storage_index(logical) if self.read_view else logical))
            gathered=gather_bf16_words(words,self.source_bytes//2)
            result.append(RowTile(gathered.inputs,gathered.indices))
        return tuple(result)

    @cached_property
    def gathers(self):return gather_windows(self.tiles,self.source_bytes)
    @property
    def phase(self):return Initialize() if self.phase_name=='init' else Finish() if self.phase_name=='finish' else Gather(self.window_index)
    @property
    def source_view(self):return self.gathers[self.window_index].view if isinstance(self.phase,Gather) else ParameterSourceView(0,32)
    @property
    def target_view(self):return ParameterSourceView(self.first//4*STATE_WORDS*2,((self.count+3)//4)*STATE_WORDS*2)
    @property
    def output_bytes(self):return VALUES*2
    @property
    def control_bytes(self):return (32+VALUES)*2
    @property
    def header_bytes(self):return 32*self.control_bytes+32*64
    @property
    def scratch_bytes(self):return 33*INPUT_WORDS*2
    @property
    def staging_bytes(self):return 32*VALUES*4
    @property
    def argument_bytes(self):return REGION+self.target_view.bytes
    @property
    def objects(self):return False

    def headers(self):
        dummy=RowTile((),(0xffff,)*VALUES)
        gather=b''.join((self.tiles[i] if i<self.count else dummy).control() for i in range(32))
        widen=struct.pack('<16i',VALUES,VALUES,*([0]*12),2,0)
        return gather+widen*32


def field_gather_waves(window,capacity):
    from itertools import islice
    from copy_engine import paired_taps
    from parameter_pack import affine_copy_spans
    from row_copy import row_copy_epochs

    # Each gathered line has a private scratch slot. Destination order
    # exposes contiguous scratch runs across the source's nine tap planes.
    parts=sorted(window.copies,key=lambda part:part.target)
    if any(a.target+a.values>b.target for a,b in zip(parts,parts[1:])):
        raise ValueError('field gather scratch lines overlap')
    spans=((None,None,p.values*2,p.source*2-window.view.offset,p.target*2) for p in parts)
    by_geometry={}
    for _,_,length,src,dst,count,ss,ts in affine_copy_spans(spans):
        for tap in paired_taps(src,dst,((length//4,4,4),(count,ss,ts)),capacity):
            (_,n,sd),(_,_,dd),iterations=tap
            by_geometry.setdefault((n,sd,dd,iterations),[]).append(tap)
    for taps in by_geometry.values():
        epochs=iter(row_copy_epochs(taps))
        while wave:=tuple(islice(epochs,8)):
            yield wave


def emit_gradient_gather(program,dma,source,headers,output,scratch,spec,complete):
    if isinstance(spec.phase,Gather) and spec.destination_field>=0:
        from row_copy import emit_copy_waves
        capacity=program.placement.memory.stage('parameter_pack').frame('in').frame.frame_bytes
        emit_copy_waves(program,dma,source,scratch,field_gather_waves(spec.gathers[spec.phase.window],capacity))
        return
    if not isinstance(spec.phase,Finish):
        emit_state_rows(program,dma,source,headers,output,scratch,spec)
        return
    run_parameter_frames(program,dma,output,scratch,spec)
    # The gather owns its input/output cursors until every worker finishes.
    complete()
    if spec.destination_field>=0:
        # Integer BF16 gather output is copied verbatim; P/M/V must never
        # pass through the legacy G widening operation (NaNs included).
        def field_spans():
            for i in range(spec.count):
                destination=(REGION+(i//4)*STATE_WORDS*2+(2+spec.destination_field)*CHUNK*2+
                             (i%4)*VALUES*2)
                yield output,output,VALUES*2,i*VALUES*2,destination
        copy_spans(program,dma,field_spans())
        # The mover drains its DMA writes. The gather's worker-done tokens
        # were consumed above; no second core dispatch produced new tokens.
        return
    size=INPUT_WORDS*2
    copy_spans(program,dma,((headers,scratch,64,32*spec.control_bytes+i*64,(i+1)*size) for i in range(32)))
    copy_spans(program,dma,((output,scratch,VALUES*2,i*VALUES*2,(i+1)*size+64) for i in range(32)))
    # TODO(D3): write FP32 directly from the gather when this traffic warrants
    # it. Reusing exact widening costs one extra NPU format pass.
    run_parameter_frames(program,dma,output,scratch,Widen())
    copy_spans(program,dma,((output,output,VALUES*4,i*VALUES*4,REGION+(i//4)*STATE_WORDS*2+(i%4)*VALUES*4)
                            for i in range(spec.count)))
    complete()
