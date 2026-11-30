"""Checked raw dW FP32 pairs to consumer-private canonical BF16 rows."""
from dataclasses import dataclass
from functools import cached_property
import re
import struct

from bf16_gradient import GradientGather
from dw_flat_output import FlatOutput
from flat_weight_pack import gather_bf16_words
from mapped_weight_pack import compact_key
from stage_storage import require_integer
from state_rows import StateRows,RowTile,VALUES

PASS_VALUES=6*4*6144


def narrow_bits(bits):
    require_integer(bits,'FP32 bits',minimum=0)
    if bits>0xffffffff:raise ValueError('FP32 bits exceed one word')
    if (bits&0x7fffffff)>0x7f800000:return 0x7fc0
    return ((bits+0x7fff+((bits>>16)&1))&0xffffffff)>>16


@dataclass(frozen=True)
class RawSource:
    descriptor: str

    def __post_init__(self):
        if not isinstance(self.descriptor,str) or not re.fullmatch(r'[0-9]+(?:,[0-9]+)*',self.descriptor):
            raise ValueError('raw rows need their actual root projection/pass descriptor')
        parts=tuple(map(int,self.descriptor.split(',')))
        if len(parts)<10 or any(p>=(1<<63) for p in parts):raise ValueError('raw root descriptor exceeds checked words')
        kind,ci,co,a,b,c,effective,extent,groups,count=parts[:10]
        if len(parts)!=10+12*groups+2*count or kind>6 or not groups or not count or not ci or not co or extent%4 or extent<count*PASS_VALUES*4:
            raise ValueError('raw root differs from its physical extent/passes')
        if kind==4:
            spec=FlatOutput(ci*a*a,co,1)
            if not a or ci*a*a>2048 or b or c:raise ValueError('raw column projection needs its actual kernel')
        else:
            if kind==5 and not b:raise ValueError('raw stem projection needs its positive stride')
            spec=FlatOutput(ci,co,4 if kind==3 else a if kind==5 else 1 if kind in (2,6) else 3,
                            phase_stride=a if kind==3 else 0,stem_stride=b if kind==5 else 0,
                            stem_padding=c if kind==5 else 0,pixel_channels=a if kind==6 else 0,pixels=b if kind==6 else 0)
            if (kind in (0,1,2) and (a or b or c) or kind==3 and (b or c) or kind==6 and c):
                raise ValueError('raw projection has unrelated parameters')
        if effective!=spec.effective_channels(int(kind==1)):raise ValueError('raw projection differs from effective producer channels')
        chunks=(effective+63)//64
        expected=(chunks//4 if kind==1 else (chunks+1)//2)*((co+127)//128)
        if count!=expected:raise ValueError('raw root pass count differs from its producer')
        for first,columns in self.passes:
            pairs=list(zip(columns[::2],columns[1::2]))
            if first>=co or first%128 or any(start%64 or row>=3 for start,row in pairs):
                raise ValueError('raw pass has invalid column geometry')
            active=[pair for pair in pairs if pair[0]<effective]
            if not active or len(set(active))!=len(active):raise ValueError('raw pass has duplicate or absent columns')
        _=self.writers

    @cached_property
    def parts(self):return tuple(map(int,self.descriptor.split(',')))
    @cached_property
    def passes(self):
        groups,count=self.parts[8:10]
        at=10+12*groups
        result=[]
        for i in range(count):
            first,ref=self.parts[at+2*i:at+2*i+2]
            if ref>=groups:raise ValueError('raw pass references an absent column group')
            result.append((first,self.parts[10+12*ref:22+12*ref]))
        return tuple(result)
    @cached_property
    def writers(self):
        result={}
        for i,(first,columns) in enumerate(self.passes):
            for col,(start,row) in enumerate(zip(columns[::2],columns[1::2])):
                if start>=self.parts[6]:continue
                key=(first,start,row)
                if key in result:raise ValueError('raw gradient has ambiguous physical writers')
                result[key]=(i,col)
        return result
    @property
    def kind(self):return self.parts[0]
    @property
    def kernel(self):return self.parts[3] if self.kind in (4,5) else 4 if self.kind==3 else 1 if self.kind in (2,6) else 3
    @property
    def values(self):return self.parts[1]*self.parts[2]*self.kernel**2
    @property
    def bytes(self):return self.parts[7]

    def word(self,logical):
        if not 0<=logical<self.values:raise ValueError('raw read exceeds its logical root')
        kind,cin,cout,a,b,c,effective,extent,groups,count=self.parts[:10]
        co,part=divmod(logical,cin*self.kernel**2)
        ci,tap=divmod(part,self.kernel**2)
        y,x=divmod(tap,self.kernel)
        channel=ci
        if kind in (1,3):
            py,px=(y+1)%2,(x+1)%2
            channel=(py*2+px)*(a if kind==3 else cin)+ci
            y,x=(y+1-py)//2,(x+1-px)//2
        elif kind==4:channel=ci*a*a+tap;y=x=1
        elif kind==5:
            spec=FlatOutput(cin,cout,a,stem_stride=b,stem_padding=c)
            origin,groups,_=spec.stem_geometry()
            qy,ay=divmod(y-c,b);qx,ax=divmod(x-c,b)
            gy,y=divmod(qy-origin,3);gx,x=divmod(qx-origin,3)
            channel=(((gy*groups+gx)*b+ay)*b+ax)*cin+ci
        elif kind==6:channel=(ci%b)*((a+63)//64*64)+ci//b;y=x=1
        elif kind==2:y=x=1
        if not 0<=channel<effective or not 0<=y<3 or not 0<=x<3:
            raise ValueError('raw projection exceeds its producer')
        key=(co//128*128,channel//64*64,y)
        if key not in self.writers:raise ValueError('raw gradient has no physical writer')
        i,col=self.writers[key]
        cc,oo=channel%64,co%128
        result=2*(i*PASS_VALUES+(col*4+oo//32)*6144+(((x*8+cc//8)*4+(oo%32)//8)*8+cc%8)*8+oo%8)
        if result+2>extent//2 or result%2:raise ValueError('raw read has no bounded source pair')
        return result


@dataclass(frozen=True)
class RawRows(GradientGather):
    raw_row_source: str
    raw_row_batch: int
    raw_row_channels: int
    raw_row_height: int
    raw_row_width: int
    raw_row_read_rows: int
    first: int=0
    count: int=32
    raw_row_phase: str='finish'
    raw_row_window: int=0
    gradient_read_view: str=''

    def __post_init__(self):
        if self.values!=self.image.values:raise ValueError('raw rows differ from their logical destination')
        require_integer(self.raw_row_window,'raw row window',minimum=0)
        if self.phase_name not in ('init','gather','finish') or self.phase_name!='gather' and self.window_index:
            raise ValueError('invalid raw row phase')
        if self.phase_name=='gather' and self.window_index>=len(self.gathers):raise ValueError('missing raw row source window')

    @cached_property
    def root(self):return RawSource(self.raw_row_source)
    @cached_property
    def image(self):return StateRows(self.raw_row_batch,self.raw_row_channels,self.raw_row_height,self.raw_row_width,
                                     self.raw_row_read_rows,0,first=self.first,count=self.count)
    @property
    def root_values(self):return self.root.values
    @property
    def source_bytes(self):return self.root.bytes
    @property
    def phase_name(self):return self.raw_row_phase
    @property
    def window_index(self):return self.raw_row_window
    @property
    def target_view(self):return self.image.target_view
    @property
    def header_bytes(self):return 32*self.control_bytes
    @cached_property
    def tiles(self):
        result=[]
        for tile in range(self.first,self.first+self.count):
            words=[]
            for lane in range(VALUES):
                logical=self.image.source_index(tile*VALUES+lane)
                words.append(None if logical is None else self.root.word(self.read_view.storage_index(logical) if self.read_view else logical))
            gathered=gather_bf16_words(words,self.source_bytes//2)
            result.append(RowTile(gathered.inputs,gathered.indices))
        return tuple(result)

    def headers(self):
        return b''.join(struct.pack('<16i256H',*([0]*14),4,0,
                     *(self.tiles[i].indices if i<self.count else (0xffff,)*VALUES)) for i in range(32))

    @property
    def key(self):
        view=self.read_view
        read='' if view is None else ('' if len(view.sizes)==4 else f'r{len(view.sizes)},')+','.join(map(str,(view.offset,*view.sizes,*view.strides)))
        shape=','.join(map(str,(self.raw_row_batch,self.raw_row_channels,self.raw_row_height,self.raw_row_width,self.raw_row_read_rows)))
        descriptor=','.join(map(str,self.root.parts))+'|'+read+'|'+shape
        return (f'parameter_pack_raw_rows_a{compact_key(descriptor)}'
                f'_i{self.first}_n{self.count}_{self.phase_name}{self.window_index}')
