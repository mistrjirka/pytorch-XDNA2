"""Completed canonical BF16 rows gathered into the optimizer's real G order."""
from dataclasses import dataclass

from bf16_gradient import GradientGather,emit_gradient_gather as emit_row_gradient
from stage_storage import require_integer


@dataclass(frozen=True)
class RowGradient(GradientGather):
    gradient_row_batch: int
    gradient_row_channels: int
    gradient_row_height: int
    gradient_row_width: int
    gradient_row_read_rows: int
    gradient_row_stride: int
    gradient_row_block_stride: int
    gradient_row_base: int
    gradient_row_bytes: int
    gradient_row_native_cin: int=0
    gradient_row_native_cout: int=0
    first: int=0
    count: int=32
    gradient_row_phase: str='finish'
    gradient_row_window: int=0
    gradient_read_view: str=''
    gradient_row_destination: int=-1

    def __post_init__(self):
        for name in ('batch','channels','height','width','read_rows','stride','bytes'):
            require_integer(getattr(self,'gradient_row_'+name),'gradient row '+name)
        for name in ('block_stride','base','native_cin','native_cout','window'):
            require_integer(getattr(self,'gradient_row_'+name),'gradient row '+name,minimum=0)
        require_integer(self.first,'first gradient row tile',minimum=0)
        require_integer(self.count,'gradient row tiles')
        if any(value>=(1<<63) for name,value in vars(self).items() if name not in ('gradient_row_phase','gradient_read_view')):
            raise ValueError('row gradient geometry exceeds checked integer extents')
        if (self.gradient_row_stride not in (64,128) or
            self.gradient_row_channels>64 and self.gradient_row_stride!=128 or
            self.gradient_row_read_rows<self.gradient_row_batch*(self.gradient_row_height+2)*(self.gradient_row_width+2) or
            self.gradient_row_bytes%2):
            raise ValueError('row gradient has no canonical source format')
        last_pixel=((self.gradient_row_batch-1)*(self.gradient_row_height+2)+self.gradient_row_height-1)*(self.gradient_row_width+2)+self.gradient_row_width-1
        span=last_pixel*self.gradient_row_stride+min(128,self.gradient_row_channels)
        if self.gradient_row_channels>128 and self.gradient_row_block_stride<span:
            raise ValueError('row gradient channel planes overlap')
        if self.native_cin and (self.read_view.sizes if self.read_view else self.sizes)!=(self.native_cout,self.native_cin,3,3):
            raise ValueError('row gradient differs from its native destination')
        _=self.source_word(self.root_values-1)
        self.validate_window()

    @property
    def sizes(self):return (self.gradient_row_batch,self.gradient_row_channels,self.gradient_row_height,self.gradient_row_width)
    @property
    def root_values(self):
        b,c,h,w=self.sizes
        return b*c*h*w
    @property
    def native_cin(self):return self.gradient_row_native_cin
    @property
    def native_cout(self):return self.gradient_row_native_cout
    @property
    def phase_name(self):return self.gradient_row_phase
    @property
    def window_index(self):return self.gradient_row_window
    @property
    def source_bytes(self):return self.gradient_row_bytes
    @property
    def destination_field(self):return self.gradient_row_destination

    def source_word(self,logical):
        if not 0<=logical<self.root_values:raise ValueError('row gradient index exceeds its source')
        b,c,h,w=self.sizes
        batch,part=divmod(logical,c*h*w)
        channel,pixel=divmod(part,h*w)
        y,x=divmod(pixel,w)
        word=(self.gradient_row_base+(channel//128)*self.gradient_row_block_stride+
              ((batch*(h+2)+y)*(w+2)+x)*self.gradient_row_stride+channel%128)
        if word<0 or word>=1<<63 or word>=self.gradient_row_bytes//2:
            raise ValueError('row gradient exceeds its physical buffer')
        return word

    @property
    def key(self):
        b,c,h,w=self.sizes
        return (f'parameter_pack_row_gradient_b{b}_c{c}_h{h}_w{w}_r{self.gradient_row_read_rows}'
                f'_s{self.gradient_row_stride}_d{self.gradient_row_block_stride}_o{self.gradient_row_base}'
                f'_v{self.gradient_row_bytes}{self.read_key}_q{self.native_cin}-{self.native_cout}{self.destination_key}'
                f'_i{self.first}_n{self.count}_{self.phase_name}{self.window_index}')
