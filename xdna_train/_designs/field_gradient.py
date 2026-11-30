"""Actual interleaved field values gathered into an independent G order."""
from dataclasses import dataclass
from functools import cached_property
import re
from state_rows import FieldView
from mapped_weight_pack import compact_key

from bf16_gradient import GradientGather
from flat_weight_pack import CHUNK,STATE_WORDS
from mapped_weight_pack import state_ordinal
from stage_storage import require_integer


@dataclass(frozen=True)
class FieldGradient(GradientGather):
    gradient_field_values: int
    gradient_field_role: int
    gradient_field_source_cin: int=0
    gradient_field_source_cout: int=0
    gradient_field_native_cin: int=0
    gradient_field_native_cout: int=0
    first: int=0
    count: int=32
    gradient_field_phase: str='finish'
    gradient_field_window: int=0
    gradient_read_view: str=''
    gradient_field_destination: int=-1
    gradient_field_overlay: str=''

    def __post_init__(self):
        require_integer(self.gradient_field_values,'gradient field values')
        for name in ('role','source_cin','source_cout','native_cin','native_cout','window'):
            require_integer(getattr(self,'gradient_field_'+name),'gradient field '+name,minimum=0)
        if (self.gradient_field_role>2 or self.source_bytes>=(1<<63) or
            bool(self.gradient_field_source_cin)!=bool(self.gradient_field_source_cout) or
            self.gradient_field_source_cin and (self.gradient_field_source_cin%128 or self.gradient_field_source_cout%128 or
                self.gradient_field_source_cin*self.gradient_field_source_cout*9!=self.root_values)):
            raise ValueError('gradient source differs from its state field')
        if self.overlay:
            if self.read_view:raise ValueError('overlay cannot also select a read view')
            role,cin,cout,view,inverse=self.overlay
            if role>2 or bool(cin)!=bool(cout) or cin and (cin%128 or cout%128 or cin*cout*9!=view.values):
                raise ValueError('overlay updated field differs from its native order')
        if self.read_view and self.native_cin and self.read_view.sizes!=(self.native_cout,self.native_cin,3,3):
            raise ValueError('gradient view differs from its native destination')
        self.validate_window()

    @property
    def root_values(self):return self.gradient_field_values
    @property
    def native_cin(self):return self.gradient_field_native_cin
    @property
    def native_cout(self):return self.gradient_field_native_cout
    @property
    def phase_name(self):return self.gradient_field_phase
    @property
    def window_index(self):return self.gradient_field_window
    @property
    def root_bytes(self):return ((self.root_values+CHUNK-1)//CHUNK)*STATE_WORDS*2
    @cached_property
    def overlay(self):
        text=self.gradient_field_overlay
        if not text:return None
        if not isinstance(text,str) or not re.fullmatch(r'[0-9]+(?:,[0-9]+)+',text):
            raise ValueError('overlay needs role, order and checked selected-view coordinates')
        role,cin,cout,rank,offset,*axes=map(int,text.split(','))
        if len(axes)!=2*rank:raise ValueError('overlay rank differs from its axes')
        view=FieldView(self.root_values,offset,tuple(axes[:rank]),tuple(axes[rank:]))
        inverse={}
        for logical in range(view.values):
            index=view.storage_index(logical)
            if index in inverse:raise ValueError('writable state field view overlaps itself')
            inverse[index]=logical
        return role,cin,cout,view,inverse
    @property
    def source_bytes(self):
        return self.root_bytes+(0 if not self.overlay else ((self.overlay[3].values+CHUNK-1)//CHUNK)*STATE_WORDS*2)

    def source_word(self,logical):
        if not 0<=logical<self.root_values:raise ValueError('gradient index exceeds its field')
        if self.overlay and logical in self.overlay[4]:
            role,cin,cout,view,inverse=self.overlay
            ordinal=state_ordinal(inverse[logical],cin,cout,bool(cin))
            chunk,lane=divmod(ordinal,CHUNK)
            return self.root_bytes//2+chunk*STATE_WORDS+(2+role)*CHUNK+lane
        ordinal=state_ordinal(logical,self.gradient_field_source_cin,self.gradient_field_source_cout,
                              bool(self.gradient_field_source_cin))
        chunk,lane=divmod(ordinal,CHUNK)
        return chunk*STATE_WORDS+(2+self.gradient_field_role)*CHUNK+lane

    @property
    def key(self):
        return (f'parameter_pack_field_gradient_v{self.root_values}_f{self.gradient_field_role}'
                f'_a{self.gradient_field_source_cin}-{self.gradient_field_source_cout}{self.read_key}'
                f'{"_oh"+compact_key(self.gradient_field_overlay) if self.overlay else ""}'
                f'_q{self.native_cin}-{self.native_cout}{self.destination_key}_i{self.first}_n{self.count}_{self.phase_name}{self.window_index}')
