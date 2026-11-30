"""Consumer coefficient maps, before BFP exponent groups are quantized."""
from dataclasses import dataclass

from flat_weight_pack import ObjectBand,WeightObjects,consumer_chunks,gather_weight_group
from stage_storage import require_integer


@dataclass(frozen=True)
class Columns:
    pass


@dataclass(frozen=True)
class Stem:
    stride: int
    padding: int


@dataclass(frozen=True)
class FourForward:
    prologue: bool
    bias: bool


@dataclass(frozen=True)
class FourReverse:
    bias: bool = False


@dataclass(frozen=True)
class PixelColumns:
    channels: int
    pixels: int

    @property
    def padded_channels(self):
        return (self.channels+63)//64*64


@dataclass(frozen=True)
class ChannelGroups:
    channels: tuple[int,...]


def group_arguments(groups):
    return 'x'.join(map(str,groups.channels))


def compact_key(arguments):
    """Stable cache fingerprint; full checked arguments must be retained."""
    a,b=14695981039346656037,7809847782465536322
    for byte in arguments.encode('ascii'):
        a=((a^byte)*1099511628211)&((1<<64)-1)
        b=((b^byte)*14029467366897019727)&((1<<64)-1)
    return f'{a:016x}{b:016x}'


def group_key(groups):
    return compact_key(group_arguments(groups))


def state_ordinal(index,cin,cout,state_order):
    if index is None or not state_order:
        return index
    co,remainder=divmod(index,cin*9)
    ci,tap=divmod(remainder,9)
    pair=(co//128)*(cin//64)+ci//64
    chunk=(pair*9+tap)*8+((co%128)//32)*2+(ci%64)//32
    lane=((ci%32)//8)*256+((co%32)//8)*64+(ci%8)*8+co%8
    return chunk*1024+lane


def logical_state_index(ordinal,cin,cout,kernel,state_order):
    for name,value in (('input channels',cin),('output channels',cout),('kernel',kernel)):
        require_integer(value,name)
    require_integer(ordinal,'state ordinal',minimum=0)
    require_integer(state_order,'state order',minimum=0)
    values=cin*cout*kernel*kernel
    if state_order not in (0,1) or values>=(1<<63) or ordinal>=values:
        raise ValueError('state ordinal is outside its parameter')
    if not state_order:
        return ordinal
    if kernel!=3 or cin%128 or cout%128:
        raise ValueError('tiled state requires native128-channel3x3 values')
    chunk,lane=divmod(ordinal,1024)
    pair=chunk//72
    co=pair//(cin//64)*128+(chunk%8//2)*32+(lane//64%4)*8+lane%8
    ci=pair%(cin//64)*64+(chunk%2)*32+(lane//256)*8+lane//8%8
    return (co*cin+ci)*9+chunk//8%9


@dataclass(frozen=True)
class WeightMap:
    cin: int
    cout: int
    kernel: int
    transpose: bool
    projection: Columns | Stem | FourForward | FourReverse | ChannelGroups | PixelColumns
    slot: int = 10
    state_order: int = 0

    def __post_init__(self):
        for name,value in (('input channels',self.cin),('output channels',self.cout),('kernel',self.kernel)):
            require_integer(value,name)
        if self.cin>(4096 if self.kernel==1 else 2048) or self.cout>2048 or self.kernel>64 or self.cin*self.cout*self.kernel*self.kernel>2**31-1:
            raise ValueError('mapped parameter geometry exceeds the integer contract')
        if type(self.transpose) is not bool or self.slot not in (9,10):
            raise ValueError('invalid mapped matrix direction or slots')
        require_integer(self.state_order,'parameter state order',minimum=0)
        if self.state_order not in (0,1) or self.state_order and (self.kernel!=3 or self.cin%128 or self.cout%128):
            raise ValueError('tiled P requires native128-channel3x3 state')
        if isinstance(self.projection,PixelColumns):
            require_integer(self.projection.channels,'pixel channels')
            require_integer(self.projection.pixels,'pixel count')
            if self.kernel!=1 or self.projection.channels*self.projection.pixels!=self.cin:
                raise ValueError('pixel coefficients differ from the original dense matrix')
        elif isinstance(self.projection,ChannelGroups):
            if self.cin>2048 or self.kernel not in (1,3) or type(self.projection.channels) is not tuple or not self.projection.channels:
                raise ValueError('composite weights need1x1/3x3 channel groups')
            for count in self.projection.channels:
                require_integer(count,'composite channel count')
            if sum(self.projection.channels)!=self.cin:
                raise ValueError('composite channels differ from original weights')
        elif isinstance(self.projection,Stem):
            require_integer(self.projection.stride,'stem stride')
            require_integer(self.projection.padding,'stem padding',minimum=0)
            if self.stem_channels>64:
                raise ValueError('stem matrix exceeds its declared64 channels')
        elif isinstance(self.projection,FourForward):
            if self.kernel!=4 or self.transpose or any(type(x) is not bool for x in (self.projection.prologue,self.projection.bias)):
                raise ValueError('invalid forward four-phase coefficient map')
        elif isinstance(self.projection,FourReverse):
            if self.kernel!=4 or not self.transpose or self.slot!=10 or type(self.projection.bias) is not bool:
                raise ValueError('invalid reverse four-phase coefficient map')
        elif not isinstance(self.projection,Columns):
            raise ValueError('unknown coefficient map')

    @property
    def stem_geometry(self):
        s,p=self.projection.stride,self.projection.padding
        first=(-p)//s
        return first,((self.kernel-1-p)//s-first)//3+1

    @property
    def stem_channels(self):
        _,groups=self.stem_geometry
        return groups*groups*self.projection.stride**2*self.cin

    @property
    def matrix_shape(self):
        physical=(self.projection.padded_channels*self.projection.pixels if isinstance(self.projection,PixelColumns)
                  else sum(consumer_chunks(count)*64 for count in self.projection.channels) if isinstance(self.projection,ChannelGroups)
                  else 64 if isinstance(self.projection,Stem) else self.cin*self.kernel**2 if isinstance(self.projection,Columns) else self.cin)
        return (physical,self.cout) if self.transpose else (self.cout,physical)

    @property
    def chunks(self):
        k=self.matrix_shape[1]
        return k//64 if isinstance(self.projection,ChannelGroups) and not self.transpose else consumer_chunks(k)

    @property
    def pointwise(self):
        return isinstance(self.projection,(Columns,PixelColumns)) or isinstance(self.projection,ChannelGroups) and self.kernel==1

    def state_ordinal(self,index):
        return state_ordinal(index,self.cin,self.cout,self.state_order)

    def source_index(self,n,k,tap,phase=0):
        """Return an original-weight element, or an explicit padded zero."""
        nv,kv=self.matrix_shape
        if n<0 or k<0 or n>=nv or k>=kv:
            return None
        if isinstance(self.projection,PixelColumns):
            co,physical=(k,n) if self.transpose else (n,k)
            pixel,channel=divmod(physical,self.projection.padded_channels)
            if tap!=4 or channel>=self.projection.channels:
                return None
            return co*self.cin+channel*self.projection.pixels+pixel
        if isinstance(self.projection,ChannelGroups):
            co,physical=(k,n) if self.transpose else (n,k)
            t=8-tap if self.transpose else tap
            if tap not in range(9) or self.kernel==1 and t!=4:
                return None
            original=consumer=0
            for count in self.projection.channels:
                next_consumer=consumer+consumer_chunks(count)*64
                if physical<next_consumer:
                    return ((co*self.cin+original+physical-consumer)*self.kernel**2+(0 if self.kernel==1 else t)
                            if physical-consumer<count else None)
                original+=count
                consumer=next_consumer
            return None
        if isinstance(self.projection,Columns):
            return k*self.cin*self.kernel**2+n if self.transpose else n*self.cin*self.kernel**2+k
        if isinstance(self.projection,Stem):
            co,physical=(k,n) if self.transpose else (n,k)
            if physical>=self.stem_channels:
                return None
            group,ci=divmod(physical,self.cin)
            shifted,phase_id=divmod(group,self.projection.stride**2)
            first,groups=self.stem_geometry
            gy,gx=divmod(shifted,groups)
            a,b=divmod(phase_id,self.projection.stride)
            ty,tx=divmod(8-tap if self.transpose else tap,3)
            ky=self.projection.stride*(ty+first+3*gy)+a+self.projection.padding
            kx=self.projection.stride*(tx+first+3*gx)+b+self.projection.padding
            if not (0<=ky<self.kernel and 0<=kx<self.kernel):
                return None
        else:
            a,b=divmod(phase,2)
            ty,tx=divmod(tap,3)
            co,ci=(k,n) if self.transpose else (n,k)
            ky,kx=(3-a-2*ty,3-b-2*tx) if self.transpose else (2*ty-1+a,2*tx-1+b)
        return ((co*self.cin+ci)*self.kernel+ky)*self.kernel+kx

    def objects(self,taps4=None):
        n,k=self.matrix_shape
        chunks=self.chunks
        if isinstance(self.projection,(FourForward,FourReverse)):
            if taps4 is None or len(taps4)!=4 or any(len(taps)!=4 for taps in taps4):
                raise ValueError('four-phase packing requires the actual consumer tap table')
            pro=self.projection.prologue if isinstance(self.projection,FourForward) else True
            used=4*chunks*(4+int(pro))
            if isinstance(self.projection,FourForward) and self.projection.bias:
                used+=4+int(pro)
            if isinstance(self.projection,FourReverse) and self.projection.bias:
                used+=4
            count=used+(13 if self.transpose else 2)
        else:
            per=self.slot if self.transpose else 2 if self.pointwise else 10
            count=chunks*per+(13 if self.transpose else 4)
        return WeightObjects((n+127)//128,count,{})

    def tiles(self,taps4=None):
        n,k=self.matrix_shape
        chunks=self.chunks
        values=self.cin*self.cout*self.kernel**2
        if isinstance(self.projection,(FourForward,FourReverse)):
            self.objects(taps4)
            pro=self.projection.prologue if isinstance(self.projection,FourForward) else True
            phase_base=0
            targets=[]
            for phase,taps in enumerate(taps4):
                if isinstance(self.projection,FourReverse) and self.projection.bias:
                    phase_base+=1
                for ch in range(chunks):
                    for ordinal,(ty,tx) in enumerate(taps):
                        targets.append((phase_base+ch*(4+int(pro))+int(pro)+ordinal,ch,ty*3+tx,phase))
                phase_base+=chunks*(4+int(pro))
                if phase==0 and isinstance(self.projection,FourForward) and self.projection.bias:
                    phase_base+=4+int(pro)
        else:
            pro=self.slot==10 if self.transpose else True
            per=self.slot if self.transpose else 2 if self.pointwise else 10
            taps=((0,) if isinstance(self.projection,Columns) else (4,)) if self.pointwise else range(9)
            targets=[(ch*per+int(pro)+(4 if self.transpose and self.pointwise else 0 if self.pointwise else tap),ch,tap,0)
                     for ch in range(chunks) for tap in taps]
        for slot,ch,tap,phase in targets:
            for first_n in range(0,n,16):
                for first_k in range(0,64,8):
                    indices=tuple(self.state_ordinal(self.source_index(first_n+j,ch*64+first_k+l,tap,phase)) for l in range(8) for j in range(16))
                    # Unwritten object bytes already represent exact zero records.
                    if all(index is None for index in indices):
                        continue
                    yield gather_weight_group(indices,values,ObjectBand(slot,first_n,first_k//8,0,144))
