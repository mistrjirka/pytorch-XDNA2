"""Continuous loss reductions; payloads never carry a per-frame header."""
from dataclasses import dataclass
from itertools import islice
from math import gcd, prod

from dma_program import DmaFrame, DmaLocks
from stage_storage import require_integer

FRAME = 1024  # second-input slot is smaller than the first
STATE_STRIDE = 10240
STATE_VALUES = 1024
P_BASE = 4096
SLOTS = 2  # ping-pong frames per resident port in core and memtile
PARTIALS_BYTES = 8 * 4 * 4  # one FP32 scalar per NPU2 core, column then row
QUEUE_REPEAT = 1 << 8  # shim/local queue repeat field
QUEUE_ENTRIES = 4  # hardware queue depth per channel
FEED = SLOTS * QUEUE_REPEAT
# An input token need not retire the two memtile slots, two core slots,
# or one packet in flight between them. Preserve that many ring credits.
LAG = SLOTS + SLOTS + 1
SHIM_STRIDE_HALFWORDS = 1<<21  # 20-bit word stride


@dataclass(frozen=True)
class CompactCast:
    count: int
    widen: bool
    rhs = False
    map = True
    seeded = False
    step = FRAME//4

    def __post_init__(self):
        require_integer(self.count,'compact cast values')
        if self.count > 0x7fffffff:
            raise ValueError('compact cast exceeds signed count ABI')

    @property
    def mode(self):return 18 if self.widen else 19
    @property
    def reduce_values(self):return self.count
    @property
    def parts(self):
        full,tail=divmod(self.count-1,self.step)
        return full,tail+1
    def lengths(self,n):
        bf=(n+1)//2*4
        return (bf,n*4) if self.widen else (n*4,bf)
    @property
    def bytes(self):return self.lengths(self.count)[0]
    @property
    def output_bytes(self):return self.lengths(self.count)[1]
    def taps(self,data,first,count,length):
        return [DmaFrame(data,count*length,first*self.lengths(self.step)[0])]
    def dst_taps(self,data,first,count,length):
        return [DmaFrame(data,count*length,first*self.lengths(self.step)[1])]
    def feed_count(self,first,remaining):return min(remaining,2*QUEUE_ENTRIES*QUEUE_REPEAT)


@dataclass(frozen=True)
class RasterCast(CompactCast):
    batch: int
    channels: int
    height: int
    width: int
    stride: int
    base: int

    def __post_init__(self):
        super().__post_init__()
        if self.count!=self.batch*self.channels*self.height*self.width or not 0<self.channels<=self.stride or self.stride not in (64,128):
            raise ValueError('invalid raster cast geometry')
    @property
    def mode(self):return (20 if self.widen else 21)|(self.channels<<8)
    @property
    def lanes(self):return (self.channels+1)&~1
    @property
    def step(self):
        cap=min(self.width,FRAME//(4*self.channels),FRAME//(2*self.lanes))
        return next(n for n in range(cap,0,-1) if self.width%n==0)
    @property
    def panels(self):return self.width//self.step
    @property
    def parts(self):return self.batch*self.height*self.panels-1,self.step
    def lengths(self,n):
        bf,fp=n*self.lanes*2,n*self.channels*4
        return (bf,fp) if self.widen else (fp,bf)
    @property
    def raster_bytes(self):
        return self.base+(((self.batch*(self.height+2)-3)*(self.width+2)+self.width-1)*self.stride+self.lanes)*2
    @property
    def bytes(self):return self.raster_bytes if self.widen else self.count*4
    @property
    def output_bytes(self):return self.count*4 if self.widen else self.raster_bytes
    def segments(self,first,count):
        while count:
            sheet,y=divmod(first,self.height)
            batch,panel=divmod(sheet,self.panels)
            n=min(count,self.height-y,1023)  # shim ND wrap field
            yield n,batch,y,panel*self.step
            first+=n;count-=n
    def frames(self,data,first,count,length,raster):
        result=[]
        for n,b,y,x in self.segments(first,count):
            step=self.step
            if raster:
                wp=self.width+2
                offset=self.base+2*((b*(self.height+2)+y)*wp+x)*self.stride
                dims=((n,wp*self.stride*2),(step,self.stride*2),(self.lanes*2,1))
            else:
                area=self.width*self.height
                offset=4*(b*self.channels*area+y*self.width+x)
                dims=((n,self.width*4),(self.channels,area*4),(step*4,1))
            result.append(DmaFrame(data,n*length,offset,dimensions=dims))
        return result
    def taps(self,data,first,count,length):return self.frames(data,first,count,length,self.widen)
    def dst_taps(self,data,first,count,length):return self.frames(data,first,count,length,not self.widen)
    def feed_count(self,first,remaining):
        # Two legs share the 16-BD bank. Each rectangle remains within a
        # sample or canonical padded row, and uses at most three dimensions.
        for count in range(min(remaining,2*QUEUE_ENTRIES*QUEUE_REPEAT)//2*2,0,-2):
            if len(list(self.segments(first,count)))<=8:return count
        raise ValueError('no paired raster cast wave fits the DMA bank')


@dataclass(frozen=True)
class LossReduce:
    reduce_values: int
    reduce_kind: int
    reduce_field: int = 0  # 0 flat; 1/2/3 interleaved P/M/V

    def __post_init__(self):
        require_integer(self.reduce_values,'loss payload count')
        require_integer(self.reduce_kind,'loss reduction mode')
        require_integer(self.reduce_field,'loss source field',minimum=0)
        if (self.reduce_values > 0x7fffffff or self.reduce_kind not in (1,2,3,4,5,6,7,8,10,11,12,13,15,16)
                or self.reduce_field > 3 or self.reduce_field and self.reduce_kind not in (3,4)
                or self.reduce_kind==4 and self.reduce_values!=1):
            raise ValueError('invalid streaming loss reduction')

    @property
    def key(self):
        return f'float_reduce_reduce_n{self.reduce_values}_m{self.reduce_kind}_f{self.reduce_field}'

    @property
    def rhs(self):
        return self.reduce_kind not in (3,4,12,13,16)

    @property
    def step(self):
        return STATE_VALUES if self.reduce_field else FRAME//self.item

    @property
    def item(self):
        return 2 if self.reduce_kind in (3,4,5,16) else 4

    @property
    def map(self): return self.reduce_kind >= 6

    @property
    def seeded(self): return self.reduce_kind in (7,8)

    @property
    def output_bytes(self): return self.bytes if self.map else 4

    def dst_taps(self,data,first,count,length): return self.taps(data,first,count,length)

    @property
    def parts(self):
        full,tail = divmod(self.reduce_values-1,self.step)
        return full,tail+1

    @property
    def bytes(self):
        full,tail = self.parts
        n = (tail*self.item+3)//4*4
        return (full*STATE_STRIDE+P_BASE+(self.reduce_field-1)*2048+n
                if self.reduce_field else full*FRAME+n)

    @property
    def rhs_bytes(self): return self.bytes

    @property
    def mode(self): return self.reduce_kind

    def lengths(self,count):
        n = (count*self.item+3)//4*4
        return n,n

    def feed_count(self,first,remaining):
        # A flat operand uses one shim BD across all queued ring entries.
        # Each entry covers 2 slots × 256 traversals. A drained map leaves
        # all four entries free; a reduction's source token can leave the
        # last entry live (LAG frames), so reserve one entry after wave one.
        # Interleaved state retains its stricter shim ND descriptor limit.
        if self.reduce_field:
            return min(FEED,remaining)
        entries = QUEUE_ENTRIES - int(first != 0 and not self.map)
        return min(entries * FEED,remaining)

    def taps(self,data,first,count,length,right=False):
        return [self.tap(data,first,count,length)]

    def tap(self,data,first,count,length):
        if not self.reduce_field:
            return DmaFrame(data,count*length,first*FRAME)
        off = first*STATE_STRIDE+P_BASE+(self.reduce_field-1)*2048
        if count==1:
            return DmaFrame(data,length,off)
        assert length==2048
        dims = ((count,STATE_STRIDE),(length,1))
        return DmaFrame(data,prod(n for n,_ in dims),off,dimensions=dims)


@dataclass(frozen=True)
class StatsMean:
    """Core-major, then plane-major FP32 channel sums in one backing BO."""
    channels: int
    width: int
    plane_bytes: int
    reduce_values: int  # final divisor (1 for FP32 sum)
    narrow: int

    def __post_init__(self):
        if (self.width not in (64,128) or self.channels <= 0 or not 0 < self.reduce_values <= 1<<24 or
                self.narrow not in (0,1) or not self.narrow and self.reduce_values != 1 or
                self.plane_bytes < 32*16384 or self.plane_bytes % 4096 or self.plane_bytes >= 1<<22 or
                self.bytes > 1<<28 or self.planes >= 1<<9):
            raise ValueError('invalid streaming statistics geometry')

    @property
    def planes(self): return (self.channels+self.width-1)//self.width

    @property
    def key(self):
        return f'float_reduce_stats_{self.channels}_{self.width}_{self.plane_bytes}_{self.reduce_values}_{self.narrow}'

    @property
    def bytes(self): return self.planes*self.plane_bytes

    rhs_bytes = output_bytes = 4
    rhs = map = seeded = False
    step = 128

    @property
    def mode(self):
        last = self.channels-(self.planes-1)*self.width
        return 14 | (last<<8) | ((self.width==64)<<16) | (self.narrow<<17) | (self.planes<<18)

    @property
    def parts(self): return 32*self.planes-1,self.step

    def lengths(self,count): return 512,4

    def feed_count(self,first,remaining):
        # Paired ring entries: max 512 frames / 256 passes. A wire
        # descriptor spans one core slab. One of the shim's 16 BDs
        # belongs to the terminal output, leaving 15 for each input part.
        available = 15*self.planes-first%self.planes
        return min(FEED,remaining,available)&~1

    def taps(self,data,first,count,length):
        taps = []
        end = first+count
        while first < end:
            core,plane = divmod(first,self.planes)
            n = min(end-first,self.planes-plane)
            off = plane*self.plane_bytes+core*16384
            taps.append(DmaFrame(data,n*length,off,dimensions=((n,self.plane_bytes),(8,256),(64,1))))
            first += n
        return taps


@dataclass(frozen=True)
class Bf16RowMean:
    batch: int
    channels: int
    height: int
    width: int
    stride: int
    wp: int
    output_stride: int = 0
    reverse: int = 0  # physical raster is the second logical operand
    planar: int = 0  # publish the gradient in ordinary NCHW order

    def __post_init__(self):
        for n in (self.batch,self.channels,self.height,self.width,self.stride,self.wp):
            require_integer(n,'BF16 MSE row geometry')
        if (self.channels>self.stride or self.wp!=self.width+2 or self.stride not in (64,128)
                or self.reduce_values>1<<24 or self.output_stride not in (0,64,128) or self.reverse not in (0,1)
                or self.output_stride and self.channels>self.output_stride
                or self.planar not in (0,1) or self.planar and (self.output_stride or (self.height*self.width)%2)):
            raise ValueError('unsupported BF16 MSE row geometry')

    @property
    def rhs(self): return True

    @property
    def key(self):
        base=f'float_reduce_reduce_rows_b{self.batch}_c{self.channels}_h{self.height}_w{self.width}_s{self.stride}'
        if self.planar: base+='_planar'
        elif self.map: base+=f'_d{self.output_stride}'
        return base+'_rev' if self.reverse else base

    @property
    def map(self): return bool(self.output_stride or self.planar)

    @property
    def seeded(self): return self.map

    @property
    def output_bytes(self):
        return self.rhs_bytes if self.planar else self._row_bytes(self.output_stride) if self.map else 4

    def dst_taps(self,data,first,count,length):
        if self.planar:
            return self.taps(data,first,count,length,True)
        return self._taps(data,first,count,length,False,self.output_stride)

    @property
    def mode(self): return (9 if self.map else 5)|(self.channels<<8)

    @property
    def reduce_values(self): return self.batch*self.height*self.width*self.channels

    @property
    def flat_planar(self): return bool(self.planar and self.width%2)

    @property
    def step(self):
        if self.flat_planar:
            plane=self.height*self.width
            cap=min(512//((self.channels+1)&~1),2*self.width,plane)
            return next(n for n in range(cap//2*2,0,-2) if plane%n==0)
        # Odd planar panels read an extra halfword, with the same envelope
        # length for either alignment. The second slot holds 512 BF16 words.
        cap=min(512//((self.channels+1)&~1), 512//self.channels-(self.width&1),self.width)
        for n in range(cap,0,-1):
            if n%2==self.width%2 and self.width%n==0:
                return n
        raise AssertionError('no aligned BF16 panel')

    @property
    def panels(self): return self.width//self.step

    @property
    def parts(self):
        frames=self.height*self.width//self.step if self.flat_planar else self.height*self.panels
        return self.batch*frames-1,self.step

    @property
    def bytes(self): return self._row_bytes(self.stride)

    def _row_bytes(self,stride):
        pixels=(self.batch*(self.height+2)-3)*self.wp+self.width-1
        return (pixels*stride+((self.channels+1)&~1))*2

    @property
    def rhs_bytes(self): return (self.reduce_values+1)//2*4

    def lengths(self,count):
        return count*((self.channels+1)&~1)*2,(count+(0 if self.flat_planar else self.width&1))*self.channels*2

    def _segments(self,first,count):
        while count:
            row,panel=divmod(first,self.panels)
            batch,h=divmod(row,self.height)
            n=min(count,(self.height-h) if self.panels==1 else (self.panels-panel))
            # Y's plane stride is a word-count field. For larger strides,
            # enumerate linear channel spans; the packet emitter refills a
            # fixed shim bank instead of configuring a BD for every span.
            if (self.width%2 or self.height*self.width>=SHIM_STRIDE_HALFWORDS and self.channels>1 or
                    self.panels==1 and self.wp*max(self.stride,self.output_stride)>=SHIM_STRIDE_HALFWORDS):
                n=1
            yield n,batch,h,panel
            count-=n;first+=n

    def feed_count(self,first,remaining):
        # Both input chains and an output share the shim's 16 BDs. A
        # reduction reserves one BD for the resident scalar drain. A map
        # reserves one while its seed is live and accounts for the output
        # data as another rectangle in every segment.
        budget=15
        plane=self.height*self.width
        parity_stride=1+(plane&1)
        rhs_cost=(self.channels if plane*parity_stride>=SHIM_STRIDE_HALFWORDS else min(parity_stride,self.channels))
        cost=rhs_cost+1+(rhs_cost if self.planar else int(self.map))
        if self.flat_planar:
            # At most 3 raster row slices per even panel (step ≤ 2W).
            return max(2,min(remaining,budget//(cost+2))//2*2)
        n=sum(seg[0] for _,seg in zip(range(budget//cost),self._segments(first,min(FEED,remaining))))
        return max(2,n//2*2)  # an over-budget pair streams RHS in subchains

    def taps(self,data,first,count,length,right=False):
        return self._taps(data,first,count,length,right,self.stride)

    def _flat_taps(self,data,first,count,right):
        plane=self.height*self.width
        w=self.step
        pitch=((self.channels+1)&~1)*2
        for frame in range(first,first+count):
            b,p=divmod(frame*w,plane)
            if right:
                off=(b*self.channels*plane+p)*2
                if self.channels==1 or plane>=SHIM_STRIDE_HALFWORDS:
                    for c in range(self.channels):yield DmaFrame(data,2*w,off+c*plane*2)
                else:
                    yield DmaFrame(data,2*w*self.channels,off,dimensions=((self.channels,2*plane),(2*w,1)))
                continue
            left=w
            while left:
                h,x=divmod(p,self.width)
                n=min(left,self.width-x)
                off=2*(((b*(self.height+2)+h)*self.wp+x)*self.stride)
                yield DmaFrame(data,n*pitch,off,dimensions=((n,2*self.stride),(pitch,1)))
                left-=n;p+=n

    def _taps(self,data,first,count,length,right,stride):
        if self.flat_planar:return list(self._flat_taps(data,first,count,right))
        taps=[]
        for n,b,h,p in self._segments(first,count):
            w=self.step
            if right:
                plane=self.height*self.width
                off=(b*self.channels*plane+h*self.width+p*w)*2
                if self.width%2:
                    # Gather planar channels by parity when their stride is
                    # halfword-aligned. Core restores logical channel order.
                    assert n==1
                    stride=1+(plane&1)
                    panel_bytes=(w+1)*2
                    for group in range(min(stride,self.channels)):
                        members=1+(self.channels-group-1)//stride
                        pitch=plane*stride*2
                        source=(off+group*plane*2)&~3
                        if members==1:
                            taps.append(DmaFrame(data,panel_bytes,source))
                        elif pitch>=2*SHIM_STRIDE_HALFWORDS:
                            taps.extend(DmaFrame(data,panel_bytes,source+i*pitch) for i in range(members))
                        else:
                            taps.append(DmaFrame(data,members*panel_bytes,source,
                                                 dimensions=((members,pitch),(panel_bytes,1))))
                    continue
                if plane>=SHIM_STRIDE_HALFWORDS and self.channels>1:
                    taps.extend(DmaFrame(data,w*2,off+c*plane*2) for c in range(self.channels))
                    continue
                dims=((n,w*2),(self.channels,plane*2),(w*2,1))
            else:
                off=(((b*(self.height+2)+h)*self.wp+p*w)*stride)*2
                dims=((n,(self.wp if self.panels==1 else w)*stride*2),
                      (w,stride*2),(((self.channels+1)&~1)*2,1))
            if n==1:
                dims=dims[1:]
            taps.append(DmaFrame(data,n*length,off,dimensions=dims))
        return taps


@dataclass(frozen=True)
class Bf16OddPlanar:
    """Run backward in planar *word* order, including cross-plane words.

    Each live output lane reads one aligned raster word and chooses its half
    in-core. Both halves of a shared DDR word are produced in the same frame.
    Area 1 uses the same direct schedule, with no edge pass or temporary.
    """
    batch: int
    channels: int
    height: int
    width: int
    stride: int
    wp: int
    block_stride: int
    reverse: int

    def __post_init__(self):
        if (min(self.batch,self.channels,self.height,self.width)<=0 or self.channels>=1<<24
                or self.wp!=self.width+2 or self.stride not in (64,128)
                or self.block_stride<0 or self.channels>self.stride and (self.stride!=128 or not self.block_stride)
                or self.reverse not in (0,1) or self.reduce_values>1<<24):
            raise ValueError('invalid odd-area BF16 planar gradient')

    @property
    def key(self):
        return 'float_reduce_reduce_odd_planar_'+'_'.join(str(getattr(self,k)) for k in self.__dataclass_fields__)

    @property
    def plane(self):return self.height*self.width
    @property
    def reduce_values(self):return self.batch*self.channels*self.plane
    @property
    def step(self):return min(512,2*self.plane)
    @property
    def parts(self):
        full,tail=divmod(self.reduce_values-1,self.step)
        return full,tail+1
    @property
    def mode(self):return 9|(self.channels<<8)
    @property
    def bytes(self):
        block,lane=divmod(self.channels-1,self.stride)
        pixel=(self.batch*(self.height+2)-3)*self.wp+self.width-1
        return 2*(block*self.block_stride+pixel*self.stride+(lane&~1)+2)
    @property
    def rhs_bytes(self):return (self.reduce_values+1)//2*4
    output_bytes=rhs_bytes
    rhs=map=seeded=planar=True

    def lengths(self,n):return 4*n,4*((n+1)//2)

    def taps(self,data,first,count,length,right=False):
        start=first*self.step
        end=start+count*self.step if first+count<=self.parts[0] else self.reduce_values
        if right:
            return [DmaFrame(data,4*((end-start+1)//2),2*start)]
        out=[]
        while start<end:
            plane,p=divmod(start,self.plane)
            b,c=divmod(plane,self.channels)
            block,lane=divmod(c,self.stride)
            base=2*(block*self.block_stride+(b*(self.height+2)*self.wp)*self.stride+(lane&~1))
            length=min(end-start,self.plane-p)
            h,x=divmod(p,self.width)
            if x:
                n=min(length,self.width-x)
                out.append(DmaFrame(data,n*4,base+2*(h*self.wp+x)*self.stride,
                                    dimensions=((n,2*self.stride),(4,1))))
                length-=n;start+=n;h+=1
            rows,tail=divmod(length,self.width)
            if rows:
                out.append(DmaFrame(data,rows*self.width*4,base+2*h*self.wp*self.stride,
                                    dimensions=((rows,2*self.wp*self.stride),(self.width,2*self.stride),(4,1))))
                start+=rows*self.width;h+=rows
            if tail:
                out.append(DmaFrame(data,tail*4,base+2*h*self.wp*self.stride,
                                    dimensions=((tail,2*self.stride),(4,1))))
                start+=tail
        return out

    def dst_taps(self,data,first,count,length):return self.taps(data,first,count,length,True)

    def feed_count(self,first,remaining):
        # One BD each for RHS, output and live seed. Bound all raster
        # rectangles by the remaining bank; an exceptional pair is split
        # into chained source tasks by the emitter, without changing data.
        n=2
        while n+2<=min(FEED,remaining) and len(self.taps(None,first,n+2,4*self.step))<=13:
            n+=2
        return n


@dataclass(frozen=True)
class Bf16BlockedRows:
    batch: int
    channels: int
    height: int
    width: int
    block_stride: int
    output_block_stride: int
    reverse: int

    def __post_init__(self):
        minimum=self.batch*(self.height+2)*(self.width+2)*128
        if (min(self.batch,self.height,self.width)<=0 or not 128<self.channels<1<<24
                or (not self.map and self.channels>4096) or self.reduce_values>1<<24 or self.reverse not in (0,1)
                or self.block_stride<minimum or self.block_stride%2
                or self.output_block_stride and (self.output_block_stride<minimum or self.output_block_stride%2)):
            raise ValueError('invalid BF16 MSE blocked raster geometry')

    @property
    def key(self):return 'float_reduce_reduce_blocked_'+'_'.join(str(getattr(self,k)) for k in self.__dataclass_fields__)
    @property
    def plane(self):return self.height*self.width
    @property
    def blocks(self):return (self.channels+127)//128
    @property
    def spatial_pairs(self):return (self.plane+1)//2
    @property
    def reduce_values(self):return self.batch*self.channels*self.plane
    @property
    def parts(self):return self.batch*self.spatial_pairs*self.blocks-1,2
    @property
    def mode(self):return (9 if self.map else 5)|(self.channels<<8)
    @property
    def map(self):return bool(self.output_block_stride)
    seeded=map
    rhs=True
    step=2
    @property
    def rhs_bytes(self):return (self.reduce_values+1)//2*4

    def _bytes(self,pitch):
        # A dead second lane of the last pair writes zero into the right halo.
        p=(self.batch*(self.height+2)-3)*(self.width+2)+self.width+(self.plane&1)
        return 2*((self.blocks-1)*pitch+128*p)

    @property
    def bytes(self):return self._bytes(self.block_stride)
    @property
    def output_bytes(self):return self._bytes(self.output_block_stride) if self.map else 4
    def lengths(self,n):return 512,1024

    def _slots(self,first,count):
        for k in range(first,first+count):
            pair,block=divmod(k,self.blocks)
            b,p=divmod(pair,self.spatial_pairs)
            yield b,2*p,block

    def _raster(self,data,first,count,pitch):
        while count:
            (batch,p,block),=self._slots(first,1)
            y,x=divmod(p,self.width)
            at=2*(block*pitch+128*((batch*(self.height+2)+y)*(self.width+2)+x))
            contiguous=x+1<self.width or p+1==self.plane
            n=min(count,self.blocks-block) if contiguous and pitch<SHIM_STRIDE_HALFWORDS else 1
            if n>1:
                yield DmaFrame(data,n*512,at,dimensions=((n,2*pitch),(512,1)))
            elif contiguous:
                yield DmaFrame(data,512,at)
            else:
                yield DmaFrame(data,256,at)
                yield DmaFrame(data,256,at+3*256)
            count-=n;first+=n

    def _planar(self,data,first,count):
        # One class at even BF16 pitch, two parity classes at odd pitch;
        # each shim BD starts on a four-byte word, not a halfword.
        group_step=1+(self.plane&1)
        for batch,p,block in self._slots(first,count):
            c=128*block
            live=min(128,self.channels-c)
            plane_origin=(batch*self.channels+c)*self.plane
            for q in (p,min(p+1,self.plane-1)):
                for parity in range(min(live,group_step)):
                    members=1+(live-1-parity)//group_step
                    at=((plane_origin+parity*self.plane+q)*2)&~3
                    stride=2*self.plane*group_step
                    if members==1 or stride>=2*SHIM_STRIDE_HALFWORDS:
                        for j in range(members):yield DmaFrame(data,4,at+j*stride)
                    else:
                        yield DmaFrame(data,4*members,at,dimensions=((members,stride),(4,1)))
                # Fixed FIFO slot for all channel blocks. These bytes are
                # read inside the input BO and masked before any arithmetic.
                padding=(128-live)*4
                while padding:
                    n=min(padding,self.rhs_bytes)
                    yield DmaFrame(data,n,0)
                    padding-=n

    def taps(self,data,first,count,length,right=False):
        return list(self._planar(data,first,count) if right else self._raster(data,first,count,self.block_stride))
    def dst_taps(self,data,first,count,length):return list(self._raster(data,first,count,self.output_block_stride))
    def feed_count(self,first,remaining):
        cost=lambda n: len(self.taps(None,first,n,0))+len(self.taps(None,first,n,0,True))+(len(self.dst_taps(None,first,n,0)) if self.map else 0)
        n=2
        while n+2<=min(FEED,remaining) and cost(n+2)<=15:n+=2
        # Whole-block-group feeds share one tap shape and replay one
        # template; split groups only past the 16-BD bank. Odd block counts
        # fall back to pairs, whose phase cycle stays bounded.
        while n>2 and self.blocks % n:
            n-=2
        return n


@dataclass(frozen=True)
class RasterSigmoid:
    batch: int
    height: int
    base: int
    pitch: int

    def __post_init__(self):
        if not (0<self.batch and 0<self.height<=1023 and self.height%2==0 and self.base>=0 and
                self.base%4==0 and self.pitch==130*128 and self.sample<4*(1<<20)):
            raise ValueError('invalid C3 sigmoid raster')

    @property
    def sample(self):return (self.height+2)*self.pitch
    @property
    def bytes(self):return self.base+(self.batch-1)*self.sample+(self.height-1)*self.pitch+127*128+8
    output_bytes=bytes
    @property
    def key(self):return 'float_reduce_sigmoid_'+ '_'.join(map(str,(self.batch,self.height,self.base,self.pitch)))
    @property
    def parts(self):return self.batch*self.height,0
    step=512
    mode=17
    map=True
    rhs=False
    seeded=False
    @property
    def reduce_values(self):return self.batch*self.height*self.step


def _flat_map_partition(full, tail, step, columns, rows, slots=SLOTS):
    """Contiguous column ranges, with round-robin workers inside each range."""
    if tail == step:
        full += 1
        tail = 0
    pairs, edge = divmod(full, slots * columns * rows)
    edge += bool(tail)
    first = 0
    result = []
    for c in range(columns):
        # With bulk in every column, put a short final frame in the last
        # column, after all full frames, so column bases stay word-aligned.
        side = columns - 1 - c if pairs and tail else c
        count = sum(min(rows, max(0, edge - (slot * columns + side) * rows)) for slot in range(slots))
        ends = tuple(tail if first + pairs * slots * rows + i + 1 == full + 1 and tail else step
                     for i in range(count))
        result.append((first, ends))
        first += pairs * slots * rows + count
    return pairs, result


def _emit_row_packet_map(program,dma,x,y,target,spec,complete,seed,partials=None):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_BROADCAST, PACKET_ROWS, lock_value_address
    from dma_program import ResidentDmaWave
    from float_loss import loss_dispatch_words
    from split_transfers import output_depth, start_dispatch

    array = program.array
    rows = len(PACKET_ROWS)
    sigmoid = isinstance(spec,RasterSigmoid)
    raster_cast = isinstance(spec,RasterCast)
    bf16 = isinstance(spec,(Bf16RowMean,Bf16OddPlanar,Bf16BlockedRows))
    planar = bf16 and getattr(spec,'planar',False)
    reduction = bf16 and not spec.map
    if reduction and partials is None:
        raise ValueError('row MSE reduction requires its FP32 partials argument')
    pass_slots = 1 if bf16 else SLOTS
    if sigmoid:
        # Split the 128 pixels across columns. Choose a frame width such
        # that each sample contains whole ping-pong passes on all four rows.
        stripe = 128//len(array.shims)
        pieces = SLOTS*rows//gcd(spec.height,SLOTS*rows)
        pixels = stripe//pieces
        step = pixels*4
        pairs = spec.batch*spec.height*pieces//(SLOTS*rows)
        columns = [(0,()) for _ in array.shims]
        lengths = lambda _: (pixels*8,pixels*8)
    else:
        step = spec.step
        pairs, columns = _flat_map_partition(*spec.parts,step,len(array.shims),rows,pass_slots)
        lengths = spec.lengths
    cs, ms = (getattr(program.placement,n).stage('float_reduce') for n in ('core','memory'))
    ci, cr, co = (cs.frame(n) for n in ('in','second','out'))
    mi, mr, mo = (ms.frame(n) for n in ('in','second','out'))
    active = lambda c,r: bool(pairs or r < len(columns[c][1]))
    program.select_engine('float_reduce',active=active)
    output_depth(array,1 if bf16 else 2,columns=tuple(c for c in range(len(columns)) if active(c,0)))
    if spec.seeded and seed is None:
        raise ValueError('MSE backward requires the device seed word')

    def words(c,r):
        if not active(c,r):
            return loss_dispatch_words(())
        sizes = columns[c][1][r::rows]
        tail = sizes[-1] if sizes and sizes[-1] != step else 0
        full = pairs*pass_slots + len(sizes) - bool(tail)
        p = (0,)*21+(1 if reduction else 2,spec.mode,full,step,tail,spec.reduce_values)
        if bf16:
            p += (columns[c][0]+r,rows,int(reduction))+(0,)*8
            if isinstance(spec,Bf16RowMean):
                p += (spec.height*spec.panels if spec.width%2 and not spec.flat_planar else 0,
                      ((spec.height*spec.width)&1) | (spec.reverse<<1) | (spec.planar<<2))
            elif isinstance(spec,Bf16OddPlanar):
                p += (spec.plane,8 | (spec.reverse<<1))
            else:
                p += (spec.plane,16 | (spec.reverse<<1))
        return loss_dispatch_words(p)

    def layout(c, groups, standing):
        mb = array.memory[c]
        ml = mb.locks
        pipes = {}
        def add(tile,direction,ch,frame):
            pipes.setdefault((tile.row.value,direction,ch),(tile,[]))[1].append(frame)
        def local(binding,n,offset,a,b,credits=1,packet=None):
            return DmaFrame(binding.arena,n,offset,packet,DmaLocks(a,b,credits,credits))
        for slot, sizes in enumerate(groups):
            widths = tuple(lengths(n) for n in sizes)
            byte_totals = [sum(n for n,_ in widths),sum(m for _,m in widths)]
            right_output = isinstance(spec,CompactCast) or planar
            out_total = byte_totals[right_output]
            slot = 0 if bf16 else slot
            if not bf16 or reduction:
                add(mb.tile,D.S2MM,4,local(mb,byte_totals[0],mi.slot_offset(slot),ml[0],ml[1],INPUT_PARTS))
                if spec.rhs:
                    add(mb.tile,D.S2MM,5,local(mb,byte_totals[1],mr.slot_offset(slot),ml[10],ml[11],INPUT_PARTS))
            xi, yi, oi = mi.slot_offset(slot),mr.slot_offset(slot),mo.slot_offset(slot)
            for r,(n,m) in enumerate(widths):
                cb = array.cores[c][r]
                ie, iff, re, rf, oe, of, _ = cb.locks
                me, mf = ml[2+2*r:4+2*r]
                packet = (0,PACKET_ROWS[r])
                # Return all slot credits only as its packets drain.
                xcredits = INPUT_PARTS-r if (not bf16 or reduction) and r+1 == len(widths) else 1
                if bf16 and not reduction:
                    add(mb.tile,D.S2MM,4,local(mb,n,xi,ml[0],ml[1]))
                    add(mb.tile,D.S2MM,5,local(mb,m,yi,ml[10],ml[11]))
                add(mb.tile,D.MM2S,0,local(mb,n,xi,ml[1],ml[0],xcredits,packet))
                add(cb.tile,D.S2MM,0,local(cb,n,ci.slot_offset(slot),ie,iff))
                if spec.rhs:
                    add(mb.tile,D.MM2S,0,local(mb,m,yi,ml[11],ml[10],xcredits,packet))
                    add(cb.tile,D.S2MM,0,local(cb,m,cr.slot_offset(slot),re,rf))
                size = m if right_output else n
                if not reduction:
                    add(cb.tile,D.MM2S,0,local(cb,size,co.slot_offset(slot),of,oe))
                    add(mb.tile,D.S2MM,r,local(mb,size,oi,me,mf))
                    add(mb.tile,D.MM2S,1,local(mb,size,oi,mf,me))
                xi += n; yi += m; oi += size
            assert oi == mo.slot_offset(slot) + out_total
        configure = dma.configure_ring if standing else dma.configure
        return [configure(tile,direction,ch,frames) for (_,direction,ch),(tile,frames) in pipes.items()]

    preload = []
    for c, (first, ends) in enumerate(columns):
        if not active(c,0):
            continue
        mb = array.memory[c]
        ml = mb.locks
        if spec.rhs:
            npu_write32(address=lock_value_address(c,1,10),value=(1 if bf16 else SLOTS)*INPUT_PARTS)
        if bf16:
            npu_write32(address=lock_value_address(c,1,0),value=INPUT_PARTS)
            for r in range(rows):
                if active(c,r):
                    npu_write32(address=lock_value_address(c,r+2,0),value=1)
                    npu_write32(address=lock_value_address(c,r+2,2),value=1)
        if spec.seeded:
            live = min(rows, pairs*rows+len(ends))
            locks = DmaLocks(ml[0],ml[1],INPUT_PARTS,INPUT_PARTS)
            # Bulk ingress writes slot 0 while the seed still owns slot 1.
            at = mi.slot_offset(1)
            # Broadcast keeps the seed inside the even channel's 24-BD
            # bank when a column has two full groups of binary packets.
            broadcast = live == rows
            copies = 1 if broadcast else live
            preload.append(dma.configure(mb.tile,D.S2MM,4,[DmaFrame(mb.arena,4*copies,at,locks=locks)]))
            sends = [DmaFrame(mb.arena,4,at,(0,PACKET_BROADCAST),
                              DmaLocks(ml[1],ml[0],INPUT_PARTS,INPUT_PARTS))] if broadcast else []
            for r in range(live):
                if not broadcast:
                    credits = INPUT_PARTS-live+1 if r==live-1 else 1
                    sends.append(DmaFrame(mb.arena,4,at+4*r,(0,PACKET_ROWS[r]),
                                          DmaLocks(ml[1],ml[0],credits,credits)))
                cb = array.cores[c][r]
                preload.append(dma.configure(cb.tile,D.S2MM,0,[DmaFrame(cb.arena,4,ci.offset+3072,
                                      locks=DmaLocks(cb.locks[0],cb.locks[1]))]))
            preload.extend((dma.configure(mb.tile,D.MM2S,0,sends),
                            dma.configure(array.shims[c],D.MM2S,0,[DmaFrame(seed,4)],repeat_count=copies-1)))
    start_dispatch(array,words)
    if preload:
        dma.start(*preload)

    if bf16:
        # Allocate once per column: 15 descriptors across the three legs,
        # leaving one BD live for the seed. Limit subwaves by those bank
        # partitions, and local passes by the four queue entries × 256.
        banks = (3,4,8)
        residents = [[ResidentDmaWave(dma) for _ in banks] for _ in columns]
        if reduction:
            gathers,drains,workers=_start_partial_gather(program,dma,partials,cs,ms,active)
        suffix_rhs = isinstance(spec,Bf16RowMean) and spec.width%2 and not spec.flat_planar and (
            spec.height*spec.width*(1+((spec.height*spec.width)&1))>=SHIM_STRIDE_HALFWORDS and
            spec.channels>banks[2])
        # On the blocked route there are only two RHS packet geometries:
        # a full 128-channel block and the short final block. For an
        # in-field plane stride both fit together in the eight RHS BDs.
        blocked_rhs = isinstance(spec,Bf16BlockedRows) and 2*spec.plane*(1+(spec.plane&1)) < 2*SHIM_STRIDE_HALFWORDS
        rhs_templates = [{} for _ in columns] if blocked_rhs else None
        if blocked_rhs:
            examples=(spec.taps(y,index,1,0,True) for index in (0,spec.blocks-1))
            layouts={tuple((f.length,f.dimensions) for f in frames) for frames in examples}
            if sum(map(len,layouts))>banks[2]:
                blocked_rhs=False

        def taps(first,count):
            end = spec.parts[0]+1
            last = spec.parts[1] if first+count==end else step
            n,m = lengths(last)
            if count>1:
                n,m = lengths(step)
            return ([] if reduction else spec.dst_taps(target,first,count,m if planar else n),
                    spec.taps(x,first,count,n),spec.taps(y,first,count,m,True))

        def window(c,first,limit):
            # Descriptor counts, not logical frame counts, determine shim
            # refills. Stop looking after the local queue capacity.
            if suffix_rhs or blocked_rhs:
                return 1,taps(first,1)
            lo,hi=0,limit+1
            while hi-lo>1:
                mid=(lo+hi)//2
                if all(len(f)<=cap for f,cap in zip(taps(first,mid),banks)):
                    lo=mid
                else:
                    hi=mid
            return max(1,lo),taps(first,max(1,lo))

        def waves(offsets,remaining):
            # Over-bank single frames can still fit the frame-granular
            # memtile slot. Drain source subchains before the final sink
            # fence, rather than waiting for a four-row ingress packet.
            while any(remaining):
                lanes = []
                for c,total in enumerate(remaining):
                    if not total:
                        continue
                    n,frames=window(c,offsets[c],total)
                    lanes.append((c,frames))
                    offsets[c]+=n
                    remaining[c]-=n
                def push(c,frames,i,part):
                    start=part*banks[i]
                    chunk=frames[i][start:start+banks[i]]
                    if not chunk:
                        return None
                    d=D.S2MM if i==0 else D.MM2S
                    ch=1 if i==2 else 0
                    tasks=((array.shims[c],d,ch,tuple(chunk),0,True),)
                    if i==2 and blocked_rhs:
                        key=tuple((f.length,f.dimensions) for f in chunk)
                        if key not in rhs_templates[c]:
                            rhs_templates[c][key]=ResidentDmaWave(dma)
                        resident=rhs_templates[c][key]
                        resident.launch(tasks,(0,),synchronize=False)
                    else:
                        resident=residents[c][i]
                        resident.launch(tasks,(0,),synchronize=False,window_banks=(banks[i],),
                                        uniform_suffix=i==2 and suffix_rhs)
                    return resident

                # Arm the sink before the sources: a multi-frame wave can
                # back up at the one-slot output credits otherwise.
                sinks=[push(c,fs,0,0) for c,fs in lanes]
                # Additional source/sink segments are only needed if the
                # 16-BD bank or 20-bit stride split one logical frame.
                rounds=max((len(fs[i])+banks[i]-1)//banks[i] for _,fs in lanes for i in (1,2))
                for part in range(rounds):
                    live=[push(c,fs,i,part) for c,fs in lanes for i in (1,2)]
                    for resident in live:
                        if resident:
                            resident.fence()
                for resident in sinks:
                    if resident:
                        resident.fence()
                for part in range(1,max((len(fs[0])+banks[0]-1)//banks[0] for _,fs in lanes)):
                    for c,fs in lanes:
                        resident=push(c,fs,0,part)
                        if resident:
                            resident.fence()
                if preload:
                    # Max-sized shards all perform a first sink; empty
                    # columns may still need the final fringe's seed.
                    if len(lanes)==sum(active(c,0) for c in range(len(columns))):
                        dma.free_synced(preload)
                        preload.clear()

        offsets=[first for first,_ in columns]
        rings=[]
        if pairs:
            rings=[ring for c in range(len(columns)) for ring in layout(c,((step,)*rows,),True)]
            cap=(QUEUE_ENTRIES-int(bool(preload) or reduction))*QUEUE_REPEAT
            for start in range(0,pairs,cap):
                n=min(cap,pairs-start)
                for ring in rings:
                    dma.queue_ring(ring,n)
                waves(offsets,[n*rows]*len(columns))
                for ring in rings:
                    dma.ring_progress(ring,max(0,start+n-LAG) if reduction else start+n)
            if not reduction:
                dma.free_synced(rings)
        fringe=[]
        for c,(_,sizes) in enumerate(columns):
            if sizes:
                fringe.extend(layout(c,(sizes[:rows],sizes[rows:]) if len(sizes)>rows else (sizes,),False))
        if fringe:
            dma.start(*fringe)
            waves(offsets,[len(sizes) for _,sizes in columns])
            if not reduction:
                dma.free_synced((*preload,*fringe))
        if reduction:
            dma.retire_drained((*gathers,*drains,*rings,*fringe),drains)
        for c,rs in enumerate(residents):
            for resident in (*rs,*(rhs_templates[c].values() if blocked_rhs else ())):
                resident.finish()
            for r in range(rows):
                if active(c,r):
                    npu_write32(address=lock_value_address(c,r+2,2),value=SLOTS)
        complete()
        if reduction:
            _emit_fixed_combine(program,dma,partials,target,spec,workers,complete)
        return

    if sigmoid:
        rings = [ring for c in range(len(columns)) for ring in layout(c,((step,)*rows,)*SLOTS,True)]
        resident = ResidentDmaWave(dma)
        per_sample = spec.height*pieces//(SLOTS*rows)
        # Each shim BD has 64 sample iterations, and each local queue
        # holds four entries × 256 passes of the two ping-pong slots.
        cap = min(64,QUEUE_ENTRIES*QUEUE_REPEAT//per_sample,spec.batch)
        for first in range(0,spec.batch,cap):
            n = min(cap,spec.batch-first)
            for ring in rings:
                dma.queue_ring(ring,n*per_sample)
            tasks = []
            for c,shim in enumerate(array.shims):
                at = spec.base+first*spec.sample+c*stripe*128
                dims = ((cap,spec.sample),(spec.height,spec.pitch),(stripe,128),(8,1))
                for arg,direction in ((target,D.S2MM),(x,D.MM2S)):
                    frame = DmaFrame(arg,spec.height*stripe*8,at,dimensions=dims)
                    tasks.append((shim,direction,0,(frame,),n-1,True))
            resident.launch(tasks,range(len(tasks)),terminal_short_repeat=True)
            for ring in rings:
                dma.ring_progress(ring,(first+n)*per_sample)
        resident.finish()
        dma.free_synced(rings)
        complete()
        return

    residents = [ResidentDmaWave(dma) for _ in columns]

    def wave(extents):
        launched = []
        n,m = spec.lengths(spec.step)
        for c,first,count,ib,ob in extents:
            shim = array.shims[c]
            xs = spec.taps(x,first,count,n) if raster_cast else (DmaFrame(x,ib,first*n),)
            zs = spec.dst_taps(target,first,count,m) if raster_cast else (DmaFrame(target,ob,first*m),)
            tasks = [(shim,D.S2MM,0,tuple(zs),0,True),
                     (shim,D.MM2S,0,tuple(xs),0,True)]
            if spec.rhs:
                tasks.append((shim,D.MM2S,1,(DmaFrame(y,ob,first*m),),0,True))
            # Fence each shim task so the terminal extent can change only
            # the length field, without allocating a second descriptor.
            resident = residents[c]
            resident.launch(tasks,range(len(tasks)),synchronize=False,
                            update_linear_lengths=not raster_cast,window_banks=(8,8) if raster_cast else ())
            launched.append(resident)
        for resident in launched:
            resident.fence()

    n,m = spec.lengths(spec.step)
    if pairs:
        rings = [layout(c,((step,)*rows,)*SLOTS,True) for c in range(len(columns))]
        # Each local DMA queue holds four entries × 256 passes of the two
        # ping-pong slots. Seeded maps reserve the ingress seed's one entry.
        cap = (QUEUE_ENTRIES-bool(preload))*QUEUE_REPEAT
        group = SLOTS*rows
        starts = [0]*len(columns)
        while min(starts)<pairs:
            extents = []
            for c,(first,_) in enumerate(columns):
                start = starts[c]
                count = min(cap,pairs-start)
                if not count:
                    continue
                first += start*group
                if raster_cast:
                    # The source and destination share the 16 shim BDs.
                    # Bound each leg to eight rectangles in its resident bank.
                    count = sum(n for n,*_ in islice(spec.segments(first,count*group),8))//group
                    if not count:
                        raise ValueError('raster cast cannot fit a full row-packet pass')
                frames = count*group
                for ring in rings[c]:
                    dma.queue_ring(ring,count)
                extents.append((c,first,frames,frames*n,frames*m))
                starts[c] += count
            wave(extents)
            for c,rs in enumerate(rings):
                for ring in rs:
                    dma.ring_progress(ring,starts[c])
            if preload:
                dma.free_synced(preload)
                preload = []
        dma.free_synced(tuple(ring for rs in rings for ring in rs))

    edges, extents = [], []
    for c,(first,sizes) in enumerate(columns):
        if not sizes:
            continue
        first += pairs*SLOTS*rows
        edges.extend(layout(c,(sizes[:rows],sizes[rows:]) if len(sizes)>rows else (sizes,),False))
        ib, ob = map(sum,zip(*(spec.lengths(size) for size in sizes)))
        extents.append((c,first,len(sizes),ib,ob))
    if edges:
        dma.start(*edges)
        wave(extents)
        dma.free_synced((*preload,*edges))
    for resident in residents:
        resident.finish()
    complete()


def _start_partial_gather(program,dma,partials,cs,ms,active):
    from aie.dialects.aie import DMAChannelDir as D

    array=program.array
    co,mo=cs.frame('out'),ms.frame('out')
    def frame(binding,n,at,a,b,credits=1,packet=None):
        return DmaFrame(binding.arena,n,at,packet,DmaLocks(binding.locks[a],binding.locks[b],credits,credits))
    drains=[]; gathers=[]; workers=0
    for c in range(len(array.shims)):
        live=sum(active(c,r) for r in range(len(array.cores[c])))
        if not live:
            continue
        mb=array.memory[c]
        fs=[]
        for r in range(live):
            cb=array.cores[c][r]
            gathers.append(dma.configure(cb.tile,D.MM2S,0,[frame(cb,4,co.offset,5,4)]))
            at=mo.offset+4*r
            gathers.append(dma.configure(mb.tile,D.S2MM,r,[frame(mb,4,at,2+2*r,3+2*r)]))
            fs.append(frame(mb,4,at,3+2*r,2+2*r))
        gathers.append(dma.configure(mb.tile,D.MM2S,1,fs))
        drains.append(dma.configure(array.shims[c],D.S2MM,0,[DmaFrame(partials,live*4,workers*4)],issue_token=True))
        workers+=live
    dma.start(*gathers,*drains)
    return gathers,drains,workers


def _emit_fixed_combine(program,dma,partials,target,spec,workers,complete,*,engine='float_reduce'):
    from aie.dialects.aie import DMAChannelDir as D
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS
    from float_loss import loss_dispatch_words
    from split_transfers import output_depth, start_dispatch

    array=program.array
    cs,ms=(getattr(program.placement,k).stage(engine) for k in ('core','memory'))
    ci,co=(cs.frame(k) for k in ('in','out'))
    mi,mo=(ms.frame(k) for k in ('in','out'))
    binary=engine=='float_reduce'
    def frame(binding,n,at,a,b,credits=1,packet=None):
        return DmaFrame(binding.arena,n,at,packet,DmaLocks(binding.locks[a],binding.locks[b],credits,credits))
    # Exactly one bounded combine frame in the same runtime sequence.
    # Stage 1 wrote partials in increasing (column,row) order.
    program.select_engine(engine,active=lambda c,r: c==r==0)
    output_depth(array,1,columns=(0,))
    combine=((0,)*21+(1,spec.mode,0,0,workers,spec.reduce_values,0,0,2)+(0,)*9+(128,)
             if binary else (0,1,0,workers,spec.reduce_values))
    start_dispatch(array,lambda c,r: loss_dispatch_words(combine if c==r==0 else ()))
    mb,cb,shim=array.memory[0],array.cores[0][0],array.shims[0]
    size=workers*4
    sink=dma.configure(shim,D.S2MM,0,[DmaFrame(target,4)],issue_token=True)
    tasks=(dma.configure(shim,D.MM2S,0,[DmaFrame(partials,size)]),
           dma.configure(mb.tile,D.S2MM,4,[frame(mb,size,mi.offset,0,1,INPUT_PARTS)]),
           dma.configure(mb.tile,D.MM2S,0,[frame(mb,size,mi.offset,1,0,INPUT_PARTS,(0,PACKET_ROWS[0]))]),
           dma.configure(cb.tile,D.S2MM,0,[frame(cb,size,ci.offset,0,1)]),
           dma.configure(cb.tile,D.MM2S,0,[frame(cb,4,co.offset,5,4)]),
           dma.configure(mb.tile,D.S2MM,0,[frame(mb,4,mo.offset,2,3)]),
           dma.configure(mb.tile,D.MM2S,1,[frame(mb,4,mo.offset,3,2)]),sink)
    dma.start(*tasks)
    dma.retire_drained(tasks,(sink,))
    complete()



def _emit_flat_reduce(program,dma,x,y,target,spec,complete,partials,*,engine='float_reduce'):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from dma_program import ResidentDmaWave
    from float_loss import loss_dispatch_words
    from split_transfers import output_depth, start_dispatch

    if partials is None:
        raise ValueError('flat reduction requires its FP32 partials argument')
    array=program.array
    rows=len(PACKET_ROWS)
    binary = y is not None
    passes,columns=_flat_map_partition(*spec.parts,spec.step,len(array.shims),rows,1)
    cs,ms=(getattr(program.placement,k).stage(engine) for k in ('core','memory'))
    ci,co=(cs.frame(k) for k in ('in','out'))
    mi,mo=(ms.frame(k) for k in ('in','out'))
    cr,mr=(cs.frame('second'),ms.frame('second')) if binary else (None,None)
    active=lambda c,r: bool(passes or r<len(columns[c][1]))
    program.select_engine(engine,active=active)
    used=tuple(c for c in range(len(columns)) if active(c,0))
    output_depth(array,1,columns=used)
    def frame(binding,n,at,a,b,credits=1,packet=None):
        return DmaFrame(binding.arena,n,at,packet,DmaLocks(binding.locks[a],binding.locks[b],credits,credits))
    def ingress(c,sizes,standing):
        mb=array.memory[c]
        configure=dma.configure_ring if standing else dma.configure
        total=sum(sizes)
        tasks=[configure(mb.tile,D.S2MM,4,[frame(mb,total,mi.offset,0,1,INPUT_PARTS)])]
        if binary:
            tasks.append(configure(mb.tile,D.S2MM,5,[frame(mb,total,mr.offset,10,11,INPUT_PARTS)]))
        sends=[]
        xi,yi=mi.offset,mr.offset if binary else 0
        for row,n in enumerate(sizes):
            cb=array.cores[c][row]
            rx=INPUT_PARTS-row if row+1==len(sizes) else 1
            packet=(0,PACKET_ROWS[row])
            sends.append(frame(mb,n,xi,1,0,rx,packet))
            recvs=[frame(cb,n,ci.offset,0,1)]
            if binary:
                sends.append(frame(mb,n,yi,11,10,rx,packet))
                recvs.append(frame(cb,n,cr.offset,2,3))
            tasks.append(configure(cb.tile,D.S2MM,0,recvs))
            xi+=n; yi+=n
        tasks.append(configure(mb.tile,D.MM2S,0,sends))
        return tasks

    for c in used:
        npu_write32(address=lock_value_address(c,1,0),value=INPUT_PARTS)
        if binary:
            npu_write32(address=lock_value_address(c,1,10),value=INPUT_PARTS)
        for r in range(rows):
            if active(c,r):
                npu_write32(address=lock_value_address(c,r+2,0),value=1)
                if binary:
                    npu_write32(address=lock_value_address(c,r+2,2),value=1)
    def words(c,r):
        if not active(c,r):
            return loss_dispatch_words(())
        ends=columns[c][1]
        tail=ends[r] if r<len(ends) else 0
        if not binary:
            return loss_dispatch_words((0,1,passes,tail,0))
        return loss_dispatch_words((0,)*21+(1,spec.mode,passes,spec.step,tail,spec.reduce_values,0,rows,1))
    start_dispatch(array,words)
    gathers,drains,workers=_start_partial_gather(program,dma,partials,cs,ms,active)

    width=spec.lengths(spec.step)[0]
    rings=[ring for c in used for ring in ingress(c,(width,)*rows,True)] if passes else []
    residents=[ResidentDmaWave(dma) for _ in columns]
    def sources(ranges):
        launched=[]
        for c,first,size in ranges:
            shim=array.shims[c]
            rs=residents[c]
            tasks=tuple((shim,D.MM2S,ch,(DmaFrame(arg,size,first*width),),0,True)
                        for ch,arg in enumerate((x,y) if binary else (x,)))
            rs.launch(tasks,range(len(tasks)),synchronize=False,update_linear_lengths=True)
            launched.append(rs)
        for rs in launched:
            rs.fence()

    # Four queue entries × 256 passes. Reserve the last entry because
    # a source token can precede consumption by the memtile and core.
    cap=(QUEUE_ENTRIES-1)*QUEUE_REPEAT
    for start in range(0,passes,cap):
        n=min(cap,passes-start)
        for ring in rings:
            dma.queue_ring(ring,n)
        sources((c,columns[c][0]+start*rows,n*rows*width) for c in used)
        for ring in rings:
            dma.ring_progress(ring,max(0,start+n-LAG))
    edge=[]; terminal=[]
    for c,(first,ends) in enumerate(columns):
        if ends:
            sizes=tuple(spec.lengths(n)[0] for n in ends)
            edge.extend(ingress(c,sizes,False))
            terminal.append((c,first+passes*rows,sum(sizes)))
    if edge:
        dma.start(*edge)
        sources(terminal)
    dma.retire_drained((*gathers,*drains,*rings,*edge),drains)
    for rs in residents:
        rs.finish()
    for c in used:
        for r in range(rows):
            if binary and active(c,r):
                npu_write32(address=lock_value_address(c,r+2,2),value=SLOTS)
    complete()

    _emit_fixed_combine(program,dma,partials,target,spec,workers,complete,engine=engine)

def _wide_channel_map(program,dma,x,y,z,spec,complete,seed):
    """Shard disjoint raster words when planar channel pitch cannot be encoded."""
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_BROADCAST, PACKET_ROWS, lock_value_address
    from dma_program import ResidentDmaWave
    from float_loss import loss_dispatch_words
    from split_transfers import output_depth, start_dispatch

    if seed is None:
        raise ValueError('MSE backward requires the device seed word')
    array=program.array
    plane=spec.height*spec.width
    pairs=(spec.channels+1)//2
    cs,ms=(getattr(program.placement,k).stage('float_reduce') for k in ('core','memory'))
    ci,cr,co=(cs.frame(k) for k in ('in','second','out'))
    mi,mr,mo=(ms.frame(k) for k in ('in','second','out'))
    rows=len(PACKET_ROWS)
    # The largest row pair uses 1024 bytes in the core RHS slot:
    # two physical rows × two channels × (126+2) halfwords.
    width=126
    x_pitch=2*spec.wp*spec.stride
    z_pitch=2*spec.wp*spec.output_stride
    can_pair=max(x_pitch,z_pitch)*2<=2*SHIM_STRIDE_HALFWORDS and spec.width*4<=2*SHIM_STRIDE_HALFWORDS

    def local(binding,length,at,i,j,credits=1,packet=None):
        return DmaFrame(binding.arena,length,at,packet,DmaLocks(binding.locks[i],binding.locks[j],credits,credits))

    # Width tail and final unpaired physical row are distinct FIFO
    # geometries. Batch parity changes which BF16 half owns the first value.
    for lanes,at_x,panels in ((width,0,spec.width//width),(spec.width%width,spec.width//width*width,1)):
        if not lanes or not panels:
            continue
        for row_count,y0,pair_count in ((2,0,spec.height//2),(1,spec.height//2*2,spec.height%2)) if can_pair else ((1,0,spec.height),):
            if not pair_count:
                continue
            parity_lanes=range(2) if (plane*spec.channels)&1 and spec.batch>1 else (0,)
            for batch_parity in parity_lanes:
                batches=range(batch_parity,spec.batch,len(parity_lanes))
                # Large named channel stride bounds the number of channel
                # pairs by the admitted 2^24 values; use spare columns to
                # split physical row bands instead of duplicating writes.
                bands=[len(array.shims)//pairs+(i<len(array.shims)%pairs) for i in range(pairs)]
                shards=[]
                for k,parts in enumerate(bands):
                    shards.extend((2*k,pair_count*j//parts,pair_count*(j+1)//parts) for j in range(parts))
                per_col=[(end-first)*panels*len(batches) for _,first,end in shards]
                def active(c,r):return c<len(shards) and r<min(rows,per_col[c])
                used=[c for c,_ in enumerate(shards) if active(c,0)]
                n=4*lanes*row_count
                envelope=(lanes+2)&~1
                m=4*envelope*row_count
                program.select_engine('float_reduce',active=active)
                output_depth(array,1,columns=used)
                preload=[]; rings={}; tails={}
                for c in used:
                    mb=array.memory[c]
                    live=min(rows,per_col[c])
                    npu_write32(address=lock_value_address(c,1,0),value=INPUT_PARTS)
                    npu_write32(address=lock_value_address(c,1,10),value=INPUT_PARTS)
                    ingress=mi.slot_offset(1)
                    broadcast=live==rows
                    copies=1 if broadcast else live
                    preload.extend((dma.configure(array.shims[c],D.MM2S,0,(DmaFrame(seed,4),),repeat_count=copies-1),
                                    dma.configure(mb.tile,D.S2MM,4,(local(mb,4*copies,ingress,0,1,INPUT_PARTS),)),
                                    dma.configure(mb.tile,D.MM2S,0,
                                        (local(mb,4,ingress,1,0,INPUT_PARTS,(0,PACKET_BROADCAST)),) if broadcast else
                                        tuple(local(mb,4,ingress+4*r,1,0,INPUT_PARTS-r if r+1==live else 1,
                                                    (0,PACKET_ROWS[r])) for r in range(live)))))
                    for r in range(live):
                        cb=array.cores[c][r]
                        npu_write32(address=lock_value_address(c,r+2,0),value=1)
                        npu_write32(address=lock_value_address(c,r+2,2),value=1)
                        preload.append(dma.configure(cb.tile,D.S2MM,0,(local(cb,4,ci.offset+3072,0,1),)))

                    def ports(count,configure):
                        sends=[]; out=[]; sz=[[],[]]; tasks=[]
                        for r in range(count):
                            cb=array.cores[c][r]
                            sx,sy,so=mi.offset+r*n,mr.offset+r*m,mo.offset+r*n
                            packet=(0,PACKET_ROWS[r])
                            sz[0].append(local(mb,n,sx,0,1)); sz[1].append(local(mb,m,sy,10,11))
                            sends.extend((local(mb,n,sx,1,0,packet=packet),local(mb,m,sy,11,10,packet=packet)))
                            out.append(local(mb,n,so,3+2*r,2+2*r))
                            tasks.extend((configure(cb.tile,D.S2MM,0,(local(cb,n,ci.offset,0,1),local(cb,m,cr.offset,2,3))),
                                          configure(cb.tile,D.MM2S,0,(local(cb,n,co.offset,5,4),)),
                                          configure(mb.tile,D.S2MM,r,(local(mb,n,so,2+2*r,3+2*r),))))
                        return (*tasks,configure(mb.tile,D.S2MM,4,sz[0]),configure(mb.tile,D.S2MM,5,sz[1]),
                                configure(mb.tile,D.MM2S,0,sends),configure(mb.tile,D.MM2S,1,out))

                    whole,tail=divmod(per_col[c],rows)
                    rings[c]=ports(rows,dma.configure_ring) if whole else ()
                    tails[c]=ports(tail,dma.configure) if tail else ()

                def words(c,r):
                    if not active(c,r):return loss_dispatch_words(())
                    ch=shards[c][0]
                    live=min(2,spec.channels-ch)
                    full=(per_col[c]+rows-1-r)//rows
                    # Row-pair batches always begin on an even raster row.
                    # RHS parity for row 2 follows width parity; no division
                    # or remainder is needed per pixel in the kernel.
                    parity=(batch_parity*spec.channels*plane+y0*spec.width+at_x)&1
                    flags=32+(64 if row_count==2 else 0)+(plane&1)+(spec.reverse<<1)
                    if not can_pair and spec.width&1:
                        raise ValueError('out-of-stride odd raster pitch exceeds shim iteration')
                    return loss_dispatch_words((0,)*21+(2,9|(live<<8),full,lanes,0,spec.reduce_values,
                               parity,rows,0)+(0,)*8+(spec.width&1,flags))
                start_dispatch(array,words)
                dma.start(*preload)
                resident={c:{} for c in used}
                progress={c:0 for c in used}
                queued={c:0 for c in used}
                tail_live=set()

                # The shim iteration field permits at most 64 repeats.
                # Its 20-bit stride may reduce that to a single physical
                # row; the 4×256 local queue is no tighter than this bound.
                cap=64 if max(x_pitch,z_pitch)*row_count<=2*SHIM_STRIDE_HALFWORDS else 1
                for b in batches:
                    for panel in range(panels):
                        xx=at_x+panel*width
                        for pos in range(0,max(end-start for _,start,end in shards),cap):
                            wave=[]
                            for c in used:
                                ch,start,end=shards[c]
                                take=min(cap,end-start-pos)
                                if take<=0:continue
                                yy=y0+row_count*(start+pos)
                                whole=min(per_col[c]//rows,(progress[c]+take+rows-1)//rows)
                                for ring in rings[c]:
                                    if whole>queued[c]:dma.queue_ring(ring,whole-queued[c])
                                queued[c]=whole
                                if progress[c]+take>whole*rows and c not in tail_live:
                                    dma.start(*tails[c]); tail_live.add(c)
                                shim=array.shims[c]
                                def raster(arg,pitch,stride):
                                    dims=((take,pitch*row_count if take>1 else 0),(row_count,pitch if row_count>1 else 4),(lanes,2*stride),(4,1))
                                    off=((b*(spec.height+2)+yy)*spec.wp+xx)*2*stride+2*ch
                                    return DmaFrame(arg,n,off,dimensions=dims)
                                rhs=[]
                                for r in range(row_count):
                                    for lane in range(2):
                                        j=min(ch+lane,spec.channels-1)
                                        at=2*((b*spec.channels+j)*plane+(yy+r)*spec.width+xx)&~3
                                        dims=((take,2*spec.width*row_count if take>1 else 0),(1,4),(1,4),(2*envelope,1))
                                        rhs.append(DmaFrame(y,2*envelope,at,dimensions=dims))
                                if take not in resident[c]:
                                    resident[c][take]=ResidentDmaWave(dma)
                                template=resident[c][take]
                                specs=((shim,D.S2MM,0,(raster(z,z_pitch,spec.output_stride),),take-1,True),
                                       (shim,D.MM2S,0,(raster(x,x_pitch,spec.stride),),take-1,True),
                                       (shim,D.MM2S,1,tuple(rhs),take-1,True))
                                template.launch(specs,(0,1,2),synchronize=False)
                                wave.append((c,template,take))
                            for c,template,take in wave:
                                template.fence()
                                progress[c]+=take
                                for ring in rings[c]:dma.ring_progress(ring,progress[c]//rows)
                            if preload and wave:
                                dma.free_synced(preload); preload=[]
                for c in used:
                    for template in resident[c].values():template.finish()
                    dma.free_synced((*rings[c],*tails[c]))
                    for r in range(rows):
                        if active(c,r):npu_write32(address=lock_value_address(c,r+2,2),value=SLOTS)
                complete()


def emit_loss_reduce(program,dma,x,y,target,spec,complete,*,seed=None,partials=None):
    if (isinstance(spec,Bf16RowMean) and spec.map and not spec.planar and
            spec.height*spec.width*(1+((spec.height*spec.width)&1))>=SHIM_STRIDE_HALFWORDS):
        return _wide_channel_map(program,dma,x,y,target,spec,complete,seed)
    if isinstance(spec,LossReduce) and spec.reduce_kind in (1,2,5):
        return _emit_flat_reduce(program,dma,x,y,target,spec,complete,partials)
    if isinstance(spec,(RasterSigmoid,CompactCast,Bf16RowMean)) or spec.map and isinstance(spec,(LossReduce,Bf16OddPlanar,Bf16BlockedRows)):
        return _emit_row_packet_map(program,dma,x,y,target,spec,complete,seed,partials)
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from split_transfers import output_depth, start_dispatch
    from float_loss import loss_dispatch_words

    # Norm (including singleton rescaling) and StatsMean have an exact
    # ordered fold. Keep that fold on one worker rather than regrouping it.
    program.select_engine('float_reduce',active=lambda c,r: c==r==0)
    output_depth(program.array,2,columns=(0,))
    # The legacy window copy treats this lock as whole slots. RHS uses the
    # ordinary memtile packet path and consumes four credits per frame.
    npu_write32(address=lock_value_address(0,1,10),value=2*INPUT_PARTS)
    cb,mb,shim = program.array.cores[0][0],program.array.memory[0],program.array.shims[0]
    cs,ms = (getattr(program.placement,n).stage('float_reduce') for n in ('core','memory'))
    cl,ml = cb.locks,mb.locks
    ci,cr,co = (cs.frame(n) for n in ('in','second','out'))
    mi,mr,mo = (ms.frame(n) for n in ('in','second','out'))
    full,tail = spec.parts
    # Word 20 belongs to the existing wide/scale mode. Use 21..26.
    p = (0,)*21+(2 if spec.map else 1,spec.mode,full,spec.step,tail,spec.reduce_values)
    if isinstance(spec,Bf16RowMean):
        parity=(spec.height*spec.width)&1
        p += (0,)*11+(spec.height*spec.panels if spec.width%2 and not spec.flat_planar else 0, parity | (spec.reverse<<1) | (spec.planar<<2))
    if isinstance(spec,Bf16OddPlanar):
        p+=(0,)*11+(spec.plane,8|(spec.reverse<<1))
    if isinstance(spec,Bf16BlockedRows):
        p+=(0,)*11+(spec.plane,16|(spec.reverse<<1))
    start_dispatch(program.array,lambda c,r:loss_dispatch_words(p if c==r==0 else ()))
    packet = (0,PACKET_ROWS[0])
    preload=[]
    if spec.seeded:
        if seed is None:
            raise ValueError('MSE backward requires the device seed word')
        preload=[dma.configure(mb.tile,D.S2MM,4,[DmaFrame(mb.arena,4,mi.offset,locks=DmaLocks(ml[0],ml[1],4,4))]),
                 dma.configure(mb.tile,D.MM2S,0,[DmaFrame(mb.arena,4,mi.offset,packet,DmaLocks(ml[1],ml[0],4,4))]),
                 dma.configure(cb.tile,D.S2MM,0,[DmaFrame(cb.arena,4,ci.offset+3072,locks=DmaLocks(cl[0],cl[1]))]),
                 dma.configure(shim,D.MM2S,0,[DmaFrame(seed,4)])]
        dma.start(*preload)

    planar_map=isinstance(spec,(Bf16RowMean,Bf16OddPlanar)) and spec.planar
    cast_map=isinstance(spec,CompactCast)

    def pipes(lengths,standing):
        def bd(binding,region,slot,n,a,b,parts=1,packet=None):
            return DmaFrame(binding.arena,n,region.slot_offset(slot),packet,DmaLocks(a,b,parts,parts))
        def task(binding,direction,ch,frames):
            return (dma.configure_ring if standing else dma.configure)(binding.tile,direction,ch,frames)
        pipes = [task(mb,D.S2MM,4,[bd(mb,mi,s,n,ml[0],ml[1],INPUT_PARTS) for s,(n,_) in enumerate(lengths)])]
        if spec.rhs:
            pipes.append(task(mb,D.S2MM,5,[bd(mb,mr,s,m,ml[10],ml[11],INPUT_PARTS) for s,(_,m) in enumerate(lengths)]))
        sends,recvs = [],[]
        for s,(n,m) in enumerate(lengths):
            sends.append(bd(mb,mi,s,n,ml[1],ml[0],INPUT_PARTS,packet))
            recvs.append(bd(cb,ci,s,n,cl[0],cl[1]))
            if spec.rhs:
                sends.append(bd(mb,mr,s,m,ml[11],ml[10],INPUT_PARTS,packet))
                recvs.append(bd(cb,cr,s,m,cl[2],cl[3]))
        pipes += [task(mb,D.MM2S,0,sends),task(cb,D.S2MM,0,recvs)]
        if spec.map:
            lengths=[(m if planar_map or cast_map else n,m) for n,m in lengths]
            pipes.extend((task(cb,D.MM2S,0,[bd(cb,co,s,n,cl[5],cl[4]) for s,(n,_) in enumerate(lengths)]),
                          task(mb,D.S2MM,0,[bd(mb,mo,s,n,ml[2],ml[3]) for s,(n,_) in enumerate(lengths)]),
                          task(mb,D.MM2S,1,[bd(mb,mo,s,n,ml[3],ml[2]) for s,(n,_) in enumerate(lengths)])))
        return pipes

    output=[] if spec.map else [dma.configure(cb.tile,D.MM2S,0,[DmaFrame(cb.arena,4,co.offset,locks=DmaLocks(cl[5],cl[4]))]),
            dma.configure(mb.tile,D.S2MM,0,[DmaFrame(mb.arena,4,mo.offset,locks=DmaLocks(ml[2],ml[3]))]),
            dma.configure(mb.tile,D.MM2S,1,[DmaFrame(mb.arena,4,mo.offset,locks=DmaLocks(ml[3],ml[2]))]),
            dma.configure(shim,D.S2MM,0,[DmaFrame(target,4)],issue_token=True)]
    if output:
        dma.start(*output)
    paired,odd = divmod(full,2)
    width = spec.lengths(spec.step)
    rings = pipes((width,width),True) if paired else []
    from dma_program import ResidentDmaWave
    resident = ResidentDmaWave(dma)
    # One shim template replayed per feed (address patch plus queue push
    # only); distinct feed geometries take their own template. Map and
    # planar publishes keep their fixed launches. The kernel still loops
    # rows in hardware (RTP counts unchanged).

    def launch(sx,sy,dst,*,local=(),reserved=1,token=False):
        if cast_map:
            if local:dma.start(*local)
            resident.launch(((shim,D.MM2S,0,tuple(sx),0,False),(shim,D.S2MM,0,tuple(dst),0,True)),(1,))
            return []
        if spec.map:
            # Map and planar publishes keep their fixed launches.
            # A planar stride outside the 20-bit word field expands RHS into
            # one BD per channel. Preserve the same FIFO byte stream across
            # subchains while keeping the raster and drain chains resident.
            if isinstance(spec,Bf16OddPlanar) and len(sx)+len(dst)+len(sy)+reserved>16:
                # RHS and sink are each one contiguous BD. The raster leg can
                # have more rectangles; its token retires each source subchain.
                right=dma.configure(shim,D.MM2S,1,sy)
                sink=dma.configure(shim,D.S2MM,0,dst,issue_token=True)
                starts=[*local,right,sink]
                room=16-reserved-len(sy)-len(dst)
                while len(sx)>room:
                    lhs=dma.configure(shim,D.MM2S,0,sx[:room],issue_token=True)
                    dma.start(*starts,lhs)
                    dma.retire_sources([lhs])
                    sx=sx[room:];starts=[]
                lhs=dma.configure(shim,D.MM2S,0,sx)
                dma.start(*starts,lhs)
                return [lhs,right,sink]
            room=16-reserved-len(sx)-len(dst)
            if sy and room<1:
                raise ValueError('no shim descriptor remains for the loss RHS')
            lhs=dma.configure(shim,D.MM2S,0,sx,issue_token=token)
            sink=dma.configure(shim,D.S2MM,0,dst,issue_token=True) if dst else None
            starts=[*local,lhs]+([sink] if sink else [])
            while len(sy)>room:
                rhs=dma.configure(shim,D.MM2S,1,sy[:room],issue_token=True)
                dma.start(*starts,rhs)
                dma.retire_sources([rhs])
                sy=sy[room:]
                starts=[]
            rhs=dma.configure(shim,D.MM2S,1,sy,issue_token=token) if sy else None
            dma.start(*starts,*([rhs] if rhs else []))
            return [lhs]+([rhs] if rhs else [])+([sink] if sink else [])
        # Non-map rows/blocked/counted path: replay one shim template per
        # feed. Every spec here is a whole-word raster or counted range, so
        # all task ports are mutable and fenceable; force a token on every
        # task so each replayed wave is fenced on all of its tasks.
        if isinstance(spec,Bf16OddPlanar):
            raise ValueError('planar edge route keeps its fixed launches')
        room=16-reserved-len(sx)-len(dst)
        if sy and room<1:
            raise ValueError('no shim descriptor remains for the loss RHS')
        pieces=[(sx,sy[:room],dst)]
        rest=sy[room:]
        while rest:
            head,rest=rest[:room],rest[room:]
            pieces.append(([],head,[]))
        if local:
            dma.start(*local)
        for psx,psy,pdst in pieces:
            specs=[]
            if psx:
                specs.append((shim,D.MM2S,0,tuple(psx),0,True))
            if psy:
                specs.append((shim,D.MM2S,1,tuple(psy),0,True))
            if pdst:
                specs.append((shim,D.S2MM,0,tuple(pdst),0,True))
            resident.launch(specs,tuple(range(len(specs))))
        return []

    def tap_groups(frames,reserved):
        def make(first,count,lengths):
            n,m=lengths
            return (spec.taps(x,first,count,n),
                    spec.taps(y,first,count,m,True) if spec.rhs else [],
                    spec.dst_taps(target,first,count,m if planar_map or cast_map else n) if spec.map else [])
        if isinstance(frames,range):
            combined=make(frames.start,len(frames),width)
            slots=((i,width) for i in frames)
        else:
            slots=frames
            combined=tuple([bd for i,lengths in frames for bd in make(i,1,lengths)[k]] for k in range(3))
        if isinstance(spec,Bf16OddPlanar) or not planar_map or len(combined[0])+len(combined[2])+reserved<16:
            return [combined]
        # An out-of-field C-plane stride can require C descriptors for
        # each planar destination slot. The paired local ring stays queued
        # while its two shim sinks are started and fenced one at a time.
        return [make(i,1,lengths) for i,lengths in slots]

    # Each feed fills the 4×256 queue or the 16-BD shim bank (minus live
    # seed/drain); paired slots preserve alignment and LAG port credits.
    first=0
    while first<2*paired:
        n = spec.feed_count(first,2*paired-first)
        if preload:
            # The seed owns one entry on shared ingress channels until the
            # first sink drain proves the worker consumed the preload.
            n=min(n,(QUEUE_ENTRIES-1)*FEED)
        if n<2:
            raise ValueError('loss source does not fit one paired ring pass')
        for ring in rings:
            dma.queue_ring(ring,n//2)
        for sx,sy,dst in tap_groups(range(first,first+n),int(bool(preload or output))):
            tasks=launch(sx,sy,dst,reserved=int(bool(preload or output)),token=not spec.map)
            if tasks:
                # Map launches stay fixed and retire per feed; resident
                # launches are fenced per wave and freed at finish.
                if spec.map:
                    dma.retire_drained(preload+tasks,tasks[-1:])
                    preload=[]
                else:
                    dma.retire_sources(tasks)
        for ring in rings:
            dma.ring_progress(ring,((first+n) if spec.map else max(0,first+n-LAG))//2)
        first+=n
    tail_bytes = spec.lengths(tail)
    local = pipes(([width] if odd else [])+[tail_bytes],False)
    frames=((full-odd,width),(full,tail_bytes)) if odd else ((full,tail_bytes),)
    groups=tap_groups(frames,int(bool(preload or output)))
    for k,(sx,sy,dst) in enumerate(groups):
        last=launch(sx,sy,dst,local=local if k==0 else (),reserved=int(bool(preload or output)))
        if last:
            # Map launches stay fixed and retire per group.
            if k+1==len(groups):
                dma.retire_drained(preload+output+rings+local+last,(last if spec.map else output)[-1:])
            else:
                dma.retire_drained(preload+last,last[-1:])
                preload=[]
    if cast_map:
        resident.finish()
        dma.free_synced((*rings,*local))
    if not spec.map:
        # Resident waves are fenced per wave; free them, then drain the
        # scalar output and the standing pipes behind the final fence.
        resident.finish()
        dma.retire_drained(output+rings+local,output[-1:])
    complete()
