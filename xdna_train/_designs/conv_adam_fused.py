"""Transport plan for Adam's native tiled K3 state and existing window packs."""
from dataclasses import dataclass
from functools import cached_property

from adam import CHUNK, CORES, HALF, IN_OBJ, OBJ, ROWS, SLOT, pack_rows, state_chunks
from dense_adam_fused import Column, Transfer
from dense_weight_pack import MAX_ITER, MAX_STRIDE

QUAD = 4
COLUMN_CHUNKS = ROWS * QUAD
COLS = CORES // ROWS


@dataclass(frozen=True)
class ConvAdamFused:
    cin: int
    cout: int
    f_obs: int
    d_obs: int
    d_slot: int = SLOT
    f_s2: int = 0
    d_s2: int = 0

    def __post_init__(self):
        if not (0 < self.cin <= 2048 and 0 < self.cout <= 2048 and
                self.cin % 128 == self.cout % 128 == 0 and min(self.f_obs, self.d_obs)>0 and
                self.d_slot in (9, SLOT)):
            raise ValueError('fused convolution Adam needs native tiled K3 P/M/V and both packs')

    @property
    def chunks(self):
        return self.cin//64*self.cout//128*72

    @property
    def state_chunks(self):
        return state_chunks(self.cin, self.cout)

    @property
    def key(self):
        return f'conv_adam_i{self.cin}_o{self.cout}_f{self.f_obs}_d{self.d_obs}_s{self.d_slot}_a{self.f_s2}_b{self.d_s2}'

    @cached_property
    def pack_plan(self):
        from program_catalogue import STREAM_ABI
        plan=pack_rows(self.cin,self.cout,self.f_obs,self.d_obs,self.d_slot,self.f_s2,self.d_s2)
        if max(plan['F'],plan['D'])>=STREAM_ABI['completion']['region_bytes']:
            raise ValueError('fused convolution Adam F/D exceed the relocation region')
        return plan

    def destinations(self):
        """Map each four-chunk update to its F and D half-object destinations.

        Both old traversals feed the same `[co32][ci32]` quad to pack_half,
        despite using different outer order, tap order and output strides.
        Preserve their prologue/phase slot rules without a second formula.
        """
        plan=self.pack_plan
        maps=[]
        for direction,extent in (('fwd','F'),('dx','D')):
            half_offsets={}
            for group in plan[direction]:
                for base,target in group['rows']:
                    if base is None:continue
                    for h,taps in enumerate(group['offs']):
                        for tap,off in enumerate(taps):
                            start=base+off
                            dest=target+h*HALF+tap*OBJ
                            if start%QUAD or start in half_offsets or not 0<=dest<=plan[extent]-HALF:
                                raise ValueError('convolution Adam pack escapes or aliases its native tile')
                            half_offsets[start]=dest
            if (set(half_offsets)!=set(range(0,self.chunks,QUAD)) or
                    len(set(half_offsets.values()))!=len(half_offsets)):
                raise ValueError('convolution Adam must cover each live quad exactly once')
            maps.append(half_offsets)
        return tuple(maps)

    @staticmethod
    def column(start, destinations=None):
        # One standing template per live width. One DDR input of whole
        # Adam records; 4 PMV/F/D drain triplets fit in the same 16-BD bank.
        input_words=IN_OBJ//2
        source=Transfer.counted(start*input_words,((COLUMN_CHUNKS,input_words),(5,CHUNK//2),(CHUNK//2,1)),1,0)
        output=[]
        for q in range(start,start+COLUMN_CHUNKS,QUAD):
            output.append(Transfer.counted(q*input_words+CHUNK,
                                           ((QUAD,input_words),(3,CHUNK//2),(CHUNK//2,1)),1,0))
            if destinations:
                for offsets in destinations:
                    output.append(Transfer.counted(offsets[q]//4,((2,HALF//8),(HALF//8,1)),1,0))
        return Column(1,(source,),(),tuple(output))

    def waves(self):
        dest=self.destinations()
        # Two input-channel blocks contain 144 chunks, exactly nine
        # column visits. Each visit at the same ordinal of the next pair
        # usually has affine strides in S/F/D. Count through the pairs
        # while all actual destination strides agree and fit the shim.
        pair=2*72
        columns=[]
        def delta(a,b):return tuple(y.offset-x.offset for x,y in zip(a.output,b.output,strict=True))
        def run(start,steps,count):
            outputs=tuple(Transfer.counted(x.offset,x.dimensions,count,s) for x,s in zip(start.output,steps,strict=True))
            x,=start.pmv
            source=Transfer.counted(x.offset,x.dimensions,count,pair*(IN_OBJ//2))
            columns.append(Column(count,(source,),(),outputs))
        for block in range(0,self.chunks,self.cin//128*pair):
            for offset in range(0,pair,COLUMN_CHUNKS):
                limit=block+self.cin//128*pair
                start,next_at=block+offset,block+offset
                while start<limit:
                    a=self.column(start,dest)
                    next_at=start+pair
                    if next_at>=limit:
                        columns.append(a)
                        break
                    b=self.column(next_at,dest)
                    steps=delta(a,b)
                    if not all(0<s<=MAX_STRIDE for s in steps):
                        columns.append(a)
                        start=next_at
                        continue
                    count=2
                    next_at+=pair
                    while count<MAX_ITER and next_at<limit:
                        q=self.column(next_at,dest)
                        if delta(b,q)!=steps:break
                        b=q
                        count+=1
                        next_at+=pair
                    run(a,steps,count)
                    start=next_at
        # The core owns disjoint quads, so matching repeat shapes can be
        # adjacent in the command stream without changing any value order.
        columns.sort(key=lambda column:column.count)
        for first in range(0,len(columns),COLS):
            yield tuple(columns[first:first+COLS])

    def padding(self):
        return tuple(self.column(q) for q in range(self.chunks,self.state_chunks,COLUMN_CHUNKS))
