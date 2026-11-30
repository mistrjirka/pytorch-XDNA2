"""Move an authorized raw dW value into native interleaved G without conversion."""
from dataclasses import dataclass
from stage_storage import require_integer


@dataclass(frozen=True)
class GradientWave:
    source: int  # BF16 words in argument0's raw region
    destination: int  # BF16 words in destination S
    taps: int
    tap_stride: int

    @property
    def words(self):
        # Four physical worker rows per native dW column; one tap per slot.
        return 4*4096

    @property
    def source_dimensions(self):
        return ((self.taps,4096),(4,3*4096),(4,1024),(1024,1))

    @property
    def dimensions(self):
        # The native drain splits1024 FP32 values into2x512 hardware words.
        return ((self.taps,self.tap_stride),(8,5120),(2,1024),(1024,1))


@dataclass(frozen=True)
class NativeGradientInput:
    cin: int
    cout: int
    s2: int = 0
    source_region: int = 1
    region_bytes: int = 1 << 28

    def __post_init__(self):
        for name in ('cin','cout','region_bytes'):
            require_integer(getattr(self,name),'native G '+name)
        require_integer(self.s2,'native G stride-two flag',minimum=0)
        require_integer(self.source_region,'native G source region')
        if self.source_region not in (1,2) or self.s2 not in (0,1) or self.cin%128 or self.cout%128 or max(self.cin,self.cout)>2048 or self.region_bytes!=1<<28:
            raise ValueError('native G requires its original3x3 state geometry')
        chunks=((self.cin//64)*(self.cout//128)*72+31)//32*32
        if chunks*5120*2>self.region_bytes or self.raw_bytes>self.region_bytes:
            raise ValueError('native G requires bounded source and destination views')

    @property
    def input_passes(self):
        # The native six-column producer covers three kernel rows for
        # each 64-channel chunk (one chunk in the stride-two phase layout).
        return self.cin//(64*(1 if self.s2 else 6//3))

    @property
    def raw_bytes(self):
        return self.input_passes*(self.cout//128)*6*4*6144*4

    @property
    def argument_words(self):
        return self.source_region*self.region_bytes//2+self.raw_bytes//2

    def waves(self,*,s2_columns):
        if self.s2 and (len(s2_columns)!=6 or any(phase not in range(4) or dy not in range(3) for phase,dy in s2_columns)):
            raise ValueError('native G needs the actual stride-two column map')
        nch=self.cin//64
        # A source pass is one producer K chunk pair (or one phase chunk)
        # and one four-row CO tile; each worker owns 32 CO lanes.
        co_passes=self.cout//(4*32)
        for ci_pass in range(self.input_passes):
            for co_pass in range(co_passes):
                pass_index=ci_pass*co_passes+co_pass
                for column in range(6):  # six physical native dW columns
                    phase,dy=s2_columns[column] if self.s2 else (0,column%3)
                    ky=2*dy-1+phase//2 if self.s2 else dy
                    if not 0<=ky<3: continue
                    taps=[dx for dx in range(3) if not self.s2 or 0<=2*dx-1+phase%2<3]
                    if not taps: continue
                    first=taps[0]
                    kx=2*first-1+phase%2 if self.s2 else first
                    ch=ci_pass if self.s2 else 2*ci_pass+column//3
                    source=((pass_index*6+column)*4*6144+first*2048)*2
                    destination=((co_pass*nch+ch)*9+3*ky+kx)*8*5120
                    yield GradientWave(self.source_region*self.region_bytes//2+source,destination,len(taps),(16 if self.s2 else 8)*5120)


    def batches(self, *, s2_columns):
        """Yield (iterations, source stride, sink stride, address pairs)."""
        ci_count, co_count = self.input_passes, self.cout//128
        # BF16 words. CO tiles interleave all CI chunks in the destination,
        # whereas the raw producer interleaves all CO tiles in each CI pass.
        raw_co = 6*4*6144*2
        dst_ci = (1 if self.s2 else 2)*9*8*5120
        dst_co = (self.cin//64)*9*8*5120
        ci_step, co_step = (co_count*raw_co,dst_ci), (raw_co,dst_co)
        # At most 8 source/sink BD pairs in the 16-entry shim bank. Each
        # iteration moves one four-row tap through one memtile slot. The
        # affine axis is bounded by 64 shim iterations and 4×256 relay
        # visits (8×64 <= 1024); either stride must fit 20 bits in DMA words.
        # Waves = ceil(affine passes/iterations) × ceil(other passes ×
        # column/tap origins/BD pairs per wave).
        pairs_per_wave, iterations = 16//2, min(64,4*256//(16//2))
        can_ci = max(ci_step) <= 1<<21
        can_co = max(co_step) <= 1<<21
        # Only the first producer pass is needed to obtain the <=18 fixed
        # column/tap origins. The remaining pass axes are handled below.
        from itertools import islice
        origins = [(w.source+t*4096,w.destination+t*w.tap_stride)
                   for w in islice(self.waves(s2_columns=s2_columns),6 if not self.s2 else
                                   sum(0<=2*dy-1+phase//2<3 and any(0<=2*dx-1+phase%2<3 for dx in range(3))
                                       for phase,dy in s2_columns))
                   for t in range(w.taps)]

        def pairs(ci_start, ci_stop, co_start, co_stop):
            for ci in range(ci_start,ci_stop):
                for co in range(co_start,co_stop):
                    for src,dst in origins:
                        yield (src+ci*ci_step[0]+co*co_step[0], dst+ci*ci_step[1]+co*co_step[1])

        def banks(addresses, count, strides):
            while chunk := tuple(islice(addresses,pairs_per_wave)):
                yield count,*strides,chunk

        # If neither pass axis fits the stride field, use both axes in BD
        # banks: ceil(CI*CO*origins/8), never one launch per pass/column.
        if not (can_ci or can_co):
            yield from banks(pairs(0,ci_count,0,co_count),1,(0,0))
        elif can_co and (not can_ci or co_count>=ci_count):
            for co in range(0,co_count,iterations):
                yield from banks(pairs(0,ci_count,co,co+1),min(iterations,co_count-co),co_step)
        else:
            for ci in range(0,ci_count,iterations):
                yield from banks(pairs(ci,ci+1,0,co_count),min(iterations,ci_count-ci),ci_step)


def emit_native_gradient_input(program,dma,state,spec,*,s2_columns,stage='state',words_per_element=1):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame

    # DMA-only, not a numerical worker. Serialize the state-owned staging
    # slot until each same-BO scatter is fenced; no core is dispatched.
    column = 1
    shuttle = program.array.memory[column]
    shim = program.array.shims[column]
    slot = program.placement.memory.stage(stage).frame('in')
    words=4*4096
    size=2*words
    if size>slot.frame.frame_bytes:
        raise ValueError('native G four-row tap exceeds the state copy slot')
    # Lock 10 normally budgets two four-part second-input frames. The G
    # relay reuses one physical frame; allowing a second fill can overwrite
    # it before the previous MM2S drain reads it. Take the lock only after
    # the prior stage has drained, and return its shared interpretation at
    # the terminal shim fence, as in the DMA-only copy engine.
    free = lock_value_address(column,1,10)
    npu_write32(address=free,value=1)
    rings = (
        dma.configure_ring(shuttle.tile,D.S2MM,5,[frame(shuttle.arena,size,slot.offset,
            locks=DmaLocks(shuttle.locks[10],shuttle.locks[11]))]),
        dma.configure_ring(shuttle.tile,D.MM2S,3,[frame(shuttle.arena,size,slot.offset,
            locks=DmaLocks(shuttle.locks[11],shuttle.locks[10]))]),
    )
    resident=ResidentDmaWave(dma)
    visits=0
    # Bounded by the shim iteration/stride and BD-bank cuts in batches().
    for iterations,src_step,dst_step,addresses in spec.batches(s2_columns=s2_columns):
        # Each cyclic shim chain visits its BD bank once per iteration.
        # Both relay legs visit the single reserved slot once per BD.
        n=iterations*len(addresses)
        for ring in rings: dma.queue_ring(ring,n)
        def bd(at,step,inner):
            dims=((iterations,step),*inner) if iterations>1 else inner
            if words_per_element != 1:
                dims=tuple((n,stride//words_per_element) for n,stride in dims[:-1])+((dims[-1][0]//words_per_element,1),)
            return frame(state,words//words_per_element,at//words_per_element,dims=dims)
        resident.launch((
            (shim,D.S2MM,1,tuple(bd(dst,dst_step,((8,5120),(2,1024),(1024,1))) for _,dst in addresses),iterations-1,True),
            (shim,D.MM2S,1,tuple(bd(src,src_step,((4,3*4096),(4,1024),(1024,1))) for src,_ in addresses),iterations-1,False),
        ),(0,))
        visits+=n
        for ring in rings: dma.ring_progress(ring,visits)
    resident.finish()
    dma.free_synced(rings)
    npu_write32(address=free,value=2*INPUT_PARTS)
