"""Finite tensor-order parameter packing on the common shared profile."""
from dataclasses import dataclass
from itertools import islice
from functools import cached_property

from flat_weight_pack import CHUNK, HEADER_WORDS, INPUT_WORDS, STATE_WORDS, consumer_chunks, parameter_slices, weight_objects, weight_pack_tiles
from stage_storage import require_integer


@dataclass(frozen=True)
class ParameterSourceView:
    offset: int  # bytes in the owner's interleaved state
    bytes: int


@dataclass(frozen=True)
class ParameterPack:
    cin: int
    cout: int
    kernel: int
    transpose: int = 0
    first: int = 0
    count: int = 32
    objects: int = 0
    slot: int = 10
    stride2: int = 0
    projection: str = ''
    stride: int = 1
    padding: int = 0
    reverse_bias: int = 0
    part_channels: str = ''
    state_order: int = 0
    pixel_channels: int = 0
    pixels: int = 0

    @cached_property
    def mapping(self):
        if not self.projection:
            return None
        from mapped_weight_pack import ChannelGroups,Columns,FourForward,FourReverse,PixelColumns,Stem,WeightMap
        if self.projection=='pixels':
            recipe=PixelColumns(self.pixel_channels,self.pixels)
        elif self.projection=='channels':
            recipe=ChannelGroups(tuple(map(int,self.part_channels.split('x'))))
        elif self.projection=='columns':
            recipe=Columns()
        elif self.projection=='stem':
            recipe=Stem(self.stride,self.padding)
        else:
            recipe=FourReverse(bool(self.reverse_bias)) if self.transpose else FourForward(bool(self.stride2&2),bool(self.stride2&4))
        return WeightMap(self.cin,self.cout,self.kernel,bool(self.transpose),recipe,self.slot,self.state_order)

    def mapped_taps(self):
        if self.projection!='four':
            return None
        from window_taps import tap_table
        lists=tap_table(0 if self.transpose else 4)[2]
        return (lists[4],)*4 if self.transpose else lists[1:]

    def __post_init__(self):
        for name, value in [('first', self.first), ('transpose', self.transpose)]:
            require_integer(value, name, minimum=0)
        require_integer(self.count, 'pack tile count')
        require_integer(self.objects, 'object packing flag', minimum=0)
        require_integer(self.stride2, 'object phase mode', minimum=0)
        require_integer(self.stride,'matrix stride')
        require_integer(self.padding,'matrix padding',minimum=0)
        require_integer(self.reverse_bias,'reverse bias flag',minimum=0)
        if self.reverse_bias not in (0,1) or self.reverse_bias and (self.projection!='four' or not self.transpose):
            raise ValueError('only a reverse four-phase matrix has a bias prefix')
        if self.projection not in ('','columns','stem','four','channels','pixels'):
            raise ValueError('unknown parameter coefficient map')
        require_integer(self.pixel_channels,'pixel channels',minimum=0)
        require_integer(self.pixels,'pixel count',minimum=0)
        if self.projection!='pixels' and (self.pixel_channels or self.pixels):
            raise ValueError('only pixel coefficients declare pixel geometry')
        require_integer(self.state_order,'parameter state order',minimum=0)
        if self.state_order not in (0,1) or self.state_order and not self.projection:
            raise ValueError('tiled P requires a mapped packing recipe')
        if type(self.part_channels) is not str or len(self.part_channels)>2048*5:
            raise ValueError('invalid composite channel list')
        if self.projection=='channels':
            parts=self.part_channels.split('x')
            if any(not part.isdecimal() or str(int(part))!=part or int(part)<=0 for part in parts):
                raise ValueError('composite channels require canonical positive counts')
        elif self.part_channels:
            raise ValueError('only composite coefficients declare channel groups')
        if self.projection!='stem' and (self.stride!=1 or self.padding):
            raise ValueError('only a stem map declares spatial stride/padding')
        if self.projection in ('columns','stem','channels','pixels') and self.stride2:
            raise ValueError('shifted/column/composite matrices are not phase layouts')
        if self.projection=='four' and (self.stride2!=1 if self.transpose else self.stride2 not in (1,3,5,7)):
            raise ValueError('invalid four-phase packing mode')
        if self.objects not in (0,1) or self.slot not in (9,10):
            raise ValueError('invalid parameter object layout')
        if not self.projection and self.objects and (not 1 <= self.kernel <= 4 or self.stride2>65 or
                             (self.stride2 and self.kernel not in (1,3)) or
                             (self.transpose and self.kernel==1 and self.stride2) or
                             (not self.transpose and self.stride2 not in (0,1,3,5,7))):
            raise ValueError('unsupported parameter object recipe')
        if not self.objects and (self.projection or self.slot!=10 or self.stride2):
            raise ValueError('record output cannot declare window object slots')
        # Bound: one tile per AIE core per dispatch (adam_layout::kCores).
        if self.transpose not in (0,1) or self.count > 32:
            raise ValueError('a parameter-pack dispatch contains at most32 tiles')
        # The iterator validates geometry before producing any descriptor.
        next(weight_pack_tiles(self.cin,self.cout,self.kernel,bool(self.transpose)))
        if self.mapping:
            next(self.mapping.tiles(self.mapped_taps()))
        if self.first >= self.tile_count or self.count > self.tile_count - self.first:
            raise ValueError('parameter-pack window exceeds its tiles')
        if self.source_view.bytes >= 1 << 28:
            raise ValueError('parameter packing requires a bounded source view below256MiB')

    @cached_property
    def tile_count(self):
        if self.mapping:
            return sum(1 for _ in self.mapping.tiles(self.mapped_taps()))
        n, k = (self.cin,self.cout) if self.transpose else (self.cout,self.cin)
        ns,ks = (8,16) if self.kernel*self.kernel<=16 else (4,8)
        return ((n+ns-1)//ns)*((k+ks-1)//ks)*((self.kernel*self.kernel+15)//16)

    @property
    def key(self):
        from mapped_weight_pack import group_key
        return (f'parameter_pack_c{self.cin}_o{self.cout}_k{self.kernel}_t{self.transpose}_b{self.first}_n{self.count}' +
                (f'_s{self.slot}_p{self.stride2}' if self.objects else '')+
                (f'_mpixels_r{self.pixel_channels}_v{self.pixels}' if self.projection=='pixels' else
                 f'_m{self.projection}_r{self.stride}_v{self.padding}' if self.projection else '')+
                ('_j1' if self.reverse_bias else '')+
                (f'_a{group_key(self.mapping.projection)}' if self.projection=='channels' else '')+
                ('_q1' if self.state_order else ''))

    def object_layout(self):
        if self.mapping:
            return self.mapping.objects(self.mapped_taps())
        phase=None
        if self.kernel==3 and self.stride2:
            # Use the exact existing consumer slot table, not a copied phase
            # ordering. This call runs only inside the installed compiler.
            import adam
            chunks=consumer_chunks(self.cout if self.transpose else self.cin)
            phase=(adam.s2_dx_slots(chunks,self.stride2-1) if self.transpose else
                   adam.s2_fwd_slots(chunks,self.stride2))
        return weight_objects(self.cin,self.cout,self.kernel,bool(self.transpose),self.slot,self.stride2,phase)

    @property
    def packed_offset(self):
        return ((32*self.output_bytes+63)//64)*64

    @property
    def result_bytes(self):
        return self.packed_offset+self.object_layout().bytes if self.objects else 32*self.output_bytes

    @cached_property
    def tiles(self):
        if self.mapping:
            return tuple(islice(self.mapping.tiles(self.mapped_taps()),self.first,self.first+self.count))
        # A late bounded source must not enumerate every earlier coefficient.
        return tuple(weight_pack_tiles(self.cin,self.cout,self.kernel,bool(self.transpose),first=self.first,count=self.count))

    @cached_property
    def source_view(self):
        parts=tuple(part for tile in self.tiles for part in tile.inputs)
        if not parts:
            raise ValueError('parameter-pack window has no source coefficients')
        first=min(part.source for part in parts)//32*32
        end=(max(part.source+part.values for part in parts)+31)//32*32
        if first<0 or end>self.state_bytes//2:
            raise ValueError('parameter source envelope exceeds its declared state')
        return ParameterSourceView(first*2,(end-first)*2)

    @property
    def state_bytes(self):
        values=self.cin*self.cout*self.kernel*self.kernel
        return ((values+CHUNK-1)//CHUNK)*STATE_WORDS*2

    @property
    def output_bytes(self):
        if self.mapping:
            return 144
        n,groups=(8,2) if self.kernel*self.kernel<=16 else (4,1)
        return min(16,self.kernel*self.kernel)*n*groups*9

    @property
    def scratch_bytes(self):
        return 33*INPUT_WORDS*2

    @property
    def control_bytes(self):
        return 320 if self.mapping else HEADER_WORDS*2

    def headers(self):
        import struct
        tiles=self.tiles
        if self.mapping:
            # Inactive cores still execute once, with explicit zero indices.
            dummy=struct.pack('<16i',*tiles[0].header)+struct.pack('<128H',*([0xffff]*128))
            return b''.join(tiles[i].control() if i<len(tiles) else dummy for i in range(32))
        dummy=list(tiles[0].header)
        dummy[4]=self.cout  # zero output without naming any source value
        return b''.join(tiles[i].control() if i<len(tiles) else struct.pack('<16i',*dummy) for i in range(32))


def copy_spans(program,dma,spans):
    """Byte spans without a destination-to-source dependency in the batch."""
    from copy_engine import CopyBlock, emit_copy_blocks, paired_taps
    from dma_program import DmaFrame
    from itertools import chain

    capacity = program.placement.memory.stage('parameter_pack').frame('in').frame.frame_bytes

    def blocks():
        for source,target,length,src,dst,count,ss,ts in affine_copy_spans(spans):
            axes = ((length//4,4,4), (count,ss,ts))
            for (a,n,ad),(b,_,bd),iterations in paired_taps(src,dst,axes,capacity):
                yield CopyBlock((DmaFrame(source,n,a,dimensions=ad),),
                                (DmaFrame(target,n,b,dimensions=bd),),n,iterations)

    rest = iter(blocks())
    first = next(rest, None)
    if first is not None:
        emit_copy_blocks(program,dma,chain((first,),rest),stage='parameter_pack')


def affine_copy_spans(spans):
    """Coalesce a forward affine span run without buffering a tensor's spans.

    Destinations may overlap between runs (header overlay); preserve order.
    Repeated or overlapping sources remain explicit BDs.
    """
    pending = None
    for source,target,length,src,dst in spans:
        if length<=0 or min(src,dst)<0 or (length|src|dst)%4:
            raise ValueError('parameter copy requires positive word-aligned byte spans')
        if pending is not None:
            a,b,n,s,t,count,ss,ts = pending
            ds,dt = src-s,dst-t
            if (source is a and target is b and n==length and
                    ((count==1 and ds>=n and dt>=n) or (count>1 and ds==count*ss and dt==count*ts))):
                pending = a,b,n,s,t,count+1,ds if count==1 else ss,dt if count==1 else ts
                continue
            yield pending
        pending = source,target,length,src,dst,1,length,length
    if pending is not None:
        yield pending


def copy_bytes(program,dma,source,target,length,source_offset=0,target_offset=0):
    copy_spans(program,dma,((source,target,length,source_offset,target_offset),))


def initialize_parameter_frames(program,dma,headers,scratch,spec):
    size=INPUT_WORDS*2

    def spans():
        for i in range(32):
            base=(i+1)*size
            yield scratch,scratch,size,0,base
            yield headers,scratch,spec.control_bytes,i*spec.control_bytes,base

    # Slot zero and headers remain read-only; S2MM BD order applies each
    # header after its matching slot initialization.
    copy_spans(program,dma,spans())


def run_parameter_frames(program,dma,output,scratch,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from split_transfers import core_transfers,frame,memory_transfers,output_depth,start_dispatch

    size=INPUT_WORDS*2
    program.select_engine('parameter_pack')
    output_depth(program.array,2)
    start_dispatch(program.array,lambda column,row:(1,))
    core=program.placement.core.stage('parameter_pack')
    memory=program.placement.memory.stage('parameter_pack')
    upstream,sources,sinks=[],[],[]
    sent=spec.output_bytes
    for column in range(8):
        upstream+=core_transfers(dma,program.array.cores[column],core,1,1,output_bytes=sent)
        upstream+=memory_transfers(dma,program.array.memory[column],memory,1,1,split=True,output_bytes=sent)
    dma.start(*upstream)
    for column in range(8):
        sources.append(dma.configure(program.array.shims[column],D.MM2S,0,[frame(scratch,4*size,(1+4*column)*size)]))
        sinks.append(dma.configure(program.array.shims[column],D.S2MM,0,[frame(output,4*sent,4*column*sent)],issue_token=True))
    dma.start(*sinks,*sources)
    dma.retire_drained(upstream+sources+sinks,sinks)
    if spec.objects:
        layout=spec.object_layout()
        copy_spans(program,dma,(
            (output,output,band.length,i*sent+band.source,spec.packed_offset+layout.band_offset(band))
            for i,tile in enumerate(spec.tiles) for band in tile.records))


def emit_parameter_pack(program,dma,state,headers,output,scratch,spec):
    # TODO(D3): feed assembled frames directly from the memory tile when the
    # partial-fill protocol owns its last-writer barrier.
    source_first=spec.source_view.offset//2
    spans = ((part.source-source_first, i, part.target, part.values)
             for i,tile in enumerate(spec.tiles) for part in tile.inputs)
    emit_parameter_spans(program,dma,state,headers,output,scratch,spec,spans)


def canonical_parameter_bytes(spec):
    if spec.state_order:
        raise ValueError('canonical parameter packing cannot read tiled Adam state')
    values=spec.cin*spec.cout*spec.kernel*spec.kernel
    size=(values+1)//2*4
    if size >= 1<<28:
        raise ValueError('canonical parameter packing requires a bounded input BO')
    return size


def canonical_parameter_spans(spec):
    limit=canonical_parameter_bytes(spec)//2
    # Same headers, frames and pack kernel as Flat P. Translate only the
    # compile-time DMA addresses, without constructing an interleaved BO.
    for i,tile in enumerate(spec.tiles):
        for part in tile.inputs:
            chunk, field_word=divmod(part.source,STATE_WORDS)
            lane=field_word-2*CHUNK
            if lane<0 or lane+part.values>CHUNK:
                raise ValueError('canonical parameter span crosses a Flat P field')
            first=chunk*CHUNK+lane
            length=min(part.values,limit-first)
            if length>0:
                yield first,i,part.target,length


def emit_parameter_spans(program,dma,source,headers,output,scratch,spec,spans):
    initialize_parameter_frames(program,dma,headers,scratch,spec)
    size=INPUT_WORDS*2
    copy_spans(program,dma,((source,scratch,length*2,start*2,(tile+1)*size+target*2)
                           for start,tile,target,length in spans))
    run_parameter_frames(program,dma,output,scratch,spec)


def emit_canonical_parameter_pack(program,dma,source,headers,output,scratch,spec):
    emit_parameter_spans(program,dma,source,headers,output,scratch,spec,canonical_parameter_spans(spec))


OBJECT_BYTES = 9216


@dataclass(frozen=True)
class ObjectCopy:
    source: int
    target: int
    bytes: int


@dataclass(frozen=True)
class ParameterBias:
    """A BF16 vector packed into one consumer's sparse BFP16 bias object."""
    bias_values: int
    bias_targets: int = 1
    bias_objects: int = 1
    bias_slot: int = 0
    first: int = 0
    count: int = 16
    bias_all: int = 0

    @property
    def blocks(self):
        return (self.bias_values+127)//128 if self.bias_all else 1

    @property
    def scratch_bytes(self):
        return 4 if self.bias_all else self.pack.scratch_bytes

    @property
    def header_bytes(self):
        return 4 if self.bias_all else 32*self.pack.control_bytes

    def __post_init__(self):
        if self.bias_all not in (0,1) or self.bias_all and (self.first or self.count!=min(16,(self.bias_values+7)//8)):
            raise ValueError('invalid whole bias stream')
        require_integer(self.bias_values, 'bias values')
        require_integer(self.bias_targets, 'bias targets')
        require_integer(self.bias_objects, 'bias objects')
        require_integer(self.bias_slot, 'bias value slot', minimum=0)
        require_integer(self.first, 'first bias tile', minimum=0)
        require_integer(self.count, 'bias tiles')
        if self.bias_targets > 4 or self.bias_objects > 16 or self.bias_slot >= self.bias_objects:
            raise ValueError('invalid bias consumer objects')
        if self.bias_values > 1 << 16 or self.first % 16 or self.count > 16:
            raise ValueError('a bias window covers one aligned128-channel output block')
        # Validate every destination before emitting transfers. The existing
        # Cin1 quantizer supplies exactly the host packer's sparse matrix.
        _ = self.copies

    @cached_property
    def pack(self):
        # Normalize the actual output block, not the full parameter vector.
        # This retains the matrix packer's limits and bounds every read inside
        # one128-value P span, which never crosses an interleaved-state hole.
        values = min(128, self.bias_values - self.first * 8)
        return ParameterPack(1, values, 1, count=self.count)

    @cached_property
    def source_view(self):
        first = next(parameter_slices(self.first * 8, 1, HEADER_WORDS)).source * 2
        local = self.pack.source_view
        if self.bias_all:
            chunk, within = divmod(self.blocks*128-1,CHUNK)
            return ParameterSourceView(0,2*(chunk*STATE_WORDS+2*CHUNK+within+1))
        return ParameterSourceView(first + local.offset - 4 * CHUNK, local.bytes)

    @property
    def key(self):
        return (f'parameter_pack_bias_v{self.bias_values}_t{self.bias_targets}_o{self.bias_objects}'
                f'_s{self.bias_slot}_b{self.first}_n{self.count}'+('_all' if self.bias_all else ''))

    @property
    def argument_bytes(self):
        # Region zero stages complete objects; later 256 MiB virtual regions
        # are relocated to the actual BOs using the 64-bit patch offset.
        return (self.blocks*self.bias_targets + 1) * (1 << 28)

    @cached_property
    def copies(self):
        layout = self.pack.object_layout()
        copies = []
        for i, tile in enumerate(self.pack.tiles):
            for band in tile.records:
                if band.n // 128 != 0:
                    raise ValueError('bias records cross their consumer output block')
                # The normal Cin1 layout has an identity prologue before its
                # one matrix object. Only that matrix belongs to this sink.
                target = layout.band_offset(band) % (layout.objects_per_block * OBJECT_BYTES) - OBJECT_BYTES
                source = i * self.pack.output_bytes + band.source
                if (target < 0 or target + band.length > OBJECT_BYTES or
                        source < 0 or source + band.length > self.pack.result_bytes or
                        any(value % 4 for value in (source, target, band.length))):
                    raise ValueError('bias records exceed their declared byte spans')
                for destination in range(self.bias_targets):
                    offset = (destination + 1) * (1 << 28) + self.bias_slot * OBJECT_BYTES + target
                    copies.append(ObjectCopy(source, offset, band.length))
        return tuple(copies)


def pack_bias_blocks(program,dma,state,output,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from column_workers import split_range
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame,output_depth,start_dispatch

    array=program.array
    lanes=len(PACKET_ROWS)
    groups,tail=divmod(spec.blocks,lanes)
    ranges=split_range(groups,min(groups,len(array.shims))) if groups else ()
    last=min(len(ranges),len(array.shims)-1)
    used=tuple(c for c in range(len(array.shims)) if c<len(ranges) or c==last and tail)
    def count(c,r):return (len(ranges[c]) if c<len(ranges) else 0)+int(c==last and r<tail)
    def args(c,r):
        visits=count(c,r)
        if not visits:return (0,)
        final=(c==last and r==tail-1) if tail else (c==len(ranges)-1 and r==lanes-1)
        valid=1+(spec.bias_values-1)%128 if final else 128
        return ((visits|((spec.bias_objects-1)<<10)|(spec.bias_slot<<14)|((valid-1)<<18))-(1<<31),)
    program.select_engine('parameter_pack',active=lambda c,r: bool(count(c,r)))
    output_depth(array,1,columns=used)
    for c in used:
        for r in range(lanes):npu_write32(address=lock_value_address(c,r+2,0),value=1)
    start_dispatch(array,args)
    cs=program.placement.core.stage('parameter_pack')
    ms=program.placement.memory.stage('parameter_pack')
    mi,mo=(ms.frame(name).offset for name in ('in','out'))
    ci,co=(cs.frame(name).offset for name in ('in','out'))
    block=128*2
    half=OBJECT_BYTES//2
    visits=2*spec.bias_objects
    stride=spec.bias_objects*OBJECT_BYTES

    def pipes(c,members):
        mb=array.memory[c]
        npu_write32(address=lock_value_address(c,1,0),value=members)
        def bd(owner,n,at,a,b,credits=1,packet=None):
            return frame(owner.arena,n,at,DmaLocks(owner.locks[a],owner.locks[b],credits,credits),packet=packet)
        def ring(owner,d,ch,frames):return dma.configure_ring(owner.tile,d,ch,frames)
        inputs=[ring(mb,D.S2MM,4,[bd(mb,members*block,mi,0,1,members)])]
        outputs,packets,drains=[],[],[]
        for r,cb in enumerate(array.cores[c][:members]):
            packets.append(bd(mb,block,mi+r*block,1,0,packet=(0,PACKET_ROWS[r])))
            inputs.append(ring(cb,D.S2MM,0,[bd(cb,block,ci,0,1)]))
            free=2+2*r
            at=mo+r*half
            outputs.extend((ring(cb,D.MM2S,0,[bd(cb,half,co,5,4)]),
                            ring(mb,D.S2MM,r,[bd(mb,half,at,free,free+1)])))
            drains.append(bd(mb,half,at,free+1,free))
        inputs.append(ring(mb,D.MM2S,0,packets))
        outputs.append(ring(mb,D.MM2S,1,drains))
        return inputs,outputs

    def run(work,members):
        banks={c:pipes(c,members) for c,_,_ in work}
        resident=ResidentDmaWave(dma)
        for i in range(max(n for _,_,n in work)):
            tasks,sinks,active=[],[],[]
            for c,first,n in work:
                if i>=n:continue
                b=first+i*lanes
                p,within=divmod(b,CHUNK//128)
                assert within+members<=CHUNK//128
                rd=frame(state,members*block,2*(p*STATE_WORDS+2*CHUNK)+within*block)
                # MEM drains one half from each worker. Scatter that stripe
                # into the existing contiguous per-block staging objects.
                wr=frame(output,members*half,b*stride,
                         dims=((visits,half),(members,stride),(2,half//2),(half//2,1)))
                for ring in banks[c][0]:dma.queue_ring(ring,1)
                for ring in banks[c][1]:dma.queue_ring(ring,visits)
                shim=array.shims[c]
                tasks.append((shim,D.MM2S,0,(rd,),0,False))
                sinks.append(len(tasks))
                tasks.append((shim,D.S2MM,0,(wr,),visits-1,True))
                active.append(c)
            resident.launch(tasks,sinks)
            for c in active:
                for ring in banks[c][0]:dma.ring_progress(ring,i+1)
                for ring in banks[c][1]:dma.ring_progress(ring,(i+1)*visits)
        resident.finish()
        dma.free_synced([ring for pair in banks.values() for legs in pair for ring in legs])
    if ranges:run(tuple((c,r.start*lanes,len(r)) for c,r in enumerate(ranges)),lanes)
    if tail:run(((last,groups*lanes,1),),tail)
    for c in used:
        npu_write32(address=lock_value_address(c,1,0),value=2*INPUT_PARTS)
        for r in range(lanes):npu_write32(address=lock_value_address(c,r+2,0),value=2)


def emit_parameter_bias_table(program, dma, state, output, spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame

    pack_bias_blocks(program,dma,state,output,spec)
    array=program.array
    ms=program.placement.memory.stage('parameter_pack')
    region=1<<28
    stride=spec.bias_objects*OBJECT_BYTES
    col=1
    mem,shim=array.memory[col],array.shims[col]
    ml=mem.locks
    free=lock_value_address(col,1,10)
    npu_write32(address=free,value=1)
    resident=ResidentDmaWave(dma)
    temp=ms.frame('in').offset
    # One complete consumer region per patch pair. The memory slot carries
    # one object and recycles for at most 16 object records per region.
    fill=frame(mem.arena,OBJECT_BYTES,temp,DmaLocks(ml[10],ml[11]))
    send=frame(mem.arena,OBJECT_BYTES,temp,DmaLocks(ml[11],ml[10]))
    from window_stream import wide_physical_remap
    routes=(dma.configure_ring(mem.tile,D.S2MM,5,(fill,)),
            dma.configure_ring(mem.tile,D.MM2S,3,(send,)))
    targets=spec.bias_targets
    # A target-major source chain reads the contiguous staging band once
    # per target; only the consumer views need separate shim addresses.
    # One wave uses targets * (1 + blocks) BDs in the shared shim bank.
    cap=16//targets-1
    for first in range(0,spec.blocks,cap):
        count=min(cap,spec.blocks-first)
        destinations=tuple(frame(output,stride,(1+b*targets+t)*region)
                           for t in range(targets) for b in range(first,first+count))
        sources=(frame(output,count*stride,first*stride),)*targets
        visits=count*targets*spec.bias_objects
        for route in routes:dma.queue_ring(route,visits)
        remap=lambda port,at:wide_physical_remap(port,at,views=1+spec.blocks*targets)
        resident.launch(((shim,D.S2MM,1,destinations,0,True),(shim,D.MM2S,1,sources,0,False)),(0,),
                        remap=remap if first else None,remap_on_config=bool(first and count!=cap))
        for route in routes:dma.ring_progress(route,(first+count)*targets*spec.bias_objects)
    resident.finish()
    dma.free_synced(routes)
    npu_write32(address=free,value=2*INPUT_PARTS)


def emit_parameter_bias(program, dma, state, headers, output, scratch, spec):
    if spec.bias_all:
        return emit_parameter_bias_table(program,dma,state,output,spec)
    emit_parameter_pack(program, dma, state, headers, output, scratch, spec.pack)
    # Clear inactive taps/channels on the device, without touching adjacent
    # prologue/statistics objects. Completion keeps its normal argument4 ABI.
    size = INPUT_WORDS * 2
    copy_spans(program,dma,(
        (scratch,output,min(size,spec.bias_objects*OBJECT_BYTES-first),0,(destination+1)*(1<<28)+first)
        for destination in range(spec.bias_targets) for first in range(0,spec.bias_objects*OBJECT_BYTES,size)))
    copy_spans(program,dma,((output,output,p.bytes,p.source,p.target) for p in spec.copies))


@dataclass(frozen=True)
class ParameterField:
    """A rank-1 parameter written as an exact FP32 field of consumer objects.

    BatchNorm coefficient objects (conv3x3w.py --coef) read gamma/beta as
    float32 at fixed byte offsets of each 128- or 64-channel block's object.
    Block b's values [b*width, ...) are widened once by a core and copied to
    every target object of that block: object (target, block) lies at
    prefix + (target * blocks + block) * OBJECT_BYTES. Other object bytes
    (headers, saved statistics) belong to their writers and stay untouched.
    """
    values: int
    width: int
    targets: int
    offset: int
    first: int = 0
    count: int = 32

    def __post_init__(self):
        require_integer(self.values, 'field values')
        require_integer(self.targets, 'field target objects')
        require_integer(self.first, 'first field block', minimum=0)
        require_integer(self.count, 'field blocks')
        require_integer(self.offset, 'field offset', minimum=0)
        require_integer(self.width, 'field width')
        if self.first % 32:
            raise ValueError('field window must start at a32-block boundary')
        if self.width not in (64, 128):
            raise ValueError('a coefficient field covers64 or128 channels per object')
        if self.offset % 64 or self.offset + 4 * self.width > OBJECT_BYTES:
            raise ValueError('field must be64-byte aligned inside its object')
        # Bound: one tile per AIE core per dispatch (adam_layout::kCores).
        if self.values > 1 << 16 or self.targets > 32 or self.count > 32:
            raise ValueError('field geometry exceeds its bounded dispatch')
        if self.first >= self.blocks or self.count > self.blocks - self.first:
            raise ValueError('field window exceeds its blocks')
        if self.result_bytes >= 1 << 28:
            raise ValueError('field objects exceed their bounded output buffer')

    @property
    def blocks(self):
        return (self.values + self.width - 1) // self.width

    @property
    def key(self):
        return (f'parameter_pack_field_v{self.values}_w{self.width}_t{self.targets}_f{self.offset}'
                f'_b{self.first}_n{self.count}')

    @property
    def output_bytes(self):
        return 4 * self.width

    @property
    def packed_offset(self):
        return ((32 * self.output_bytes + 63) // 64) * 64

    @property
    def result_bytes(self):
        return self.packed_offset + self.blocks * self.targets * OBJECT_BYTES

    @property
    def control_bytes(self):
        return HEADER_WORDS * 2

    @property
    def scratch_bytes(self):
        return 33 * INPUT_WORDS * 2

    def block_values(self, block):
        return min(self.width, self.values - block * self.width)

    def inputs(self, block):
        # Shim transfers are word sized. Block starts are even, and an odd
        # tail reads one more P lane of the same chunk, never a G/M/V hole.
        n = self.block_values(block)
        return tuple(parameter_slices(block * self.width, n + (n & 1), HEADER_WORDS))

    @cached_property
    def source_view(self):
        words = [part.source for b in range(self.first, self.first + self.count) for part in self.inputs(b)]
        ends = [part.source + part.values for b in range(self.first, self.first + self.count) for part in self.inputs(b)]
        begin, limit = min(words) // 32 * 32, (max(ends) + 31) // 32 * 32
        return ParameterSourceView(begin * 2, (limit - begin) * 2)

    def headers(self):
        import struct
        blocks = []
        for i in range(32):
            n = self.block_values(self.first + i) if i < self.count else 0
            blocks.append(struct.pack('<16i', n, self.width, *([0] * 12), 2, 0))
        return b''.join(blocks)


@dataclass(frozen=True)
class ParameterGradient:
    gradient_values: int
    first: int = 0
    count: int = 32

    def __post_init__(self):
        _ = self.field

    @cached_property
    def field(self):
        return ParameterField(self.gradient_values,128,1,0,self.first,self.count)

    @property
    def key(self):
        return f'parameter_pack_gradient_v{self.gradient_values}_b{self.first}_n{self.count}'

    @property
    def destination_bytes(self):
        return ((self.gradient_values+CHUNK-1)//CHUNK)*STATE_WORDS*2

    @property
    def argument_bytes(self):
        # Region0 stages widened blocks. Region1 names the actual S buffer.
        return (1<<28)+self.destination_bytes

    def destinations(self,block):
        require_integer(block,'gradient field block',minimum=0)
        if block>=self.field.blocks:
            raise ValueError('gradient block is outside its field')
        chunk,lane=divmod(block*128,CHUNK)
        return ((1<<28)+chunk*STATE_WORDS*2+lane*4,)


def emit_parameter_gradient(program,dma,state,headers,output,scratch,spec):
    emit_parameter_field(program,dma,state,headers,output,scratch,spec.field,destinations=spec.destinations)


def emit_parameter_field(program, dma, state, headers, output, scratch, spec, *, destinations=None):
    from aie.dialects.aie import DMAChannelDir as D
    from split_transfers import core_transfers, frame, memory_transfers, output_depth, start_dispatch

    size = INPUT_WORDS * 2
    source_first = spec.source_view.offset // 2
    def frame_spans():
        for i in range(32):
            yield headers,scratch,spec.control_bytes,i*spec.control_bytes,(i+1)*size
        for i in range(spec.count):
            for part in spec.inputs(spec.first+i):
                yield state,scratch,part.values*2,(part.source-source_first)*2,(i+1)*size+part.target*2

    copy_spans(program,dma,frame_spans())
    program.select_engine('parameter_pack')
    output_depth(program.array, 2)
    start_dispatch(program.array, lambda column, row: (1,))
    core = program.placement.core.stage('parameter_pack')
    memory = program.placement.memory.stage('parameter_pack')
    upstream, sources, sinks = [], [], []
    sent = spec.output_bytes
    for column in range(8):
        upstream += core_transfers(dma, program.array.cores[column], core, 1, 1, output_bytes=sent)
        upstream += memory_transfers(dma, program.array.memory[column], memory, 1, 1, split=True, output_bytes=sent)
    dma.start(*upstream)
    for column in range(8):
        sources.append(dma.configure(program.array.shims[column], D.MM2S, 0, [frame(scratch, 4 * size, (1 + 4 * column) * size)]))
        sinks.append(dma.configure(program.array.shims[column], D.S2MM, 0, [frame(output, 4 * sent, 4 * column * sent)], issue_token=True))
    dma.start(*sinks, *sources)
    dma.retire_drained(upstream + sources + sinks, sinks)
    def field_spans():
        for i in range(spec.count):
            block = spec.first + i
            offsets=(destinations(block) if destinations is not None else
                     (spec.packed_offset+(target*spec.blocks+block)*OBJECT_BYTES+spec.offset
                      for target in range(spec.targets)))
            for offset in offsets:
                yield output,output,sent,i*sent,offset

    copy_spans(program,dma,field_spans())
