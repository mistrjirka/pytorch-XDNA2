"""Tracked BN on direct published conv statistics and device running state."""
from dataclasses import dataclass
from stage_storage import FrameStorage, StageStorage, StorageType

PARTIAL_BYTES = 32*2*4*4
STATS_EXTENT = 31*16384+7*256+128
STATE_BYTES = 2*4*2
DIRECT = tuple(FrameStorage(name,(size,),StorageType.BYTE,1) for name,size in
               (('stats',PARTIAL_BYTES),('running',STATE_BYTES),('updated',STATE_BYTES)))
MEM_DIRECT = tuple(FrameStorage(f.name,(4*f.frame_bytes,),StorageType.BYTE,1) for f in DIRECT)


def channel_shards(channels):
    # Each worker owns a whole BF16 destination word, so C < 64 has
    # fewer than 32 independent shards. With more channels, keep 32
    # workers by taking some complete producer swizzle quads.
    quads=max(0,channels//2-32)
    return tuple((c,4) for c in range(0,4*quads,4))+tuple((c,2) for c in range(4*quads,channels,2))


@dataclass(frozen=True)
class TrackedBN:
    tracked_bn: str

    @property
    def geometry(self):
        pieces=self.tracked_bn.split('x')
        if len(pieces)!=3 or any(not v.isascii() or not v.isdecimal() for v in pieces):
            raise ValueError('invalid tracked BN stream descriptor')
        return tuple(map(int,pieces))

    def __post_init__(self):
        channels,samples,momentum=self.geometry
        if not 0<channels<=128 or channels%2 or not 0<samples<=2**20 or momentum>0xffff:
            raise ValueError('unsupported tracked BN statistics geometry')

    @property
    def key(self): return 'float_bn_tracked'+self.tracked_bn


def float_bn_engine():
    from pathlib import Path
    import numpy as np
    from float_loss import CORE, MEMORY, INPUT_BYTES, CORE_OUTPUT_BYTES
    from shared_program import ImageEngine, PreparedEngine

    def prepare():
        from aie.iron.controlflow import range_
        from arena_port import ArenaPort, frame_view
        from kernel_declarations import KernelSpec, declare_kernels
        def bytes_type(n): return np.ndarray[(n,),np.dtype[np.int8]]
        kernels=declare_kernels(Path(__file__).with_name('float_bn_kernel.cc'),
            dict(input=bytes_type(INPUT_BYTES), output=bytes_type(CORE_OUTPUT_BYTES),
                 stats=bytes_type(PARTIAL_BYTES), state=bytes_type(STATE_BYTES), i32=np.int32), {},
            (KernelSpec('float_bn_frame_kernel', ('input','output'), ('-Oz',)),
             KernelSpec('float_bn_tracked_kernel', ('stats','state','state','i32','i32','i32'), ('-Oz',))))
        for kernel in kernels.values(): kernel.resolve()
        def bind(binding,placement,column,row,done):
            layout=placement.core.stage('float_bn')
            ie,iff,de,df,oe,of,_=binding.locks
            source=ArenaPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
            target=ArenaPort(binding.arena,layout.frame('out'),oe,of,binding.cursors,2)
            def emit():
                source.reset();target.reset()
                p=binding.parameters
                for _ in range_(p[0]):
                    inp=source.acquire(1);out=target.acquire(1)
                    kernels['float_bn_frame_kernel'](inp,out)
                    source.release(1);target.release(1)
                from aie.dialects.aie import LockAction,use_lock
                def take(lock): use_lock(lock,LockAction.AcquireGreaterEqual,value=1)
                def put(lock): use_lock(lock,LockAction.Release,value=1)
                for _ in range_(p[1]):
                    take(iff);take(df);take(oe)
                    frames=[frame_view(binding.arena,layout.frame(name)) for name in ('stats','running','updated')]
                    kernels['float_bn_tracked_kernel'](*frames,p[2],p[3],p[4])
                    put(ie);put(de);put(of)
            return emit
        return PreparedEngine(tuple(kernels.values()),bind)
    return ImageEngine('float_bn','float-bn-tracked-v2',StageStorage('float_bn',CORE.frames+DIRECT,2048),
                       StageStorage('float_bn',MEMORY.frames+MEM_DIRECT,0),64,5,2,prepare)


def emit_tracked_bn(program,dma,stats,mean,variance,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, PACKET_ROWS, lock_value_address
    from split_transfers import frame,DmaLocks,output_depth,start_dispatch

    channels,samples,momentum=spec.geometry
    shards=channel_shards(channels)
    array=program.array
    parts=len(PACKET_ROWS)
    used=range((len(shards)+parts-1)//parts)
    program.select_engine('float_bn');output_depth(array,1,columns=used)
    start_dispatch(array,lambda c,r:(0,1,shards[c*parts+r][1],samples,momentum)
                   if c*parts+r<len(shards) else (0,)*5)
    cs,ms=program.placement.core.stage('float_bn'),program.placement.memory.stage('float_bn')
    local,inputs,sinks=[],[],[]
    for col in used:
        members=shards[col*parts:(col+1)*parts]
        mb,shim=array.memory[col],array.shims[col]
        for lid in (0,10):npu_write32(address=lock_value_address(col,1,lid),value=INPUT_PARTS)
        sends,collect=[],[]
        recv_stats,recv_state,write=[],[],[]
        stats_at=state_at=0
        def bd(binding,layout,name,n,a,b,offset=0,credits=1,pkt=None):
            return frame(binding.arena,n,layout.frame(name).offset+offset,
                         DmaLocks(binding.locks[a],binding.locks[b],credits,credits),packet=pkt)
        for r,(c,width) in enumerate(members):
            cb=array.cores[col][r]
            stat_bytes=32*2*width*4
            state_bytes=2*width*2
            credits=1 if r+1<len(members) else INPUT_PARTS-len(members)+1
            packet=(0,PACKET_ROWS[r])
            sends.extend((bd(mb,ms,'stats',stat_bytes,1,0,stats_at,credits,packet),
                          bd(mb,ms,'running',state_bytes,11,10,state_at,credits,packet)))
            offset=256*(c//4%8)+16*(c//32)+4*(c%4)
            recv_stats.append(frame(stats,stat_bytes,offset,dims=((32,16384),(2,64),(width*4,1))))
            recv_state.extend((frame(mean,2*width,2*c),frame(variance,2*width,2*c)))
            write.extend((frame(mean,2*width,2*c),frame(variance,2*width,2*c)))
            out_lock=2+2*r
            local.extend((dma.configure(cb.tile,D.S2MM,0,[bd(cb,cs,'stats',stat_bytes,0,1),
                                                        bd(cb,cs,'running',state_bytes,2,3)]),
                          dma.configure(cb.tile,D.MM2S,0,[bd(cb,cs,'updated',state_bytes,5,4)]),
                          dma.configure(mb.tile,D.S2MM,r,[bd(mb,ms,'updated',state_bytes,out_lock,out_lock+1,state_at)])))
            collect.append(bd(mb,ms,'updated',state_bytes,out_lock+1,out_lock,state_at))
            stats_at+=stat_bytes
            state_at+=state_bytes
        local.extend((dma.configure(mb.tile,D.S2MM,4,[bd(mb,ms,'stats',stats_at,0,1,credits=INPUT_PARTS)]),
                      dma.configure(mb.tile,D.S2MM,5,[bd(mb,ms,'running',state_at,10,11,credits=INPUT_PARTS)]),
                      dma.configure(mb.tile,D.MM2S,0,sends),dma.configure(mb.tile,D.MM2S,1,collect)))
        inputs.extend((dma.configure(shim,D.MM2S,0,recv_stats,issue_token=True),
                       dma.configure(shim,D.MM2S,1,recv_state,issue_token=True)))
        sinks.append((shim,write))
    dma.start(*local,*inputs)
    # All old running words are captured before any drain overwrites them.
    # Retiring ingress keeps 4 + 8 source BDs and 8 sink BDs out of one bank.
    dma.retire_sources(inputs)
    drains=[dma.configure(shim,D.S2MM,0,write,issue_token=True) for shim,write in sinks]
    dma.start(*drains)
    dma.retire_drained((*local,*drains),drains)
    for col in used:
        for lid in (0,10):npu_write32(address=lock_value_address(col,1,lid),value=2*INPUT_PARTS)
