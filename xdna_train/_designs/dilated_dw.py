"""Tap-spaced dW on the existing rasters, with canonical BF16 output."""
from dataclasses import dataclass
from pathlib import Path

NAME = 'dw_dilated'
CI, CO, TAPS, CHANNELS = 8, 4, 9, 32
MAX_AXIS, MAX_BATCH = 32, 2
PIXELS = MAX_BATCH * (MAX_AXIS + 2)**2
MARKER = 1 << 27


def dilated_dw_engine():
    import numpy as np
    from ml_dtypes import bfloat16
    from arena_port import ArenaPort
    from conv3x3w import default_aie_kernels
    from kernel_declarations import KernelSpec, declare_kernels
    from shared_program import ImageEngine, PreparedEngine
    from stage_storage import FrameStorage, StageStorage, StorageType

    def storage(x, y, g):
        return tuple(FrameStorage(k,(n,),StorageType.BF16,1) for k,n in (('in',x),('second',y),('out',g)))

    core = StageStorage(NAME,storage(PIXELS*CI, PIXELS*CO, CO*CI*TAPS),0xa00)
    mem = StageStorage(NAME,storage(PIXELS*CI, 4*PIXELS*CO, 4*CO*CI*TAPS),0)

    def prepare():
        args = {k:np.ndarray[(n,),np.dtype[bfloat16]] for k,n in
                (('x',PIXELS*CI),('y',PIXELS*CO),('g',CO*CI*TAPS))}
        kernels = declare_kernels(Path(__file__).with_name('dilated_dw_kernel.cc'), dict(args,i32=np.int32),
                                  {'include':default_aie_kernels()},
                                  (KernelSpec('dilated_gradient',('x','y','g')+('i32',)*4,('-O2','-I{include}')),))
        kernel = kernels['dilated_gradient']
        kernel.resolve()

        def bind(core,placement,col,row,done):
            plan=placement.core.stage(NAME)
            ie,iff,de,df,oe,of,_=core.locks
            x=ArenaPort(core.arena,plan.frame('in'),iff,ie,core.cursors,0)
            y=ArenaPort(core.arena,plan.frame('second'),df,de,core.cursors,1)
            g=ArenaPort(core.arena,plan.frame('out'),oe,of,core.cursors,2)

            def apply():
                x.reset(); y.reset(); g.reset()
                a,b,c=x.acquire(1),y.acquire(1),g.acquire(1)
                kernel(a,b,c,*(core.parameters[i] for i in range(4)))
                x.release(1); y.release(1); g.release(1)
            return apply
        return PreparedEngine((kernel,),bind)
    return ImageEngine(NAME,'coefficient-cohort',core,mem,56,4,1,prepare)


@dataclass(frozen=True)
class DilatedDwStream:
    batch: int
    height: int
    width: int
    dilation: int
    x_stride: int
    dy_stride: int

    def stream(self):
        import numpy as np
        from ml_dtypes import bfloat16
        from aie.dialects.aie import DMAChannelDir as D
        from aie.dialects.aiex import npu_write32
        from broadcast_split_dataflow import INPUT_PARTS, PACKET_BROADCAST, PACKET_ROWS, lock_value_address
        from dma_program import DmaLocks
        from shared_program import ProgramStream
        from split_transfers import frame, output_depth, start_dispatch

        b,h,w,d,xs,ds=self.batch,self.height,self.width,self.dilation,self.x_stride,self.dy_stride
        if (not 1 <= b <= MAX_BATCH or not 8 <= min(h,w) <= max(h,w) <= MAX_AXIS or d not in (2,4) or
                xs not in (64,128) or ds not in (64,128)):
            raise ValueError('dilated gradient exceeds the checked 32x32 cohort profile')
        plane=(h+2)*(w+2)
        p=b*plane
        gn=CO*CI*TAPS
        bf=lambda n:np.ndarray[(n,),np.dtype[bfloat16]]
        shapes=(bf(p*xs),bf(p*ds),bf(CHANNELS*CHANNELS*TAPS),bf(1),bf(MARKER+64))

        def emit(program,dma,x,y,g,aux,mark):
            array=program.array
            cd,md=(getattr(program.placement,where).stage(NAME) for where in ('core','memory'))

            def local(obj,plan,name,n,locks,offset=0,packet=None):
                slot=plan.frame(name)
                return frame(obj.arena,n,slot.slot_offset(0)+offset,locks,packet=packet)

            def cohort(tensor,stride,lanes,offset):
                # Keep the raster's two axes instead of flattening them
                # into a shim inner extent limited to 1023.
                return frame(tensor,p*lanes,offset,dims=((b*(h+2),(w+2)*stride),(w+2,stride),(lanes,1)))

            output_depth(array,1)
            program.select_engine(NAME,active=lambda col,row:True)
            start_dispatch(array,lambda col,row:(b,h,w,d))
            tasks,drains=[],[]
            for col in range(8):
                # 4 Ci blocks × 2 Co cohorts; each core owns all nine taps
                # for its 8 input × 4 output coefficient submatrix.
                ci,co=col%4*CI,col//4*4*CO
                shim,mem=array.shims[col],array.memory[col]
                ml=mem.locks
                npu_write32(address=lock_value_address(col,1,10),value=INPUT_PARTS)
                source=cohort(x,xs,CI,ci)
                gradients=[]; destinations=[]; feed=[]; finish=[]
                feed.append(local(mem,md,'in',2*p*CI,DmaLocks(ml[1],ml[0],4,4),packet=(0,PACKET_BROADCAST)))
                for row,core in enumerate(array.cores[col]):
                    out=co+row*CO
                    lr=core.locks
                    r=[local(core,cd,'in',2*p*CI,DmaLocks(lr[0],lr[1])),
                       local(core,cd,'second',2*p*CO,DmaLocks(lr[2],lr[3]))]
                    t=[local(core,cd,'out',2*gn,DmaLocks(lr[5],lr[4]))]
                    out_at=2*row*gn
                    s=[local(mem,md,'out',2*gn,DmaLocks(ml[2+2*row],ml[3+2*row]),out_at)]
                    tasks.extend((dma.configure(core.tile,D.S2MM,0,r),dma.configure(core.tile,D.MM2S,0,t),
                                  dma.configure(mem.tile,D.S2MM,row,s)))
                    gradients.append(cohort(y,ds,CO,out))
                    feed.append(local(mem,md,'second',2*p*CO,DmaLocks(ml[11],ml[10]),2*row*p*CO,
                                      (0,PACKET_ROWS[row])))
                    finish.append(local(mem,md,'out',2*gn,DmaLocks(ml[3+2*row],ml[2+2*row]),out_at))
                    destinations.append(frame(g,gn,(out*CHANNELS+ci)*TAPS,
                                              dims=((CO,CHANNELS*TAPS),(CI*TAPS,1))))
                tasks.extend((dma.configure(mem.tile,D.S2MM,4,[local(mem,md,'in',2*p*CI,DmaLocks(ml[0],ml[1],4,4))]),
                              dma.configure(mem.tile,D.S2MM,5,[local(mem,md,'second',8*p*CO,DmaLocks(ml[10],ml[11],4,4))]),
                              dma.configure(mem.tile,D.MM2S,0,feed),dma.configure(mem.tile,D.MM2S,1,finish),
                              dma.configure(shim,D.MM2S,0,[source]),dma.configure(shim,D.MM2S,1,gradients)))
                drains.append(dma.configure(shim,D.S2MM,0,destinations,issue_token=True))
            dma.start(*tasks,*drains)
            dma.retire_drained([*tasks,*drains],drains)
            program.complete_stage(NAME,dma,mark,MARKER,element_bytes=2)

        return ProgramStream(f'{NAME}_{b}_{h}_{w}_{d}_{xs}_{ds}',shapes,emit)
