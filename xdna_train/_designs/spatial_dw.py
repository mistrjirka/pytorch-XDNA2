"""Direct dW tap pairs; the only stored result is the logical BF16 gradient."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

NAME='dw_spatial'
M=16
COLS,ROWS=8,4
CI,CO,LANES=32,32,8
GOUT=CI*LANES*2
MARKER=1<<27


def spatial_dw_engine():
    from ml_dtypes import bfloat16
    from arena_port import ArenaPort
    from kernel_declarations import KernelSpec, declare_kernels
    from stage_storage import FrameStorage, StageStorage, StorageType as T
    from shared_program import ImageEngine, PreparedEngine
    from aie.dialects.arith import CmpIPredicate, cmpi, index_cast, select
    from aie.extras.dialects.arith import constant
    from aie.iron.controlflow import range_
    from aie.ir import IntegerType
    from conv3x3w import default_aie_kernels
    core=StageStorage(NAME,(FrameStorage('in',(M,CI),T.BF16,2),FrameStorage('second',(M,LANES),T.BF16,2),
                            FrameStorage('out',(GOUT,),T.F32,1)),0xa00)
    memory=StageStorage(NAME,(FrameStorage('in',(M,CI),T.BF16,2),FrameStorage('second',(M,CO),T.BF16,2),
                              FrameStorage('out',(GOUT*ROWS,),T.F32,1)),0)
    def prepare():
        flags=('-O2','-I{include}')
        kernels=declare_kernels(Path(__file__).with_name('dw_spatial_kernel.cc'),{
            'x':np.ndarray[(M,CI),np.dtype[bfloat16]], 'dy':np.ndarray[(M,LANES),np.dtype[bfloat16]],
            'out':np.ndarray[(GOUT,),np.dtype[np.float32]],'i32':np.int32,
        },{'include':default_aie_kernels()},(
            KernelSpec('reset_spatial_dw',('out',),flags),KernelSpec('spatial_dw_step',('x','dy','out','i32','i32'),flags),
            KernelSpec('publish_spatial_dw',('out',),flags)))
        for f in kernels.values(): f.resolve()
        i32=IntegerType.get_signless(32)
        def bind(binding,placement,col,row,done):
            layout=placement.core.stage(NAME)
            ie,iff,de,df,oe,of,_=binding.locks
            x=ArenaPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
            d=ArenaPort(binding.arena,layout.frame('second'),df,de,binding.cursors,1)
            c=ArenaPort(binding.arena,layout.frame('out'),oe,of,binding.cursors,2)
            def apply():
                x.reset(); d.reset(); c.reset()
                acc=c.acquire(1)
                kernels['reset_spatial_dw'](acc)
                for phase in range_(2):
                    for step in range_(binding.parameters[0]):
                        xs,ys=x.acquire(1),d.acquire(1)
                        last=cmpi(CmpIPredicate.eq,index_cast(i32,step),binding.parameters[0]-constant(1,i32))
                        live=select(last,binding.parameters[1],constant(M,i32))
                        kernels['spatial_dw_step'](xs,ys,acc,index_cast(i32,phase),live)
                        x.release(1); d.release(1)
                kernels['publish_spatial_dw'](acc)
                c.release(1)
            return apply
        return PreparedEngine(tuple(kernels.values()),bind)
    return ImageEngine(NAME,'pair8',core,memory,48,2,2,prepare)


@dataclass(frozen=True)
class SpatialDwStream:
    batch: int
    height: int
    width: int
    kernel: int
    x_stride: int
    dy_stride: int

    def __post_init__(self):
        if (not 1 <= self.batch <= 64 or self.kernel not in (2,4) or
                min(self.height,self.width)<self.kernel or self.steps>256 or
                self.x_stride not in (64,128) or self.dy_stride not in (64,128)):
            raise ValueError('spatial dW exceeds the direct two-slot tap-pair profile')

    @property
    def output(self):
        return self.height-self.kernel+1,self.width-self.kernel+1

    @property
    def steps(self):
        h,w=self.output
        return (self.batch*h*w+M-1)//M

    @property
    def key(self):
        return f'dw_spatial_b{self.batch}_h{self.height}_w{self.width}_k{self.kernel}_x{self.x_stride}_d{self.dy_stride}'

    def stream(self):
        from aie.dialects.aie import DMAChannelDir as D
        from ml_dtypes import bfloat16
        from shared_program import ProgramStream
        from split_transfers import core_transfers, memory_transfers, frame, output_depth, start_dispatch

        b,k=self.batch,self.kernel
        ih,iw=self.height+2,self.width+2
        dh,dw=self.output
        xs,ds=self.x_stride,self.dy_stride
        count=b*dh*dw
        tail=self.steps*M-count
        pairs=k*k//2
        bf=lambda n:np.ndarray[(n,),np.dtype[bfloat16]]
        dypitch=dw+2
        dyarea=(dh+2)*dypitch
        shapes=(bf(b*ih*iw*xs),bf(b*dyarea*ds),bf(CO*CI*k*k),bf(1),bf(MARKER+64))
        def emit(program,dma,x,y,g,aux,mark):
            p,a=program.placement,program.array
            cd,md=p.core.stage(NAME),p.memory.stage(NAME)
            output_depth(a,1)
            program.select_engine(NAME,active=lambda col,row:col<pairs)
            start_dispatch(a,lambda col,row:(self.steps,M-tail))
            xdims=((M,16),(CI//8,M*16),(16,1))
            d_slice=((M,CO*2),(LANES*2,1))
            def slice_d(row): return row*LANES*2,d_slice,M*LANES*2
            tasks=[]; drains=[]
            for col in range(pairs):
                shim=a.shims[col]
                tasks.extend(core_transfers(dma,a.cores[col],cd,2*self.steps,1,input_dims=xdims,
                                            second_dims=((M,LANES*2),(LANES*2,1)),output_bytes=GOUT*2))
                tasks.extend(memory_transfers(dma,a.memory[col],md,2*self.steps,1,split=False,
                                               second_slices=slice_d,output_bytes=GOUT*2))
                for phase in (0,1):
                    ty,tx=divmod(2*col+phase,k)
                    xt=frame(x,dh*dw*CI,((ty+1)*iw+tx+1)*xs,dims=((b,ih*iw*xs),(dh,iw*xs),(dw,xs),(CI,1)))
                    yt=frame(y,dh*dw*CO,(dypitch+1)*ds,dims=((b,dyarea*ds),(dh,dypitch*ds),(dw,ds),(CO,1)))
                    for channel,source,rectangle,lanes in ((0,x,xt,CI),(1,y,yt,CO)):
                        tasks.append(dma.configure(shim,D.MM2S,channel,[rectangle],repeat_count=b-1))
                        if tail:
                            # The last core panel masks these filler lanes;
                            # neither producer needs to initialize its gutter.
                            # Two rectangles plus two tails fit the shim queue.
                            pad=frame(source,lanes,0,dims=((tail,0),(1,0),(1,0),(lanes,1)))
                            tasks.append(dma.configure(shim,D.MM2S,channel,[pad],repeat_count=tail-1))
                target=frame(g,CO*CI*2,2*col,dims=((CO,CI*k*k),(CI,k*k),(2,1)))
                drains.append(dma.configure(shim,D.S2MM,0,[target],issue_token=True))
            dma.start(*tasks,*drains)
            dma.retire_drained([*tasks,*drains],drains)
            program.complete_stage(NAME,dma,mark,MARKER,element_bytes=2)
        return ProgramStream(self.key,shapes,emit)
