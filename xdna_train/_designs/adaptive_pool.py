"""Independent bit-exact BF16 adaptive average frame engine and controller."""
from dataclasses import dataclass
from stage_storage import FrameStorage,StageStorage,StorageType,require_integer

INPUT_BYTES=9216
CORE_OUTPUT_BYTES=512
OUTPUT_BYTES=4*CORE_OUTPUT_BYTES
CORE=StageStorage('adaptive_pool',(FrameStorage('in',(INPUT_BYTES,),StorageType.BYTE,2),
                                  FrameStorage('out',(CORE_OUTPUT_BYTES,),StorageType.BYTE,2),
                                  FrameStorage('carry',(25600,),StorageType.BYTE)),2048)
MEMORY=StageStorage('adaptive_pool',(FrameStorage('in',(INPUT_BYTES,),StorageType.BYTE,2),
                                    FrameStorage('out',(OUTPUT_BYTES,),StorageType.BYTE,2)),0)

@dataclass(frozen=True)
class AdaptivePool:
    tasks:int
    def __post_init__(self):
        require_integer(self.tasks,'adaptive task count')
        if self.tasks>16:raise ValueError('adaptive stream exceeds sixteen finite frames')
    @property
    def key(self):return f'adaptive_pool_n{self.tasks}'


def adaptive_pool_engine():
    return _engine('adaptive_pool', False)


def adaptive_sweep_engine():
    return _engine('adaptive_sweep', True)


def _engine(name, sweep):
    from pathlib import Path
    import numpy as np
    from aie.iron.controlflow import range_
    from shared_program import ImageEngine,PreparedEngine
    from arena_port import ArenaPort, frame_view
    from dataclasses import replace
    from adaptive_pool_sweep import declare_sweep, emit_sweep_worker
    from kernel_declarations import KernelSpec,declare_kernels
    def prepare():
        path = Path(__file__).with_name('adaptive_pool_kernel.cc')
        kernels = declare_sweep(path) if sweep else declare_kernels(path,
            {'input':np.ndarray[(INPUT_BYTES,),np.dtype[np.int8]],
             'output':np.ndarray[(CORE_OUTPUT_BYTES,),np.dtype[np.int8]]},{},
            (KernelSpec('adaptive_pool_frame',('input','output'),('-Oz','-DPOOL_FRAME_ONLY')),))
        for kernel in kernels.values():
            kernel.resolve()
        def bind(binding,placement,column,row,done):
            layout=placement.core.stage(name)
            ie,iff,de,df,oe,of,ready=binding.locks
            source=ArenaPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
            target=ArenaPort(binding.arena,layout.frame('out'),oe,of,binding.cursors,2)
            def single(name):
                slot = layout.frame(name)
                return replace(slot, frame=replace(slot.frame, depth=1))
            sweep_source=ArenaPort(binding.arena,single('in'),iff,ie,binding.cursors,0)
            sweep_target=ArenaPort(binding.arena,single('out'),oe,of,binding.cursors,2)
            def emit():
                source.reset();target.reset()
                if not sweep:
                    for _ in range_(binding.parameters[0]):
                        inp=source.acquire(1);out=target.acquire(1)
                        kernels['adaptive_pool_frame'](inp,out)
                        source.release(1);target.release(1)
                else:
                    # The stream assigns zero ordinals to unused row workers.
                    emit_sweep_worker(binding, sweep_source, sweep_target,
                                      frame_view(binding.arena, layout.frame('carry')), kernels)
            return emit
        return PreparedEngine(tuple(kernels.values()),bind)
    return ImageEngine(name,'integer-ieee-split-v1',replace(CORE,name=name),replace(MEMORY,name=name),96,14,2,prepare)


def emit_adaptive_pool(program,dma,source,target,spec):
    from aie.dialects.aie import DMAChannelDir as D
    from split_transfers import core_transfers,memory_transfers,output_depth,start_dispatch,frame
    program.select_engine('adaptive_pool')
    output_depth(program.array,2)
    # Broadcast one geometry/value frame to the four rows of column zero.
    # All other cores enter/leave the ordinary dispatch with zero iterations.
    start_dispatch(program.array,lambda column,row:(spec.tasks if column==0 else 0,)+(0,)*13)
    core=program.placement.core.stage('adaptive_pool');memory=program.placement.memory.stage('adaptive_pool')
    upstream=core_transfers(dma,program.array.cores[0],core,spec.tasks,spec.tasks)
    upstream+=memory_transfers(dma,program.array.memory[0],memory,spec.tasks,spec.tasks,split=False)
    src=dma.configure(program.array.shims[0],D.MM2S,0,[frame(source,spec.tasks*INPUT_BYTES)])
    dst=dma.configure(program.array.shims[0],D.S2MM,0,[frame(target,spec.tasks*OUTPUT_BYTES)],issue_token=True)
    dma.start(*upstream,dst,src)
    dma.retire_drained(upstream+[src,dst],[dst])
