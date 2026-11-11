"""Full-array fixture binding of real window producers and shared exports."""
from pathlib import Path
from dataclasses import replace
import hashlib
import numpy as np
from ml_dtypes import bfloat16
import conv3x3w as cw
from aie.dialects.aie import buffer,lock
from aie.dialects.aiex import v8bfp16ebs8
from aie.dialects.arith import index_cast
from aie.ir import IntegerType
from aie.iron.controlflow import range_
from arena_port import ArenaPort,frame_view
from window_stage import WindowPort,window_storage,STATE_AT
from window_fragments import WindowPorts
from window_worker import emit_tap_walk,emit_window_transform
from window_kernels import window_kernel_specs
from unary_fragments import KERNEL_SOURCE,export_kernel_specs
from kernel_declarations import KernelSpec,declare_kernels
from shared_program import ImageEngine,PreparedEngine
from stage_storage import FrameStorage,StorageType

REPO=Path(__file__).resolve().parents[1]

def engine(second_depth,mask,producers):
    assert second_depth in (1,2) and mask in (3,7,1024)
    assert producers and producers<=frozenset(('conv','materialize'))
    core,memory,persistent=window_storage(sum_elements=4)
    def depths(stage):
        return replace(stage,frames=tuple(replace(f,depth=second_depth) if f.name=='second' else f for f in stage.frames))
    core=replace(depths(core),frames=(*depths(core).frames,FrameStorage('export_part',(512,),StorageType.BF16)),stack_bytes=64)
    memory=depths(memory)
    files=[Path(__file__),KERNEL_SOURCE,REPO/'xdna_train/_designs/unary_fragments.py',
        *[REPO/'xdna_train/_designs'/n for n in ('unary_math.h','unary_bits.h','unary_tile_geometry.h')],
        REPO/'xdna_train/_native/unary_export_packet.h',REPO/'tests/unary_exports_hw.cc']
    if mask & 1024:files.append(REPO/'xdna_train/_designs/channel_placement.h')
    digest=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()[:16]
    variant=f'exports-m{mask}-b{second_depth}-'+('-'.join(sorted(producers)))+'-'+digest
    part_locks={}
    def prepare():
        part_locks.clear()
        types={'a':np.ndarray[(cw.WIN_ROWS,64),np.dtype[bfloat16]],
            'b':np.ndarray[(64,16),np.dtype[v8bfp16ebs8]],'c':np.ndarray[(64,128),np.dtype[bfloat16]],
            'rtp':np.ndarray[(64,),np.dtype[np.int32]],'part':np.ndarray[(512,),np.dtype[bfloat16]],
            'state':np.ndarray[(4,),np.dtype[np.int32]],'i32':np.int32}
        symbols=set()
        if 'conv' in producers:symbols.update(('zero_kernel_bf16','matmul_window'))
        if 'materialize' in producers:symbols.add('materialize_half')
        specs=[s for s in window_kernel_specs() if s.symbol in symbols]
        kernels=declare_kernels(cw.KERNEL_SRC,types,
            {'DIM_M':64,'DIM_K':64,'DIM_N':64,'WIN_R':cw.WIN_ROWS,'include':cw.default_aie_kernels()},specs)
        kernels.update(declare_kernels(KERNEL_SOURCE,types,{},export_kernel_specs(mask,core_word=cw.RTP_CORE,window_rows=cw.WIN_ROWS)))
        kernels.update(declare_kernels(REPO/'tests/unary_exports_hw.cc',types,{},
            [KernelSpec('unary_export_controls',('b','state'),('-I'+str(REPO/'xdna_train/_native'),))]))
        for value in kernels.values():value.resolve()
        def bind(binding,placement,column,row,done):
            layout=placement.core.stage('window')
            # Keep all state scalar. No Tensor/BO ownership enters an engine descriptor.
            control=buffer(binding.tile,types['state'],name=f'export_state_{column}_{row}',
                initial_value=np.zeros(4,np.int32),address=placement.core.stack_bytes+STATE_AT)
            part_free=lock(binding.tile,lock_id=8,init=1)
            part_full=lock(binding.tile,lock_id=9,init=0)
            part_locks[column,row]=(part_free,part_full)
            ie,iff,de,df,*_=binding.locks
            xp=WindowPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
            bp=(WindowPort if second_depth==1 else ArenaPort)(binding.arena,layout.frame('second'),df,de,binding.cursors,1)
            pp=WindowPort(binding.arena,layout.frame('export_part'),part_free,part_full,binding.cursors,0)
            class ExportPort:
                # The raw tile is private producer memory, never a DMA source.
                # Only the independently locked part slot can leave the core.
                def acquire(self,count):
                    assert count==1
                    self.tile=frame_view(binding.arena,layout.frame('out'),0)
                    return self.tile
                def release(self,count):
                    assert count==1
                    parameters=bp.acquire(1)
                    kernels['unary_export_controls'](parameters,control)
                    for output in range_(control[3]):
                        for ordinal in range_(16):
                            part=pp.acquire(1)
                            # Forward masks never read the saved window: an unlocked view fills it.
                            kernels['unary_export_part'](self.tile,frame_view(binding.arena,layout.frame('in'),0),
                                parameters,part,binding.parameters,binding.cursors[2],
                                index_cast(IntegerType.get_signless(32),output),index_cast(IntegerType.get_signless(32),ordinal))
                            pp.release(1)
                    bp.release(1)
                    binding.cursors[2]=binding.cursors[2]+1
            ports=WindowPorts(xp,bp,ExportPort(),binding.parameters,
                {'NPASS':cw.RTP_NPASS,'MODE':cw.RTP_MODE,'COUNTS':cw.RTP_COUNTS,'NTAPS':cw.RTP_NTAPS,
                 'TBASE':cw.RTP_TBASE,'MSRC':cw.RTP_MSRC,'PRO':cw.RTP_PRO,'MINNER':cw.RTP_MINNER})
            def emit():
                bp.reset();binding.cursors[2]=0
                if 'conv' in producers:
                    emit_tap_walk(ports,kernels['zero_kernel_bf16'],kernels['matmul_window'],binding.parameters[0],len(cw.TAPS))
                if 'materialize' in producers:
                    emit_window_transform(ports,kernels['materialize_half'],binding.parameters[cw.RTP_MAT],
                        binding.parameters[cw.RTP_MAT2],binding.parameters[cw.RTP_MATR])
            return emit
        return PreparedEngine(tuple(kernels.values()),bind)
    return ImageEngine('window',variant,core,memory,persistent,63,1,prepare),part_locks
