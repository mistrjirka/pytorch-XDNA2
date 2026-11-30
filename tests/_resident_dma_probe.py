"""Observe resident transactions without a measurement mode in ProgramDma."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def measure_resident():
    from aie.dialects import aiex
    from dma_program import ProgramDma, ResidentDmaWave

    queue,launch,fields,fence=(ProgramDma.queue_ring,ResidentDmaWave.launch,
                               ResidentDmaWave._update_fields,ResidentDmaWave.fence)
    captures=[]
    @contextmanager
    def record():
        ops=[]
        captures.append(ops)
        try:yield ops
        finally:captures.pop()
    def emitter(name):
        original=getattr(aiex,name)
        def wrapper(*args,**kwargs):
            result=original(*args,**kwargs)
            for ops in captures:
                ops.append((name,kwargs,result.operation))
            return result
        return wrapper
    def erase(ops):
        for _,_,op in reversed(ops):
            op.erase()

    def queue_probe(dma,ring,passes):
        if not getattr(dma,'model_resident_rings',False):
            return queue(dma,ring,passes)
        with record() as ops:
            queue(dma,ring,passes)
        cost=getattr(dma,'resident_cost',None)
        if cost is not None:cost['ring_pushes']+=len(ops)
        if getattr(dma,'probe_fixed',False):erase(ops)

    def fields_probe(wave,*args,**kwargs):
        cost=getattr(wave.dma,'resident_cost',None)
        if cost is None:return fields(wave,*args,**kwargs)
        with record() as ops:
            fields(wave,*args,**kwargs)
        for name,kwargs,_ in ops:
            link=name=='npu_maskwrite32' and kwargs['mask']==0x1f<<26
            cost['link_writes' if link else 'field_writes']+=1

    def launch_probe(wave,specs,terminal,*args,**kwargs):
        fixed=getattr(wave.dma,'probe_fixed',False)
        cost=getattr(wave.dma,'resident_cost',None)
        if not fixed and cost is None:return launch(wave,specs,terminal,*args,**kwargs)
        previous=wave.tasks
        with record() as ops:
            launch(wave,specs,terminal,*args,**kwargs)
        replay=bool(previous) and wave.tasks is previous
        patches=[op for op in ops if op[0]=='npu_address_patch']
        if cost is not None:
            cost['waves']+=1
            cost['refills' if replay else 'templates']+=1
            cost['patches']+=len(patches)
            if replay:
                cost['task_pushes']+=len(specs)
                cost['refill_syncs']+=len(terminal)
        if fixed and replay:
            erase(ops)
            wave._probe_refill_fence=bool(wave.pending)
        elif fixed and kwargs.get('remap_on_config'):
            erase(patches)

    def fence_probe(wave):
        if not getattr(wave,'_probe_refill_fence',False):return fence(wave)
        with record() as ops:
            fence(wave)
        erase(ops)
        wave._probe_refill_fence=False

    with ExitStack() as stack:
        for name in ('npu_write32','npu_maskwrite32','npu_address_patch','npu_sync'):
            stack.enter_context(patch.object(aiex,name,emitter(name)))
        for name,fn in (('launch',launch_probe),('_update_fields',fields_probe),('fence',fence_probe)):
            stack.enter_context(patch.object(ResidentDmaWave,name,fn))
        stack.enter_context(patch.object(ProgramDma,'queue_ring',queue_probe))
        yield
