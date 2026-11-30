"""Verify that composite host IR reuses the object route after a stage fence."""
from collections import Counter
from pathlib import Path
import sys

from importlib.util import find_spec
from unittest import skipUnless

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))


@skipUnless(find_spec('aie'), 'requires the pinned IR bindings')
def test_composite_ce_and_dense_share_fenced_object_route():
    from aie.dialects.aie import AIEDevice,device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from dma_program import ProgramDma
    from engine_catalogue import ProgramSelection
    from float_ce_nll import NllIndexWeights,emit_index_weights,emit_index_merge,emit_index_capture
    import numpy as np
    from program_catalogue import ProgramRequest,WindowRequest,FloatCELogRequest,FloatCENllRequest
    from program_streams import create_program_stream
    from shared_engines import window_engine,float_ce_log_engine,float_ce_nll_engine
    from shared_program import ProgramStream,place_program,emit_program

    selection=ProgramSelection(('dense',),())
    request=ProgramRequest((WindowRequest(selection),FloatCELogRequest(),FloatCENllRequest()))
    streams=[create_program_stream(request,family,options) for family,options in (
        ('float_ce_log',{'log_softmax_sweeps':'3x1025x0'}),
        ('conv3x3w',dict(dense_batch=3,dense_chunks=1,dense_blocks=1,dense_bias=0)),
        ('float_ce_nll',{'nll_rows':'3x11x5x-100'}),
    )]
    # Exercise the real indexed join with its required sorted sideband.
    for descriptor in ('2500x12289','2500x16385','2500x24577'):
        spec=NllIndexWeights(descriptor)
        def index(program,dma,records,weights,target,marker,spec=spec):
            emit_index_weights(program,dma,records,weights,target,spec,
                lambda upstream:program.complete_stage('float_ce_nll',dma,marker,0,element_bytes=1,upstream=upstream))
        streams.append(ProgramStream(spec.key,tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in (*spec.args,4096)),index))
    def merge(program,dma,left,right,target,marker):
        emit_index_merge(program,dma,left,right,target,336,101,
            lambda upstream:program.complete_stage('float_ce_nll',dma,marker,0,element_bytes=1,upstream=upstream))
    streams.append(ProgramStream('merge',tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in (336*24,101*24,437*24,4096)),merge))
    def capture(program,dma,logits,labels,target,marker):
        emit_index_capture(program,dma,logits,labels,target,10,16385,0,-(1<<63),
            lambda upstream:program.complete_stage('float_ce_nll',dma,marker,0,element_bytes=1,upstream=upstream))
    streams.append(ProgramStream('capture',tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in (10*16385*4,80,240,4096)),capture))
    claims=[]
    costs=[]

    class ObservedDma(ProgramDma):
        def begin_object_route(self,owner):
            super().begin_object_route(owner)
            claims.append(('begin',owner))
            if owner=='float_ce_nll':costs.append(Counter())

        def end_object_route(self,owner):
            super().end_object_route(owner)
            claims.append(('end',owner))

        def configure(self,tile,direction,channel,frames,**kwargs):
            frames=tuple(frames)
            if self._object_route_owner=='float_ce_nll':
                tag=(tile.row.value,direction.name,channel)
                costs[-1][(*tag,'tasks')]+=1
                costs[-1][(*tag,'bds')]+=len(frames)
            return super().configure(tile,direction,channel,frames,**kwargs)

    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def dev():
            engines=(window_engine(selection),float_ce_log_engine(),float_ce_nll_engine())
            program=emit_program(place_program(engines,stack_bytes=64))

            @runtime_sequence(*(ty for stream in streams for ty in stream.argument_types))
            def seq(*args):
                dma=ObservedDma()
                offset=0
                for stream in streams:
                    end=offset+len(stream.argument_types)
                    stream.emit(program,dma,*args[offset:end])
                    offset=end
                assert not list(dma.resources.reserved_channels())
        assert ctx.module.operation.verify()
    # Oversized CE sweeps exchange stats through each column's local
    # row packets; fitted NLL also does not claim the object route.
    assert claims==[(event,owner) for owner in ('dense_window',*('float_ce_nll',)*5)
                    for event in ('begin','end')]
    # All 64 equal weight slabs use a two-slot chain repeated 32 times.
    # One nonempty remainder uses one extra descriptor. Exactly the same
    # template is emitted at the sender and at every one of the 32 peers.
    assert costs[0]==costs[1]==costs[2]
    for cost in costs[:3]:
        assert cost[(1,'MM2S',2,'tasks')]==2
        assert cost[(1,'MM2S',2,'bds')]==3
        assert sum(cost[(row,'S2MM',1,'bds')] for row in range(2,6))==32*3
        assert cost[(0,'MM2S',1,'bds')]==1


if __name__=='__main__':
    test_composite_ce_and_dense_share_fenced_object_route()
