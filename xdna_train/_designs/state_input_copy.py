"""Copy declared state inputs through the existing drained memory-tile route."""
from stage_storage import require_integer


def copy_state_inputs(program,dma,waves,*,stage='state'):
    """Each wave owns one staging frame until its shim sink retires."""
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from dma_program import DmaLocks
    from split_transfers import frame

    column=1
    memory=program.array.memory[column]
    shim=program.array.shims[column]
    temporary=program.placement.memory.stage(stage).frame('in')
    free=lock_value_address(column,1,10)
    npu_write32(address=free,value=1)
    for source_frame,sink_frame,byte_count in waves:
        require_integer(byte_count,'state input byte count')
        if byte_count%4 or byte_count>temporary.frame.frame_bytes:
            raise ValueError('state input exceeds the existing copy frame')
        source=dma.configure(shim,D.MM2S,1,[source_frame])
        fill=dma.configure(memory.tile,D.S2MM,5,[frame(memory.arena,byte_count,temporary.offset,
            locks=DmaLocks(memory.locks[10],memory.locks[11]))])
        read=dma.configure(memory.tile,D.MM2S,3,[frame(memory.arena,byte_count,temporary.offset,
            locks=DmaLocks(memory.locks[11],memory.locks[10]))])
        sink=dma.configure(shim,D.S2MM,1,[sink_frame],issue_token=True)
        dma.start(fill,read,sink,source)
        dma.retire_drained([source,fill,read,sink],[sink])
    npu_write32(address=free,value=2*INPUT_PARTS)
