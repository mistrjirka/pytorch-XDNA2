"""Drain immutable memtile zero data directly into checked destination BDs."""
from broadcast_split_dataflow import DMA_ZERO_BYTES


def emit_zero_waves(program,dma,waves):
    from aie.dialects.aie import DMAChannelDir as D
    from dma_program import DmaFrame, ResidentDmaWave

    resident=ResidentDmaWave(dma)
    for wave in waves:  # callers split at the destination BD and zero-source queue bounds
        specs,sinks=[],[]
        for col,target,repeat,total in wave:
            mt=program.array.memory[col]
            if mt.zero is None or total<=0 or total%4:
                raise ValueError('DMA zero fill requires a word-aligned extent and its immutable source')
            full,tail=divmod(total,DMA_ZERO_BYTES)
            passes=[(DMA_ZERO_BYTES,min(256,full-first)) for first in range(0,full,256)]
            if tail:
                passes.append((tail,1))
            if len(passes)>4:
                raise ValueError('DMA zero fill exceeds four memory queue starts')
            for length,count in passes:
                specs.append((mt.tile,D.MM2S,1,(DmaFrame(mt.zero,length),),count-1,False))
            sinks.append(len(specs))
            specs.append((program.array.shims[col],D.S2MM,0,(target,),repeat,True))
        resident.launch(tuple(specs),tuple(sinks))
    resident.finish()


def emit_linear_zeros(program,dma,target,offset,length,*,element_bytes=1):
    from column_workers import split_range
    from dma_program import DmaFrame

    if (offset|length)%4:
        raise ValueError('DMA zero fill must be word-aligned')
    if length==0:
        return
    extents=split_range(length//4,min(8,length//4))
    # A memory queue admits 4 starts × 256 repeats × 4 KiB.
    bound=4*256*DMA_ZERO_BYTES//4
    waves=(tuple((col,DmaFrame(target,4*min(bound,len(span)-first)//element_bytes,
                                (offset+4*(span.start+first))//element_bytes),
                        0,4*min(bound,len(span)-first))
                 for col,span in enumerate(extents) if first<len(span))
           for first in range(0,max(map(len,extents)),bound))
    emit_zero_waves(program,dma,waves)
