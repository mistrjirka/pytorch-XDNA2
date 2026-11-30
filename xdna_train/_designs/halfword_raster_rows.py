"""Replay one grouped raster bank across same-geometry members."""


def emit_replay_rows(program,dma,source,predecessor,target,other,spec,offsets,bands,marker,marker_offset):
    from itertools import groupby
    from aie.dialects.aie import DMAChannelDir as D
    from dma_program import ResidentDmaWave
    from dma_zero import emit_linear_zeros
    from halfword_copy import IDLE, worker_bands
    from halfword_copy_rows import row_rings
    from split_transfers import frame, output_depth, start_dispatch
    from stage_barriers import worker_completion_specs

    total,logical,pitch,sample,old,*_=spec.fields
    origin=spec.fields[15] if len(spec.fields)==16 else 0
    classes={}
    for i,band in enumerate(bands):
        classes.setdefault((band[1],band[5]),[]).append(i)
    array=program.array
    program.select_engine('halfword_copy')
    output_depth(array,1)
    core=program.placement.core.stage('halfword_copy')
    memory=program.placement.memory.stage('halfword_copy')
    receipt=worker_completion_specs(array,core,memory,program.completed,marker,marker_offset,element_bytes=1)
    for strides,members in classes.items():
        a,b=strides
        roles=tuple((arg,stride,slot) for arg,stride,slot in ((predecessor,old,3),(source,a,1),(other,b,2)) if stride)
        if not roles:
            for i in members:
                emit_linear_zeros(program,dma,target,offsets[i][0],total*256)
            continue
        for (rows,count),batch in groupby((w for w in spec.waves(limit=256) if w[0]<logical),key=lambda w:w[1:]):
            waves=tuple(batch)
            output=rows*256
            lengths=tuple(rows*stride*2 for _,stride,_ in roles)
            for part,workers,cols,visits in worker_bands(count*len(waves)):
                # Split at 256 ring visits and set the row factor once per
                # worker dispatch; each member can carry distinct RTP bands.
                rings=tuple(row_rings(program,dma,col,workers,lengths,output) for col in range(cols))
                resident=ResidentDmaWave(dma)
                completion=ResidentDmaWave(dma)
                progress=0
                # Two packed inputs share shim channel 1 (2 BDs/visit),
                # leaving BDs for ingress 0, destination, and the receipt.
                quota=(16-3)//2 if len(roles)==3 else 256
                for i in members:
                    dest,*_=offsets[i]
                    band=bands[i]
                    def params(col,row):
                        if col>=cols or row>=workers:
                            return IDLE
                        first=origin+waves[0][0]+rows*(part+col*workers*visits+row)
                        return visits,rows,first,origin+logical,pitch,sample,old,*band,workers
                    start_dispatch(array,params)
                    for first in range(0,visits,quota):
                        n=min(quota,visits-first)
                        specs,sinks=[],[]
                        for col,legs in enumerate(rings):
                            for ring in legs:
                                dma.queue_ring(ring,n)
                            pixel=waves[0][0]+rows*(part+workers*(col*visits+first))
                            shim=array.shims[col]
                            inputs=[]
                            for (arg,stride,slot),length in zip(roles,lengths,strict=True):
                                base=offsets[i][slot]
                                if base<0:
                                    raise ValueError('raster replay misses a bound input port')
                                inputs.append((arg,base+pixel*stride*2,workers*length,workers*rows*stride*2))
                            specs.append((shim,D.MM2S,0,(frame(inputs[0][0],n*inputs[0][2],inputs[0][1]),),0,False))
                            if len(inputs)==2:
                                arg,base,size,_=inputs[1]
                                specs.append((shim,D.MM2S,1,(frame(arg,n*size,base),),0,False))
                            elif len(inputs)==3:
                                reads=tuple(frame(arg,size,base+j*step) for j in range(n)
                                            for arg,base,size,step in inputs[1:])
                                specs.append((shim,D.MM2S,1,reads,0,False))
                            sinks.append(len(specs))
                            specs.append((shim,D.S2MM,0,(frame(target,workers*n*output,dest+pixel*256),),0,True))
                        resident.launch(tuple(specs),tuple(sinks))
                        progress+=n
                        for legs in rings:
                            for ring in legs:
                                dma.ring_progress(ring,progress)
                    completion.launch(*receipt)
                completion.finish()
                resident.finish()
                dma.free_synced(tuple(r for legs in rings for r in legs))
        for i in members:
            emit_linear_zeros(program,dma,target,offsets[i][0]+logical*256,(total-logical)*256)
