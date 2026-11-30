"""Resident word-aligned row transports for the halfword copy worker."""


def row_rings(program,dma,col,rows,inputs,output,*,stage='halfword_copy',core_slice=(0,None),separate_rhs=False):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from dma_program import DmaLocks
    from split_transfers import frame

    cs=program.placement.core.stage(stage)
    ms=program.placement.memory.stage(stage)
    m=program.array.memory[col]
    ml=m.locks
    available=ms.frame('out').offset+ms.frame('out').frame.frame_bytes
    # The halfword stage reserves sequential in/previous/out regions. Use
    # the whole drained arena for this phase, then restore the normal views.
    mi=ms.frame('in').offset+rows*output
    assert mi+rows*sum(inputs)<=available
    in_slots=[]
    in_rings=[]
    for ch,channel_inputs in enumerate((inputs[:1],inputs[1:])):
        if not channel_inputs:
            continue
        lid=0 if ch==0 else 10
        npu_write32(address=lock_value_address(col,1,lid),value=len(channel_inputs))
        free,ready=ml[lid:lid+2]
        bds=[]
        for length in channel_inputs:
            bds.append(frame(m.arena,rows*length,mi,DmaLocks(free,ready,1,rows)))
            in_slots.append((mi,free,ready,length))
            mi+=rows*length
        in_rings.append(dma.configure_ring(m.tile,D.S2MM,4+ch,bds))
    in_rings.append(dma.configure_ring(m.tile,D.MM2S,0,[frame(m.arena,n,at+r*n,
        DmaLocks(ready,free,1,int(r+1==rows)),packet=(0,PACKET_ROWS[r]))
        for r in range(rows) for at,free,ready,n in in_slots]))
    co,ci=(cs.frame(k).offset for k in ('out','in'))
    mo=ms.frame('in').offset
    out_rings=[]
    for r,c in enumerate(program.array.cores[col][:rows]):
        ie,iff,de,df,oe,of,_=c.locks
        free,ready=ml[2+2*r:4+2*r]
        if separate_rhs:
            lhs,rhs=inputs
            recvs=[frame(c.arena,lhs,ci,DmaLocks(ie,iff)),
                   frame(c.arena,rhs,cs.frame('second').offset,DmaLocks(de,df))]
        else:
            recvs=[frame(c.arena,n,ci,DmaLocks(ie,iff)) for n in inputs]
        in_rings.append(dma.configure_ring(c.tile,D.S2MM,0,recvs))
        offset,dims=core_slice
        out_rings.extend((dma.configure_ring(c.tile,D.MM2S,0,[frame(c.arena,output,co+offset,DmaLocks(of,oe),dims=dims)]),
                          dma.configure_ring(m.tile,D.S2MM,r,[frame(m.arena,output,mo+r*output,DmaLocks(free,ready))])))
    out_rings.append(dma.configure_ring(m.tile,D.MM2S,1,[frame(m.arena,output,mo+r*output,
                           DmaLocks(ml[3+2*r],ml[2+2*r])) for r in range(rows)]))
    return tuple(in_rings+out_rings)
