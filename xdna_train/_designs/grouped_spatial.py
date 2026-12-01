"""Bounded K3 group cohorts over the ordinary guarded BF16 raster."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COLS, SHARDS, AXIS = 8, 4, 32
PART = 9 * 16
MARKER = 1 << 27
FAMILIES = ('depthwise_window', 'depthwise_dw', 'grouped_window', 'grouped_dw')


def traits(name):
    if name not in FAMILIES:
        raise ValueError(f'not a grouped spatial family: {name}')
    depthwise, dw = name.startswith('depthwise'), name.endswith('_dw')
    return depthwise, dw, 16 if depthwise else 8


def grouped_spatial_engine(name):
    from ml_dtypes import bfloat16
    from arena_port import ArenaPort
    from kernel_declarations import KernelSpec, declare_kernels
    from shared_program import ImageEngine, PreparedEngine
    from stage_storage import FrameStorage, StageStorage, StorageType as T
    from conv3x3w import default_aie_kernels
    depthwise,dw,lanes=traits(name)
    combine=depthwise and dw
    square=(AXIS+2)**2
    a=(AXIS//4+2)*(AXIS+2)*lanes if combine else square*lanes
    b=(AXIS//4*AXIS*lanes if combine else square*2) if dw else 9*lanes*(1 if depthwise else lanes)
    stripe=(AXIS+2+3)//4*(AXIS+2)
    c=(PART if combine else 2*8*9) if dw else ((stripe+7)//8)*8*lanes
    out_type=T.F32 if combine else T.BF16
    f=lambda label,n,t=T.BF16:FrameStorage(label,(n,),t,1)
    cf=[f('in',a),f('second',b),f('out',c,out_type)]
    mf=[f('in',a*(4 if combine else 1)),f('second',b*(4 if dw else 1)),f('out',c*4,out_type)]
    if combine:
        cf += [f('partials',PART*4,T.F32),f('result',PART)]
        mf += [f('result',PART)]
    core=StageStorage(name,tuple(cf),0xa00)
    mem=StageStorage(name,tuple(mf),0)
    symbol = ('depthwise_partial_bf16' if combine else 'depthwise_window_bf16' if depthwise else
              'grouped_dw_bfp' if dw else 'grouped_window_bfp')
    ty=lambda n,dt:np.ndarray[(n,),np.dtype[dt]]
    include={'include':default_aie_kernels()}

    def prepare():
        source=Path(__file__).with_name('grouped_spatial_kernel.cc')
        flags=('-O2','-I{include}','-D'+name.upper())
        kernels=declare_kernels(source,dict(a=ty(a,bfloat16),b=ty(b,bfloat16),
              c=ty(c,np.float32 if combine else bfloat16),i32=np.int32),include,
              (KernelSpec(symbol,('a','b','c')+('i32',)*8,flags),))
        if combine:
            kernels.update(declare_kernels(Path(__file__).with_name('depthwise_partial_combine.cc'),
                dict(p=ty(PART*4,np.float32),g=ty(PART,bfloat16)),include,
                (KernelSpec('depthwise_partial_combine',('p','g'),('-O2','-I{include}')),)))
        for k in kernels.values():k.resolve()
        def bind(core,placement,col,row,done):
            plan=placement.core.stage(name)
            ie,iff,de,df,oe,of,_=core.locks
            def port(frame,first,second,c):
                return ArenaPort(core.arena,plan.frame(frame),first,second,core.cursors,c)
            x,y,z=port('in',iff,ie,0),port('second',df,de,1),port('out',oe,of,2)
            if combine:
                u,v=port('partials',iff,ie,0),port('result',oe,of,2)
            def apply():
                x.reset();y.reset();z.reset()
                r=core.parameters
                a,b,c=x.acquire(1),y.acquire(1),z.acquire(1)
                kernels[symbol](a,b,c,*(r[i] for i in range(8)))
                x.release(1);y.release(1);z.release(1)
                if combine and row==0:
                    p,g=u.acquire(1),v.acquire(1)
                    kernels['depthwise_partial_combine'](p,g)
                    u.release(1);v.release(1)
            return apply
        return PreparedEngine(tuple(kernels.values()),bind)
    return ImageEngine(name,'k3-cohort',core,mem,72,8,1,prepare)


def depthwise_window_engine():return grouped_spatial_engine('depthwise_window')
def depthwise_dw_engine():return grouped_spatial_engine('depthwise_dw')
def grouped_window_engine():return grouped_spatial_engine('grouped_window')
def grouped_dw_engine():return grouped_spatial_engine('grouped_dw')


@dataclass(frozen=True)
class GroupedSpatialStream:
    name: str
    height: int
    width: int
    channels: int
    stride: int
    reverse: int
    x_stride: int
    y_stride: int
    flat: int

    @property
    def key(self):
        return self.name+'_'+ '_'.join(str(v) for k,v in vars(self).items() if k!='name')

    def stream(self):
        from aie.dialects.aie import DMAChannelDir as D
        from aie.dialects.aiex import npu_write32
        from broadcast_split_dataflow import INPUT_PARTS, PACKET_BROADCAST, PACKET_ROWS, lock_value_address
        from dma_program import DmaLocks
        from ml_dtypes import bfloat16
        from shared_program import ProgramStream
        from split_transfers import frame, output_depth, start_dispatch
        from flat_weight_pack import CHUNK, STATE_WORDS

        depthwise,dw,L=traits(self.name)
        partial=depthwise and dw
        ih,iw,C,s,reverse,xs,ys,flat=(self.height,self.width,self.channels,self.stride,self.reverse,
                                         self.x_stride,self.y_stride,self.flat)
        if not (1<=ih<=AXIS and 1<=iw<=AXIS and 0<C<=128 and C%L==0 and s in (1,2)
                and reverse in (0,1) and not (reverse and dw) and flat in (0,1) and not (flat and dw)
                and xs in (64,128) and ys in (64,128) and C<=min(xs,ys)):
            raise ValueError('grouped spatial arguments exceed their guarded profile')
        oh,ow=(ih-1)//s+1,(iw-1)//s+1
        if oh<4: raise ValueError('grouped spatial profile has four nonempty logical shards')
        sh,sw,dh,dw_= (oh,ow,ih,iw) if reverse else (ih,iw,oh,ow)
        spans=lambda total: [(total*r//4,total*(r+1)//4-total*r//4) for r in range(4)]
        perw=L*(1 if depthwise else L)*9
        count=C//L
        bf=lambda n:np.ndarray[(n,),np.dtype[bfloat16]]
        xsize=(sh+2)*(sw+2)*xs
        ysize=(oh+2)*(ow+2)*ys if dw else ((C*(1 if depthwise else L)*9+CHUNK-1)//CHUNK*STATE_WORDS if flat else C*(1 if depthwise else L)*9)
        outsize=C*(1 if depthwise else L)*9 if dw else (dh+2)*(dw_+2)*ys
        shape=(bf(xsize),bf(ysize),bf(outsize),bf(1),bf(MARKER+64))

        def emit(program,dma,x,y,g,aux,mark):
            ar=program.array
            cd,md=(getattr(program.placement,where).stage(self.name) for where in ('core','memory'))
            def local(v,layout,name,length,locks,shift=0,packet=None):
                place=layout.frame(name)
                if shift<0 or shift+length>place.frame.frame_bytes:
                    raise ValueError(f'grouped spatial frame escape {name}: {shift}+{length}>{place.frame.frame_bytes}')
                return frame(v.arena,length,place.slot_offset(0)+shift,locks,packet=packet)
            def offset_layout(lengths):
                value=0; positions=[]
                for n in lengths:positions.append(value);value+=2*n
                return positions,value
            def port(tensor,rows,width,stride,lane,at):
                return frame(tensor,rows*width*lane,at,dims=((rows,(sw+2)*stride),(width,stride),(lane,1)))
            for first in range(0,count,COLS):
                cols=range(min(COLS,count-first))
                pieces=spans(oh if dw else dh+2)
                output_depth(ar,1,columns=cols)
                program.select_engine(self.name,active=lambda col,row:col in cols)
                start_dispatch(ar,lambda col,row:(ih,iw,oh,ow,s,reverse,*pieces[row]))
                tasks=[];sinks=[]
                for col in cols:
                    co=first+col; m=ar.memory[col]; shim=ar.shims[col]
                    npu_write32(address=lock_value_address(col,1,10),value=INPUT_PARTS)
                    if partial:npu_write32(address=lock_value_address(col,1,16),value=1)
                    xsrc=[];ysrc=[];dest=[]
                    if partial:
                        wp=iw+2; yp=ow+2
                        for lo,n in pieces:
                            rows=(n-1)*s+3
                            xsrc.append(port(x,rows,wp,xs,L,lo*s*wp*xs+co*L))
                            ysrc.append(frame(y,n*ow*L,((lo+1)*yp+1)*ys+co*L,
                                    dims=((n,yp*ys),(ow,ys),(L,1))))
                        dest.append(frame(g,PART,co*PART))
                    else:
                        xsrc.append(port(x,sh+2,sw+2,xs,L,co*L))
                        if dw:
                            for row in range(4):
                                ysrc.append(frame(y,(oh+2)*(ow+2)*2,co*L+row*2,
                                    dims=((oh+2,(ow+2)*ys),(ow+2,ys),(2,1))))
                            dest.append(frame(g,perw,co*perw))
                        else:
                            pos=co*perw; stop=pos+perw
                            while pos<stop:
                                chunk,lane=divmod(pos,CHUNK)
                                amount=min(stop-pos,CHUNK-lane) if flat else perw
                                ysrc.append(frame(y,amount,chunk*STATE_WORDS+2*CHUNK+lane if flat else pos))
                                pos+=amount
                            for lo,n in pieces:
                                width=dw_+2
                                dest.append(frame(g,n*width*L,lo*width*ys+co*L,
                                         dims=((n*width,ys),(L,1))))
                    split_x=partial;split_y=dw
                    x_off,A=offset_layout([q.length for q in xsrc]); y_off,B=offset_layout([q.length for q in ysrc])
                    out_bytes=[(4*PART if partial else perw//2 if dw else n*(dw_+2)*L*2) for _,n in pieces]
                    ml=m.locks
                    for row,core in enumerate(ar.cores[col]):
                        na=2*xsrc[row if split_x else 0].length
                        nb=2*ysrc[row].length if split_y else B
                        r_ports=[local(core,cd,'in',na,DmaLocks(core.locks[0],core.locks[1])),
                                 local(core,cd,'second',nb,DmaLocks(core.locks[2],core.locks[3]))]
                        w_ports=[local(core,cd,'out',out_bytes[row],DmaLocks(core.locks[5],core.locks[4]))]
                        mr=[local(m,md,'out',out_bytes[row],DmaLocks(ml[2+2*row],ml[3+2*row]),
                                  row*md.frame('out').frame.frame_bytes//4)]
                        if partial and row==0:
                            r_ports.append(local(core,cd,'partials',4*PART*4,DmaLocks(core.locks[0],core.locks[1])))
                            w_ports.append(local(core,cd,'result',2*PART,DmaLocks(core.locks[5],core.locks[4])))
                            mr.append(local(m,md,'result',2*PART,DmaLocks(*m.partial_locks)))
                        tasks.extend((dma.configure(core.tile,D.S2MM,0,r_ports),dma.configure(core.tile,D.MM2S,0,w_ports),
                                      dma.configure(m.tile,D.S2MM,row,mr)))
                    tasks.extend((dma.configure(m.tile,D.S2MM,4,[local(m,md,'in',A,DmaLocks(ml[0],ml[1],4,4))]),
                                  dma.configure(m.tile,D.S2MM,5,[local(m,md,'second',B,DmaLocks(ml[10],ml[11],4,4))])))
                    feed=[]
                    if not split_x:
                        feed.append(local(m,md,'in',A,DmaLocks(ml[1],ml[0],4,4),packet=(0,PACKET_BROADCAST)))
                    for row in range(4):
                        pkt=(0,PACKET_ROWS[row])
                        if split_x:feed.append(local(m,md,'in',2*xsrc[row].length,DmaLocks(ml[1],ml[0]),x_off[row],pkt))
                        feed.append(local(m,md,'second',2*ysrc[row].length if split_y else B,
                                           DmaLocks(ml[11],ml[10]),y_off[row] if split_y else 0,pkt))
                    partials=[local(m,md,'out',n,DmaLocks(ml[3+2*r],ml[2+2*r]),
                                    r*md.frame('out').frame.frame_bytes//4,(0,PACKET_ROWS[0]) if partial else None)
                              for r,n in enumerate(out_bytes)]
                    if partial:
                        feed.extend(partials)
                        drains=[local(m,md,'result',2*PART,DmaLocks(*m.partial_locks[::-1]))]
                    else:drains=partials
                    tasks.extend((dma.configure(m.tile,D.MM2S,0,feed),dma.configure(m.tile,D.MM2S,1,drains),
                                  dma.configure(shim,D.MM2S,0,xsrc),dma.configure(shim,D.MM2S,1,ysrc)))
                    sinks.append(dma.configure(shim,D.S2MM,0,dest,issue_token=True))
                dma.start(*tasks,*sinks)
                dma.retire_drained([*tasks,*sinks],sinks)
                program.complete_stage(self.name,dma,mark,MARKER,element_bytes=2)
        return ProgramStream(self.key,shape,emit)
