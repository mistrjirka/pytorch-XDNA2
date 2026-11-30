"""Word-owned compact BF16 copies; destination boundary lanes are preserved."""
from dataclasses import dataclass
from functools import cached_property

FRAME = 8192  # bytes, plus one aligned source word for odd-origin reads
ITER = 64   # shim iteration field, not the wider task repeat field
LIMIT = 1 << 28  # host argument region
# Zero counts for the row-0 copy workers this dispatch does not use: they
# run their loop with zero frames instead of stale parameters.
IDLE = (0,)*17


@dataclass(frozen=True)
class HalfwordCopy:
    halfword_copy: str
    raster_replay: str = '' 

    @property
    def fields(self):
        return tuple(map(int, self.halfword_copy.split(',')))

    def __post_init__(self):
        a,b,n,src,dst,*repeat = self.fields
        rows,ss,ts = repeat if repeat else (1,0,0)
        if min(a,b)<0 or n<=0 or not 0<src<=LIMIT or not 0<dst<=LIMIT or (src|dst)%4:
            raise ValueError('invalid halfword copy word envelope')
        if (rows<=0 or min(ss,ts)<0 or (rows>1 and
                ((ss|ts)&1 or ss < n or ts < 2*((b%2+n+1)//2) or max(ss,ts)>=1<<21))):
            raise ValueError('strided halfword rows require disjoint aligned destination envelopes')
        if 4*((a+(rows-1)*ss+n+1)//2)>src or 4*((b+(rows-1)*ts+n+1)//2)>dst:
            raise ValueError('halfword copy exceeds a backing allocation')

    @property
    def key(self):
        return 'halfword_copy_' + self.halfword_copy.replace(',', '_')

    def waves(self):
        a,b,n,_,_ = self.fields[:5]
        # One single-word read-modify-write at each partial boundary. Bulk
        # frames never read the predecessor and never write a partial word.
        if b%2:
            yield a,b,1,1,True
            a,b,n = a+1,b+1,n-1
        chunk = FRAME//2
        full,tail = divmod(n//2*2,chunk)
        for first in range(0,full,ITER):
            yield a+first*chunk,b+first*chunk,chunk,min(ITER,full-first),False
        a,b = a+full*chunk,b+full*chunk
        if tail:
            yield a,b,tail,1,False
        if n%2:
            yield a+tail,b+tail,1,1,True

    def transport(self):
        if len(self.fields)==5:
            yield from ((*wave,FRAME,FRAME) for wave in self.waves())
            return
        a,b,n,_,_,rows,ss,ts = self.fields
        def segments(a,b,n):
            if b%2:
                yield a,b,1,True
                a,b,n = a+1,b+1,n-1
            # Each segment fits the 1023-word wrap, including the possible
            # leading halfword's alignment envelope. Rows preserve parity.
            width = n//2*2
            # An odd source origin consumes one additional shim word.
            segment = 2 * (1023 - a % 2)
            for first in range(0,width,segment):
                yield a+first,b+first,min(segment,width-first),False
            if n%2:
                yield a+width,b+width,1,True
        for a,b,n,preserve in segments(a,b,n):
            for first in range(0,rows,ITER):
                yield a+first*ss,b+first*ts,n,min(ITER,rows-first),preserve,ss*2,ts*2


@dataclass(frozen=True)
class HalfwordRaster:
    halfword_copy: str

    @property
    def fields(self):
        return tuple(map(int,self.halfword_copy.split(',')[1:]))

    def __post_init__(self):
        rows,logical,pitch,sample,old,live,a,aa,ab,an,b,ba,bb,bn,target_live,*phase=self.fields
        if (self.halfword_copy.split(',')[0]!='r' or not 0<=logical<=rows<=LIMIT//256 or not rows or
                not 3<=pitch<=sample or sample%pitch or sample//pitch<3 or
                len(phase)>1 or (phase and not 0<=phase[0]<sample) or
                (not phase and logical%sample) or not logical and (old or a or b) or
                not 0<target_live<=128 or old not in (0,64,128) or live != (target_live if old else 0) or live>old):
            raise ValueError('invalid halfword raster geometry')
        for stride,src,dst,n in ((a,aa,ab,an),(b,ba,bb,bn)):
            if (stride not in (0,64,128) or bool(stride)!=bool(n) or min(src,dst,n)<0 or
                    src+n>stride or dst+n>target_live or (not stride and (src or dst))):
                raise ValueError('invalid halfword raster source band')
        if an and bn and ab+an!=bb:
            raise ValueError('raster source bands must partition one slice')

    @property
    def key(self):
        return 'halfword_copy_'+self.halfword_copy.replace(',','_')

    @property
    def sizes(self):
        rows,logical,_,_,old,_,a,_,_,_,b,*_=self.fields
        return max(4,logical*a*2),max(4,logical*old*2),rows*256,max(4,logical*b*2)

    def waves(self, limit=None):
        rows,logical,_,_,old,_,a,_,_,_,b,*_=self.fields
        size=FRAME//256
        full,tail=divmod(logical,size)
        # The second shim source channel owns two BDs per frame when
        # preserving and crossing a source plane. Reserve sink+first source
        # in the 16-entry bank: floor((16-2)/2) = 7 frames per epoch.
        # A mixed-band replay passes its class limit explicitly so every
        # raster of one mask class shares one wave shape (one template).
        if limit is None:
            limit=7 if old and a and b else 256
        for first in range(0,full,limit):
            yield first*size,size,min(limit,full-first)
        if tail:
            yield full*size,tail,1
        # Do not borrow the source or predecessor's extra/ring padding.
        # Every byte of the output plane is produced, even its final margin.
        full,tail=divmod(rows-logical,size)
        for first in range(0,full,256):
            yield logical+first*size,size,min(256,full-first)
        if tail:
            yield logical+full*size,tail,1


@dataclass(frozen=True)
class HalfwordRasterReplay:
    """One template plus DMA replays over an op's rasters in one window.

    `groups` holds one entry per raster: absolute (dest, src0, src1, prev)
    offsets (-1 absent) plus that raster's 9 RTP band values
    (live,a,aa,ab,an,b,ba,bb,bn). Four-number entries reuse the shared
    geometry's bands (uniform replays). Template legs come from the union
    of strides; every raster replays with its own RTP under the
    terminal-token idle fence (see emit_halfword_raster_replay).
    """
    halfword_copy: str
    raster_replay: str

    @cached_property
    def base(self):
        return HalfwordRaster(self.halfword_copy)

    @cached_property
    def groups(self):
        parts = self.raster_replay.split(':')
        if len(parts) != 2:
            raise ValueError('raster replay needs count:offsets')
        count = int(parts[0])
        waves = parts[1].split(';')
        if len(waves) != count or count < 1:
            raise ValueError('raster replay needs one or more offset sets')
        offsets = []
        for wave in waves:
            ports = wave.split(',')
            if len(ports) not in (4, 13):
                raise ValueError('raster replay needs four port offsets with optional nine band values')
            offsets.append(tuple(int(p) for p in ports))
        if any(len(entry) != len(offsets[0]) for entry in offsets):
            raise ValueError('raster replay entries need one shared width')
        return offsets

    @cached_property
    def bands(self):
        """Per-raster RTP band values, or None for uniform replays."""
        if len(self.groups[0]) == 4:
            return None
        return [tuple(entry[4:]) for entry in self.groups]

    @property
    def sizes(self):
        rows,logical,_,_,old,_,a,_,_,_,b,*_=self.base.fields
        if self.bands is not None:
            union_a=union_b=0
            for entry in self.bands:
                union_a=union_a or entry[1]
                union_b=union_b or entry[5]
            a,b=union_a,union_b
        return max(4,logical*a*2),max(4,logical*old*2),rows*256,max(4,logical*b*2)

    @property
    def key(self):
        key = self.base.key + f'_R{len(self.groups)}'
        if self.bands is None:
            return key
        mixed = ';'.join(','.join(map(str, entry)) for entry in self.bands)
        return key + '_M' + mixed.replace(',', '_').replace(';', '-') 


@dataclass(frozen=True)
class PairAssembly:
    halfword_copy: str

    @property
    def fields(self):
        return tuple(map(int,self.halfword_copy.split(',')[1:]))

    def __post_init__(self):
        if (len(self.fields)==10) != self.halfword_copy.startswith('p,'):
            raise ValueError('pair assembly encoding and operands disagree')
        x,y,z,rows,words,sx,sy,rx,ry,rz,xb,yb,zb=self.geometry
        if (min(x,y,z)<0 or min(rows,words,sx,sy,rx,ry,rz)<=0 or z%2 or rz%2 or rz<2*words or
                min(xb,yb,zb)<=0 or max(xb,yb,zb)>LIMIT or (xb|yb|zb)%4 or max(sx,sy,rx,ry,rz)>=1<<20 or
                (x+(rows-1)*rx+2*(words-1)*sx)//2*4+4>xb or (y+(rows-1)*ry+2*(words-1)*sy)//2*4+4>yb or
                (z+(rows-1)*rz+2*words)*2>zb):
            raise ValueError('separated BF16 pairs do not fit the affine word envelopes')
    @property
    def geometry(self):
        if len(self.fields)==10:
            a,b,r,n,sa,sb,ta,tb,src,dst=self.fields
            if ta!=2:
                raise ValueError('destination pair lanes must be adjacent')
            return a,a+sa,b,r,n,sa,sa,sb,sb,tb,src,src,dst
        return self.fields

    @property
    def key(self):
        return 'halfword_copy_'+self.halfword_copy.replace(',','_')

    def waves(self):
        a,b,z,rows,words,sa,sb,ra,rb,rt,*_=self.geometry
        parity=2 if (ra|rb)&1 else 1
        for p in range(min(rows,parity)):
            for r in range(p,rows,parity*ITER):
                count=min(ITER,(rows-r+parity-1)//parity)
                for w in range(0,words,1023):
                    n=min(1023,words-w)
                    x=a+r*ra+2*w*sa
                    y=b+r*rb+2*w*sb
                    t=z+r*rt+2*w
                    yield x,y,t,n,count,(4*sa,4*sb),(2*parity*ra,2*parity*rb),2*parity*rt


def halfword_copy_engine():
    from pathlib import Path
    import numpy as np
    from aie.iron.controlflow import range_
    from aie.dialects import arith, scf
    from aie.ir import InsertionPoint, IntegerType
    from arena_port import ArenaPort, frame_view
    from kernel_declarations import KernelSpec, declare_kernels
    from shared_program import ImageEngine, PreparedEngine
    from stage_storage import FrameStorage, StageStorage, StorageType

    inputs = FrameStorage('in',(FRAME+4,),StorageType.BYTE)
    output = FrameStorage('out',(FRAME,),StorageType.BYTE)
    core = StageStorage('halfword_copy',(inputs,output),1024)
    memory = StageStorage('halfword_copy',(inputs,FrameStorage('previous',(FRAME,),StorageType.BYTE),
                                           FrameStorage('out',(14*FRAME+16,),StorageType.BYTE)),0)

    def prepare():
        kernel, raster, leaky = declare_kernels(Path(__file__).with_name('halfword_copy_kernel.cc'),
            {'i':np.ndarray[(FRAME+4,),np.dtype[np.int8]], 'o':np.ndarray[(FRAME,),np.dtype[np.int8]], 'n':np.int32,
             't':np.ndarray[(1+32*9,),np.dtype[np.int32]]}, {},
            (KernelSpec('halfword_copy',('i','o')+('n',)*4,('-Oz',)),
             KernelSpec('halfword_raster',('i','o')+('n',)*10,('-Oz',)),

             KernelSpec('halfword_leaky',('i','o')+('n',)*4,('-Oz',)))).values()
        kernel.resolve()
        raster.resolve()
        leaky.resolve()

        def bind(binding, placement, column, row, done):
            layout = placement.core.stage('halfword_copy')
            ie,iff,_,_,oe,of,_ = binding.locks
            ip = ArenaPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
            op = ArenaPort(binding.arena,layout.frame('out'),oe,of,binding.cursors,2)

            def emit_flat():
                count,live,src_lane,dst_lane,preserve = (binding.parameters[i] for i in range(5))
                i32 = IntegerType.get_signless(32)
                zero,one = (arith.constant(i32,i) for i in (0,1))
                for _ in range_(count):
                    out = op.acquire(1)
                    src = ip.acquire(1)
                    kernel(src,out,live,src_lane,dst_lane,zero)
                    ip.release(1)
                    branch = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,preserve,zero))
                    with InsertionPoint(branch.then_block):
                        old = ip.acquire(1)
                        kernel(old,out,live,src_lane,dst_lane,one)
                        ip.release(1)
                        scf.yield_([])
                    op.release(1)

            def emit():
                ip.reset(); op.reset()
                p=binding.parameters
                i32=IntegerType.get_signless(32)
                val=lambda n:arith.constant(i32,n)
                has=lambda n:arith.cmpi(arith.CmpIPredicate.ne,p[n],val(0))
                raster_mode=scf.IfOp(has(5),has_else=True)
                with InsertionPoint(raster_mode.then_block):
                    for i in range_(p[0]):
                        out=op.acquire(1)
                        start=arith.addi(p[2],arith.muli(arith.index_cast(i32,i),arith.muli(p[1],p[16])))
                        common=(p[1],start,p[3],p[4],p[5])
                        assemble=scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt,p[5],val(0)),has_else=True)
                        with InsertionPoint(assemble.then_block):
                            for lane in (0,1):
                                present=scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge,p[2+lane],val(0)),has_else=True)
                                with InsertionPoint(present.then_block):
                                    src=ip.acquire(1)
                                    scatter=scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq,p[5],val(-3)),has_else=True)
                                    with InsertionPoint(scatter.then_block):
                                        if lane==0:
                                            kernel(src,out,p[1],val(0),val(0),val(4))
                                        else:
                                            row=arith.addi(p[7],arith.muli(arith.index_cast(i32,i),p[6]))
                                            kernel(src,out,p[6],row,val(0),arith.addi(p[8],val(4)))
                                        scf.yield_([])
                                    with InsertionPoint(scatter.else_block):
                                        gather=scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq,p[5],val(-4)))
                                        with InsertionPoint(gather.then_block):
                                            kernel(src,out,p[1],p[6],val(0),val(-(1<<31)))
                                            scf.yield_([])
                                        transform=scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq,p[5],val(-2)),has_else=True)
                                        with InsertionPoint(transform.then_block):
                                            leaky(src,out,p[1],p[2+lane],val(lane),p[6])
                                            scf.yield_([])
                                        with InsertionPoint(transform.else_block):
                                            ordinary=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[5],val(-4)))
                                            with InsertionPoint(ordinary.then_block):
                                                kernel(src,out,p[1],p[2+lane],val(lane),val(2))
                                                scf.yield_([])
                                            scf.yield_([])
                                        scf.yield_([])
                                    ip.release(1)
                                    scf.yield_([])
                                with InsertionPoint(present.else_block):
                                    fill=scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne,p[5],val(-4)))
                                    with InsertionPoint(fill.then_block):
                                        kernel(frame_view(binding.arena,layout.frame('in')),out,p[1],val(0),val(lane),val(3))
                                        scf.yield_([])
                                    scf.yield_([])
                            scf.yield_([])
                        with InsertionPoint(assemble.else_block):
                            raster_frame(out,common)
                            scf.yield_([])
                        op.release(1)
                    scf.yield_([])
                with InsertionPoint(raster_mode.else_block):
                    emit_flat()
                    scf.yield_([])

            def raster_frame(out,common):
                p=binding.parameters
                i32=IntegerType.get_signless(32)
                val=lambda n:arith.constant(i32,n)
                has=lambda n:arith.cmpi(arith.CmpIPredicate.ne,p[n],val(0))
                preserve=scf.IfOp(has(6),has_else=True)
                with InsertionPoint(preserve.then_block):
                    old=ip.acquire(1)
                    raster(old,out,val(1),*common,p[6],val(0),val(0),p[7])
                    ip.release(1)
                    scf.yield_([])
                with InsertionPoint(preserve.else_block):
                    raster(frame_view(binding.arena,layout.frame('in')),out,val(0),*common,
                           val(0),val(0),val(0),val(0))
                    scf.yield_([])
                for n in (8,12):
                    band=scf.IfOp(has(n))
                    with InsertionPoint(band.then_block):
                        src=ip.acquire(1)
                        raster(src,out,val(2),*common,*(p[j] for j in range(n,n+4)))
                        ip.release(1)
                        scf.yield_([])

            return emit
        return PreparedEngine((kernel,raster,leaky),bind)
    return ImageEngine('halfword_copy','halfword-copy-v2',core,memory,104,17,1,prepare)


def worker_bands(count):
    from itertools import groupby
    groups,tail=divmod(count,4)
    if groups:
        cols=min(8,groups)
        for visits,active in groupby(range(cols),key=lambda c:groups//cols+(c<groups%cols)):
            columns=tuple(active)
            first=4*(columns[0]*(groups//cols)+min(columns[0],groups%cols))
            yield first,4,len(columns),visits
    if tail:
        yield 4*groups,tail,1,1


def emit_halfword_copy(program,dma,source,predecessor,target,spec,complete):
    from aie.dialects.aie import DMAChannelDir as D
    from dma_program import ResidentDmaWave
    from halfword_copy_rows import row_rings
    from split_transfers import frame, output_depth, start_dispatch

    array=program.array
    program.select_engine('halfword_copy')
    output_depth(array,1)
    phases={}
    # L1 frame capacity, 1023-word wrap and 64 shim iterations bound waves.
    for a,b,n,count,preserve,ss,ts in spec.transport():
        phases.setdefault((a%2,b%2,n,count,preserve,ss,ts),[]).append((a,b))
    for (sa,da,n,count,preserve,ss,ts),waves in phases.items():
        nsrc=4*((sa+n+1)//2)
        nout=4*((da+n+1)//2)
        for first,rows,cols,visits in worker_bands(count):
            params=(visits*len(waves),n,sa,da,int(preserve),0)
            start_dispatch(array,lambda col,row:params if col<cols and row<rows else IDLE)
            rings=tuple(row_rings(program,dma,col,rows,(nsrc,4) if preserve else (nsrc,),nout) for col in range(cols))
            resident=ResidentDmaWave(dma)
            for wave,(a,b) in enumerate(waves):
                specs,sinks=[],[]
                for col,legs in enumerate(rings):
                    start=first+col*rows*visits
                    for ring in legs:
                        dma.queue_ring(ring,visits)
                    def ddr(arg,at,length,step):
                        if rows==visits==1 or step==length and visits==1:
                            return frame(arg,rows*length,at+start*step)
                        unit=length if length<=4092 else 1024 if length==FRAME else 2732
                        dims=((rows,step if rows>1 else 4),(length//unit,unit),(unit,1))
                        if visits>1:
                            dims=((visits,rows*step),*dims)
                        return frame(arg,rows*length,at+start*step,dims=dims)
                    shim=array.shims[col]
                    specs.append((shim,D.MM2S,0,(ddr(source,a//2*4,nsrc,ss),),visits-1,False))
                    if preserve:
                        specs.append((shim,D.MM2S,1,(ddr(predecessor,b//2*4,4,ts),),visits-1,False))
                    sinks.append(len(specs))
                    specs.append((shim,D.S2MM,0,(ddr(target,b//2*4,nout,ts),),visits-1,True))
                resident.launch(tuple(specs),tuple(sinks))
                for legs in rings:
                    for ring in legs:
                        dma.ring_progress(ring,(wave+1)*visits)
            resident.finish()
            dma.free_synced(tuple(r for legs in rings for r in legs))
            complete()


def emit_pair_assembly(program,dma,source,other,target,spec,complete):
    from itertools import groupby
    from aie.dialects.aie import DMAChannelDir as D
    from dma_program import ResidentDmaWave
    from halfword_copy_rows import row_rings
    from split_transfers import frame, output_depth, start_dispatch

    def geometry(wave):
        a,b,_,n,count,word_stride,row_stride,dst_stride=wave
        return a%2,b%2,n,count,word_stride,row_stride,dst_stride

    array=program.array
    program.select_engine('halfword_copy')
    output_depth(array,1)
    # Spec cuts at the 64-iteration and 1023-word bounds; parity and
    # lengths define the bank shape. Same-geometry offsets only replay.
    for (sa,sb,n,count,word_stride,row_stride,dst_stride),batch in groupby(spec.waves(),key=geometry):
        waves=tuple(batch)
        length=n*4
        for first,rows,cols,visits in worker_bands(count):
            params=(visits*len(waves),n,sa,sb,0,-1)
            start_dispatch(array,lambda col,row:params if col<cols and row<rows else IDLE)
            rings=tuple(row_rings(program,dma,col,rows,(length,length),length) for col in range(cols))
            resident=ResidentDmaWave(dma)
            for wave,(a,b,at,*_) in enumerate(waves):
                specs,terminal=[],[]
                for col,legs in enumerate(rings):
                    start=first+col*rows*visits
                    for ring in legs:
                        dma.queue_ring(ring,visits)
                    def ddr(arg,offset,step,stride):
                        dims=((rows,step if rows>1 else 4),(n,stride),(4,1))
                        if visits>1:
                            dims=((visits,rows*step),*dims)
                        return frame(arg,rows*length,offset+start*step,dims=dims)
                    shim=array.shims[col]
                    for ch,(arg,base,outer,inner) in enumerate(zip((source,other),(a,b),row_stride,word_stride,strict=True)):
                        specs.append((shim,D.MM2S,ch,(ddr(arg,base//2*4,outer,inner),),visits-1,False))
                    terminal.append(len(specs))
                    specs.append((shim,D.S2MM,0,(ddr(target,at*2,dst_stride,4),),visits-1,True))
                resident.launch(tuple(specs),tuple(terminal))
                for legs in rings:
                    for ring in legs:
                        dma.ring_progress(ring,(wave+1)*visits)
            resident.finish()
            dma.free_synced(tuple(r for legs in rings for r in legs))
            complete()


def emit_halfword_raster(program,dma,source,predecessor,target,other,spec,complete):
    from itertools import groupby
    from aie.dialects.aie import DMAChannelDir as D
    from dma_program import ResidentDmaWave
    from dma_zero import emit_linear_zeros
    from halfword_copy_rows import row_rings
    from split_transfers import frame, output_depth, start_dispatch

    array=program.array
    program.select_engine('halfword_copy')
    output_depth(array,1)
    total_rows,logical,pitch,sample,old,live,a,aa,ab,an,b,ba,bb,bn,_,*phase=spec.fields
    origin=phase[0] if phase else 0
    ports=tuple((arg,stride) for arg,stride in ((predecessor,old),(source,a),(other,b)) if stride)
    if logical and (not ports or len(ports)>2):
        # All-zero live raster and three-band data use different engines:
        # its three-band dispatcher selects CrossRasterWords.
        if not ports:
            emit_linear_zeros(program,dma,target,0,total_rows*256)
            return
        raise ValueError('three-band raster needs the cross-raster engine')
    # L1 sets rows/frame, the 256-start repeat field sets frames/wave.
    for (rows,count),batch in groupby((w for w in spec.waves() if w[0]<logical),key=lambda w:w[1:]):
        waves=tuple(batch)
        n=rows*256
        lengths=tuple(rows*stride*2 for _,stride in ports)
        for part,workers,cols,visits in worker_bands(count*len(waves)):
            # Allocate one contiguous band per column across all equal-size
            # waves. An RTP start plus a row-group step then stays correct
            # even across an input/output DMA queue refill.
            params=lambda col,row:(visits,rows,origin+waves[0][0]+rows*(part+col*workers*visits+row),
                 origin+logical,pitch,sample,old,live,a,aa,ab,an,b,ba,bb,bn,workers)
            start_dispatch(array,lambda col,row:params(col,row) if col<cols and row<workers else IDLE)
            rings=tuple(row_rings(program,dma,col,workers,lengths,n) for col in range(cols))
            resident=ResidentDmaWave(dma)
            # Up to 256 visits per DMA start; full refills are identical.
            for first in range(0,visits,256):
                count=min(256,visits-first)
                specs,sinks=[],[]
                for col,legs in enumerate(rings):
                    base=waves[0][0]+rows*(part+workers*(col*visits+first))
                    shim=array.shims[col]
                    for r in legs:
                        dma.queue_ring(r,count)
                    specs.extend((shim,D.MM2S,ch,(frame(arg,workers*count*size,base*stride*2),),0,False)
                                 for ch,((arg,stride),size) in enumerate(zip(ports,lengths,strict=True)))
                    sinks.append(len(specs))
                    specs.append((shim,D.S2MM,0,(frame(target,workers*count*n,base*256),),0,True))
                resident.launch(tuple(specs),tuple(sinks))
                for legs in rings:
                    for r in legs:
                        dma.ring_progress(r,first+count)
            resident.finish()
            dma.free_synced(tuple(r for legs in rings for r in legs))
            complete()
    emit_linear_zeros(program,dma,target,logical*256,(total_rows-logical)*256)

def emit_halfword_raster_replay(program,dma,source,predecessor,target,other,spec,offsets,bands,marker,marker_offset):
    """Replay geometry classes with checked port offsets and per-raster RTP bands."""
    from halfword_raster_rows import emit_replay_rows
    if bands is None:
        bands=[spec.fields[5:14]]*len(offsets)
    if len(bands)!=len(offsets) or any(len(entry)!=9 for entry in bands):
        raise ValueError('raster replay needs one 9-value band entry per raster')
    emit_replay_rows(program,dma,source,predecessor,target,other,spec,offsets,bands,marker,marker_offset)
