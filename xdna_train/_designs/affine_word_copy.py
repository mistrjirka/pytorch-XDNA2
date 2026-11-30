"""Destination-word assembly from two independently affine BF16 lanes.

Offsets and DMA strides on the shim are uint32 words. A logical box has at
most four axes (outer-first); an odd source stride creates two parity boxes
before converting to word strides. The tile pipeline frames the innermost
axis, and queues up to four 256-repeat entries per resident pipe.
"""
from dataclasses import dataclass
from math import gcd, prod

from dma_program import DmaFrame

DIM, ITER, STEP, REGION = 1023, 64, 1 << 20, 1 << 28
RING_FRAMES = 4 * 256
COLUMNS = 8  # array columns, one copy worker each


@dataclass(frozen=True)
class AffineWords:
    halfword_copy: str

    @property
    def values(self):
        return tuple(map(int,self.halfword_copy.split(',')[2 if self.slope is not None else 1:]))

    @property
    def slope(self):
        return int(self.halfword_copy.split(',')[1]) if self.halfword_copy.startswith('l,') else None

    @property
    def sizes(self):
        return self.values[:3]

    @property
    def key(self):
        return 'halfword_copy_'+self.halfword_copy.replace(',','_')

    @property
    def axes(self):
        return tuple(zip(*(self.values[i::4] for i in range(6,10))))

    def __post_init__(self):
        v=self.values
        if (not self.halfword_copy.startswith(('a,','l,')) or
                (self.slope is not None and (not 0<=self.slope<1<<32 or (self.slope&0x7fffffff)>=0x7f800000)) or len(v)<10 or (len(v)-6)%4 or
                min(self.sizes)<=0 or max(self.sizes)>REGION//4 or min(v[3:5])< -1 or v[5]<0):
            raise ValueError('invalid affine word recipe')
        if any(n<=0 or min(a,b,c)<0 or (n>1 and not c) for n,a,b,c in self.axes):
            raise ValueError('invalid affine word dimension')
        # Reject overlapping destination words, including interleaved axes.
        span=1
        for n,_,_,s in sorted(self.axes,key=lambda axis:axis[3]):
            if n==1: continue
            if s<span: raise ValueError('affine destination words overlap')
            span+=(n-1)*s
        for i,(origin,limit) in enumerate(zip(v[3:6],self.sizes)):
            if origin==-1:
                if any(axis[i+1] for axis in self.axes):
                    raise ValueError('zero lane has a source stride')
                continue
            end=origin+sum((n-1)*axis[i] for n,*axis in self.axes)
            if (end//2 if i<2 else end)>=limit:
                raise ValueError('affine word recipe exceeds its BO window')

    def boxes(self):
        def parity(base,axes):
            for i,(n,a,b,c) in enumerate(axes):
                if n>1 and (a|b)&1:
                    for p in (0,1):
                        yield from parity((base[0]+p*a,base[1]+p*b,base[2]+p*c),
                                          (*axes[:i],((n+1-p)//2,2*a,2*b,2*c),*axes[i+1:]))
                    return
            yield base,tuple((n,a//2,b//2,c) for n,a,b,c in axes)
        for base,axes in parity(self.values[3:6],self.axes):
            lanes=tuple(-1 if x==-1 else x%2 for x in base[:2])
            merged=[]
            for n,a,b,c in axes:
                if n==1: continue
                if merged:
                    m,x,y,z=merged[-1]
                    if (x,y,z)==(n*a,n*b,n*c):
                        merged[-1]=(m*n,a,b,c)
                        continue
                merged.append((n,a,b,c))
            # Output words are disjoint; DMA order need not follow logical
            # axis order. Reserve the shim iteration slot for the outer
            # sweep (batch in native recipes), not for an inner layout axis.
            if len(merged)>4:
                merged=[*merged[1:-3],merged[0],*merged[-3:]]
            active=tuple(merged) or ((1,1,1,1),)
            # Only four independently strided axes can fit one shim BD.
            # For each parity class, box count = product(ceil(n_i / width_i));
            # width_i=1 outside the innermost four. Only an unmergeable
            # outer axis (or a stride overflow) requires a new base per step.
            # The wire's fourth axis uses <=64 shim repetitions; core and
            # memtile pipes use ceil(product(outer widths)/256) <=4 starts.
            widths=[]
            left=RING_FRAMES
            for i,(n,a,b,c) in enumerate(reversed(active)):
                limit=1 if i>=4 else ITER if i==3 else DIM
                width=1 if max(a,b,c)>=STEP else min(n,limit,left if i else DIM)
                widths.append(width)
                if i: left//=width
            widths.reverse()
            def split(d,origin,shape):
                if d==len(active):
                    yield origin,shape[-4:]
                    return
                n,*stride=active[d]
                for at in range(0,n,widths[d]):
                    yield from split(d+1,tuple(x+at*s for x,s in zip(origin,stride)),
                                     (*shape,(min(n-at,widths[d]),*stride)))
            for origin,shape in split(0,(base[0]//2,base[1]//2,base[2]),()):
                yield lanes,origin,shape


@dataclass(frozen=True)
class NchwRaster:
    halfword_copy: str

    @property
    def fields(self):
        return tuple(map(int,self.halfword_copy.split(',')[1:7]))

    @property
    def plane_run(self):
        extra=self.halfword_copy.split(',')[7:]
        return tuple(map(int,extra)) if extra else (1,self.fields[-1])

    def __post_init__(self):
        b,c,h,w,first,rows=self.fields
        planes,stride=self.plane_run
        if (min(b,c,h,w,planes)<=0 or first<0 or first+128*(planes-1)>=c or first%128 or
                rows<b*(h+2)*(w+2) or stride<rows or max(self.sizes)>REGION//4):
            raise ValueError('NCHW raster exceeds its bounded relocation window')

    @property
    def sizes(self):
        b,c,h,w,_,rows=self.fields
        planes,stride=self.plane_run
        return (b*c*h*w+1)//2,(rows+(planes-1)*stride)*64

    def members(self):
        b,c,h,w,first,rows=self.fields
        planes,stride=self.plane_run
        for i in range(planes):
            yield NchwRaster('n,'+','.join(map(str,(b,c,h,w,first+i*128,rows)))),i*stride*64

    @property
    def key(self):
        return 'halfword_copy_'+self.halfword_copy.replace(',','_')

    def tiles(self):
        b,c,h,w,first,rows=self.fields
        live=min(c-first,128)
        from halfword_copy import FRAME
        # The placed L1 slot holds FRAME bytes and each raster pixel owns
        # 64 words. The contiguous shim wrap holds at most DIM words.
        # Use the largest even divisor: channel-plane origins stay aligned.
        pixel_words=128*2//4
        tile_cap=min(FRAME//4,DIM)//pixel_words
        t=next((i for i in range(tile_cap,1,-1) if i%2==0 and w%i==0),0)
        if not t or h*w//2>=STEP or (w+2)*64>=STEP:
            return
        batch_cap=ITER if max(c*h*w//2,(h+2)*(w+2)*64)<STEP else 1
        x=w//t
        if x>DIM or x>RING_FRAMES:
            return
        hc=min(h,DIM//x,RING_FRAMES//x)
        # Enough equal row tiles for every column worker (they are dealt
        # round-robin by emit_affine_words) when the batch alone is small.
        if b<COLUMNS:
            hc=min(hc,max(1,-(-h*b//COLUMNS)))
        for y in range(0,h,hc):
            nh=min(hc,h-y)
            # Expose up to eight independently addressed tiles before the
            # local packet split. Keep each tile within the ring-visit bound.
            bc=min(batch_cap,RING_FRAMES//(nh*x),max(1,-(-b//COLUMNS)))
            for n in range(0,b,bc):
                nb=min(bc,b-n)
                src=(n*c*h*w+first*h*w+y*w)//2
                dst=(n*(h+2)*(w+2)+(y+1)*(w+2)+1)*64
                yield (nb,nh,x,t,live,src,dst)

    def boxes(self, *, halo_only=False):
        b,c,h,w,first,rows=self.fields
        src,dst=self.sizes
        hw=h*w
        wp=w+2
        sample=(h+2)*wp
        def emit(a,z,t,*axes):
            desc='a,'+','.join(map(str,(src,src,dst,a,z,t,*(x for axis in axes for x in axis))))
            return AffineWords(desc).boxes()
        live=min(128,c-first)
        interior=((b,c*hw,c*hw,64*sample),(h,w,w,64*wp),(w,1,1,64))
        start=64*(wp+1)
        if live//2 and not halo_only:
            yield from emit(first*hw,(first+1)*hw,start,*interior,(live//2,2*hw,2*hw,1))
        if live%2 and not halo_only:
            one=(first+live-1)*hw
            yield from emit(one,-1,start+live//2,*( (n,a,0,t) for n,a,_,t in interior))
        spare=64-(live+1)//2
        if spare and not halo_only:
            yield from emit(-1,-1,start+(live+1)//2,*( (n,0,0,t) for n,_,_,t in interior),(spare,0,0,1))
        # Complement of the interior, disjoint even at corners.
        # Keep pixel and lane dimensions separate: merging them would
        # split every halo row into ceil(wp*64/1023) tiny dispatches.
        for x in range(0,wp,DIM):
            nx=min(DIM,wp-x)
            bc=min(ITER,RING_FRAMES//(2*nx)) if 2*nx<=RING_FRAMES and sample*64<STEP else 1
            for batch in range(0,b,bc):
                nb=min(bc,b-batch)
                ny=1 if 2*nx>RING_FRAMES or (h+1)*wp*64>=STEP else 2
                for y in range(0,2,ny):
                    yield (-1,-1),(-1,-1,((batch*sample+y*(h+1)*wp)+x)*64),(
                        (nb,0,0,sample*64),(ny,0,0,(h+1)*wp*64),(nx,0,0,64),(64,0,0,1))
        yield from emit(-1,-1,wp*64,(b,0,0,sample*64),(h,0,0,wp*64),
                        (2,0,0,(w+1)*64),(64,0,0,1))
        if rows>b*sample:
            # A rectangular zero sweep, not one box per 1023 words.
            full,tail=divmod((rows-b*sample)*64,DIM//64*64)
            burst=DIM//64*64
            for at in range(0,full,DIM):
                count=min(DIM,full-at)
                yield (-1,-1),(-1,-1,b*sample*64+at*burst),((count,0,0,burst),(burst,0,0,1))
            if tail:
                yield (-1,-1),(-1,-1,b*sample*64+full*burst),((tail,0,0,1),)


@dataclass(frozen=True)
class StemRasterWords:
    halfword_copy: str

    @property
    def fields(self):
        return tuple(map(int,self.halfword_copy.split(',')[1:17]))

    @property
    def upsample(self):
        fields=self.halfword_copy.split(',')
        return int(fields[17]) if len(fields)==18 else 1

    def __post_init__(self):
        if len(self.halfword_copy.split(',')) not in (17,18):
            raise ValueError('invalid shifted stem descriptor')
        b,c,h,w,oh,ow,s,d,g,src,dst,base,bs,cs,ys,xs=self.fields
        up=self.upsample
        if (up not in (1,2) or h%up or w%up or
                min(b,c,h,w,oh,ow,s,g,src,dst,bs,cs,ys,xs)<=0 or c*(s*g)**2>64 or
                not 0<=base or max(src,dst)>REGION//4 or dst<b*(oh+2)*(ow+2)*32 or
                (base+(b-1)*bs+(c-1)*cs+(h//up-1)*ys+(w//up-1)*xs)//2>=src):
            raise ValueError('stem raster exceeds its checked affine envelope')

    @property
    def sizes(self):
        return self.fields[9:11]

    @property
    def key(self):
        return 'halfword_copy_'+self.halfword_copy.replace(',','_')

    def sweeps(self):
        b,c,h,w,oh,ow,s,d,g,src,dst,base,bs,cs,ys,xs=self.fields
        def tap(ch):
            if ch>=c*(g*s)**2:return None
            ch,cl=divmod(ch,c)
            ch,bb=divmod(ch,s)
            ch,a=divmod(ch,s)
            gy,gx=divmod(ch,g)
            y=s*(d+3*gy)+a
            x=s*(d+3*gx)+bb
            return cl*cs,y,x
        def bounds(ts,axis,dest,limit):
            clip=lambda n:min(dest,max(0,n))
            points={0,dest}
            for t in ts:
                if t is not None:
                    shift=t[axis]
                    points.update((clip(-(shift//s)),clip((limit-1-shift)//s+1)))
            points=sorted(points)
            return zip(points,points[1:])
        # floor((s*i+tap)/up) is affine on each destination residue.
        # For 2x nearest, stride 2 has one residue and stride 1 has two
        # per axis. No inner zero-stride repeat or intermediate raster.
        up=self.upsample
        period=up//gcd(s,up)
        step=period*s//up
        def phases(lo,hi):
            for p in range(period):
                start=lo+(p-lo)%period
                if start<hi:yield start,(hi-start+period-1)//period
        # Rectangle seams depend only on the two fixed tap shifts, never
        # on the image area. Each rectangle owns a full destination word.
        for pair in range((c*(g*s)**2+1)//2):
            ts=(tap(2*pair),tap(2*pair+1))
            for y,ye in bounds(ts,1,oh+2,h):
                for x,xe in bounds(ts,2,ow+2,w):
                    live=tuple(t is not None and 0<=y*s+t[1]<h and 0<=x*s+t[2]<w for t in ts)
                    if not any(live):continue  # the device zero sweep owns these words
                    for yy,n_y in phases(y,ye):
                        for xx,n_x in phases(x,xe):
                            origins=tuple(base+t[0]+((s*yy+t[1])//up)*ys+((s*xx+t[2])//up)*xs
                                          if yes else -1 for t,yes in zip(ts,live))
                            at=(yy*(ow+2)+xx)*32+pair
                            axes=((b,bs,(oh+2)*(ow+2)*32),
                                  (n_y,step*ys,period*(ow+2)*32),(n_x,step*xs,period*32))
                            args=(src,src,dst,*origins,at,*(v for n,r,t in axes for v in (n,r*live[0],r*live[1],t)))
                            yield (0,0),AffineWords('a,'+','.join(map(str,args)))


@dataclass(frozen=True)
class CrossRasterWords:
    raster: object

    def sweeps(self):
        rows,logical,wp,sample,old,live,a,aa,ab,an,b,ba,bb,bn,_,*phase=self.raster.fields
        sizes=tuple(n//4 for n in self.raster.sizes)
        origin=phase[0] if phase else 0
        # Build at most one word run per owner boundary. A seam word can
        # use two different BOs; a 128-lane row never needs all three for one word.
        lanes=[(1,old,c) if c<live else (-1,0,0) for c in range(128)]
        for owner,stride,begin,target,n in ((0,a,aa,ab,an),(3,b,ba,bb,bn)):
            lanes[target:target+n]=[(owner,stride,begin+j) for j in range(n)]
        pairs=list(zip(lanes[::2],lanes[1::2]))
        runs=[]
        for at,pair in enumerate(pairs):
            if runs:
                start,count,basis=runs[-1]
                if all(x[:2]==y[:2] and (x[0]<0 or x[2]==y[2]+2*count)
                       for x,y in zip(pair,basis)):
                    runs[-1]=(start,count+1,basis)
                    continue
            runs.append((at,1,pair))

        def emit(first,rect,valid):
            spans=runs if valid else [(0,64,((-1,0,0),)*2)]
            for start,count,pair in spans:
                owners=tuple(x[0] for x in pair)
                bases=tuple(first*x[1]+x[2] if x[0]>=0 else -1 for x in pair)
                strides=tuple(x[1] for x in pair)
                axes=[(n,step*strides[0],step*strides[1],64*step) for n,step in rect]
                axes.append((count,2*int(owners[0]>=0),2*int(owners[1]>=0),1))
                values=(*(sizes[i] if i>=0 else 1 for i in owners),sizes[2],*bases,first*64+start,
                        *(x for axis in axes for x in axis))
                yield owners,AffineWords('a,'+','.join(map(str,values)))

        # A full sample band factors batch, grid row and grid column. At
        # most two partial samples border the live interval of a BO window.
        height=sample//wp
        end=origin+logical
        head=min(end,((origin+sample-1)//sample)*sample)
        full=(end-head)//sample
        if full:
            start=head-origin
            outer=((full,sample),)
            yield from emit(start,(*outer,(2,(height-1)*wp),(wp,1)),False)
            yield from emit(start+wp,(*outer,(height-2,wp),(2,wp-1)),False)
            yield from emit(start+wp+1,(*outer,(height-2,wp),(wp-2,1)),True)
        for lo,hi in ((origin,head),(head+full*sample,end)):
            if lo==hi:
                continue
            # Partition a partial sample into clipped horizontal bands. The
            # interval has at most two partial rows; interior whole rows
            # retain their regular height stride.
            base=lo//sample*sample
            for top,bottom,valid in ((0,1,False),(1,height-1,True),(height-1,height,False)):
                f,t=max(lo,base+top*wp),min(hi,base+bottom*wp)
                if f>=t:
                    continue
                whole=min(t,((f+wp-1)//wp)*wp)
                n=(t-whole)//wp
                def line(row,col,count,nrows):
                    if count<=0:
                        return
                    for x,y,live_col in ((0,1,False),(1,wp-1,valid),(wp-1,wp,False)):
                        a1,b1=max(x,col),min(y,col+count)
                        if a1<b1:
                            yield from emit(row+a1-origin,((nrows,wp),(b1-a1,1)),live_col)
                yield from line(f-f%wp,f%wp,whole-f,1)
                if n:
                    yield from line(whole,0,wp,n)
                stop=whole+n*wp
                yield from line(stop,0,t-stop,1)
        if logical<rows:
            yield from emit(logical,((rows-logical,1),),False)


@dataclass(frozen=True)
class QuadraticScatter:
    halfword_copy: str

    @property
    def geometry(self):
        return tuple(map(int,self.halfword_copy.split(',')[1:]))

    @property
    def key(self):
        return 'halfword_copy_'+self.halfword_copy.replace(',','_')

    @property
    def sizes(self):
        return (prod(self.geometry),)*3

    def __post_init__(self):
        from halfword_copy import FRAME
        rows,pitch=self.geometry
        if rows<1 or pitch<1 or pitch>DIM or max(self.sizes)>REGION//4 or pitch*4>FRAME:
            raise ValueError('quadratic scatter exceeds its word envelope')

    def boxes(self):
        from halfword_copy import FRAME
        rows,pitch=self.geometry
        # Take the largest divisor that fills the allocated input/output
        # frames without a short extra tail when possible. Ring stays at
        # depth one and the shim iteration field counts frame repeats.
        cap=min(FRAME//(4*pitch),DIM)
        full,tail=divmod(rows,cap)
        if tail and rows<=cap*ITER:
            divisor=next((n for n in range(min(rows,cap),1,-1) if rows%n==0),0)
            if divisor and rows//divisor<=ITER:
                cap=divisor
                full,tail=rows//cap,0
        for first in range(0,full,ITER):
            repeat=min(ITER,full-first)
            yield (0,0),(first*cap*pitch,)*3,((repeat,cap*pitch,cap*pitch,cap*pitch),(cap,0,0,0),(pitch,1,1,1))
        if tail:
            yield (0,0),(full*cap*pitch,)*3,((1,0,0,0),(tail,0,0,0),(pitch,1,1,1))


def emit_affine_words(program,dma,left,right,target,spec,complete,*,cross_args=None,marker=None,marker_offset=0):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS,lock_value_address
    from dma_program import DmaLocks
    from split_transfers import frame,output_depth,start_dispatch

    array=program.array
    columns=len(array.cores)
    ci,co=(program.placement.core.stage('halfword_copy').frame(n).offset for n in ('in','out'))
    mi,mp,mo=(program.placement.memory.stage('halfword_copy').frame(n).offset for n in ('in','previous','out'))
    program.select_engine('halfword_copy')
    for column in range(columns):
        for lid in (0,10): npu_write32(address=lock_value_address(column,1,lid),value=1)
    output_depth(array,1)
    packet=(0,PACKET_ROWS[0])
    sweeps=(((0,1),spec),) if cross_args is None else spec.sweeps()
    arguments=(left,right) if cross_args is None else cross_args
    if isinstance(spec,NchwRaster):
        boxes=[]
        for member,base in spec.members():
            tiles=tuple(member.tiles())
            boxes.extend(((0,0),((0,-1),(t[5],0,t[6]+base),()),t) for t in tiles)
            for lanes,(src0,src1,dst),shape in member.boxes(halo_only=bool(tiles)):
                boxes.append(((0,1),(lanes,(src0,src1,dst+base),shape),None))
    else:
        boxes=[(owners,box,None) for owners,sweep in sweeps for box in sweep.boxes()]

    def local_completion(active):
        # Intra-stage epochs only wake the active row-0 workers; the final
        # epoch's full-array barrier is `complete`.
        tasks,drains=[],[]
        for column in active:
            c,m,s=array.cores[column][0],array.memory[column],array.shims[column]
            ml=m.locks
            done=program.completed[column,0]
            wr=dma.configure(s,D.S2MM,0,[frame(marker,4,marker_offset)],issue_token=True)
            tasks+=[dma.configure(c.tile,D.MM2S,0,[frame(c.arena,4,co,DmaLocks(done,done,1,0))]),
                    dma.configure(m.tile,D.S2MM,0,[frame(m.arena,4,mo,DmaLocks(ml[2],ml[3]))]),
                    dma.configure(m.tile,D.MM2S,1,[frame(m.arena,4,mo,DmaLocks(ml[3],ml[2]))]),wr]
            drains.append(wr)
        dma.start(*tasks)
        dma.retire_drained(tasks,drains)

    phases={}
    for index,(owners,box,tile) in enumerate(boxes):
        lanes,offset,shape=box
        if marker is None:
            key=index
        elif tile:
            key=('tile',tile[:5])
        else:
            key=('box',owners,lanes,shape)
        phases.setdefault(key,[]).append((owners,box,tile))

    # One template per shape from the L1/1023-wrap, 64-iteration,
    # 20-bit-stride and 4×256 local ring cuts; bases alone use replay.
    # A phase's waves write disjoint destination boxes (tiles, halo and
    # zero sweeps): they are dealt to the row-0 workers of all columns,
    # each with its own memtile, shim and replayed shim chain.
    for index,waves in enumerate(phases.values()):
        if getattr(dma,'probe_fixed',False):
            waves=waves[:1]
        owners,(lanes,offset,shape),tile=waves[0]
        if tile:
            nb,nh,nx,t,nc,_,_=tile
            btotal,channels,h,w,_,_=spec.fields
            shape=((nb,channels*h*w//2,0,(h+2)*(w+2)*64),
                   (nh,0,0,(w+2)*64),(nx,0,0,t*64),(t*64,0,0,1))
        live=tuple(i for i in (0,1) if lanes[i]>=0)
        if not live and not tile:
            from dma_zero import emit_zero_waves
            dims=tuple((axis[0],axis[3] if axis[0]>1 else (0 if j==0 and len(shape)==4 else 1))
                       for j,axis in enumerate(shape))
            length=prod(n for n,_ in dims[-3:])
            repeat=shape[0][0]-1 if len(shape)==4 else 0
            # Zero-only boxes have disjoint destinations. Deal co-shaped
            # boxes to 8 shim sources without starting any worker.
            zero_waves=(tuple((col,DmaFrame(target,length,box[1][2],dimensions=dims),
                               repeat,length*4*(repeat+1)) for col,(_,box,_) in enumerate(waves[i:i+columns]))
                        for i in range(0,len(waves),columns))
            emit_zero_waves(program,dma,zero_waves)
            if marker is not None and index+1==len(phases):
                # The optional final stage receipt still needs a done credit
                # from every core, but no core produces zero payload.
                start_dispatch(array,lambda col,row:(0,)*16)
                complete()
            continue
        words=shape[-1][0]
        scatter=isinstance(spec,QuadraticScatter)
        rows=shape[-2][0] if scatter else 1
        frames=shape[0][0] if scatter else prod(axis[0] for axis in shape[:-1])
        length=words*rows*4
        ingress=(t*nc*2 if tile else length,rows*4 if scatter else length)
        slope=getattr(spec,'slope',None)
        params=(frames,words,*lanes,0,-1) if slope is None else (frames,words,*lanes,0,-2,slope if slope<1<<31 else slope-(1<<32))
        if scatter:
            params=(frames,words*rows,0,0,0,-3,rows,offset[2]//words,words)
        if tile:
            params=(frames,t,0,-1,0,-4,nc)
        owned=[waves[col::columns] for col in range(columns)]
        active=[col for col in range(columns) if owned[col]]
        def column_params(col):
            return (params[0]*len(owned[col]),*params[1:])
        last=index+1==len(phases)
        def ring(tile,direction,ch,*views):
            return dma.configure_ring(tile,direction,ch,views)
        def taps_for(base):
            taps={}
            for i in (*live,2):
                arg=target if i==2 else arguments[owners[i]]
                dims=tuple((axis[0],axis[i+1] if axis[0]>1 else (0 if j==0 and len(shape)==4 else 1))
                           for j,axis in enumerate(shape))
                if tile and i==0:
                    dims=((nb,channels*h*w//2 if nb>1 else 0),(nh*nx,t//2),(nc,h*w//2 if nc>1 else 1),(t//2,1))
                if scatter:
                    step=rows*words
                    dims=((frames,step if frames>1 else 0),(1,1),(rows,words),(1 if i==1 else words,1))
                taps[i]=DmaFrame(arg,prod(n for n,_ in dims[-3:]),base[i],dimensions=dims)
            return taps
        repeat=frames-1 if scatter else shape[0][0]-1 if len(shape)==4 else 0
        if not scatter and frames%4==0:
            from dma_program import ResidentDmaWave
            from halfword_copy_rows import row_rings
            visits=frames//4
            start_dispatch(array,lambda col,row:(visits*len(owned[col]),*params[1:]) if owned[col] else (0,)*17)
            rings={col:row_rings(program,dma,col,4,tuple(ingress[i] for i in live),length) for col in active}
            resident=ResidentDmaWave(dma)
            # Local ring capacity bounds each box; eight boxes per refill
            # use the same resident BDs when their full geometry matches.
            for k in range(max(len(owned[col]) for col in active)):
                specs,drains,participating=[],[],[]
                for col in active:
                    if k>=len(owned[col]):
                        continue
                    st=array.shims[col]
                    taps=taps_for(owned[col][k][1][1])
                    for r in rings[col]:
                        dma.queue_ring(r,visits)
                    for ch,i in enumerate(live):
                        specs.append((st,D.MM2S,ch,(taps[i],),repeat,False))
                    drains.append(len(specs))
                    specs.append((st,D.S2MM,0,(taps[2],),repeat,True))
                    participating.append(col)
                resident.launch(tuple(specs),tuple(drains))
                for col in participating:
                    for r in rings[col]:
                        dma.ring_progress(r,visits*(k+1))
            resident.finish()
            dma.free_synced(tuple(r for col in active for r in rings[col]))
            complete()
            continue
        if marker is None or last:
            start_dispatch(array,lambda col,row:column_params(col) if row==0 else (0,)*17)
        else:
            for col in active:
                for j,value in enumerate(column_params(col)): array.cores[col][0].parameters[j]=value
                npu_write32(address=lock_value_address(col,2,6),value=1)
        lanes_out={}
        for col in active:
            c,m,s=array.cores[col][0],array.memory[col],array.shims[col]
            ie,iff,_,_,oe,of,_=c.locks
            ml=m.locks
            rings=[ring(c.tile,D.MM2S,0,frame(c.arena,length,co,DmaLocks(of,oe))),
                   ring(m.tile,D.S2MM,0,frame(m.arena,length,mo,DmaLocks(ml[2],ml[3]))),
                   ring(m.tile,D.MM2S,1,frame(m.arena,length,mo,DmaLocks(ml[3],ml[2])))]
            paths=((mi,ml[0],ml[1]),(mp,ml[10],ml[11]))
            if live:
                rings.extend(ring(m.tile,D.S2MM,4+i,frame(m.arena,ingress[i],paths[i][0],DmaLocks(*paths[i][1:]))) for i in live)
                rings.extend((ring(m.tile,D.MM2S,0,*(frame(m.arena,ingress[i],paths[i][0],
                              DmaLocks(paths[i][2],paths[i][1]),packet=packet) for i in live)),
                              ring(c.tile,D.S2MM,0,*(frame(c.arena,ingress[i],ci,DmaLocks(ie,iff)) for i in live))))
            first_base=owned[col][0][1][1]
            taps=taps_for(first_base)
            rd=[dma.configure(s,D.MM2S,i,[taps[i]],repeat_count=repeat) for i in live]
            wr=dma.configure(s,D.S2MM,0,[taps[2]],repeat_count=repeat,issue_token=True)
            for r in rings: dma.queue_ring(r,frames)
            dma.start(wr,*rd)
            lanes_out[col]=(rings,rd,wr)
        for k in range(1,max(len(owned[col]) for col in active)):  # ≤4×256 local frames per refill
            for col in active:
                if k>=len(owned[col]):
                    continue
                rings,rd,wr=lanes_out[col]
                base=owned[col][k][1][1]
                dma.sync_shim_replay(wr)
                for r in rings:
                    dma.ring_progress(r,k*frames)
                    dma.queue_ring(r,frames)
                dma.replay_shim(wr,2,base[2]*4)
                for i,task in zip(live,rd):
                    dma.replay_shim(task,owners[i],base[i]*4)
        dma.retire_drained(tuple(x for col in active for x in (lanes_out[col][2],*lanes_out[col][1],*lanes_out[col][0])),
                           tuple(lanes_out[col][2] for col in active))
        if marker is None or last:
            complete()
        else:
            local_completion(active)
