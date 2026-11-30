"""Host-known regular rectangles; adaptive bin intervals are core runtime data."""
from dataclasses import dataclass
from dma_program import DmaFrame

CARRY_VALUES = 16 * 128  # each of the three fixed FP32 carry rows in Sweep
QUEUE_REPEAT = 256
SHIM_BDS = 16
SLICE_BANK = SHIM_BDS//2  # reserve the other half for the simultaneously live endpoint


@dataclass(frozen=True)
class AdaptiveSweep:
    sweep: str

    @property
    def fields(self):
        return tuple(int(v) for v in self.sweep.split('x'))

    def __post_init__(self):
        if len(self.fields) != 16 or any(v < 0 or v >= 1 << 63 for v in self.fields):
            raise ValueError('invalid adaptive sweep descriptor')
        n, c, ih, iw, oh, ow, mode, lanes, sb, sp, ss, so, db, dp, ds, do = self.fields
        if not all((n, c, ih, iw, oh, ow, lanes, sp, ss, dp, ds)) or mode > 3 or max(ih, iw, oh, ow) >= 1 << 31:
            raise ValueError('invalid adaptive sweep geometry')
        if (lanes != 1 if mode & 2 else lanes not in (64, 128)) or any(v % 4 for v in (sb, sp, ss, so, db, dp, ds, do)):
            raise ValueError('adaptive sweep requires aligned whole raster lanes')
        if c > lanes and not (so and do):
            raise ValueError('adaptive sweep requires complete channel planes')
        if self.strip_count >= 1 << 31:
            raise ValueError('adaptive sweep strip count exceeds worker ABI')

    @property
    def key(self):
        return 'adaptive_sweep_s' + self.sweep

    @property
    def dimensions(self):
        n, c, ih, iw, oh, ow, mode, lanes, *_ = self.fields
        sh, sw, dh, dw = (oh, ow, ih, iw) if mode & 1 else (ih, iw, oh, ow)
        return sh, sw, dh, dw, lanes * (4 if mode & 2 else 2)

    @property
    def extents(self):
        n, c, _, _, _, _, _, lanes, sb, sp, ss, so, db, dp, ds, do = self.fields
        sh, sw, dh, dw, pixel = self.dimensions
        plane = (c - 1) // lanes
        return (sb + (n - 1) * ss + plane * so + (sh - 1) * sp + sw * pixel,
                db + (n - 1) * ds + plane * do + (dh - 1) * dp + dw * pixel)

    @property
    def strip_width(self):
        return CARRY_VALUES//self.fields[7]

    @property
    def strip_count(self):
        n,c,_,_,_,_,_,lanes,*_=self.fields
        dw=self.dimensions[3]
        return n*((c+lanes-1)//lanes)*((dw+self.strip_width-1)//self.strip_width)

    def strips(self):
        n, c, ih, iw, oh, ow, mode, lanes, sb, sp, ss, so, db, dp, ds, do = self.fields
        sh, sw, dh, dw, pixel = self.dimensions
        # ceil(batch * channel-planes * dst-width / strip-width) strips (strip width = 2048 L1 carry values / lanes).
        for b in range(n):
            for p in range((c + lanes - 1) // lanes):
                for x0 in range(0,dw,self.strip_width):
                    width = min(self.strip_width,dw-x0)
                    sx0 = x0 * sw // dw
                    sx1 = ((x0 + width) * sw + dw - 1) // dw
                    source = Rect(sb + b * ss + p * so + sx0 * pixel, sp, pixel, sh, sx1 - sx0)
                    target = Rect(db + b * ds + p * do + x0 * pixel, dp, pixel, dh, width)
                    yield source, target, (0, ih, iw, oh, ow, x0, width, lanes, mode, sh, dh, sx1 - sx0, 1,
                                           min(lanes, c - p * lanes))


@dataclass(frozen=True)
class Rect:
    base: int
    pitch: int
    step: int
    height: int
    width: int

    def frames(self, data, first, count):
        """A bounded rectangle slice: head, complete rows, tail (≤3 BDs)."""
        # At most one head plus one tail partial row and one body run: the
        # body is one ND BD in field, or one BD per row past 2**20 words.
        if not 0 <= first < first + count <= self.height * self.width:
            raise ValueError('adaptive rectangle slice exceeds its declared raster')
        y, x = divmod(first, self.width)
        offset = self.base + y * self.pitch + x * self.step
        if x:
            head = min(count, self.width - x)
            yield DmaFrame(data, head * self.step, offset)
            count -= head
            y += 1
        rows, tail = divmod(count, self.width)
        if rows:
            offset = self.base + y * self.pitch
            if self.pitch == self.width * self.step:
                yield DmaFrame(data, rows * self.pitch, offset)
            elif self.pitch // 4 < 1 << 20:
                # Separate pixels so the inner word trip count stays bounded
                # even for 128 BF16 channels.
                yield DmaFrame(data, rows * self.width * self.step, offset,
                               dimensions=((rows, self.pitch), (self.width, self.step), (self.step, 1)))
            else:
                for i in range(rows):
                    yield DmaFrame(data, self.width * self.step, offset + i * self.pitch)
        if tail:
            yield DmaFrame(data, tail * self.step, self.base + (y + rows) * self.pitch)

    @property
    def count(self):
        return self.width * self.height


def blocks(source, result):
    """Drain credit precedes input. Feed up to the first source row whose
    completion can produce the drain's last result. One further drain wave
    may require no input (a source row can generate many identical outputs).
    """
    def limit(rect):
        # At most eight descriptors for the other live endpoint; each drain wave holds ceil(rect-pixels / 256).
        return min(QUEUE_REPEAT, rect.width * (SLICE_BANK-1)) if rect.pitch // 4 >= 1 << 20 else QUEUE_REPEAT

    src = 0
    # ceil(dst-pixels / drain limit) drain slices; each slice waits for its source rows only.
    for dst in range(0, result.count, limit(result)):
        n = min(limit(result), result.count - dst)
        y_end = (dst + n - 1) // result.width + 1
        row_end = (y_end * source.height + result.height - 1) // result.height
        src_end = row_end * source.width
        yield dst, n, range(src, src_end, limit(source)), src_end, limit(source)
        src = src_end
    if src != source.count:
        raise ValueError('adaptive sweep failed to cover its source rectangle')


def declare_sweep(source):
    import numpy as np
    from kernel_declarations import KernelSpec, declare_kernels

    return declare_kernels(source, {'input': np.ndarray[(9216,), np.dtype[np.int8]],
        'output': np.ndarray[(512,), np.dtype[np.int8]], 'state': np.ndarray[(25600,), np.dtype[np.int8]],
        'i32': np.int32}, {}, tuple(KernelSpec('adaptive_sweep_' + name, ('state', *args), ('-Oz','-DPOOL_SWEEP_ONLY'))
            for name, args in (('init', ('i32',)*9), ('begin', ()), ('end', ()),
                               ('pull', ('input',)), ('push', ('output',)))))


def emit_sweep_worker(binding, source, target, state, kernels):
    from aie.dialects import arith
    from aie.iron.controlflow import range_
    from aie.ir import IntegerType

    p = binding.parameters
    ih, iw, oh, ow, x0, width, lanes, mode, sh, dh, sw = (p[i] for i in range(1, 12))
    work = {name: kernels['adaptive_sweep_' + name] for name in ('init', 'begin', 'end', 'pull', 'push')}
    i32, i64 = (IntegerType.get_signless(n) for n in (32, 64))
    one = arith.constant(i64, 1)
    zero32=arith.constant(i32,0)
    one32=arith.constant(i32,1)
    for ordinal in range_(p[12]):
        # width=0 selects the raster-wide strip walker. Fixed-width waves
        # still pass their original per-sweep geometry in the same ABI.
        walk=arith.cmpi(arith.CmpIPredicate.eq,width,zero32)
        src_w=arith.select(arith.cmpi(arith.CmpIPredicate.ne,arith.andi(mode,one32),zero32),ow,iw)
        dst_w=arith.select(arith.cmpi(arith.CmpIPredicate.ne,arith.andi(mode,one32),zero32),iw,ow)
        limit=arith.divui(arith.constant(i32,CARRY_VALUES),lanes)
        strips=arith.addi(arith.divui(arith.subi(dst_w,one32),limit),one32)
        i=arith.index_cast(i32,ordinal)
        first=arith.muli(arith.remui(i,strips),limit)
        span=arith.minui(limit,arith.subi(dst_w,first))
        planes=arith.addi(arith.divui(arith.subi(p[13],one32),lanes),one32)
        plane=arith.remui(arith.divui(i,strips),planes)
        valid=arith.minui(lanes,arith.subi(p[13],arith.muli(plane,lanes)))
        src64,dst64=(arith.extui(i64,v) for v in (src_w,dst_w))
        begin=arith.divui(arith.muli(arith.extui(i64,first),src64),dst64)
        end=arith.addi(arith.divui(arith.subi(arith.muli(arith.extui(i64,arith.addi(first,span)),src64),one),dst64),one)
        span=arith.select(walk,span,width)
        sw=arith.select(walk,arith.trunci(i32,arith.subi(end,begin)),p[11])
        work['init'](state,ih,iw,oh,ow,arith.select(walk,first,x0),span,lanes,mode,arith.select(walk,valid,p[13]))
        src_h, dst_h = arith.extui(i64, sh), arith.extui(i64, dh)
        for sy in range_(sh):
            work['begin'](state)
            for _ in range_(sw):
                value = source.acquire(1)
                work['pull'](state, value)
                source.release(1)
            y = arith.index_cast(i64, sy)
            end = arith.divui(arith.muli(arith.addi(y, one), dst_h), src_h)
            start = arith.divui(arith.muli(y, dst_h), src_h)
            for _ in range_(arith.trunci(i32, arith.subi(end, start))):
                for _ in range_(span):
                    out = target.acquire(1)
                    work['push'](state, out)
                    target.release(1)
            work['end'](state)


def emit_counted_row_groups(program,dma,source,target,spec,complete,*,by_plane,rows,first,groups,strip):
    """Independent plane/sample sweeps with equal row counts per phase."""
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from column_workers import column_workers
    from dma_program import DmaLocks, ResidentDmaWave
    from split_transfers import frame, output_depth, start_dispatch

    n,c,_,_,_,_,_,lanes,sb,sp,ss,so,db,dp,ds,do = spec.fields
    sh,_,dh,_,pixel=spec.dimensions
    x0,dw,sx0,sw=strip
    sb+=sx0*pixel
    db+=x0*pixel
    planes=c//lanes
    workers=column_workers(groups,n) if by_plane else column_workers(planes,groups)
    _,_,params=next(spec.strips())
    params=(*params[:5],x0,dw,*params[7:11],sw,*params[12:])
    array=program.array
    cs,ms=(getattr(program.placement,place).stage('adaptive_sweep') for place in ('core','memory'))
    ci,co=(cs.frame(k).slot_offset(0) for k in ('in','out'))
    mi,mo=(ms.frame(k).slot_offset(0) for k in ('in','out'))
    assert min(ms.frame(k).frame.frame_bytes for k in ('in','out'))>=rows*pixel
    # A pitched sheet is split at the 64-row shim iteration field. All
    # chunks fit one four-entry queue; local rings still count whole sheets.
    row_chunks=(max(sh,dh)+63)//64
    quota=min(4//row_chunks,4*QUEUE_REPEAT//max(sh*sw,dh*dw))
    assert quota
    output_depth(array,1)
    start_dispatch(array,lambda col,row:(*params[:12],len(workers[col][0])*len(workers[col][1]),lanes)
                   if col<len(workers) and row<rows else (*params[:12],0,lanes))
    rings=[]
    for col in range(len(workers)):
        mt=array.memory[col]
        ml=mt.locks
        npu_write32(address=lock_value_address(col,1,0),value=1)
        input_legs=[dma.configure_ring(mt.tile,D.S2MM,4,[frame(mt.arena,rows*pixel,mi,DmaLocks(ml[0],ml[1],1,rows))]),
                    dma.configure_ring(mt.tile,D.MM2S,0,[frame(mt.arena,pixel,mi+r*pixel,
                        DmaLocks(ml[1],ml[0],1,int(r+1==rows)),packet=(0,PACKET_ROWS[r])) for r in range(rows)])]
        output_legs=[]
        for r,core in enumerate(array.cores[col][:rows]):
            ie,iff,_,_,oe,of,_=core.locks
            npu_write32(address=lock_value_address(col,r+2,0),value=1)
            input_legs.append(dma.configure_ring(core.tile,D.S2MM,0,[frame(core.arena,pixel,ci,DmaLocks(ie,iff))]))
            output_legs.extend((dma.configure_ring(core.tile,D.MM2S,0,[frame(core.arena,pixel,co,DmaLocks(of,oe))]),
                                dma.configure_ring(mt.tile,D.S2MM,r,[frame(mt.arena,pixel,mo+r*pixel,DmaLocks(ml[2+2*r],ml[3+2*r]))])))
        output_legs.append(dma.configure_ring(mt.tile,D.MM2S,1,[frame(mt.arena,pixel,mo+r*pixel,
                               DmaLocks(ml[3+2*r],ml[2+2*r])) for r in range(rows)]))
        rings.append((input_legs,output_legs))
    sheets=tuple(tuple((first+p*rows,b) if by_plane else (p,first+b*rows) for p in ps for b in bs)
                 for ps,bs in workers)
    resident=ResidentDmaWave(dma)
    for i in range(0,max(map(len,sheets)),quota):
        specs,terminal,active=[],[],[]
        for col,jobs in enumerate(sheets):
            visit=jobs[i:i+quota]
            if not visit:
                continue
            shim=array.shims[col]
            for p,b in visit:
                src_step,dst_step=(so,do) if by_plane else (ss,ds)
                for arg,height,width,pitch,step,base,direction in (
                        (source,sh,sw,sp,src_step,sb+b*ss+p*so,D.MM2S),
                        (target,dh,dw,dp,dst_step,db+b*ds+p*do,D.S2MM)):
                    for y in range(0,height,64):
                        count=min(64,height-y)
                        bd=frame(arg,rows*width*pixel,base+y*pitch,
                                 dims=((count,pitch),(width,pixel),(rows,step or 4),(pixel,1)))
                        token=direction==D.S2MM
                        if token:terminal.append(len(specs))
                        specs.append((shim,direction,0,(bd,),count-1,token))
            for legs,count in zip(rings[col],(len(visit)*sh*sw,len(visit)*dh*dw),strict=True):
                for ring in legs:
                    dma.queue_ring(ring,count)
            active.append((col,i+len(visit)))
        resident.launch(tuple(specs),tuple(terminal))
        for col,end in active:
            for legs,count in zip(rings[col],(end*sh*sw,end*dh*dw),strict=True):
                for ring in legs:
                    dma.ring_progress(ring,count)
    resident.finish()
    complete(tuple(r for pair in rings for legs in pair for r in legs))


def emit_sweep(program, dma, source, target, spec, complete):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address
    from dma_program import DmaLocks
    from split_transfers import frame, output_depth, start_dispatch

    program.select_engine('adaptive_sweep')
    array = program.array
    cb, mb, shim = array.cores[0][0], array.memory[0], array.shims[0]
    cs, ms = (getattr(program.placement, place).stage('adaptive_sweep') for place in ('core', 'memory'))
    ci, co = (cs.frame(f).slot_offset(0) for f in ('in', 'out'))
    mi, mo = (ms.frame(f).slot_offset(0) for f in ('in', 'out'))
    pixel = spec.dimensions[-1]
    def ring(tile, direction, channel, arena, offset, locks, packet=None):
        return dma.configure_ring(tile, direction, channel, [frame(arena, pixel, offset, locks, packet=packet)])

    def routes(column=0):
        cb, mb = array.cores[column][0], array.memory[column]
        ie, iff, _, _, oe, of, _ = cb.locks
        ml = mb.locks
        return (
            (ring(mb.tile,D.S2MM,4,mb.arena,mi,DmaLocks(ml[0],ml[1])),
             ring(mb.tile,D.MM2S,0,mb.arena,mi,DmaLocks(ml[1],ml[0]),(0,PACKET_ROWS[0])),
             ring(cb.tile,D.S2MM,0,cb.arena,ci,DmaLocks(ie,iff))),
            (ring(cb.tile,D.MM2S,0,cb.arena,co,DmaLocks(of,oe)),
             ring(mb.tile,D.S2MM,0,mb.arena,mo,DmaLocks(ml[2],ml[3])),
             ring(mb.tile,D.MM2S,1,mb.arena,mo,DmaLocks(ml[3],ml[2]))))

    n,c,_,_,_,_,mode,lanes,sb,sp,ss,so,db,dp,ds,do = spec.fields
    sh,sw,dh,dw,_ = spec.dimensions
    # Fast routes below cover full-width sweeps. The general strip walker
    # does not inherit their iteration or queue bound.
    planar = bool(mode&2) and (sp,ss,so,dp,ds,do)==(sw*pixel,c*sh*sw*pixel,sh*sw*pixel,
                                                   dw*pixel,c*dh*dw*pixel,dh*dw*pixel)
    one_plane = c<=lanes and max(ss,ds) < 4*(1<<20) and max(sh,sw,dh,dw)<=1023
    planes=(c+lanes-1)//lanes
    # Plane, row and contiguous row words occupy the three counted axes;
    # batch fits the fourth (iteration) axis in whole-sample queue waves.
    counted_planes = (not planar and c>lanes and c%lanes==0 and max(planes,sh,dh,sw*pixel//4,dw*pixel//4)<=1023
                      and max(ss,ds,so,do,sp,dp)<4*(1<<20))
    sample_wave=min(64,4*QUEUE_REPEAT//(planes*max(sh*sw,dh*dw)))
    # Planar Float owns one full word per plane; it is equally safe to
    # group with independent workers when its counted axes fit.
    groupable=c%lanes==0
    def strip_shape(x):
        width=min(spec.strip_width,dw-x)
        src=x*sw//dw
        end=((x+width)*sw+dw-1)//dw
        return x,width,src,end-src
    strips=range(0,dw,spec.strip_width)
    def counted(strip):
        _,dst,_,src=strip
        return max(sh*src,dh*dst)<=4*QUEUE_REPEAT and max(src,dst)<=1023
    if (groupable and max(sh,dh)<=4*64 and max(sp,dp,so,do,ss,ds)<4*(1<<20)
            and all(counted(strip_shape(x)) for x in strips)):
        # Pick the axis with the greater number of full four-row groups.
        # A short residue is a separate 2/1-row phase, never an unequal
        # count inside a column. Singleton geometry naturally idles rows.
        by_plane=((planes//4*n,planes) >= (planes*(n//4),n))
        count=planes if by_plane else n
        for x in strips:
            first=0
            for rows in (4,2,1):
                groups=(count-first)//rows
                if groups:
                    emit_counted_row_groups(program,dma,source,target,spec,complete,
                                            by_plane=by_plane,rows=rows,first=first,groups=groups,
                                            strip=strip_shape(x))
                    first+=rows*groups
        return
    if dw<=spec.strip_width and counted_planes and sample_wave:
        from column_workers import column_workers
        from dma_program import ResidentDmaWave
        # (sample, plane) sweeps are independent: each column's row-0 worker
        # sweeps a disjoint (plane range x batch range) through its own path.
        # Whole planes only (c%lanes==0), so each worker's channel count is
        # its plane count times lanes and every lane is valid.
        workers=column_workers(planes,n)
        _,_,params=next(spec.strips())
        def worker_params(col,row):
            if row or col>=len(workers):
                return (*params[:12],0,lanes)
            ps,bs=workers[col]
            return (*params[:12],len(bs)*len(ps),len(ps)*lanes)
        output_depth(array,1)
        for w in range(len(workers)):
            npu_write32(address=lock_value_address(w,1,0),value=1)
            npu_write32(address=lock_value_address(w,2,0),value=1)
        start_dispatch(array,worker_params)
        legs=[routes(w) for w in range(len(workers))]
        resident=ResidentDmaWave(dma)
        done=[0]*len(workers)
        # Aligned waves: ceil(max worker batch / min(64 outer iterations,
        # floor(4x256 / pixels per sample))); every column fenced together.
        for first in range(0,max(len(bs) for _,bs in workers),sample_wave):
            specs,terminal,active=[],[],[]
            for w,(ps,bs) in enumerate(workers):
                count=min(sample_wave,len(bs)-first)
                if count<=0:
                    continue
                b0,p0,np_=bs.start+first,ps.start,len(ps)
                rd=frame(source,np_*sh*sw*pixel,sb+b0*ss+p0*so,
                         dims=((count,ss),(np_,so),(sh,sp),(sw*pixel,1)))
                wr=frame(target,np_*dh*dw*pixel,db+b0*ds+p0*do,
                         dims=((count,ds),(np_,do),(dh,dp),(dw*pixel,1)))
                inputs,outputs=legs[w]
                for r in inputs: dma.queue_ring(r,count*np_*sh*sw)
                for r in outputs: dma.queue_ring(r,count*np_*dh*dw)
                terminal.append(len(specs))
                specs+=[(array.shims[w],D.S2MM,0,(wr,),count-1,True),
                        (array.shims[w],D.MM2S,0,(rd,),count-1,False)]
                active.append((w,count,np_))
            resident.launch(tuple(specs),tuple(terminal))
            for w,count,np_ in active:
                done[w]+=count
                inputs,outputs=legs[w]
                for r in inputs: dma.ring_progress(r,done[w]*np_*sh*sw)
                for r in outputs: dma.ring_progress(r,done[w]*np_*dh*dw)
        resident.finish()
        complete(tuple(r for inputs,outputs in legs for r in (*inputs,*outputs)))
        return
    wave = (4*QUEUE_REPEAT)//max(sh*sw,dh*dw)
    if dw<=spec.strip_width and wave and (planar or one_plane):
        from dma_program import ResidentDmaWave
        total=n*c if planar else n
        # ceil(total / min(64 shim iterations, floor(4x256 / pixels per plane))).
        wave=wave if planar else min(wave,64)
        _,_,params=next(spec.strips())
        params=(*params[:12],total,params[13])
        output_depth(array,1)
        npu_write32(address=lock_value_address(0,1,0),value=1)
        npu_write32(address=lock_value_address(0,2,0),value=1)
        start_dispatch(array,lambda col,row:params if col==row==0 else (0,)*14)
        inputs,outputs=routes()
        def transfer(arg,base,pitch,stride,height,width,k,count):
            length=height*width*pixel
            if planar:
                return frame(arg,count*length,base+k*length),0
            dims=((count,stride),(height,pitch),(width,pixel),(pixel,1))
            return frame(arg,length,base+k*stride,dims=dims),count-1
        resident=ResidentDmaWave(dma)
        for first in range(0,total,wave):
            count=min(wave,total-first)
            rd,rr=transfer(source,sb,sp,ss,sh,sw,first,count)
            wr,wr_repeat=transfer(target,db,dp,ds,dh,dw,first,count)
            for r in inputs: dma.queue_ring(r,count*sh*sw)
            for r in outputs: dma.queue_ring(r,count*dh*dw)
            resident.launch(((shim,D.S2MM,0,(wr,),wr_repeat,True),
                             (shim,D.MM2S,0,(rd,),rr,False)),(0,))
            for r in inputs: dma.ring_progress(r,(first+count)*sh*sw)
            for r in outputs: dma.ring_progress(r,(first+count)*dh*dw)
        resident.finish()
        complete((*inputs,*outputs))
        return

    # Only the DDR rectangle moves between strips. Keep the local transport
    # live and derive the identical strip sequence from one worker dispatch.
    _,_,params=next(spec.strips())
    params=(*params[:6],0,*params[7:12],spec.strip_count,c)
    output_depth(array,1)
    npu_write32(address=lock_value_address(0,1,0),value=1)
    npu_write32(address=lock_value_address(0,2,0),value=1)
    start_dispatch(array,lambda col,row:params if col==row==0 else (0,)*14)
    inputs,outputs=routes()
    if (dw<=spec.strip_width and max(sh*sw,dh*dw)<=QUEUE_REPEAT and
            max(sp,dp)<4*(1<<20)):
        from itertools import islice
        from dma_program import ResidentDmaWave
        resident=ResidentDmaWave(dma)
        # Full rectangles chained up to 16 BDs and 4x256 pixels: ceil(strips / min(8, floor(4x256 / pixels))).
        src_pixels,dst_pixels=sh*sw,dh*dw
        per_wave=min(16//2,4*QUEUE_REPEAT//max(src_pixels,dst_pixels))
        strips=iter(spec.strips())
        total=0
        while group:=tuple(islice(strips,per_wave)):
            nr=len(group)*src_pixels
            nw=len(group)*dst_pixels
            for r in inputs: dma.queue_ring(r,nr)
            for r in outputs: dma.queue_ring(r,nw)
            rd=tuple(f for src,_,_ in group for f in src.frames(source,0,src.count))
            wr=tuple(f for _,dst,_ in group for f in dst.frames(target,0,dst.count))
            resident.launch(((shim,D.S2MM,0,wr,0,True),(shim,D.MM2S,0,rd,0,False)),(0,))
            total+=len(group)
            for r in inputs: dma.ring_progress(r,total*src_pixels)
            for r in outputs: dma.ring_progress(r,total*dst_pixels)
        resident.finish()
        complete((*inputs,*outputs))
        return
    from dma_program import ResidentDmaWave
    read=ResidentDmaWave(dma)
    write=ResidentDmaWave(dma)
    read_total=write_total=0
    # L1 carry capacity bounds strip width (2048 values / lanes); drain slices use <=256 pixels per queue entry.
    for src,dst,_ in spec.strips():  # ceil(batch * planes * dst-width / strip-width) strips.
        for first, n, feed, end, limit in blocks(src, dst):  # ceil(slice-pixels / 256 queue repeats) drain waves.
            for r in outputs:
                dma.queue_ring(r, n)
            # At an out-of-field stride the chain is linear. One checked
            # length write per changed fragment, at most eight per endpoint.
            write.launch(((shim,D.S2MM,0,tuple(dst.frames(target,first,n)),0,True),),(0,),
                         synchronize=False,update_linear_lengths=dst.pitch//4>=1<<20,
                         linear_bank=SLICE_BANK if dst.pitch//4>=1<<20 else 0)
            for at in feed:
                count = min(limit, end - at)
                for r in inputs:
                    dma.queue_ring(r, count)
                read.launch(((shim,D.MM2S,0,tuple(src.frames(source,at,count)),0,True),),(0,),
                            update_linear_lengths=src.pitch//4>=1<<20,
                            linear_bank=SLICE_BANK if src.pitch//4>=1<<20 else 0)
                # One memtile frame, one core frame, and one in transit.
                for r in inputs:
                    dma.ring_progress(r,read_total+max(0,at+count-3))
            write.fence()
            for r in outputs:
                dma.ring_progress(r,write_total+first+n)
        read_total+=src.count
        write_total+=dst.count
        for r in inputs: dma.ring_progress(r,read_total)
    read.finish(); write.finish()
    complete((*inputs,*outputs))
