"""On-core BF16 max-pool stripes for the shared image topology."""
from dataclasses import dataclass
from pathlib import Path

from stage_storage import FrameStorage, StageStorage, StorageType

NAME = 'max_pool_stripe'
# Match max_pool_stripe.h: half of L1 is carry; the other half
# accommodates two BF16+i64 row groups and dispatch/stack/alignment.
CORE_DATA_BYTES = 64 * 1024
CARRY = CORE_DATA_BYTES // 2
ROW_SHARE = (CORE_DATA_BYTES - CARRY) // (2 * (1 + 8 // 2))
ROW = 1 << (ROW_SHARE.bit_length() - 1)
INDEX = ROW * (8 // 2)
# Stages reuse the memtile arena after a drain barrier. The two ingress
# slots coexist with the staged sheet and reserve their bytes first.
SHEET_BYTES = 512 * 1024 - ROW - INDEX
# Each tensor port binds one contiguous BO. The native address patcher
# advances within that BO across its 256 MiB segments. Only multi-target
# ports are constrained to one segment per target.
PORT_BYTES = 1 << 30
PARAMETERS = 20
AFFINE_RELU = 8
COEFFICIENT_HALF_CHANNELS = 64
COEFFICIENT_HALF_BYTES = 4096


def stripe_lane_count(ih,iw,oh,ow,kh,sy,dh,backward,physical):
    from math import gcd

    span=(kh-1)*dh
    retained=min(oh,span//sy+1) if backward else min(ih,span+1)
    ingress=2*(ow if backward else iw)
    egress=2*iw if backward else 10*ow
    carry=retained*(10*ow if backward else 2*iw)
    common=gcd(*physical)
    maximum=min(ROW//ingress,(ROW+INDEX)//egress,(CARRY-128)//carry,
                INDEX//(8*ow) if backward else SHEET_BYTES//egress,common)
    # BF16 DMA is word-aligned, packed forward i64 and backward carry
    # slots are double-word aligned. A slab cannot cross a physical plane.
    alignment=4 if ow%2 else 2
    return next((n for n in range(maximum,alignment-1,-1) if n%alignment==0 and common%n==0),0)


@dataclass(frozen=True)
class StripeStream:
    stripe: str

    def __post_init__(self):
        if len(self.fields) not in (27,28):
            raise ValueError('max_pool stripe needs geometry and three raster layouts')
        batch,channels,ih,iw,oh,ow,kh,kw,sy,sx,ph,pw,dh,dw,back=self.fields[:15]
        if (min(batch,channels,ih,iw,oh,ow,kh,kw,sy,sx,dh,dw)<1 or min(ph,pw)<0 or
                back not in (0,1,2,4,AFFINE_RELU) or not self.lanes or max(iw,ow)>1023):
            raise ValueError('max_pool geometry does not fit the on-core stripe')
        if (back==AFFINE_RELU) != (len(self.fields)==28) or (back==AFFINE_RELU and self.coefficient_width not in (64,128)):
            raise ValueError('invalid stripe coefficient bank width')
        if back==AFFINE_RELU:
            from max_pool_stripe_dma import RING_VISITS
            if self.coefficient_banks > RING_VISITS:
                raise ValueError('max_pool coefficient banks exceed standing DMA queue capacity')
        if back==4 and (iw%2 or ih*iw*2>1<<22 or self.fields[15:19]!=(0,0,0,0)):
            raise ValueError('compact pool source requires word-aligned rows and a 20-bit word plane stride')
        if max(k*d+s*n+p for k,d,s,n,p in ((kh,dh,sy,oh,ph),(kw,dw,sx,ow,pw)))>=2**31:
            raise ValueError('max_pool geometry exceeds signed core coordinates')
        if any(not 0<n<=PORT_BYTES for n in self.extents):
            raise ValueError('max_pool stripe exceeds the 1 GiB contiguous DDR port bound')

    @property
    def fields(self): return tuple(map(int,self.stripe.split('x')))

    @property
    def key(self): return NAME+'_'+self.stripe

    @property
    def coefficient_width(self): return self.fields[27] if len(self.fields)==28 else 0

    @property
    def coefficient_banks(self):
        width=self.coefficient_width
        return (self.fields[1]+width-1)//width if width else 0

    @property
    def coefficient_bytes(self): return self.coefficient_width//COEFFICIENT_HALF_CHANNELS*COEFFICIENT_HALF_BYTES

    @property
    def lanes(self):
        _,channels,ih,iw,oh,ow,kh,_,sy,_,_,_,dh,_,mode=self.fields[:15]
        pixels=self.fields[17:27:4]
        elements=(2,8,2)
        if mode==4:
            pixels,elements=pixels[1:],elements[1:]
        if any(p<=0 or p%e for p,e in zip(pixels,elements,strict=True)):return 0
        physical=tuple(p//e for p,e in zip(pixels,elements,strict=True))
        if mode==4: physical+=(channels,)  # compact slabs have no padded tail
        if self.coefficient_width: physical+=(self.coefficient_width,COEFFICIENT_HALF_CHANNELS)
        return stripe_lane_count(ih,iw,oh,ow,kh,sy,dh,mode&1,physical)

    def group_lanes(self):
        from math import gcd
        channels, _, _, _, ow = self.fields[1:6]
        physical = [p//e for p,e in zip(self.fields[17:27:4],(2,8,2)) if p]
        if self.fields[14]==4:
            physical.append(channels)
        quantum = 4 if ow%2 else 2
        common = gcd(*physical)
        lanes = gcd(self.lanes,common//4) if common%4==0 else 0
        # Compact NCHW has no padding past C and cannot feed an incomplete
        # lane frame; row-raster planes can feed a padded final lane frame.
        if lanes < quantum or lanes % quantum or (self.fields[14]==4 and channels%lanes!=0):
            return 0
        # Wide slabs that leave rows idle can be subdivided without changing
        # any channel's pool/reduction order. Preserve the physical plane.
        bank = min(channels, self.coefficient_width) if self.coefficient_width else channels
        while -(-bank//lanes) < 4 and lanes % (2 * quantum) == 0:
            lanes //= 2
        return lanes

    def rectangles(self, lanes=None):
        from max_pool_stripe_transport import CompactStripeInput, StripeRect
        batch,channels,ih,iw,oh,ow,*_=self.fields[:15]
        backward=bool(self.fields[14]&1)
        shape=((oh,ow),(oh,ow),(ih,iw)) if backward else ((ih,iw),(oh,ow),(oh,ow))
        params=self.fields[15:]
        lanes=self.lanes if lanes is None else lanes
        slabs=(channels+lanes-1)//lanes
        # One sheet per capacity-selected channel slab and batch element.
        for slab in range(slabs):
            for b in range(batch):
                rects=[]
                for j,(h,w) in enumerate(shape):
                    if j==0 and self.fields[14]==4:
                        plane=2*h*w
                        rects.append(CompactStripeInput((b*channels+slab*lanes)*plane,h,w,lanes,channels*plane))
                        continue
                    base,pitch,pixel,plane=params[j*4:j*4+4]
                    element=(2,8,2)[j]
                    physical=pixel//element
                    if physical%lanes or not physical or min(base,pitch,pixel,plane)<0:
                        raise ValueError('invalid max_pool channel-plane layout')
                    at=base+(slab*lanes//physical)*plane+(slab*lanes%physical)*element+b*(h+2)*pitch
                    rects.append(StripeRect(at,h,w,pitch,pixel,element*lanes))
                yield tuple(rects)

    @property
    def extents(self):
        # Every rectangle advances monotonically by plane and batch.
        # Use final addresses, rather than per-pixel enumeration.
        batch,channels,ih,iw,oh,ow,*_=self.fields[:15]
        lanes=self.lanes
        slabs=(channels+lanes-1)//lanes
        backward=bool(self.fields[14]&1)
        shape=((oh,ow),(oh,ow),(ih,iw)) if backward else ((ih,iw),(oh,ow),(oh,ow))
        params=self.fields[15:]
        ends=[]
        for j,(h,w) in enumerate(shape):
            if j==0 and self.fields[14]==4:
                ends.append(2*batch*channels*h*w)
                continue
            base,pitch,pixel,plane=params[j*4:j*4+4]
            element=(2,8,2)[j]
            physical=pixel//element
            if physical%lanes or not physical or min(base,pitch,pixel,plane)<0:
                raise ValueError('invalid max_pool channel-plane layout')
            slab=(slabs-1)*lanes
            at=base+(slab//physical)*plane+(slab%physical)*element+(batch-1)*(h+2)*pitch
            ends.append(at+(h-1)*pitch+(w-1)*pixel+element*lanes)
        return tuple(ends)


def stripe_workers(slabs, batch, affine, columns=8):
    """Independent sheet rectangles (slab range x batch range), one per column.

    BN-affine coefficient banks are broadcast in slab order to every core,
    so affine workers split the batch only and step through the slabs together.
    """
    from column_workers import column_workers
    return column_workers(slabs, batch, split_items=not affine, columns=columns)


def emit_stripe(program,dma,src,indices,out,spec,complete,coefficients=None):
    from max_pool_stripe_dma import emit_stripe_dma
    from split_transfers import start_dispatch
    batch,channels,ih,iw,oh,ow,kh,kw,sy,sx,ph,pw,dh,dw,back=spec.fields[:15]
    span=(kh-1)*dh
    end=(lambda y:min(oh,(y+ph)//sy+1)) if back&1 else (lambda y:min(ih,y*sy-ph+span+1))
    program.select_engine(NAME)
    geometry=(ih,iw,oh,ow,kh,kw,sy,sx,ph,pw,dh,dw,back,channels)
    # Per-group channel slabs never cross an operand plane. Reduce lanes
    # when needed so a full physical plane can feed four independent rows.
    from max_pool_stripe_rows import grouped_rect, emit_grouped_rows
    group_lanes=spec.group_lanes()
    output_rows=ih if back&1 else oh
    read_rows=end(output_rows-1)
    affine = spec.coefficient_width
    if (group_lanes and (not affine or coefficients is not None) and output_rows%2==0
            and output_rows<=(1023 if back&1 else 64) and 0<read_rows<=1023):
        lanes=group_lanes
        rectangles=tuple(spec.rectangles(lanes))
        slabs=-(-channels//lanes)
        bank_slabs=affine//lanes if affine else slabs
        for bank, first in enumerate(range(0, slabs, bank_slabs)):
            limit=min(first+bank_slabs, slabs)
            coefficient=(coefficients,spec.coefficient_bytes,bank) if affine else None
            # Never combine slabs on different physical coefficient banks.
            # The final at-most-three slabs use a 2/1-row tail.
            for rows in (4,2,1):
                groups=(limit-first)//rows
                if not groups:
                    continue
                workers=stripe_workers(groups,batch,False)
                columns=tuple(tuple(tuple(grouped_rect(r,rows) for r in rectangles[(first+rows*s)*batch+b])
                                    for s in ss for b in bs) for ss,bs in workers)

                def grouped_args(col,row):
                    if col<len(workers) and row<rows:
                        ss,bs=workers[col]
                        return (len(ss)*len(bs),*geometry,len(bs),lanes,affine,first+rows*ss.start+row,rows)
                    # Idle workers receive one bank, regardless of the global C.
                    return (0,*geometry[:-1],affine or channels,1,lanes,affine,0,rows)

                start_dispatch(program.array,grouped_args)
                emit_grouped_rows(program,dma,src,indices,out,columns,rows,backward=bool(back&1),read_rows=read_rows,
                                  complete=complete,coefficient=coefficient)
                first+=groups*rows
        return
    sheets=iter(spec.rectangles())
    source,index,result=next(sheets)
    from itertools import chain
    started=((source,result,index),)
    # The last slab may be partial. Pass the logical channel count; the
    # worker derives its valid lane count from the sheet ordinal.
    lanes=spec.lanes
    slabs=(channels+lanes-1)//lanes
    workers=stripe_workers(slabs,batch,bool(spec.coefficient_width))
    def worker_args(col,row):
        # Row 0 of column `col` owns worker `col`; every other core only
        # drains broadcast coefficient banks (p[0]==0).
        if row==0 and col<len(workers):
            s,b=workers[col]
            return (len(s)*len(b),*geometry,len(b),lanes,spec.coefficient_width,s.start,1)
        return (0,*geometry,1,lanes,spec.coefficient_width,0,1)
    emit_stripe_dma(program.array,program.placement,dma,source,result,index,(src,indices,out),end,
                    backward=bool(back&1),complete=complete,batch=batch,workers=workers,
                    start=lambda: start_dispatch(program.array,worker_args),
                    sheets=chain(started,((a,c,b) for a,b,c in sheets)),
                    coefficients=(coefficients,spec.coefficient_bytes,spec.coefficient_banks,spec.coefficient_width//lanes)
                                 if coefficients is not None else None)


def stripe_storage(name, carry):
    frames = [FrameStorage('in',(ROW,),StorageType.BYTE),
              FrameStorage('indices',(INDEX,),StorageType.BYTE),
              FrameStorage('out',(ROW+INDEX if carry else SHEET_BYTES,),StorageType.BYTE)]
    if carry:
        frames.append(FrameStorage('carry',(CARRY,),StorageType.BYTE))
    return StageStorage(name,tuple(frames),2048 if carry else 0)


def stripe_kernel_specs(include):
    from kernel_declarations import KernelSpec
    return tuple(KernelSpec(NAME+'_'+symbol,args,('-Oz',f'-I{include}')) for symbol,args in (
        ('init',('carry',)+('i32',)*15), ('push_forward',('carry','input')),
        ('push_affine',('carry','input','indices','i32')),
        ('push_backward',('carry','input','indices')), ('forward_packed',('carry','i32','output')),
        ('backward',('carry','i32','output'))))


def declare_stripe_kernels(types, include):
    from dataclasses import replace
    from kernel_declarations import declare_kernels

    specs = stripe_kernel_specs(include)
    packed, gather = NAME+'_forward_packed', NAME+'_backward'
    # Only row compute benefits from -O2; keep init and carry pushes at -Oz
    # so the linked row worker remains below the 16 KiB program limit.
    other = tuple(replace(s, flags=(*s.flags, '-DMAX_POOL_STRIPE_NO_FORWARD', '-DMAX_POOL_STRIPE_NO_BACKWARD'))
                  for s in specs if s.symbol not in (packed, gather))
    source = Path(__file__)
    kernels = declare_kernels(source.with_name('max_pool_stripe_kernel.cc'), types, {}, other)
    for symbol, basename in ((packed,'forward'),(gather,'backward')):
        body = tuple(replace(s, flags=('-O2', f'-I{include}')) for s in specs if s.symbol == symbol)
        kernels.update(declare_kernels(source.with_name(f'max_pool_stripe_{basename}.cc'), types, {}, body))
    return kernels


def max_pool_stripe_engine():
    from shared_program import ImageEngine, PreparedEngine

    def prepare():
        import numpy as np
        from aie.iron.controlflow import range_
        from aie.dialects import arith, scf
        from aie.ir import IntegerType, InsertionPoint
        from arena_port import ArenaPort, frame_view

        def array(n):
            return np.ndarray[(n,),np.dtype[np.int8]]

        import aie
        include = Path(aie.__file__).resolve().parents[2] / 'include' / 'aie_kernels'
        kernels = declare_stripe_kernels(
            dict(input=array(ROW), indices=array(INDEX), output=array(ROW+INDEX), carry=array(CARRY), i32=np.int32), include)
        for kernel in kernels.values():
            kernel.resolve()

        def bind(binding, placement, column, row, done):
            layout=placement.core.stage(NAME)
            ie, iff, je, jf, oe, of, _ = binding.locks
            source=ArenaPort(binding.arena,layout.frame('in'),iff,ie,binding.cursors,0)
            indices=ArenaPort(binding.arena,layout.frame('indices'),jf,je,binding.cursors,1)
            target=ArenaPort(binding.arena,layout.frame('out'),oe,of,binding.cursors,2)

            def emit():
                p=binding.parameters
                # Sheets, input/out H/W, k, s, pad, dilation, backward, lanes.
                i32=IntegerType.get_signless(32)
                zero,one=(arith.constant(i32,n) for n in (0,1))
                affine=arith.cmpi(arith.CmpIPredicate.ne,p[17],zero)
                bank_width=arith.select(affine,p[17],one)
                def drain_banks():
                    drain=scf.IfOp(affine,has_else=False)
                    with InsertionPoint(drain.then_block):
                        indices.reset()
                        for _ in range_(arith.divui(arith.addi(p[14],arith.subi(bank_width,one)),bank_width)):
                            indices.acquire(1); indices.release(1)
                        scf.yield_([])
                # A worker without sheets still consumes every broadcast bank.
                idle=scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq,p[0],zero),has_else=False)
                with InsertionPoint(idle.then_block):
                    drain_banks()
                    scf.yield_([])
                ih,oh,kh,sy,ph,dh=p[1],p[3],p[5],p[7],p[9],p[11]
                backward=arith.cmpi(arith.CmpIPredicate.ne,arith.andi(p[13],one),zero)
                span=arith.muli(arith.subi(kh,one),dh)
                output_end=arith.select(backward,ih,oh)
                carry=frame_view(binding.arena,layout.frame('carry'))
                source.reset(); indices.reset(); target.reset()
                for s in range_(p[0]):
                    lane_width=p[16]
                    slab=arith.addi(arith.muli(arith.divui(arith.index_cast(i32,s),p[15]),p[19]),p[18])
                    first=arith.muli(slab,lane_width)
                    local=arith.remui(first,bank_width)
                    valid=arith.minui(lane_width,arith.subi(p[14],first))
                    bank_first=arith.andi(affine,arith.cmpi(arith.CmpIPredicate.eq,
                        arith.remui(arith.index_cast(i32,s),arith.muli(arith.maxui(one,arith.divui(bank_width,lane_width)),p[15])),zero))
                    take=scf.IfOp(bank_first,has_else=False)
                    with InsertionPoint(take.then_block):
                        indices.acquire(1); scf.yield_([])
                    kernels[NAME+'_init'](carry,*(p[i] for i in range(1,14)),valid,lane_width)
                    loop=scf.ForOp(zero,output_end,one,[zero])
                    with InsertionPoint(loop.body):
                        y,previous=loop.body.arguments
                        forward_end=arith.minsi(ih,arith.addi(arith.subi(arith.muli(y,sy),ph),arith.addi(span,one)))
                        backward_end=arith.minsi(oh,arith.addi(arith.divui(arith.addi(y,ph),sy),one))
                        end=arith.maxsi(previous,arith.select(backward,backward_end,forward_end))
                        for _ in range_(arith.subi(end,previous)):
                            incoming=source.acquire(1)
                            branch=scf.IfOp(backward,has_else=True)
                            with InsertionPoint(branch.then_block):
                                mask=indices.acquire(1)
                                kernels[NAME+'_push_backward'](carry,incoming,mask)
                                indices.release(1)
                                scf.yield_([])
                            with InsertionPoint(branch.else_block):
                                transform=scf.IfOp(affine,has_else=True)
                                with InsertionPoint(transform.then_block):
                                    kernels[NAME+'_push_affine'](carry,incoming,indices.current(),local);scf.yield_([])
                                with InsertionPoint(transform.else_block):
                                    kernels[NAME+'_push_forward'](carry,incoming);scf.yield_([])
                                scf.yield_([])
                            source.release(1)
                        result=target.acquire(1)
                        branch=scf.IfOp(backward,has_else=True)
                        with InsertionPoint(branch.then_block):
                            kernels[NAME+'_backward'](carry,y,result)
                            scf.yield_([])
                        with InsertionPoint(branch.else_block):
                            kernels[NAME+'_forward_packed'](carry,y,result)
                            scf.yield_([])
                        target.release(1)
                        scf.yield_([end])
                    sheet_next=arith.addi(arith.index_cast(i32,s),one)
                    last_batch=arith.cmpi(arith.CmpIPredicate.eq,arith.remui(sheet_next,p[15]),zero)
                    last_slab=arith.cmpi(arith.CmpIPredicate.eq,arith.addi(local,lane_width),bank_width)
                    last_sheet=arith.cmpi(arith.CmpIPredicate.eq,sheet_next,p[0])
                    release=scf.IfOp(arith.andi(affine,arith.ori(last_sheet,arith.andi(last_batch,last_slab))),has_else=False)
                    with InsertionPoint(release.then_block):
                        indices.release(1);scf.yield_([])
            return emit

        return PreparedEngine(tuple(kernels.values()),bind)

    return ImageEngine(NAME,'bf16-i64-stripe-v2',stripe_storage(NAME,True),stripe_storage(NAME,False),
                       32+4*(PARAMETERS+1),PARAMETERS,1,prepare)
