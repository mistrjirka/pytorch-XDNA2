"""DDR stripe wave geometry for the BF16 max-pool row worker."""
from dataclasses import dataclass

from dma_program import DmaFrame


@dataclass(frozen=True)
class StripeRect:
    """Byte-affine rectangle of word-aligned channel slabs, independently for each port."""
    base: int
    height: int
    width: int
    row_stride: int
    pixel_stride: int
    pixel_bytes: int

    def __post_init__(self):
        if (self.base < 0 or min(self.height, self.width) < 1 or not 4 <= self.pixel_bytes <= 1023*4 or self.pixel_bytes % 4
                or self.pixel_stride < self.pixel_bytes or self.width > 1023
                or not (self.width-1)*self.pixel_stride+self.pixel_bytes <= self.row_stride <= 1 << 22
                or (self.base | self.row_stride | self.pixel_stride) % 4):
            raise ValueError('max_pool stripe exceeds a shim rectangle')

    @property
    def batch_pitch(self):
        return (self.height+2)*self.row_stride

    def repeated_row(self, buffer, start, count):
        # The outer dimension advances this BD on each chain repeat. It is
        # not included in the length of a single visit to the BD.
        if not (0 <= start < self.height and 0 < count <= min(64, self.height-start)):
            raise ValueError('max_pool stripe exceeds the shim iteration field')
        dims = ((count, self.row_stride), (self.width, self.pixel_stride), (self.pixel_bytes, 1))
        if count == 1:
            dims = dims[1:]
        else:
            # The lower three axes must describe one visit. Use an inert
            # plane axis to put row iteration in the actual fourth field.
            dims = (dims[0], (1, 0), *dims[1:])
        return DmaFrame(buffer, self.width*self.pixel_bytes, self.base+start*self.row_stride, dimensions=dims)

    def repeated_sheet(self, buffer, count, step, rows):
        if not 0<count<=64 or (count>1 and not (0<step<=1<<22 and step%4==0)):
            raise ValueError('max_pool sheet exceeds the shim iteration field')
        f=self.frame(buffer,0,rows)
        return DmaFrame(buffer,f.length,f.offset,dimensions=((count,step),*f.dimensions) if count>1 else f.dimensions)

    def frame(self, buffer, start, count):
        if not (0 <= start < self.height and 0 < count <= min(1023, self.height-start)):
            raise ValueError('max_pool stripe exceeds a shim row count')
        result = self.width*self.pixel_bytes
        dims = ((count, self.row_stride), (self.width, self.pixel_stride), (self.pixel_bytes, 1))
        return DmaFrame(buffer, count*result, self.base+start*self.row_stride, dimensions=dims)


@dataclass(frozen=True)
class CompactStripeInput:
    """NCHW ingress: one (row, channel, word) rectangle per sheet."""
    base: int
    height: int
    width: int
    lanes: int
    batch_pitch: int

    @property
    def pixel_bytes(self): return 2*self.lanes

    def frame(self, buffer, start, count):
        assert 0<=start<self.height and 0<count<=min(1023,self.height-start)
        row=2*self.width
        return DmaFrame(buffer,count*row*self.lanes,self.base+start*row,
                        dimensions=((count,row),(self.lanes,self.height*row),(row,1)))

    def repeated_sheet(self, buffer, count, step, rows):
        assert 0<count<=64 and (count==1 or 0<step<=1<<22)
        f=self.frame(buffer,0,rows)
        return DmaFrame(buffer,f.length,f.offset,dimensions=((count,step),*f.dimensions) if count>1 else f.dimensions)


def forward_sheet_egress(values,indices,value_bo,index_bo,rows,start,count,sheet_steps):
    """Deinterleaved V sheet then I sheet on the same terminal route."""
    if not 0<count<=64 or not 0<rows<=1023 or not 0<=start<=values.height-rows or \
            (values.height,values.width)!=(indices.height,indices.width):
        raise ValueError('max_pool sheet exceeds the shim iteration or row field')
    frames=[]
    for rect,bo,step in zip((values,indices),(value_bo,index_bo),sheet_steps,strict=True):
        if count>1 and not (0<step<=1<<22 and step%4==0):
            raise ValueError('max_pool sheet pitch exceeds the shim iteration stride')
        inner=((rows,rect.row_stride),(rect.width,rect.pixel_stride),(rect.pixel_bytes,1))
        frames.append(DmaFrame(bo,rows*rect.width*rect.pixel_bytes,rect.base+start*rect.row_stride,
                               dimensions=((count,step),*inner) if count>1 else inner))
    return tuple(frames),count-1


def forward_egress(values, indices, value_bo, index_bo, start, count):
    """Existing shim lane, [value row, index row] on every chain visit.

    Each BD advances independently by its raster's row pitch. One queue
    entry and two descriptors cover up to 64 rows (iteration field), with a
    maximum pitch of 2**20 words (stride-minus-one encoding).
    """
    if (values.height, values.width)!=(indices.height, indices.width) or indices.pixel_bytes!=4*values.pixel_bytes:
        raise ValueError('max_pool stripe outputs do not describe the same slab')
    return (values.repeated_row(value_bo,start,count), indices.repeated_row(index_bo,start,count)), count-1


@dataclass(frozen=True)
class StripeWave:
    source_first: int
    source_count: int
    target_first: int
    target_count: int


def stripe_waves(source_rows, target_rows, end, *, limit=1023, target_limit=None, drain_unused=True):
    """Largest affine row runs bounded by the local DMA ring and shim dimension.

    `end(target_row)` is the exclusive source watermark for that row, as in
    walk_stripe. Advance through at most two arithmetic runs plus the final
    unused ingress suffix per sheet; never query each row of the tensor.
    A source-only wave queues ingress without awaiting worker output; the
    next output wave proves consumption of that prefix.
    """
    target_limit = limit if target_limit is None else target_limit
    if min(source_rows, target_rows, limit, target_limit) < 1 or max(limit,target_limit)>1023:
        raise ValueError('invalid max_pool stripe wave extent')
    source = target = 0
    while target < target_rows:
        start, stop = target, min(target_rows, target+target_limit)
        # Binary-search the last target whose complete footprint fits.
        while start < stop:
            middle = (start+stop+1)//2
            if end(middle-1) <= source+limit:
                start = middle
            else:
                stop = middle-1
        if start == target:
            yield StripeWave(source, limit, target, 0)
            source += limit
            continue
        upper = max(source, end(start-1))
        yield StripeWave(source, upper-source, target, start-target)
        source, target = upper, start
    while drain_unused and source < source_rows:
        n = min(limit, source_rows-source)
        yield StripeWave(source, n, target, 0)
        source += n


def forward_shim_waves(source, values, indices, input_bo, value_bo, index_bo, end, *, drain_unused=True):
    """One read ND descriptor and up to two chained write BDs per wave.

    A wave packs <=1023 ingress rows and <=64 egress rows. For a constant
    stride s and interior (unclipped) watermarks, it emits up to
    min(64, floor(1023/s)) output rows, with a single partial tail. Only
    geometry-dependent boundary and source-only slices shorten a wave.
    """
    if source.pixel_bytes != values.pixel_bytes or indices.pixel_bytes != 4*values.pixel_bytes:
        raise ValueError('max_pool forward layout differs across operand slabs')
    for wave in stripe_waves(source.height,values.height,end,target_limit=64,drain_unused=drain_unused):
        rd = source.frame(input_bo,wave.source_first,wave.source_count) if wave.source_count else None
        wr, repeat = forward_egress(values,indices,value_bo,index_bo,wave.target_first,wave.target_count) \
            if wave.target_count else ((), 0)
        yield wave, rd, wr, repeat


def backward_shim_waves(grad, indices, output, grad_bo, index_bo, output_bo, end, *, drain_unused=True):
    """Use the two existing ingress lanes and the original BF16 egress.

    The read BDs stream identical logical row ordinals from independently
    pitched rasters. The output rectangle writes only logical rows; its
    owner must clear halo, padded tail and unused channels before publication.
    """
    if (grad.height,grad.width)!=(indices.height,indices.width) or \
            indices.pixel_bytes!=4*grad.pixel_bytes or output.pixel_bytes!=grad.pixel_bytes:
        raise ValueError('max_pool backward source geometry differs from saved indices')
    for wave in stripe_waves(grad.height,output.height,end,drain_unused=drain_unused):
        reads = tuple(rect.frame(bo,wave.source_first,wave.source_count)
                      for rect, bo in ((grad,grad_bo),(indices,index_bo))) if wave.source_count else ()
        target = output.frame(output_bo,wave.target_first,wave.target_count) if wave.target_count else None
        yield wave, reads, target
