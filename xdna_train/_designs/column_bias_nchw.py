"""Word-aligned input envelopes for compact BF16 NCHW column sums.

The device processes one or two channels at a time. A batch record keeps
those channels' original spatial order. For odd HW, readers skip the
leading neighbour on odd addresses or ignore the trailing neighbour on
even addresses; no neighbour becomes a reduction term.
"""
from dataclasses import dataclass

from dma_program import DmaFrame

FRAME = 2048  # BF16 elements per input slot, i.e. 4096 B
MAX_STRIDE = 1 << 21  # BF16 elements (20-bit word stride)
MAX_DIM = 1023


@dataclass(frozen=True)
class CompactNchw:
    batch: int
    channels: int
    height: int
    width: int

    def __post_init__(self):
        if min(self.batch,self.channels,self.height,self.width) <= 0:
            raise ValueError('NCHW column sum requires positive geometry')
        if max(self.batch,self.channels,self.spatial*2) >= 1<<31:
            raise ValueError('NCHW column sum exceeds its signed-32-bit worker counters')

    @property
    def spatial(self):
        return self.height*self.width

    @property
    def source_bytes(self):
        return 4*((self.batch*self.channels*self.spatial+1)//2)

    def planes(self):
        # Pair outputs so each S2MM result owns its complete BF16 word.
        for c in range(0,self.channels,2):
            active=min(2,self.channels-c)
            yield c, active, self.envelope(active)

    def envelope(self, active):
        length = self.spatial * active
        return length + (length % 2 or 2 * ((self.channels * self.spatial) % 2))

    def ordered_frames(self):
        """Plane-major stream of FP32 pairs, with no worker padding.

        Within each plane, frame order is batch-major then spatial-envelope
        offset. The combine must read this exact order, not worker order.
        """
        for channel, planes, active, envelope, fragment, first, count in self.ordered_groups():
            for p in range(planes):
                yield channel+2*p, active, envelope, fragment, first+p*count, count

    def ordered_groups(self):
        from math import gcd

        first=0
        for channel,planes,active in ((0,self.channels//2,2),
                                      (self.channels//2*2,self.channels%2,1)):
            if not planes:continue
            envelope=self.envelope(active)
            fragment=gcd(FRAME,envelope)
            count=self.batch*(envelope//fragment)
            yield channel,planes,active,envelope,fragment,first,count
            first+=planes*count

    @property
    def partials_bytes(self):
        # Two FP32 fields per frame even for a singleton final channel.
        return 8*sum(planes*count for _,planes,_,_,_,_,count in self.ordered_groups())

    def record(self, batch, channel, active, envelope):
        logical=(batch*self.channels+channel)*self.spatial
        skip=logical%2
        at=2*(logical-skip)
        if at+2*envelope>self.source_bytes:
            raise ValueError('NCHW column sum envelope would overread the source')
        assert skip+active*self.spatial<=envelope
        return at,skip

    def feeds(self, data, first, count, channel, active, envelope):
        """One ND descriptor over an even stride, or over batches in pairs.

        Both parity envelopes have equal (even) length. Because their start
        is word aligned, the odd-pitch interleaved case needs a third axis;
        the innermost dimension is split into 1,024-BF16 aligned runs when
        possible, otherwise use chained aligned contiguous records.
        """
        bstep=self.channels*self.spatial
        current=first
        end=first+count
        while current<end:
            at,_=self.record(current,channel,active,envelope)
            n=end-current
            if bstep%2==0 and bstep<MAX_STRIDE and envelope<=2*MAX_DIM:
                take=min(n,MAX_DIM)
                yield DmaFrame(data,2*envelope*take,at,dimensions=((take,2*bstep),(2*envelope,1)))
            elif n>=2 and bstep%2 and 2*bstep<MAX_STRIDE and envelope<=2*MAX_DIM:
                next_at,_=self.record(current+1,channel,active,envelope)
                take=2*min(n//2,MAX_DIM)
                if next_at == at:
                    # The two envelopes can coincide for C=1 and HW=1;
                    # zero counted stride is not representable by a shim BD.
                    take=1
                    yield DmaFrame(data,2*envelope,at)
                else:
                    yield DmaFrame(data,2*envelope*take,at,dimensions=(
                        (take//2,4*bstep),(2,next_at-at),(2*envelope,1)))
            else:
                take=1
                yield DmaFrame(data,2*envelope,at)
            current+=take

    def batch_frames(self,data,channel,active,envelope,fragment,first,count):
        per=envelope//fragment
        batch,part=divmod(first,per)
        if part:
            take=min(count,per-part)
            at,_=self.record(batch,channel,active,envelope)
            yield DmaFrame(data,2*take*fragment,at+2*part*fragment)
            count-=take
            batch+=1
        whole,tail=divmod(count,per)
        yield from self.feeds(data,batch,whole,channel,active,envelope)
        if tail:
            at,_=self.record(batch+whole,channel,active,envelope)
            yield DmaFrame(data,2*tail*fragment,at)

