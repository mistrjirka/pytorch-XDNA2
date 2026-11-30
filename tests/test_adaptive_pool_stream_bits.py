"""Device row carry preserves the strict existing adaptive arithmetic."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))
from adaptive_pool_sweep import AdaptiveSweep, blocks


def test_adaptive_row_carry_and_inverse_limits(tmp_path):
    cpp = tmp_path / 'adaptive.cpp'
    cpp.write_text(r'''
#include "float_loss_bits.h"
#include "adaptive_pool_sweep.h"
#include <cassert>
#include <type_traits>
#include <vector>
using adaptive_pool_stream_bits::span;
using adaptive_pool_stream_bits::row_targets;
const auto divide = [](uint32_t bits, unsigned n) { return float_loss_bits::divide_integer(bits, n); };

template<class Word>
void check(unsigned ih, unsigned iw, unsigned oh, unsigned ow, bool back) {
  const unsigned sh = back ? oh : ih, sw = back ? ow : iw, dh = back ? ih : oh, dw = back ? iw : ow;
  constexpr unsigned lanes = sizeof(Word)==2 ? 64 : 16;
  std::vector<Word> source(sh*sw*lanes);
  for (unsigned i=0;i<source.size();++i) {
    uint32_t bits[] = {0x80000000, 0x00010000, 0xbfa30000, 0x40010000, 0x41c20000, 0x7fc30000};
    source[i] = sizeof(Word)==2 ? bits[(i*31+i/9)%6]>>16 : bits[(i*31+i/9)%6];
  }
  std::vector<Word> swept(dh*dw*lanes);
  for (unsigned x0=0;x0<dw;x0+=16) {
    const unsigned w=(dw-x0<16)?dw-x0:16;
    adaptive_pool_stream_bits::Sweep sweep;
    sweep.init(ih,iw,oh,ow,x0,w,lanes,unsigned(back)+(sizeof(Word)==4?2:0),lanes);
    for (unsigned sy=0;sy<sh;++sy) {
      sweep.begin();
      for (unsigned sx=span(x0,sw,dw).first;sx<span(x0+w-1,sw,dw).end;++sx)
        sweep.pull(source.data()+(sy*sw+sx)*lanes,divide);
      const unsigned end=(sy+1)*dh/sh;
      while(sweep.dst_y<end)
        sweep.push(swept.data()+(sweep.dst_y*dw+x0+sweep.dst_x)*lanes,divide);
      sweep.end();
    }
    assert(sweep.dst_y==dh);
  }
  for (unsigned y=0;y<dh;++y) {
    const auto ys=span(y,sh,dh);
    for (unsigned x=0;x<dw;++x) {
      const auto xs=span(x,sw,dw);
      uint32_t sums[lanes]{};
      Word out[lanes]{};
      for (unsigned yy=ys.first;yy<ys.end;++yy)
        adaptive_pool_stream_bits::row(source.data()+(yy*sw+xs.first)*lanes,sums,xs.first,x,1,lanes,ih,iw,oh,ow,yy,back,divide);
      adaptive_pool_stream_bits::finish(sums,out,y,x,1,lanes,ih,iw,oh,ow,back,divide);
      alignas(4) uint16_t frame[4608]{}, result[256]{};
      frame[0] = (sizeof(Word)==2 ? 0 : 2)+unsigned(back);
      for (unsigned yy=ys.first;yy<ys.end;++yy) for(unsigned xx=xs.first;xx<xs.end;++xx) {
        const auto a=span(back?yy:y,ih,oh), b=span(back?xx:x,iw,ow);
        const unsigned t=frame[1]++;
        assert(t<64);
        frame[2+2*t]=a.end-a.first; frame[3+2*t]=b.end-b.first;
        auto* values=reinterpret_cast<Word*>(frame+512);
        for(unsigned c=0;c<lanes;++c) values[t*lanes+c]=source[(yy*sw+xx)*lanes+c];
      }
      adaptive_pool_bits::evaluate(frame,result,divide);
      for(unsigned c=0;c<lanes;++c) {
        assert(out[c]==reinterpret_cast<Word*>(result)[c]);
        assert(swept[(y*dw+x)*lanes+c]==out[c]);
      }
    }
  }
}

int main() {
  for(unsigned i=1;i<40;++i) for(unsigned o=1;o<40;++o)
    for(unsigned x=0;x<i;++x) for(unsigned y=0;y<o;++y) {
      const auto a=span(y,i,o), b=span(x,o,i);
      assert((a.first<=x && x<a.end)==(b.first<=y && y<b.end));
      if(x+1<i) assert(b.end<=span(x+1,o,i).first+1);
      const auto plan=row_targets(x,i,o);
      assert(plan.head.first==b.first && plan.tail.end==b.end);
      assert(plan.head.end==plan.same.first && plan.same.end==plan.tail.first);
      assert(plan.head.end-plan.head.first<=1 && plan.tail.end-plan.tail.first<=1);
      if(y>=plan.same.first && y<plan.same.end) assert(a.first==x && a.end==x+1);
      unsigned completed=0, continuing=0;
      for(unsigned d=b.first;d<b.end;++d) {
        const auto z=span(d,i,o);
        completed+=z.end==x+1;
        continuing+=z.end>x+1;
      }
      assert(continuing<=1);
      assert(completed==(x+1)*o/i-x*o/i);
    }
  for(bool back:{false,true}) {
    check<uint16_t>(5,9,3,2,back); check<uint32_t>(5,9,3,2,back);
    check<uint16_t>(3,2,11,13,back); check<uint32_t>(3,2,11,13,back);
  }
  check<uint16_t>(4,4,7,7,true); // VGG classifier-side dY
  // 3315 terms, one across-row carry, no term-count argument at all.
  uint16_t ones[65]; for(auto& value:ones) value=0x3f80;
  uint32_t sum=0;
  for(unsigned y=0;y<51;++y) for(unsigned x=0;x<65;x+=16)
    adaptive_pool_stream_bits::segment(ones+x,&sum,x,x+((65-x<16)?65-x:16),0,1,1,51,65,1,1,y,false,divide);
  uint16_t avg=0;
  adaptive_pool_stream_bits::finish(&sum,&avg,0,0,1,1,51,65,1,1,false,divide);
  assert(avg==0x3f80);
  adaptive_pool_stream_bits::Sweep wide;
  wide.init(3,5001,2,1,0,1,1,0,1);
  for (unsigned y=0;y<3;++y) {
    wide.begin();
    for (unsigned x=0;x<5001;++x) wide.pull(ones,divide);
    while (wide.dst_y<(y+1)*2/3) {
      uint16_t out=0;
      wide.push(&out,divide);
      assert(out==0x3f80);
    }
    wide.end();
  }
  assert(wide.dst_y==2);
}
''')
    exe = tmp_path / 'adaptive'
    subprocess.run(['c++', '-std=c++17', '-O2', '-I' + str(ROOT / 'xdna_train/_designs'),
                    str(cpp), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=15)


def test_vgg_backward_uses_one_affine_read_and_write_per_raster_plane():
    for batch in (8,32):
        spec=AdaptiveSweep('x'.join(map(str,(batch,512,4,4,7,7,1,128,
            10*256,9*256,81*256,(batch*81+4096)*256,7*256,6*256,36*256,(batch*36+4096)*256))))
        # 49 source pixels and 16 destination pixels fit the queue repeat;
        # the 7x7 and 4x4 rectangles each fit one row-affine BD.
        count=0
        for src,dst,_ in spec.strips():
            (first,n,feed,end,limit),=blocks(src,dst)
            assert (first,n,end,list(feed))==(0,16,49,[0])
            rd,=src.frames(None,0,49)
            wr,=dst.frames(None,0,16)
            assert rd.length==49*256 and wr.length==16*256
            count+=1
        assert count==batch*(512//128)


def test_transport_coalesces_raster_and_spans_wide_bins():
    for sh, sw, dh, dw in [(3, 1025, 1031, 2), (13, 5001, 2, 3), (997, 23, 1001, 31)]:
        # One Float channel, exact NCHW, no row gaps (no BO or AIE import).
        spec = AdaptiveSweep('x'.join(map(str, (1, 1, sh, sw, dh, dw, 2, 1,
            0, 4*sw, 4*sw*sh, 4*sw*sh, 0, 4*dw, 4*dw*dh, 4*dw*dh))))
        assert spec.extents == (4*sh*sw, 4*dh*dw)
        for src, dst, _ in spec.strips():
            read = written = 0
            for first, n, feed, end, limit in blocks(src, dst):
                assert first == written
                drains = list(dst.frames(None, first, n))
                assert len(drains) <= 3 and sum(f.length for f in drains) == n * 4
                written += n
                for a in feed:
                    count = min(limit, end - a)
                    assert a == read
                    frames = list(src.frames(None, a, count))
                    assert len(frames) <= 3 and sum(f.length for f in frames) == count * 4
                    read += count
            assert read == src.count and written == dst.count
