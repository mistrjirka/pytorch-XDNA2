#include "float_cast_rows.h"
#include "float_loss_plan.h"
#include "float_loss_frame.h"
#include <cassert>
#include <cstring>

static void copy(const row_copy::Plan& plan,const void* source,void* target) {
  for(const auto& r:plan.copies)for(int64_t n=0;n<r.count;++n)
    std::memcpy(static_cast<char*>(target)+r.target+n*r.target_step,
                static_cast<const char*>(source)+r.source+n*r.source_step,r.width);
}

static void check(const std::array<int64_t,4>& shape) {
  const auto [b,c,h,w]=shape;
  const auto output=float_cast_rows::plan(shape,0);
  const auto& rows=output.rows;
  const auto logical=b*(h+2)*(w+2), groups=(logical+2047)/2048;
  const auto read=groups*2048+dw_stream::direct_tail(w+2);
  assert(rows.strips==1 && rows.wp==w+2 && rows.rows==logical && rows.row_stride==128);
  assert(rows.base==rows.margin*128 && rows.block_stride%2==0 && rows.base%2==0);
  assert(rows.block_stride>=read*128 && output.blocks==size_t((c+127)/128));
  assert(window_inputs::read_offset(rows,{w+2,logical,int64_t(output.blocks)*128,read,int64_t(output.blocks)-1})==
         size_t((output.blocks-1)*rows.block_stride*2));
  std::vector<uint16_t> actual(rows.bytes/2), expected(rows.bytes/2);
  std::vector<uint32_t> fp(b*c*h*w);
  const uint32_t bits[]={0x3f808000,0x3f818000,0xbf808001,0x80000000,0x7f800001,0xff800000,0x00008000,0x00008001};
  const uint16_t rounded[]={0x3f80,0x3f82,0xbf81,0x8000,0x7fc0,0xff80,0,1};
  for(int64_t n=0,i=0;n<b;++n)for(int64_t ch=0;ch<c;++ch)for(int64_t y=0;y<h;++y)for(int64_t x=0;x<w;++x,++i) {
    const auto p=(n*(h+2)+1+y)*(w+2)+1+x;
    const auto dst=(ch/128)*rows.block_stride+p*128+ch%128;
    expected[dst]=rounded[i%8];
    fp[i]=bits[i%8];
  }
  for(const auto& chunk:float_loss_plan::cast(shape,rows,false)) {
    auto frame=chunk.controls;
    std::array<uint32_t,float_loss_plan::output_bytes/4> cast{};
    copy(chunk.reads.at(0),fp.data(),frame.data());
    float_loss_frame::evaluate(frame.data(),cast.data());
    copy(chunk.write,cast.data(),actual.data());
  }
  assert(expected==actual);
}

int main() {
  check({40,3,36,36});  // StyleNet loss gradient
  check({8,1,96,96});   // U-Net loss gradient, wide single strip
  check({2,131,3,5});   // Multiple co128 blocks with a partial final block
  try { (void)float_cast_rows::plan({INT64_MAX,1,1,1},0); assert(false); }
  catch(const std::overflow_error&) {}
}
