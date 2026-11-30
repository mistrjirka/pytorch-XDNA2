// Private implementation shared by the max-pool kernel translation units.
#include "max_pool_stripe.h"
#include "bn_affine_packet.h"
#if defined(__AIE_ARCH__)
#include <aie_api/aie.hpp>
#endif

namespace {
using namespace max_pool_stripe;

// One header per pool dispatch, with an independent circular input stripe
// per worker. Store indices before BF16 dY so every index load is aligned.
struct alignas(8) Header {
  CoreAxis y,x;
  int32_t valid_lanes,lanes,slots,pushed;
  bool relu, compact;
};

void copy_words(uint32_t* out,const uint32_t* in,int32_t n) {
  int32_t i=0;
#if defined(__AIE_ARCH__)
  for (;i+16<=n;i+=16) aie::store_unaligned_v(out+i,aie::load_unaligned_v<16>(in+i));
#endif
  for (;i<n;++i) out[i]=in[i];
}

static_assert(sizeof(Header)<=128);
Header& header(uint8_t* state) {return *reinterpret_cast<Header*>(state);}
uint8_t* slot(uint8_t* state,int32_t row,int32_t bytes) {
  return state+sizeof(Header)+(row%header(state).slots)*bytes;
}
// Ring slot of `row`, advanced by `step` rows without dividing per row
// (AIE has no hardware divider). Callers pass rows in increasing order.
struct Ring {
  uint8_t* base; int32_t bytes, slots, at;
  Ring(uint8_t* state,int32_t row,int32_t row_bytes)
      : base(state+sizeof(Header)),bytes(row_bytes),slots(header(state).slots),at(row%header(state).slots) {}
  uint8_t* row() const {return base+at*bytes;}
  void advance(int32_t step) {at+=step;while(at>=slots)at-=slots;}
};

#if defined(__AIE_ARCH__)
// Lane-parallel forms of max_pool_stripe.h's scalar rules, exact per lane.
// One 16-lane vector holds either 16 channel lanes of one pixel (lanes%16==0)
// or the 8 lanes of two adjacent pixels (lanes==8, a pixel pair). Each half
// is loaded separately; per-half masks keep edge pixels independent.
using Bits=aie::vector<int16_t,16>;
using Words=aie::vector<int32_t,16>;
using Lanes=aie::mask<16>;
Lanes is_nan(Bits v) {return aie::gt(aie::bit_and(int16_t(0x7fff),v),int16_t(0x7f80));}
// Order keys: IEEE `greater` for non-NaN (both zeros equal), NaN above all.
Bits order_key(Bits v) {
  auto key=aie::select(v,aie::bit_xor(int16_t(0x7fff),v),aie::lt(v,int16_t(0)));
  key=aie::select(key,aie::broadcast<int16_t,16>(0),aie::eq(aie::bit_and(int16_t(0x7fff),v),int16_t(0)));
  return aie::select(key,aie::broadcast<int16_t,16>(0x7fff),is_nan(v));
}
Bits halves(const int16_t* a,const int16_t* b) {
  return aie::concat(aie::load_unaligned_v<8>(a),aie::load_unaligned_v<8>(b));
}
Lanes half_mask(bool low,bool high) {return Lanes::from_uint32((low?0xffu:0u)|(high?0xff00u:0u));}
Words high_offset(int32_t n) {return aie::select(aie::broadcast<int32_t,16>(0),aie::broadcast<int32_t,16>(n),half_mask(false,true));}
void store_pixels(int16_t* out,Bits v,bool both) {
  if (both) {aie::store_unaligned_v(out,v);return;}
  alignas(64) int16_t lanes[16];
  aie::store_v(lanes,v);
  for (int i=0;i<8;++i) out[i]=lanes[i];
}

// Maximum::consider per lane: a NaN candidate always replaces (last NaN
// wins); otherwise only a strictly greater value replaces (first max wins).
// Taps run in the scalar order (iy, then ix) for each pixel.
void forward_lanes(const Header& h,uint8_t* state,int32_t oy,uint16_t* values,int64_t* indices) {
  const int32_t bytes=h.x.input*h.lanes*2;
  const int32_t pair=h.lanes==8, step=pair?2:1, width=pair?8:16;
  const int32_t y0=first_input(h.y,oy),y1=input_end(h.y,oy);
  for (int32_t ox=0;ox<h.x.output;ox+=step) {
    const bool both=!pair || ox+1<h.x.output;
    const int32_t a0=first_input(h.x,ox),a1=input_end(h.x,ox);
    const int32_t b0=both&&pair?first_input(h.x,ox+1):a0,b1=both&&pair?input_end(h.x,ox+1):a1;
    for (int32_t c=0;c<h.lanes;c+=width) {
      Bits best=aie::broadcast<int16_t,16>(int16_t(0xff80));
      Bits best_key=order_key(best);
      Words best_index=aie::add(aie::broadcast<int32_t,16>(y0*h.x.input+a0),high_offset(b0-a0));
      Ring ring(state,y0,bytes);
      for (int32_t iy=y0;iy<y1;iy+=h.y.dilation,ring.advance(h.y.dilation)) {
        const auto* row=reinterpret_cast<const int16_t*>(ring.row())+c;
        // Tap k of each pixel: pixel B's window is pixel A's shifted by the stride.
        for (int32_t ka=a0,kb=b0;ka<a1 || kb<b1;ka+=h.x.dilation,kb+=h.x.dilation) {
          const bool va=ka<a1, vb=kb<b1;
          const int32_t ia=va?ka:kb, ib=vb?kb:ka;
          const auto candidate=pair?halves(row+ia*8,row+ib*8):halves(row+ia*h.lanes,row+ia*h.lanes+8);
          const auto key=order_key(candidate);
          const auto replace=(aie::gt(key,best_key)|is_nan(candidate))&(pair?half_mask(va,vb):half_mask(true,true));
          best=aie::select(best,candidate,replace);
          best_key=aie::select(best_key,key,replace);
          const auto here=aie::add(aie::broadcast<int32_t,16>(iy*h.x.input+ia),high_offset(pair?ib-ia:0));
          best_index=aie::select(best_index,here,replace);
        }
      }
      best=aie::select(best,aie::broadcast<int16_t,16>(0x7fc0),is_nan(best));
      store_pixels(reinterpret_cast<int16_t*>(values+ox*h.lanes+c),best,both);
      if (indices) {
        // Little-endian I64 of a nonnegative index: low word, zero high word.
        const auto [low,high]=aie::interleave_zip(best_index,aie::broadcast<int32_t,16>(0),1);
        auto* out=reinterpret_cast<int32_t*>(indices+ox*h.lanes+c);
        aie::store_unaligned_v(out,low);
        if (both) aie::store_unaligned_v(out+16,high);
      }
    }
  }
}

// Inverse gather per lane in (oy,ox) order. The first contribution onto the
// +0 sum is exact as a select (accumulate(+0,g): -0 -> +0, NaN -> 0x7fc0);
// any later one for the same lane uses the scalar exact accumulate.
void backward_lanes(const Header& h,uint8_t* state,int32_t iy,uint16_t* grad) {
  const int32_t values=h.x.output*h.lanes, bytes=values*10;
  const int32_t pair=h.lanes==8, step=pair?2:1, width=pair?8:16;
  // Disjoint 2x2 pooling has a single candidate per axis. Specialize its
  // bounds without per-pixel software divides; the saved index still decides.
  const auto by_two=[](const CoreAxis& a) {
    return a.kernel==2 && a.stride==2 && a.padding==0 && a.dilation==1;
  };
  const bool disjoint_x=by_two(h.x),disjoint_y=by_two(h.y);
  const auto first=[](const CoreAxis& a,int32_t at,bool disjoint) {
    return disjoint?(at>>1):first_output(a,at);
  };
  const auto end=[](const CoreAxis& a,int32_t at,bool disjoint) {
    const int32_t next=(at>>1)+1;
    return disjoint?(next<a.output?next:a.output):output_end(a,at);
  };
  const int32_t y0=first(h.y,iy,disjoint_y),y1=end(h.y,iy,disjoint_y);
  const Ring first_row(state,y0,bytes);
  for (int32_t ix=0;ix<h.x.input;ix+=step) {
    const bool both=!pair || ix+1<h.x.input;
    const int32_t a0=first(h.x,ix,disjoint_x),a1=end(h.x,ix,disjoint_x);
    const int32_t b0=both&&pair?first(h.x,ix+1,disjoint_x):a0,b1=both&&pair?end(h.x,ix+1,disjoint_x):a1;
    const int32_t o0=a0<b0?a0:b0,o1=a1>b1?a1:b1;
    const auto position=aie::add(aie::broadcast<int32_t,16>(iy*h.x.input+ix),high_offset(pair?1:0));
    for (int32_t c=0;c<h.lanes;c+=width) {
      Bits sum=aie::broadcast<int16_t,16>(0);
      Lanes touched;
      Ring ring=first_row;
      for (int32_t oy=y0;oy<y1;++oy,ring.advance(1)) {
        const auto* raw=ring.row();
        const auto* index=reinterpret_cast<const int32_t*>(raw);
        const auto* source=reinterpret_cast<const int16_t*>(raw+values*8);
        for (int32_t ox=o0;ox<o1;++ox) {
          const int32_t i=ox*h.lanes+c;
          // Both halves of a pixel pair test the same 8 recorded indices.
          const auto first_words=aie::load_unaligned_v<16>(index+2*i);
          const auto [low,high]=aie::interleave_unzip(first_words,
              pair?first_words:aie::load_unaligned_v<16>(index+2*i+16),1);
          const auto match=aie::eq(low,position)&aie::eq(high,int32_t(0))&
              (pair?half_mask(a0<=ox && ox<a1,b0<=ox && ox<b1):half_mask(true,true));
          if (match.empty()) continue;
          const auto g=halves(source+i,source+i+(pair?0:8));
          auto first=aie::select(g,aie::broadcast<int16_t,16>(0),aie::eq(g,int16_t(0x8000)));
          first=aie::select(first,aie::broadcast<int16_t,16>(0x7fc0),is_nan(g));
          const auto later=match&touched;
          sum=aie::select(sum,first,match&~touched);
          touched|=match;
          if (!later.empty()) {
            alignas(64) uint16_t lanes[16], contribution[16];
            aie::store_v(reinterpret_cast<int16_t*>(lanes),sum);
            aie::store_v(reinterpret_cast<int16_t*>(contribution),g);
            for (unsigned l=0;l<16;++l)
              if (later.test(l)) lanes[l]=accumulate(lanes[l],contribution[l]);
            sum=aie::load_v<16>(reinterpret_cast<const int16_t*>(lanes));
          }
        }
      }
      store_pixels(reinterpret_cast<int16_t*>(grad+ix*h.lanes+c),sum,both);
    }
  }
}

// Lane vectors only when every flat index fits I32, as the vector index
// lanes are I32 (the scalar path keeps I64 arithmetic).
inline bool lane_vectors(const Header& h) {
  return int64_t(h.y.input)*h.x.input<(int64_t(1)<<31) && (h.lanes==8 || h.lanes%16==0);
}
#endif
} // namespace

#if !defined(MAX_POOL_STRIPE_FORWARD_ONLY) && !defined(MAX_POOL_STRIPE_BACKWARD_ONLY)
extern "C" void max_pool_stripe_init(uint8_t* state,int32_t ih,int32_t iw,int32_t oh,int32_t ow,
    int32_t kh,int32_t kw,int32_t sy,int32_t sx,int32_t ph,int32_t pw,int32_t dh,int32_t dw,
    int32_t mode,int32_t valid_lanes,int32_t lanes) {
  auto& h=header(state);
  h={{ih,oh,kh,sy,ph,dh},{iw,ow,kw,sx,pw,dw},valid_lanes,lanes,0,0,bool(mode&2),bool(mode&4)};
  const int32_t span=(kh-1)*dh;
  const int32_t retained=(mode&1)?span/sy+1:span+1;
  const int32_t source_rows=(mode&1)?oh:ih;
  h.slots=retained<source_rows?retained:source_rows;
}

extern "C" void max_pool_stripe_push_forward(uint8_t* state,const uint32_t* input) {
  auto& h=header(state);
  const auto bytes=h.x.input*h.lanes*2;
  auto* destination=slot(state,h.pushed++,bytes);
  if(h.compact) {
    const auto* in=reinterpret_cast<const uint16_t*>(input);
    auto* out=reinterpret_cast<uint16_t*>(destination);
    // One L1 frame: transpose the compact DMA row [channel][x].
    for(int32_t x=0;x<h.x.input;++x)
      for(int32_t c=0;c<h.lanes;++c)out[x*h.lanes+c]=in[c*h.x.input+x];
  } else if(!h.relu) {
    copy_words(reinterpret_cast<uint32_t*>(destination),input,bytes/4);
  } else {
    const auto* bits=reinterpret_cast<const uint16_t*>(input);
    auto* out=reinterpret_cast<uint16_t*>(destination);
    int32_t j=0;
#if defined(__AIE_ARCH__)
    // Negative non-NaN values other than -0 become +0.
    for(;j+16<=bytes/2;j+=16) {
      const auto v=aie::load_unaligned_v<16>(reinterpret_cast<const int16_t*>(bits+j));
      const auto zero=aie::lt(v,int16_t(0))&aie::neq(v,int16_t(0x8000))&~is_nan(v);
      aie::store_unaligned_v(reinterpret_cast<int16_t*>(out+j),aie::select(v,aie::broadcast<int16_t,16>(0),zero));
    }
#endif
    for(;j<bytes/2;++j)out[j]=bits[j]>0x8000 && !nan(bits[j]) ? 0 : bits[j];
  }
}

extern "C" void max_pool_stripe_push_affine(uint8_t* state,const uint16_t* input,
                                           const uint8_t* coefficient,int32_t first) {
  auto& h=header(state);
  const int32_t length=h.x.input*h.lanes;
  auto* out=reinterpret_cast<uint16_t*>(slot(state,h.pushed++,length*2));
  // See coef_chunk's put_obj and XdnaAffine::Device: each 64-channel half
  // is one 4096-byte prologue record. The eight rows repeat coefficients.
  using namespace bn_affine_packet;
  const auto* half=coefficient+(first/half_channels)*half_bytes;
  const auto* scale=reinterpret_cast<const uint16_t*>(half);
  const auto* shift=reinterpret_cast<const uint32_t*>(half+bn_affine_packet::shift_bytes);
  const auto word=[&](int32_t at) {return coefficient_word(first%half_channels+at%h.lanes);};
#if defined(__AIE_ARCH__)
  alignas(64) uint16_t values[16], scales[16], narrowed[16];
  alignas(64) uint32_t shifts[16];
  const auto previous=aie::swap_rounding(aie::rounding_mode::conv_even);
  for(int32_t at=0;at<length;at+=16) {
    for(int32_t i=0;i<16;++i) {
      const auto at_word=word(at+i);
      values[i]=at+i<length?input[at+i]:0;
      scales[i]=scale[at_word];shifts[i]=shift[at_word];
    }
    aie::accum<accfloat,16> acc;
    acc.from_vector(aie::vector_cast<float>(aie::load_v<16>(shifts)));
    acc=aie::mac(acc,aie::vector_cast<bfloat16>(aie::load_v<16>(values)),
                    aie::vector_cast<bfloat16>(aie::load_v<16>(scales)));
    aie::store_v(narrowed,aie::vector_cast<uint16_t>(acc.to_vector<bfloat16>()));
    for(int32_t i=0;i<16 && at+i<length;++i)
      out[at+i]=narrowed[i]>0x8000 && !nan(narrowed[i])?0:narrowed[i];
  }
  aie::set_rounding(previous);
#else
  // Host numerical fixture. Products of normal BF16 values are exact in
  // FP32, so this models the same MAC and RNE boundary for those inputs.
  for(int32_t at=0;at<length;++at) {
    const auto w=word(at);
    const auto product=exact_float_bits::multiply(uint32_t(input[at])<<16,uint32_t(scale[w])<<16);
    const auto narrowed=fp32_bf16_bits::narrow(exact_float_bits::add(product,shift[w]));
    out[at]=narrowed>0x8000 && !nan(narrowed)?0:narrowed;
  }
#endif
}

extern "C" void max_pool_stripe_push_backward(uint8_t* state,const uint32_t* grad,const uint32_t* indices) {
  auto& h=header(state);
  const auto values=h.x.output*h.lanes;
  auto* out=reinterpret_cast<uint32_t*>(slot(state,h.pushed++,values*10));
  copy_words(out,indices,values*2);
  copy_words(out+values*2,grad,values/2);
}

#endif

#if !defined(MAX_POOL_STRIPE_NO_FORWARD) && !defined(MAX_POOL_STRIPE_BACKWARD_ONLY)
extern "C" void max_pool_stripe_forward(uint8_t* state,int32_t oy,uint16_t* values,int64_t* indices) {
  const auto& h=header(state);
  const int32_t y0=first_input(h.y,oy),y1=input_end(h.y,oy);
  const int32_t bytes=h.x.input*h.lanes*2;
#if defined(__AIE_ARCH__)
  if (lane_vectors(h)) {
    forward_lanes(h,state,oy,values,indices);
    for (int32_t ox=0;ox<h.x.output;++ox)
      for (int32_t c=h.valid_lanes;c<h.lanes;++c) {
        values[ox*h.lanes+c]=0;
        if(indices)indices[ox*h.lanes+c]=-1;
      }
    return;
  }
#endif
  for (int32_t ox=0;ox<h.x.output;++ox) {
    const int32_t x0=first_input(h.x,ox),x1=input_end(h.x,ox);
    for (int32_t c=0;c<h.valid_lanes;++c) {
      Maximum best{0xff80,int64_t(y0)*h.x.input+x0};
      for (int32_t iy=y0;iy<y1;iy+=h.y.dilation) {
        const auto* row=reinterpret_cast<const uint16_t*>(slot(state,iy,bytes));
        const int64_t base=int64_t(iy)*h.x.input;
        for (int32_t ix=x0;ix<x1;ix+=h.x.dilation)
          best.consider(row[ix*h.lanes+c],base+ix);
      }
      values[c]=best.value();
      if(indices)indices[c]=best.index;
    }
    for (int32_t c=h.valid_lanes;c<h.lanes;++c) {
      values[c]=0;
      if(indices)indices[c]=-1;
    }
    values+=h.lanes;
    if(indices)indices+=h.lanes;
  }
}

// Pack the index immediately after the BF16 row. Both lanes travel via
// core MM2S 0 to one shim output chain, not to separate physical routes.
extern "C" void max_pool_stripe_forward_packed(uint8_t* state,int32_t oy,uint8_t* out) {
  const auto bytes=header(state).x.output*header(state).lanes*2;
  max_pool_stripe_forward(state,oy,reinterpret_cast<uint16_t*>(out),reinterpret_cast<int64_t*>(out+bytes));
}

#endif

#if !defined(MAX_POOL_STRIPE_FORWARD_ONLY) && !defined(MAX_POOL_STRIPE_NO_BACKWARD)
extern "C" void max_pool_stripe_backward(uint8_t* state,int32_t iy,uint16_t* grad) {
  const auto& h=header(state);
  const int32_t values=h.x.output*h.lanes, bytes=values*10;
#if defined(__AIE_ARCH__)
  if (lane_vectors(h)) {
    backward_lanes(h,state,iy,grad);
    for (int32_t ix=0;ix<h.x.input;++ix)
      for (int32_t c=h.valid_lanes;c<h.lanes;++c) grad[ix*h.lanes+c]=0;
    return;
  }
#endif
  const int32_t y0=first_output(h.y,iy),y1=output_end(h.y,iy);
  const int64_t base=int64_t(iy)*h.x.input;
  for (int32_t ix=0;ix<h.x.input;++ix) {
    const int32_t x0=first_output(h.x,ix),x1=output_end(h.x,ix);
    const int64_t position=base+ix;
    for (int32_t c=0;c<h.valid_lanes;++c) {
      uint16_t sum=0;
      for (int32_t oy=y0;oy<y1;++oy) {
        const auto* raw=slot(state,oy,bytes);
        const auto* indices=reinterpret_cast<const int64_t*>(raw);
        const auto* source=reinterpret_cast<const uint16_t*>(raw+values*8);
        for (int32_t ox=x0;ox<x1;++ox) {
          const int32_t i=ox*h.lanes+c;
          if(indices[i]==position)sum=accumulate(sum,source[i]);
        }
      }
      grad[c]=sum;
    }
    for (int32_t c=h.valid_lanes;c<h.lanes;++c)grad[c]=0;
    grad+=h.lanes;
  }
}
#endif
