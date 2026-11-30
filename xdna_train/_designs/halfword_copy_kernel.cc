// BF16 is transported as opaque halfwords. In boundary mode, replace
// only the unowned lane from the incoming predecessor word before release.
#include <stdint.h>
#include "exact_float_bits.h"
#include "fp32_bf16_bits.h"

#if defined(__AIE_ARCH__)
#include "halfword_leaky_vector.h"
#endif

extern "C" void halfword_leaky(const uint16_t *source, uint16_t *target,
    unsigned live, unsigned src_lane, unsigned dst_lane, uint32_t slope) {
#if defined(__AIE_ARCH__)
  using namespace halfword_leaky_vector;
  const auto rounding = aie::swap_rounding(aie::rounding_mode::floor);
  const auto saturation = aie::swap_saturation(aie::saturation_mode::none);
  const auto coefficient = decode(slope);
  const auto apply = [&](const uint32_t* src, uint32_t* dst) {
    const auto source_pair = aie::load_v<16>(src);
    const auto target_pair = aie::load_v<16>(dst);
    const auto selected = src_lane ? hi(source_pair, 16) : band(source_pair, 0xffff);
    const auto value = leaky(selected, coefficient);
    const auto merged = dst_lane ? aie::add(lo(value, 16), band(target_pair, 0xffff))
                                 : aie::add(value, band(target_pair, 0xffff0000));
    aie::store_v(dst, merged);
  };
  unsigned i = 0;
  for (; i + 16 <= live; i += 16) {
    apply(reinterpret_cast<const uint32_t*>(source) + i, reinterpret_cast<uint32_t*>(target) + i);
  }
  if (i < live) {
    alignas(64) uint32_t src[16]{}, dst[16]{};
    const unsigned bytes = (live - i) * sizeof(uint32_t);
    __builtin_memcpy(src, source + 2*i, bytes);
    __builtin_memcpy(dst, target + 2*i, bytes);
    apply(src, dst);
    __builtin_memcpy(target + 2*i, dst, bytes);
  }
  aie::set_saturation(saturation);
  aie::set_rounding(rounding);
#else
  for(unsigned i=0;i<live;++i) {
    const uint32_t bits=uint32_t(source[2*i+src_lane])<<16;
    const bool positive=(bits-1)<0x7f800000U;
    target[2*i+dst_lane]=fp32_bf16_bits::narrow(
        positive?bits:exact_float_bits::multiply(bits,slope));
  }
#endif
}

extern "C" void halfword_copy(const uint16_t *source, uint16_t *target,
    unsigned live, unsigned src_lane, unsigned dst_lane, unsigned mode) {
  if (mode == 1) {
    target[dst_lane ^ 1] = source[dst_lane ^ 1];
    return;
  }
  if (mode == 4) {
    // Preserve all untouched words from the immutable predecessor frame.
    for (unsigned i=0;i<2*live;++i) target[i]=source[i];
    return;
  }
  if (mode & 0x80000000U) {
    // Compact channel-major tile -> full 128-lane raster pixels.
    for (unsigned x=0;x<live;++x)
      for (unsigned c=0;c<128;++c)
        target[x*128+c]=c<src_lane?source[c*live+x]:0;
    return;
  }
  if (mode > 4) {
    const unsigned pitch=mode-4;
    unsigned row=src_lane%pitch;
    for (unsigned i=0;i<live;++i) {
      const unsigned j=2*(i*pitch+(row*row)%pitch);
      target[j]=source[2*i]; target[j+1]=source[2*i+1];
      if (++row==pitch) row=0;
    }
    return;
  }
  if (mode == 3) {
    for (unsigned i=0;i<live;++i) target[2*i+dst_lane]=0;
    return;
  }
  if (mode == 2) {
    for (unsigned i=0;i<live;++i) target[2*i+dst_lane]=source[2*i+src_lane];
    return;
  }
  for (unsigned i = 0; i < live; ++i) target[dst_lane + i] = source[src_lane + i];
}

// A destination envelope is an entire 128-channel pixel. The previous
// plane is immutable; one or two source bands are applied before draining.
extern "C" void halfword_raster(const uint16_t *source, uint16_t *target,
    unsigned mode, unsigned rows, unsigned start, unsigned logical_rows,
    unsigned pitch, unsigned raster_rows, unsigned source_stride,
    unsigned src_lane, unsigned dst_lane, unsigned live) {
  for (unsigned r=0; r<rows; ++r, target+=128) {
    const unsigned p=start+r;
    const unsigned x=p%pitch, y=(p%raster_rows)/pitch;
    const bool valid=p<logical_rows && x && x+1<pitch && y && y+1<raster_rows/pitch;
    if (mode<=1) {
      for (unsigned c=0; c<128; ++c)
        target[c]=(mode==1 && valid && c<live)?source[r*source_stride+c]:0;
    } else if (valid) {
      for (unsigned c=0; c<live; ++c)
        target[dst_lane+c]=source[r*source_stride+src_lane+c];
    }
  }
}
