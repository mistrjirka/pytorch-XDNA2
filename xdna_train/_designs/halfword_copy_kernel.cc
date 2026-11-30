// BF16 is transported as opaque halfwords. In boundary mode, replace
// only the unowned lane from the incoming predecessor word before release.
#include <stdint.h>
#include "exact_float_bits.h"
#include "fp32_bf16_bits.h"

#if defined(__AIE_ARCH__)
#include <aie_api/aie.hpp>
#endif

extern "C" void halfword_leaky(const uint16_t *source, uint16_t *target,
    unsigned live, unsigned src_lane, unsigned dst_lane, uint32_t slope) {
#if defined(__AIE_ARCH__)
  // Vector lanes are exact: widening BF16 to FP32 is exact, the IEEE
  // multiply matches the scalar software multiply bit for bit on finite
  // inputs, and the positive test and narrowing below replicate the scalar
  // integer arithmetic. Subnormal inputs may differ if the core flushes
  // them; NaN payloads canonicalize to 0x7fc0 exactly like the scalar.
  // Only scalar-first-operand bit_and and shifts on signed vectors are
  // used (Peano cannot lower 16-lane 32-bit vector-vector bit_and).
  const auto vslope = aie::broadcast<float, 16>(*reinterpret_cast<const float*>(&slope));
  const auto zero = aie::broadcast<int32_t, 16>(0);
  const auto one = aie::broadcast<int32_t, 16>(1);
  unsigned i = 0;
  for (; i + 16 <= live; i += 16) {
    // 16 consecutive pairs; the kernel reads src_lane and writes dst_lane.
    aie::vector<int32_t, 16> pair = aie::load_v<16>(reinterpret_cast<const int32_t*>(source) + i);
    aie::vector<int32_t, 16> keep = aie::load_v<16>(reinterpret_cast<const int32_t*>(target) + i);
    aie::vector<int32_t, 16> half = (src_lane == 0) ? aie::bit_and(0xffff, pair)
                                                      : aie::downshift(pair, 16);
    // Lane value in FP32 position; arithmetic shifts cancel for lane 1.
    aie::vector<int32_t, 16> bits = aie::upshift(half, 16);
    // Unsigned (bits-1) < 0x7f800000 via a signed borrow test.
    const auto positive = aie::lt(aie::sub(aie::sub(bits, one),
        aie::broadcast<int32_t, 16>(0x7f800000)), zero);
    aie::vector<float, 16> value = aie::select(aie::vector_cast<float>(bits),
        aie::mul(aie::vector_cast<float>(bits), vslope).to_vector<float>(), positive);
    aie::vector<int32_t, 16> raw = aie::vector_cast<int32_t>(value);
    const auto nan = aie::gt(aie::bit_and(0x7fffffff, bits), aie::broadcast<int32_t, 16>(0x7f800000));
    raw = aie::select(raw, aie::broadcast<int32_t, 16>(0x7fc00000), nan);
    // Round to nearest even, matching fp32_bf16_bits::narrow.
    aie::vector<int32_t, 16> shifted = aie::downshift(raw, 16);
    aie::vector<int32_t, 16> narrow = aie::downshift(aie::add(raw, aie::add(
        aie::broadcast<int32_t, 16>(0x7fff), aie::bit_and(1, shifted))), 16);
    aie::vector<int32_t, 16> merged = (dst_lane == 0)
        ? aie::add(narrow, aie::upshift(aie::downshift(keep, 16), 16))
        : aie::add(aie::upshift(narrow, 16), aie::bit_and(0xffff, keep));
    aie::store_v(reinterpret_cast<int32_t*>(target) + i, merged);
  }
  for (; i < live; ++i) {
    const uint32_t bits=uint32_t(source[2*i+src_lane])<<16;
    const bool positive=(bits-1)<0x7f800000U;
    target[2*i+dst_lane]=fp32_bf16_bits::narrow(
        positive?bits:exact_float_bits::multiply(bits,slope));
  }
  return;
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
