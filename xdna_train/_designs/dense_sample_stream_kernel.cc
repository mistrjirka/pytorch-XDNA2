// BF16 payloads are opaque bits; no conversion or arithmetic on the values.
#include <stdint.h>
#if defined(__AIE_ARCH__)
#include <aie_api/aie.hpp>
#endif

namespace {
// out[0, n) = in[0, n) as raw halfwords; `in` may be one halfword off a word.
void copy_lanes(const uint16_t* in, uint16_t* out, unsigned n) {
  unsigned i = 0;
#if defined(__AIE_ARCH__)
  for (; i + 32 <= n; i += 32)
    aie::store_unaligned_v(reinterpret_cast<int16_t*>(out + i),
                           aie::load_unaligned_v<32>(reinterpret_cast<const int16_t*>(in + i)));
#endif
  for (; i < n; ++i) out[i] = in[i];
}
void zero_lanes(uint16_t* out, unsigned n) {
  unsigned i = 0;
#if defined(__AIE_ARCH__)
  for (; i + 32 <= n; i += 32)
    aie::store_unaligned_v(reinterpret_cast<int16_t*>(out + i), aie::zeros<int16_t, 32>());
#endif
  for (; i < n; ++i) out[i] = 0;
}
} // namespace

extern "C" void dense_sample_stream(const uint16_t *in, uint16_t *out,
    unsigned mode, unsigned records, unsigned input_pitch, unsigned output_pitch,
    unsigned live, unsigned shift) {
  for (unsigned r = 0; r < records; ++r) {
    if (mode == 2) {
      // Second input of an odd compact row-pair bridge. The output lock is
      // still held from the first input, so DMA can only see complete words.
      out[1] = in[0];
    } else {
      unsigned i = 0;
      if (mode != 1) {
        copy_lanes(in + shift, out, live);
        i = live;
      }
      if (i < output_pitch) zero_lanes(out + i, output_pitch - i);
    }
    in += input_pitch;
    out += output_pitch;
  }
}
