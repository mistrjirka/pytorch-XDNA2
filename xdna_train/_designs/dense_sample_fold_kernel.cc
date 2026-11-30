// Bounded fold/unfold of a complete sample. BF16 values are opaque uint16_t
// bits. DMA always writes aligned words; the core assembles odd neighbours.
#include <stdint.h>

extern "C" void dense_sample_fold(const uint16_t *in, uint16_t *out,
    unsigned channels, unsigned pixels, unsigned image_lanes,
    unsigned sample_lanes, unsigned state_c, unsigned state_p,
    unsigned state_stride, unsigned mode) {
  // mode 0: fold, 1: unfold, 2: zero sample (padded batch rows).
  const bool unfold = mode == 1;
  const unsigned n = unfold ? image_lanes * pixels : sample_lanes;
  for (unsigned i = 0; i < n; ++i) out[i] = 0;
  if (mode == 2) return;
  const unsigned stride = state_c ? state_stride : 1;
  unsigned sample = 0, row = 0, column = 0;
  for (unsigned c = 0; c < channels; ++c) {
    unsigned image = c;
    for (unsigned p = 0; p < pixels; ++p, image += image_lanes) {
      out[unfold ? image : sample] = in[unfold ? sample : image];
      // Consecutive logical values move down a state column. Step the
      // cursor rather than dividing and taking a remainder for each lane.
      sample += stride;
      if (state_c && ++row == state_p) {
        row = 0;
        sample = ++column;
      }
    }
  }
}
