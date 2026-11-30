#include "slice_sum_handoff.h"
#include "window_inputs.h"
#include <cassert>

int main() {
  namespace handoff = slice_sum_handoff;
  constexpr int64_t batch=64, h=64, w=64, channels=4, wp=w+2;
  constexpr int64_t logical=batch*(h+2)*wp;
  constexpr int64_t groups=(logical+2047)/2048;
  const int64_t required=groups*2048+dw_stream::direct_tail(wp);
  assert(groups==137 && required==137*2048+198);
  // The two parents accompanying one channel-slice write each.  Ch 0..2
  // and ch 3 are disjoint; the complete add is the dW reader's exact dY.
  assert(handoff::admit(channels,true,true,true));
  assert(!handoff::admit(channels,true,false,true));
  assert(!handoff::admit(channels,true,true,false));
  assert(handoff::input(128,1,true,false));
  assert(!handoff::input(64,1,true,false));
  assert(!handoff::input(128,1,true,true));
  assert(!handoff::input(128,1,false,false));
  constexpr size_t row_bytes=128*sizeof(uint16_t);
  const size_t extent=required*row_bytes;
  const auto rows=window_inputs::output_rows(wp,logical,128,required*128,extent);
  assert(rows && rows->strips==1 && rows->wp==wp && rows->rows==logical && rows->row_stride==128);
  assert(handoff::publication(groups,rows->wp,rows->rows,rows->row_stride,rows->bytes,true,true));
  assert(!handoff::publication(groups,wp,logical,128,extent-1,true,true));
  assert(!handoff::publication(groups,wp,logical,128,extent,false,true));
  assert(!handoff::publication(groups,wp,logical,128,extent,true,false));
}
