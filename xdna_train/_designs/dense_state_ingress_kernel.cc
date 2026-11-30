#include <cstdint>

// Input contains enclosing shim words, field then row parity then column
// parity. Even and odd compact rows can begin on opposite halfwords.
extern "C" void dense_state_ingress(const uint16_t* in, uint16_t* out,
                                    int rows, int cols, int flags) {
  constexpr int chunk = 1024;
  // A moment-only pass delivers just one BF16 field; it never touches
  // the other state fields or widens a partial word into a neighbour.
  const int base = flags & 32 ? 0 : 2 * chunk;
  for (int i = 0; i < (base ? 5 * chunk : chunk); ++i) out[i] = 0;
  if (!rows || !cols) return;
  // Compact input is contiguous. The even-K single-P envelope (bit 4)
  // also visits one row and column part but alternates its selected halfword.
  // Otherwise DMA visits the separate parity parts before the next field.
  const bool compact = flags & 64, ordered = flags & (64 | 16);
  const int row_parts = ordered ? 1 : 1 + (flags & 1);
  const int col_parts = ordered ? 1 : 1 + ((flags >> 1) & 1);
  const int high = compact ? 0 : (flags >> 2) & 1;
  const int fields = !ordered && (flags & 8) ? 3 : 1;
  const int alternating = ordered && !compact, stride = compact ? 1 : 2;
  for (int field = 0; field < fields; ++field) {
    for (int rp = 0; rp < row_parts; ++rp) {
      for (int cp = 0; cp < col_parts; ++cp) {
        const int lane = high ^ rp ^ cp;
        for (int r = rp; r < rows; r += row_parts) {
          for (int c = cp; c < cols; c += col_parts) {
            const int tiled = (((c / 8 * 4 + r / 8) * 8 + c % 8) * 8 + r % 8);
            out[base + field * chunk + tiled] = in[lane ^ (c & alternating)];
            in += stride;
          }
        }
      }
    }
  }
}
