#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>

namespace xdna_pack {
using vi = aie::vector<int32_t, 16>;
inline vi ibcast(int32_t v) { return aie::broadcast<int32_t, 16>(v); }

// bfp16ebs8 groups of 8 bf16 values: one exponent byte (the largest
// biased exponent e_max), then 8 int8 mantissas RNE(f 2^(133 - e_max))
// clamped to [-128, 127], as conv_pack.cpp's
// xdna_conv3x3w_pack_weights_plan_bfp16.  With M the significand with its
// hidden bit (value M 2^(max(e, 1) - 134)), that is M >> (e_max + 1 -
// max(e, 1)) rounded to nearest even: integer ops only (no rounding-mode
// dependence, bf16 subnormals as the host packer).  16 groups at once, one
// per lane: rows[l] holds value l of each group.  AIE2P has no per-lane
// variable shift: the shift is 4 selects of constant shifts (8, 4, 2, 1).
inline vi widen(aie::vector<int16_t, 16> x) { return aie::unpack(x); }
inline aie::vector<int16_t, 16> narrow(vi x) {
  aie::accum<acc32, 16> a;
  a.from_vector(x);
  return a.template to_vector<int16_t>(0);
}
// The 15 magnitude bits of a sign-extended bf16 pattern (b & 0x7FFF).
inline vi magnitude(vi b) { return aie::sub(b, aie::upshift(aie::downshift(b, 15), 15)); }

// q[0] = the exponent bytes, q[1 + l] = the mantissas of value l (int16 lanes).
// Shared by native-state, flat and bias packing. Only pointers cross the
// call; the vector temporaries stay within the quantizer. External inline
// linkage emits one COMDAT body per core, including mixed packing images.
inline __attribute__((noinline)) void quantize16(const aie::vector<int16_t, 16> *rows, int16_t (*q)[16]) {
  vi emax = ibcast(0);
  #pragma clang loop unroll(disable)
  for (int l = 0; l < 8; ++l) emax = aie::max(emax, aie::downshift(magnitude(widen(rows[l])), 7));
  aie::store_v(q[0], narrow(emax));
  const vi emax1 = aie::add(emax, ibcast(1));
  #pragma clang loop unroll(disable)
  for (int l = 0; l < 8; ++l) {
    const vi b = widen(rows[l]);
    const vi a = magnitude(b);
    const vi e = aie::downshift(a, 7);
    const auto normal = aie::gt(e, ibcast(0));
    const vi m = aie::add(aie::sub(a, aie::upshift(e, 7)), aie::select(ibcast(0), ibcast(0x80), normal));
    vi sh = aie::min(aie::sub(emax1, aie::max(e, ibcast(1))), ibcast(15));
    // Keep the lane shift in this leaf: an outlined vector call increases
    // both the linked text and the spill needed by packing-only images.
    vi x = aie::upshift(m, 16);
    for (int k = 8; k > 0; k >>= 1) {
      const auto take = aie::ge(sh, ibcast(k));
      x = aie::select(x, aie::downshift(x, k), take);
      sh = aie::select(sh, aie::sub(sh, ibcast(k)), take);
    }
    // Round the shifted significand with 16 fraction bits to nearest even.
    const vi h = aie::downshift(x, 16);
    const vi lsb = aie::sub(h, aie::upshift(aie::downshift(h, 1), 1));
    vi r = aie::downshift(aie::add(aie::add(x, ibcast(0x7fff)), lsb), 16);
    r = aie::select(r, aie::sub(ibcast(0), r), aie::lt(b, ibcast(0)));
    aie::store_v(q[1 + l], narrow(aie::max(aie::min(r, ibcast(127)), ibcast(-128))));
  }
}

}  // namespace xdna_pack
