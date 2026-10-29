// XDNA2 Adam / AdamW step of one 1024-value chunk of a parameter's state
// (adam.py), as torch's fused Adam (aten _fused_adam_: bf16 parameter and
// state, fp32 math):
//   g  = bf16(G)                     the gradient as torch sees it (bf16)
//   p *= decay                       (AdamW: 1 - lr wd; Adam: 1)
//   g += wd p                        (Adam's L2 decay; AdamW: wd = 0)
//   m  = m + (1 - b1) (g - m)        (exp_avg.lerp_, weight < 0.5)
//   v  = v b2 + ((1 - b2) g) g
//   p  = p + (nstep m) / (sqrt(v) ibc2 + eps),  nstep = -lr / bc1, ibc2 = 1 / sqrt(bc2)
// each stored rounded to bf16 (nearest even).  Differences from torch: ibc2
// is a host constant (torch divides by sqrt(bc2)), sqrt(v) = v rsqrt(v) and
// the division a reciprocal, both Newton steps (AIE2P has no fp32 divide or
// sqrt; its fp32 multiply is emulated).  tests/run_adam_hw.py bounds the
// effect on the bf16 results: P within 1 ulp (99.998 % exact), M, V exact.
// TODO(speed): ~1.75 ns per value on 32 cores (resnet18's 11 M parameters
// ~20 ms NPU), bound by the emulated multiply (~27 per 16 values).  One
// Newton step fewer each is 22 % faster but up to 20 ulp off; the upgrade is
// native bf16 MACs on hi + lo splits where fp32 is not needed (the update
// term needs ~2^-12).  Revisit when the optimizer's NPU time shows in a step
// breakdown.
//   in:  [G fp32 x 1024 | P | M | V bf16 x 1024];  out: [P | M | V] updated
//   prm: adam.py PRM floats, in PRM_* order.

#include <stdint.h>
#include <aie_api/aie.hpp>

enum { PRM_NSTEP, PRM_IBC2, PRM_EPS, PRM_C1, PRM_B2, PRM_C2, PRM_WD, PRM_DECAY };
constexpr int kChunk = 1024;

using vf = aie::vector<float, 16>;
using vi = aie::vector<int32_t, 16>;

static inline vf mulf(vf a, vf b) { return aie::mul(a, b).template to_vector<float>(); }
static inline vf bcast(float v) { return aie::broadcast<float, 16>(v); }
static inline vi ibcast(int32_t v) { return aie::broadcast<int32_t, 16>(v); }

// bf16 bits -> fp32 (exact).
static inline vf load_bf16(const bfloat16 *p) {
  aie::accum<accfloat, 16> a;
  a.from_vector(aie::load_v<16>(p));
  return a.template to_vector<float>();
}
// fp32 rounded to bf16, nearest even, kept in the upper 16 bits (integer ops:
// no rounding-mode dependence).  A NaN stays NaN (a signalling NaN with only
// low mantissa bits could round to inf: torch gives NaN there; not seen from
// these inputs).
// Shifts only: Peano cannot lower a 16-lane integer bit_and (G_AND <8 x s64>).
static inline vi round_bits(vf x) {
  const vi b = aie::vector_cast<int32_t>(x);
  const vi h = aie::downshift(b, 16);
  const vi lsb = aie::sub(h, aie::upshift(aie::downshift(h, 1), 1));  // h & 1 (arithmetic shift)
  return aie::add(aie::add(b, ibcast(0x7fff)), lsb);
}
static inline vf round_bf16(vf x) {
  return aie::vector_cast<float>(aie::upshift(aie::downshift(round_bits(x), 16), 16));
}
static inline void store_bf16(bfloat16 *p, vf x) {
  // The upper 16 bits after an arithmetic shift are an int16 (no saturation).
  aie::accum<acc32, 16> a;
  a.from_vector(aie::downshift(round_bits(x), 16));
  aie::store_v(reinterpret_cast<int16_t *>(p), a.template to_vector<int16_t>(0));
}
// 1 / sqrt(x), x > 0 normal: bit-trick guess (0.2 %), 3 Newton steps.
static inline vf rsqrt(vf x) {
  vf y = aie::vector_cast<float>(aie::sub(ibcast(0x5f3759df), aie::downshift(aie::vector_cast<int32_t>(x), 1)));
  const vf hx = mulf(x, bcast(0.5f));
  for (int it = 0; it < 3; ++it) y = mulf(y, aie::sub(bcast(1.5f), mulf(hx, mulf(y, y))));
  return y;
}
// 1 / x, x > 0 normal: bit-trick guess (12 %), 4 Newton steps.
static inline vf recip(vf x) {
  vf y = aie::vector_cast<float>(aie::sub(ibcast(0x7ef311c3), aie::vector_cast<int32_t>(x)));
  for (int it = 0; it < 4; ++it) y = mulf(y, aie::sub(bcast(2.f), mulf(x, y)));
  return y;
}

// bfp16ebs8 groups of 8 bf16 values: one exponent byte (the largest
// biased exponent e_max), then 8 int8 mantissas RNE(f 2^(133 - e_max))
// clamped to [-128, 127], as conv_pack.cpp's
// xdna_conv3x3w_pack_weights_plan_bfp16.  With M the significand with its
// hidden bit (value M 2^(max(e, 1) - 134)), that is M >> (e_max + 1 -
// max(e, 1)) rounded to nearest even: integer ops only (no rounding-mode
// dependence, bf16 subnormals as the host packer).  16 groups at once, one
// per lane: rows[l] holds value l of each group.  AIE2P has no per-lane
// variable shift: the shift is 4 selects of constant shifts (8, 4, 2, 1).
static inline vi widen(aie::vector<int16_t, 16> x) { return aie::unpack(x); }
static inline aie::vector<int16_t, 16> narrow(vi x) {
  aie::accum<acc32, 16> a;
  a.from_vector(x);
  return a.template to_vector<int16_t>(0);
}
// x >> s per lane, s in [0, 15].
static inline vi shift_right_lanes(vi x, vi s) {
  for (int k = 8; k > 0; k >>= 1) {
    const auto take = aie::ge(s, ibcast(k));
    x = aie::select(x, aie::downshift(x, k), take);
    s = aie::select(s, aie::sub(s, ibcast(k)), take);
  }
  return x;
}
// The 15 magnitude bits of a sign-extended bf16 pattern (b & 0x7FFF).
static inline vi magnitude(vi b) { return aie::sub(b, aie::upshift(aie::downshift(b, 15), 15)); }

// q[0] = the exponent bytes, q[1 + l] = the mantissas of value l (int16 lanes).
static inline void quantize16(const aie::vector<int16_t, 16> *rows, int16_t (*q)[16]) {
  vi emax = ibcast(0);
  for (int l = 0; l < 8; ++l) emax = aie::max(emax, aie::downshift(magnitude(widen(rows[l])), 7));
  aie::store_v(q[0], narrow(emax));
  const vi emax1 = aie::add(emax, ibcast(1));
  for (int l = 0; l < 8; ++l) {
    const vi b = widen(rows[l]);
    const vi a = magnitude(b);
    const vi e = aie::downshift(a, 7);
    const auto normal = aie::gt(e, ibcast(0));
    const vi m = aie::add(aie::sub(a, aie::upshift(e, 7)), aie::select(ibcast(0), ibcast(0x80), normal));
    const vi sh = aie::min(aie::sub(emax1, aie::max(e, ibcast(1))), ibcast(15));
    // M with 16 fraction bits, shifted, then rounded as round_bits.
    const vi x = shift_right_lanes(aie::upshift(m, 16), sh);
    const vi h = aie::downshift(x, 16);
    const vi lsb = aie::sub(h, aie::upshift(aie::downshift(h, 1), 1));
    vi r = aie::downshift(aie::add(aie::add(x, ibcast(0x7fff)), lsb), 16);
    r = aie::select(r, aie::sub(ibcast(0), r), aie::lt(b, ibcast(0)));
    aie::store_v(q[1 + l], narrow(aie::max(aie::min(r, ibcast(127)), ibcast(-128))));
  }
}

extern "C" {

// Half a conv weight object (4 n16 blocks: 64 output x 64 input channels,
// 4608 B, layout [n16][k8][2][8 n][1 + 8 k]) from 4 state chunks (adam.py:
// [2 co slices rl][2 ci halves h], each [4 ci blk][4 co blk][8 ci][8 co]).
//   mode 0, forward object (n = co, k = ci): n16 = 2 rl + co blk / 2,
//     k8 = 4 h + ci blk.
//   mode 1, dX object W'[ci][co] (n = ci, k = co): n16 = 2 h + ci blk / 2,
//     k8 = 4 rl + co blk.
// in holds a 5th chunk's worth of filler (the Adam stage's object size).
// Each ExternalFunction compiles this file on its own: one function each.
#ifdef PACK_ONLY
void pack_half(const bfloat16 *__restrict in, bfloat16 *__restrict out, int32_t mode) {
  const int16_t *v = reinterpret_cast<const int16_t *>(in);
  uint8_t *ob = reinterpret_cast<uint8_t *>(out);
  alignas(64) int16_t q[9][16];
  alignas(64) int16_t t[8][16];
  // 16 records per (n16, k8): lane two * 8 + nl.  Their 8 x 8 blocks as [l][nl]:
  // the forward chunk holds [a = l][e = nl], the dX chunk [a = nl][e = l].
  for (int n16 = 0; n16 < 4; ++n16)
    for (int k8 = 0; k8 < 8; ++k8) {
      const int kb = k8 & 3;
      // n block in its chunk: (n16 & 1) * 2 + two
      const int nb = (n16 & 1) * 2;
      aie::vector<int16_t, 64> b0, b1;
      if (mode == 0) {  // chunk (rl = n16 / 2, h = k8 / 4), [kb ci blk][nb co blk]
        const int16_t *c = v + ((n16 >> 1) * 2 + (k8 >> 2)) * 1024 + (kb * 4 + nb) * 64;
        b0 = aie::load_v<64>(c);
        b1 = aie::load_v<64>(c + 64);
      } else {  // chunk (rl = k8 / 4, h = n16 / 2), [nb ci blk][kb co blk]
        const int16_t *c = v + ((k8 >> 2) * 2 + (n16 >> 1)) * 1024 + (nb * 4 + kb) * 64;
        b0 = aie::transpose(aie::load_v<64>(c), 8, 8);
        b1 = aie::transpose(aie::load_v<64>(c + 256), 8, 8);
      }
      // Rows through memory: Peano miscompiles aie::concat of two 8-lane
      // int16 halves (both halves become the second; seen on hardware).
      for (int l = 0; l < 8; ++l) {
        aie::store_v(t[l], b0.extract<8>(l));
        aie::store_v(t[l] + 8, b1.extract<8>(l));
      }
      aie::vector<int16_t, 16> rows[8];
      for (int l = 0; l < 8; ++l) rows[l] = aie::load_v<16>(t[l]);
      quantize16(rows, q);
      // Records [1 + 8 k] of 9 B: byte stores (not word aligned).
      uint8_t *o = ob + (n16 * 8 + k8) * 16 * 9;
      for (int j = 0; j < 16; ++j)
        for (int s = 0; s < 9; ++s) o[j * 9 + s] = uint8_t(q[s][j]);
    }
}

#endif

#ifdef PARAMS_ONLY
// The step's scalars from the first object of the dispatch (adam.py).
void adam_params(const bfloat16 *__restrict in, float *__restrict prm) {
  const float *f = reinterpret_cast<const float *>(in);
  for (int i = 0; i < 8; ++i) prm[i] = f[i];
}

#endif

#ifdef ADAM_ONLY
void adam_chunk(const bfloat16 *__restrict in, bfloat16 *__restrict out, const float *__restrict prm) {
  const vf nstep = bcast(prm[PRM_NSTEP]), ibc2 = bcast(prm[PRM_IBC2]), eps = bcast(prm[PRM_EPS]);
  const vf c1 = bcast(prm[PRM_C1]), b2 = bcast(prm[PRM_B2]), c2 = bcast(prm[PRM_C2]);
  const vf wd = bcast(prm[PRM_WD]), decay = bcast(prm[PRM_DECAY]);
  const bool l2 = prm[PRM_WD] != 0.f, decoupled = prm[PRM_DECAY] != 1.f;
  // sqrt(v) = v rsqrt(max(v, tiny)): v = 0 gives 0 (rsqrt(0) is inf).  tiny
  // is far above the smallest normal: 0.5 tiny (inside rsqrt) must not flush
  // to zero.  Below tiny the error is hidden by eps.
  const vf tiny = bcast(1e-30f);
  const float *g = reinterpret_cast<const float *>(in);
  const bfloat16 *s = in + 2 * kChunk;
  for (int i = 0; i < kChunk; i += 16) {
    vf gv = round_bf16(aie::load_v<16>(g + i));
    vf p = load_bf16(s + i), m = load_bf16(s + kChunk + i), v = load_bf16(s + 2 * kChunk + i);
    if (decoupled) p = mulf(p, decay);
    if (l2) gv = aie::add(gv, mulf(p, wd));
    m = aie::add(m, mulf(c1, aie::sub(gv, m)));
    v = aie::add(mulf(v, b2), mulf(mulf(c2, gv), gv));
    const vf den = aie::add(mulf(mulf(v, rsqrt(aie::max(v, tiny))), ibc2), eps);
    p = aie::add(p, mulf(mulf(nstep, m), recip(den)));
    store_bf16(out + i, p);
    store_bf16(out + kChunk + i, m);
    store_bf16(out + 2 * kChunk + i, v);
  }
}

#endif
}  // extern "C"
