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

// bfp16ebs8 group of 8 bf16 values (bits v[0], v[st], ..): one exponent
// byte (the largest biased exponent e_max), then 8 int8 mantissas
// RNE(f 2^(133 - e_max)) clamped to [-128, 127], as conv_pack.cpp's
// xdna_conv3x3w_pack_weights_plan_bfp16.  With M the significand with its
// hidden bit (value M 2^(max(e, 1) - 134)), that is M >> (e_max + 1 -
// max(e, 1)) rounded to nearest even: integer ops only.
static inline void quantize8(const uint16_t *__restrict v, int st, uint8_t *__restrict o) {
  int mx = 0;
  for (int l = 0; l < 8; ++l) {
    const int e = (v[l * st] >> 7) & 0xFF;
    mx = e > mx ? e : mx;
  }
  o[0] = uint8_t(mx);
  for (int l = 0; l < 8; ++l) {
    const uint16_t b = v[l * st];
    const int e = (b >> 7) & 0xFF;
    const int m = (e ? 0x80 : 0) | (b & 0x7F);
    int sh = mx + 1 - (e ? e : 1);
    sh = sh > 15 ? 15 : sh;
    int q = m;
    if (sh > 0) {
      const int r = m >> sh, rem = m & ((1 << sh) - 1), half = 1 << (sh - 1);
      q = r + ((rem > half || (rem == half && (r & 1))) ? 1 : 0);
    }
    if (b & 0x8000) q = -q;
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    o[1 + l] = uint8_t(int8_t(q));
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
  const uint16_t *v = reinterpret_cast<const uint16_t *>(in);
  uint8_t *ob = reinterpret_cast<uint8_t *>(out);
  for (int n16 = 0; n16 < 4; ++n16)
    for (int k8 = 0; k8 < 8; ++k8)
      for (int two = 0; two < 2; ++two)
        for (int nl = 0; nl < 8; ++nl) {
          uint8_t *o = ob + (((n16 * 8 + k8) * 2 + two) * 8 + nl) * 9;
          const int nb = (n16 & 1) * 2 + two, kb = k8 & 3;  // n block, k block in their chunk
          if (mode == 0) {  // chunk (rl = n16 / 2, h = k8 / 4), [kb ci blk][nb co blk][a = k][e = nl]
            const int c = (n16 >> 1) * 2 + (k8 >> 2);
            quantize8(v + c * 1024 + ((kb * 4 + nb) * 8) * 8 + nl, 8, o);
          } else {  // chunk (rl = k8 / 4, h = n16 / 2), [nb ci blk][kb co blk][a = nl][e = k]
            const int c = (k8 >> 2) * 2 + (n16 >> 1);
            quantize8(v + c * 1024 + ((nb * 4 + kb) * 8 + nl) * 8, 1, o);
          }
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
