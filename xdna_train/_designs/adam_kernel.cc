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
// The loop runs 32 lanes: run_adam_hw.py's warm dispatch fell from about
// 2.47 to 1.89 ms (ABBA, two rounds) with bit-identical P, M and V.
// TODO(speed): still bound by the emulated multiply.  One Newton step fewer
// each is 22 % faster but up to 20 ulp off.  A bf16-piece rewrite (exact
// bf16 x constant-piece MACs, two pieces for the update term) needed fewer
// multiplies but more conversions, and was slower as written (gates/
// adam_kernel_variants_v1).  Revisit in the performance phase.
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
// Shared by native-state, flat and bias packing. Only pointers cross the
// call; the vector temporaries stay within the quantizer.
static inline __attribute__((noinline)) void quantize16(const aie::vector<int16_t, 16> *rows, int16_t (*q)[16]) {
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
#ifdef CONV4_PACK_ONLY
// Four slices provide 16 independent exponent groups. The map addresses
// rounded P in a column-local slab, never the DDR Adam record.
void pack_resident_four(const bfloat16* in, bfloat16* out, int slab_words, int slices) {
  const auto* p = reinterpret_cast<const int16_t*>(in);
  const auto* map = reinterpret_cast<const uint16_t*>(in) + slab_words;
  auto* bytes = reinterpret_cast<uint8_t*>(out);
  alignas(64) int16_t lanes[8][16], q[9][16];
  for (int base = 0; base < slices; base += 4) {
    const int count = slices - base < 4 ? slices - base : 4;
    for (int l = 0; l < 8; ++l)
      for (int j = 0; j < 16; ++j) {
        const int s = j / 4;
        const uint16_t at = s < count ? map[(base + s) * 32 + 4 * l + j % 4] : 0xffff;
        lanes[l][j] = at == 0xffff ? 0 : p[at];
      }
    aie::vector<int16_t,16> rows[8];
    for (int l = 0; l < 8; ++l) rows[l] = aie::load_v<16>(lanes[l]);
    quantize16(rows, q);
    for (int j = 0; j < 4 * count; ++j)
      for (int k = 0; k < 9; ++k) bytes[(4 * base + j) * 9 + k] = uint8_t(q[k][j]);
  }
}
#endif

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
      } else if (mode == 1) {  // chunk (rl = k8 / 4, h = n16 / 2), [nb ci blk][kb co blk]
        const int16_t *c = v + ((k8 >> 2) * 2 + (n16 >> 1)) * 1024 + (nb * 4 + kb) * 64;
        b0 = aie::transpose(aie::load_v<64>(c), 8, 8);
        b1 = aie::transpose(aie::load_v<64>(c + 256), 8, 8);
      }
      if (mode >= 2) {
        // Bias uses only k=0; the dense worker supplies the matching ones.
        // Do not read the aligned envelope's extra BF16 lane, even if nonzero.
        const int valid = mode - 2;
        for (int j = 0; j < 16; ++j) {
          const int n = n16 * 16 + j;
          t[0][j] = k8 == 0 && n < valid ? v[n] : 0;
        }
        for (int l = 1; l < 8; ++l)
          aie::store_v(t[l], aie::zeros<int16_t, 16>());
      } else {
        // Rows through memory: Peano miscompiles aie::concat of two 8-lane
        // int16 halves (both halves become the second; seen on hardware).
        for (int l = 0; l < 8; ++l) {
          aie::store_v(t[l], b0.extract<8>(l));
          aie::store_v(t[l] + 8, b1.extract<8>(l));
        }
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
  // Both objects start on a 32-byte boundary. A vector copy keeps the
  // scalar encodings untouched, including -0 and NaN payloads.
  aie::store_v(prm, aie::load_v<8>(reinterpret_cast<const float *>(in)));
}

#endif

#if defined(ADAM_ONLY) || defined(DENSE_ADAM_ONLY) || defined(CONV_ADAM_ONLY)
// 32 lanes match the fp32 multiply emulation, which always works on 32 lanes
// (aie_api muls_per_mul): a 16-lane loop wasted half of every multiply.
// No in-loop branches: on 32-lane vectors they make wide PHIs, and Peano's
// register bank selection asserts on them. One loop per decay mode would
// cost about 15 KB of code.
using vf32 = aie::vector<float, 32>;
using vi32 = aie::vector<int32_t, 32>;
static inline vf32 mul32(vf32 a, vf32 b) { return aie::mul(a, b).template to_vector<float>(); }
static inline vf32 bc32(float v) { return aie::broadcast<float, 32>(v); }
static inline vi32 ibc32(int32_t v) { return aie::broadcast<int32_t, 32>(v); }
static inline vf32 load32(const bfloat16 *p) {
  aie::accum<accfloat, 32> a;
  a.from_vector(aie::load_v<32>(p));
  return a.template to_vector<float>();
}
static inline vi32 round_bits32(vf32 x) {
  const vi32 b = aie::vector_cast<int32_t>(x);
  const vi32 h = aie::downshift(b, 16);
  const vi32 lsb = aie::sub(h, aie::upshift(aie::downshift(h, 1), 1));
  return aie::add(aie::add(b, ibc32(0x7fff)), lsb);
}
static inline vf32 round32(vf32 x) {
  return aie::vector_cast<float>(aie::upshift(aie::downshift(round_bits32(x), 16), 16));
}
static inline void store32(bfloat16 *p, vf32 x) {
  aie::accum<acc32, 32> a;
  a.from_vector(aie::downshift(round_bits32(x), 16));
  aie::store_v(reinterpret_cast<int16_t *>(p), a.template to_vector<int16_t>(0));
}
static inline vf32 rsqrt32(vf32 x) {
  vf32 y = aie::vector_cast<float>(aie::sub(ibc32(0x5f3759df), aie::downshift(aie::vector_cast<int32_t>(x), 1)));
  const vf32 hx = mul32(x, bc32(0.5f));
  for (int it = 0; it < 3; ++it) y = mul32(y, aie::sub(bc32(1.5f), mul32(hx, mul32(y, y))));
  return y;
}
static inline vf32 recip32(vf32 x) {
  vf32 y = aie::vector_cast<float>(aie::sub(ibc32(0x7ef311c3), aie::vector_cast<int32_t>(x)));
  for (int it = 0; it < 4; ++it) y = mul32(y, aie::sub(bc32(2.f), mul32(x, y)));
  return y;
}
// Store the unrounded FP32 intermediates at the call boundary. The two
// phases never keep live vector registers in the caller.
#ifdef DENSE_ADAM_ONLY
#define ADAM_PHASE inline __attribute__((always_inline))
using gradient_lane = bfloat16;
#else
#define ADAM_PHASE __attribute__((noinline))
using gradient_lane = float;
#endif
static ADAM_PHASE void adam_moments(const gradient_lane *g, const bfloat16 *s,
                                   bfloat16 *out, const float *prm, float *tile) {
  const vf32 c1 = bc32(prm[PRM_C1]), b2 = bc32(prm[PRM_B2]), c2 = bc32(prm[PRM_C2]);
  const vf32 wd = bc32(prm[PRM_WD]), decay = bc32(prm[PRM_DECAY]);
  // Lane masks, not branches: selecting keeps the untouched value bit-exact
  // (multiplying by 1 or adding 0 would not, for infinities and -0).
  const auto l2 = aie::neq(ibc32(prm[PRM_WD] != 0.f), ibc32(0));
  const auto decoupled = aie::neq(ibc32(prm[PRM_DECAY] != 1.f), ibc32(0));
#ifdef DENSE_ADAM_ONLY
  vf32 gv = load32(g);
#else
  vf32 gv = round32(aie::load_v<32>(g));
#endif
  vf32 p = load32(s), m = load32(s + kChunk), v = load32(s + 2 * kChunk);
  p = aie::select(p, mul32(p, decay), decoupled);
  gv = aie::select(gv, aie::add(gv, mul32(p, wd)), l2);
  m = aie::add(m, mul32(c1, aie::sub(gv, m)));
  v = aie::add(mul32(v, b2), mul32(mul32(c2, gv), gv));
  aie::store_v(tile, p);
  aie::store_v(tile + 32, m);
  aie::store_v(tile + 64, v);
  store32(out + kChunk, m);
  store32(out + 2 * kChunk, v);
}

static ADAM_PHASE void adam_parameter(bfloat16 *out, const float *prm, const float *tile) {
  const auto v = aie::load_v<32>(tile + 64);
  const auto den = aie::add(mul32(mul32(v, rsqrt32(aie::max(v, bc32(1e-30f)))),
                                  bc32(prm[PRM_IBC2])), bc32(prm[PRM_EPS]));
  const auto update = mul32(mul32(bc32(prm[PRM_NSTEP]), aie::load_v<32>(tile + 32)), recip32(den));
  store32(out, aie::add(aie::load_v<32>(tile), update));
}

#ifdef DENSE_ADAM_ONLY
// One writable quad holds four [P | M | V | compact G] records. As each
// record is consumed, write its rounded P into the leading four chunks for
// pack_half. Except for slot zero's P, all destinations precede the record
// being read, so no still-live PMV/G lanes are overwritten.
void adam_chunk_g16(bfloat16 *__restrict quad, bfloat16 *__restrict out,
                    const float *__restrict prm, int slot) {
  alignas(64) float tile[96];
  const auto *s = quad + slot * (4 * kChunk);
  const auto *g = s + 3 * kChunk;
  auto *packed_p = quad + slot * kChunk;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < kChunk; i += 32) {
    adam_moments(g + i, s + i, out + i, prm, tile);
    adam_parameter(out + i, prm, tile);
    aie::store_v(packed_p + i, aie::load_v<32>(out + i));
  }
}
#elif defined(CONV_ADAM_ONLY)
// Native convolution uses the unchanged [FP32 G | BF16 P/M/V] record.
// Retain only rounded P in the already-consumed prefix of the local quad.
void adam_chunk_g32(bfloat16 *__restrict quad, bfloat16 *__restrict out,
                    const float *__restrict prm, int slot) {
  alignas(64) float tile[96];
  const auto* record=quad+slot*(5*kChunk);
  const auto* g=reinterpret_cast<const float*>(record);
  const auto* state=record+2*kChunk;
  auto* packed_p=quad+slot*kChunk;
  #pragma clang loop unroll(disable)
  for (int i=0;i<kChunk;i+=32) {
    adam_moments(g+i,state+i,out+i,prm,tile);
    adam_parameter(out+i,prm,tile);
    aie::store_v(packed_p+i,aie::load_v<32>(out+i));
  }
}
#else
void adam_chunk(const bfloat16 *__restrict in, bfloat16 *__restrict out, const float *__restrict prm) {
  alignas(64) float tile[96];
  const float *g = reinterpret_cast<const float *>(in);
  const bfloat16 *s = in + 2 * kChunk;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < kChunk; i += 32) {
    adam_moments(g + i, s + i, out + i, prm, tile);
    adam_parameter(out + i, prm, tile);
  }
}
#endif
#undef ADAM_PHASE

#endif
}  // extern "C"
