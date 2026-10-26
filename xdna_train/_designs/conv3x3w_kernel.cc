// XDNA2 conv3x3 window kernel: bf16 activations x bfp16ebs8 weights -> bf16.
// Microkernel derived from AMD mlir-aie's Peano ATB config1 k4/RNE kernel
// (2x2 output blocking, 4-stage K pump, round-to-nearest-even).
// Keeps config1's 4-way asymmetric C accumulation, but uses the generic
// Peano-compatible 2x2 mixed microkernel instead of Chess register-placement
// annotations. Derived from AMD mlir-aie aie_kernels/aie2p/mm_bfp_mixed.cc.

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

// K32 windows share the normal receive transpose. Each virtual row holds
// two actual 32-channel pixels. Gather eight adjacent pixels before BFP conversion.
inline aie::vector<bfloat16, 64> load_k32_pixels(const bfloat16 *win, unsigned block,
                                               unsigned z, unsigned tap, unsigned win_r) {
  const auto *p = win + block * win_r * 8 + (tap / 2 + z * 4) * 8;
  const auto even = aie::load_unaligned_v<32>(p + (tap & 1) * 8, 8);
  const auto odd = aie::load_unaligned_v<32>(p + 4 * win_r * 8, 8);
  return (tap & 1) ? aie::concat(aie::interleave_zip(odd, even, 8))
                  : aie::concat(aie::interleave_zip(even, odd, 8));
}

template <typename T, int M, int N>
void zero_vectorized(T *__restrict c) {
  constexpr int r = 512 / (sizeof(T) * 8);
  static_assert((M * N) % r == 0);
  const aie::vector<T, r> zeros = aie::zeros<T, r>();
  const T *__restrict c_end = c + M * N;
  for (; c < c_end; c += r) aie::store_v(c, zeros);
}

// Window variant: A is read straight out of a per-core input window held in
// L1 in 8-channel-blocked layout [64/8][WIN_R][8] (one 64-channel k-step).
// Output row p of the core's tile reads window row p + tap_rows, so every 3x3
// tap is the same window at a different row offset -- no DMA expansion.
// A tap offset moves the pointer by 16-byte rows; aligned vector loads drop the
// low address bits (silently reading the wrong rows), so A uses unaligned loads.
// 8x8 block (row block z, channel block i) starts at
//   win + tap_rows*8 + z*64 + i*WIN_R*8.
// Weight blocks pair up (j, j + 1) along K in the weight object, streamed in
// block order.
//
// The bf16 -> bfp16 conversion of A, not the MACs, bounded this kernel: with
// 2x2 blocking (4 accumulators fill the register file) each A block was
// converted once per output block pair, 8 times per tap (conv B64 64x64
// 256->128: 15.0 ms, 9.7 ms with A not converted at all).  So row blocks
// z, z + 1 of the tap are converted once into a scratch of 72-byte block
// vectors (the weights' layout) and used for every output block of both
// halves (12.2 ms).  Same conversion, same MAC order: bit-equal.  The scratch
// (1152 B) took the stack's spare (see the stack size in conv3x3w.py).
// nb: output blocks (8 per half; 16 = both halves).
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t, unsigned win_r>
void matmul_window_scratch(const bfloat16 *__restrict pWin,
                           const bfp16ebs8 *__restrict pB,
                           bfloat16 *__restrict pC, unsigned nb, unsigned nk, unsigned tap_rows) {
  constexpr unsigned sizeC = r * t;
  constexpr unsigned blk_stride = win_r * 8;
  alignas(64) static uint8_t scratch_bytes[2 * colA * 72];
  bfp16ebs8 *scratch = reinterpret_cast<bfp16ebs8 *>(scratch_bytes);

  for (unsigned z = 0; z < rowA; z += 2) {
    {
      aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(scratch);
      const bfloat16 *__restrict pA1 = pWin + tap_rows * 8 + z * 64;
      const bfloat16 *__restrict pA2 = pWin + tap_rows * 8 + (z + 1) * 64;
      // Interleaved [k block][row block]: one input stream reads both rows
      // (three block streams in one loop crash Peano: "immediate operand
      // value -48 is not a multiple of 64").
      for (unsigned i = 0; i < nk; ++i) {
        const auto A0 = nk == 4 ? load_k32_pixels(pWin, i, z, tap_rows, win_r) : aie::load_unaligned_v<64>(pA1, 8); pA1 += blk_stride;
        const auto A1 = nk == 4 ? load_k32_pixels(pWin, i, z + 1, tap_rows, win_r) : aie::load_unaligned_v<64>(pA2, 8); pA2 += blk_stride;
        aie::accum<accfloat, 64> a0; a0 = A0;
        aie::accum<accfloat, 64> a1; a1 = A1;
        out.push(aie::block_vector<bfp16ebs8, 64>(::to_v64bfp16ebs8(a0)));
        out.push(aie::block_vector<bfp16ebs8, 64>(::to_v64bfp16ebs8(a1)));
      }
    }
    AIE_PREPARE_FOR_PIPELINING
    for (unsigned jj = 0; jj < nb; jj += 2) {
      // Weight block jj; output half jj / colB, block jj % colB of that half.
      const unsigned h = jj / colB, j = jj % colB;
      bfloat16 *__restrict pC1 = pC + h * (rowA * colB * sizeC) + (z * colB + j) * sizeC;
      bfloat16 *__restrict pC2 = pC1 + colB * sizeC;
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sA(scratch);
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pBstream(pB);
      pBstream.seek(jj * nk);

      aie::accum<accfloat, sizeC> c00(aie::load_v<sizeC>(pC1));
      aie::accum<accfloat, sizeC> c01(aie::load_v<sizeC>(pC1 + sizeC));
      aie::accum<accfloat, sizeC> c10(aie::load_v<sizeC>(pC2));
      aie::accum<accfloat, sizeC> c11(aie::load_v<sizeC>(pC2 + sizeC));
      for (unsigned i = 0; i < nk; i += 4) {
        const auto A0b0 = sA.pop(); const auto A1b0 = sA.pop();
        const auto B00 = pBstream.pop(); const auto B10 = pBstream.pop();
        const auto A0b1 = sA.pop(); const auto A1b1 = sA.pop();
        const auto B01 = pBstream.pop(); const auto B11 = pBstream.pop();
        const auto A0b2 = sA.pop(); const auto A1b2 = sA.pop();
        const auto B02 = pBstream.pop(); const auto B12 = pBstream.pop();
        const auto A0b3 = sA.pop(); const auto A1b3 = sA.pop();
        const auto B03 = pBstream.pop(); const auto B13 = pBstream.pop();
        c00 = mac_8x8_8x8T(A0b0, B00, c00);
        c01 = mac_8x8_8x8T(A0b0, B10, c01);
        c10 = mac_8x8_8x8T(A1b0, B00, c10);
        c11 = mac_8x8_8x8T(A1b0, B10, c11);
        c00 = mac_8x8_8x8T(A0b1, B01, c00);
        c01 = mac_8x8_8x8T(A0b1, B11, c01);
        c10 = mac_8x8_8x8T(A1b1, B01, c10);
        c11 = mac_8x8_8x8T(A1b1, B11, c11);
        c00 = mac_8x8_8x8T(A0b2, B02, c00);
        c01 = mac_8x8_8x8T(A0b2, B12, c01);
        c10 = mac_8x8_8x8T(A1b2, B02, c10);
        c11 = mac_8x8_8x8T(A1b2, B12, c11);
        c00 = mac_8x8_8x8T(A0b3, B03, c00);
        c01 = mac_8x8_8x8T(A0b3, B13, c01);
        c10 = mac_8x8_8x8T(A1b3, B03, c10);
        c11 = mac_8x8_8x8T(A1b3, B13, c11);
      }
      aie::store_v(pC1, c00.template to_vector<bfloat16>());
      aie::store_v(pC1 + sizeC, c01.template to_vector<bfloat16>());
      aie::store_v(pC2, c10.template to_vector<bfloat16>());
      aie::store_v(pC2 + sizeC, c11.template to_vector<bfloat16>());
    }
  }
}

extern "C" {
#ifndef DIM_M
#define DIM_M 128
#endif
#ifndef DIM_K
#define DIM_K 64
#endif
#ifndef DIM_N
#define DIM_N 64
#endif


#ifdef WINDOW_ONLY
#ifndef WIN_R
#error "WIN_R (window rows) must be defined"
#endif
// DIM_N: channels per half (64) of the 64 x 128 output object; the weight
// object holds both halves' channels.  mode 2: channels [0, 64) to the first
// half and [64, 128) to the second; mode 0/1: channels [0, 64) to that half
// (a narrow stream, cout <= 64, whose halves are two groups).
void matmul_window(const bfloat16 *__restrict pWin,
                   const bfp16ebs8 *__restrict pB,
                   bfloat16 *__restrict pC, int32_t tap_rows, int32_t mode) {
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  constexpr unsigned r = 8, s = 8, t = 8;
  static_assert(DIM_M % 16 == 0 && DIM_K == 64 && DIM_N % 16 == 0);
  constexpr unsigned half = DIM_M * DIM_N;
  const unsigned nk = (mode & 4) ? 4 : 8;
  const auto *weights = reinterpret_cast<const bfp16ebs8 *>(
      reinterpret_cast<const uint8_t *>(pB) + ((mode & 8) ? 4608 : 0));
  mode &= 3;
  matmul_window_scratch<DIM_M / r, DIM_K / s, DIM_N / t, r, s, t, WIN_R>(
      pWin, weights, pC + (mode == 1 ? half : 0),
      mode == 2 ? 2 * (DIM_N / t) : DIM_N / t, nk, tap_rows);
  aie::set_rounding(saved_rounding);
}
#endif


#ifdef PROLOGUE_ONLY
#ifndef WIN_R
#error "WIN_R (window rows) must be defined"
#endif
// Stage 7 prologue: the window of one 64-channel chunk becomes
// act(x * scale + shift) in place before its 9 taps, then the padding rows
// are zeroed again (affine(0) = shift).  The parameters arrive as an extra
// object of the B stream (the core has only two input DMA channels), laid out
// by the host for the vector code (AIE has no scalar float unit, so the core
// converts nothing itself): per 8-channel block i, bf16 scale[64] at
// i*64 elements and float shift[64] at byte 1024 + i*256, each its 8 channels
// repeated for 8 rows; int32 hdr[8] at byte 3072 = {wp, image rows (H+2)*wp,
// m_total, slope bits, enable, row0}.  A row's place in the padded grid
// follows from the dispatch's first grid row (row0: a conv split into pieces
// runs each as its own dispatch over the same stream), the core's first row
// (rtp[RTP_CORE]) and the group number, which `state` counts (state[0]
// group, state[1] chunk within the group).
#ifdef PROLOGUE_BEGIN
void prologue_begin(int32_t *__restrict state) {
  state[0] = 0;
  state[1] = 0;
}
#else
// 4 row bits -> 32 lane bits (8 lanes per row).
extern const uint32_t kSpread4[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu,
    0x00FFFF00u, 0x00FFFFFFu, 0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};

void prologue_window(bfloat16 *__restrict win, const bfp16ebs8 *__restrict pS,
                     const int32_t *__restrict rtp, int32_t *__restrict state) {
  const char *__restrict base = reinterpret_cast<const char *>(pS);
  const bfloat16 *__restrict scb = reinterpret_cast<const bfloat16 *>(base);
  const float *__restrict shb = reinterpret_cast<const float *>(base + 1024);
  const int32_t *__restrict hdr = reinterpret_cast<const int32_t *>(base + 3072);
  const int32_t group = state[0];
  if (++state[1] == rtp[1]) {
    state[1] = 0;
    state[0] = group + 1;
  }
  if (hdr[4] == 0) return;
  // Padding rows of this window as a bitmap.  They come in runs (a whole
  // top/bottom image row, or one border column), so jump from run to run.
  uint32_t pad[(WIN_R + 31) / 32 + 1] = {};
  {
    const int32_t wp = hdr[0], ip = hdr[1], m_total = hdr[2], hp = ip / wp;
    int32_t q = hdr[5] + group * GROUP_OUT + rtp[RTP_CORE];
    const int32_t t = q % ip;
    int32_t y = t / wp, x = t - (t / wp) * wp;
    int r = 0;
    while (r < WIN_R) {
      int run;
      if (q >= m_total) {
        run = WIN_R - r;
      } else if (y == 0 || y == hp - 1) {
        run = wp - x;
      } else if (x == 0 || x == wp - 1) {
        run = 1;
      } else {
        const int skip = wp - 1 - x;
        r += skip;
        q += skip;
        x = wp - 1;
        continue;
      }
      if (run > WIN_R - r) run = WIN_R - r;
      for (int k = r; k < r + run; ++k) pad[k >> 5] |= 1u << (k & 31);
      r += run;
      q += run;
      x += run;
      if (x >= wp) {
        x -= wp;
        if (++y == hp) y = 0;
      }
    }
  }
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  // slope as bf16 bits: the upper half of the float (host rounds it).
  const uint16_t slope16 = static_cast<uint16_t>(static_cast<uint32_t>(hdr[3]) >> 16);
  bfloat16 slope;
  __builtin_memcpy(&slope, &slope16, 2);
  constexpr int full = WIN_R / 8 * 8;
  const aie::vector<bfloat16, 64> zeros = aie::zeros<bfloat16, 64>();
  for (int i = 0; i < 8; ++i) {
    const aie::vector<bfloat16, 64> vsc = aie::load_v<64>(scb + i * 64);
    const aie::vector<float, 64> vsh = aie::load_v<64>(shb + i * 64);
    bfloat16 *__restrict p = win + i * WIN_R * 8;
    AIE_PREPARE_FOR_PIPELINING
    for (int r = 0; r < full; r += 8) {
      const auto x = aie::load_unaligned_v<64>(p + r * 8, 8);
      aie::accum<accfloat, 64> acc;
      acc.from_vector(vsh);
      acc = aie::mac(acc, x, vsc);
      const auto y = acc.template to_vector<bfloat16>();
      const auto a = aie::max(y, aie::mul(y, slope).template to_vector<bfloat16>());
      const uint32_t bits = (pad[r >> 5] >> (r & 31)) & 0xFFu;
      const auto m = aie::mask<64>::from_uint32(kSpread4[bits & 15], kSpread4[bits >> 4]);
      aie::store_unaligned_v(p + r * 8, aie::select(a, zeros, m), 8);
    }
    for (int r = full; r < WIN_R; r += 2) {
      const auto x = aie::load_unaligned_v<16>(p + r * 8, 8);
      aie::accum<accfloat, 16> acc;
      acc.from_vector(vsh.template extract<16>(0));
      acc = aie::mac(acc, x, vsc.template extract<16>(0));
      const auto y = acc.template to_vector<bfloat16>();
      const auto a = aie::max(y, aie::mul(y, slope).template to_vector<bfloat16>());
      const uint32_t bits = (pad[r >> 5] >> (r & 31)) & 0x3u;
      const auto m = aie::mask<16>::from_uint32(kSpread4[bits] & 0xFFFFu);
      aie::store_unaligned_v(p + r * 8, aie::select(a, zeros.template extract<16>(0), m), 8);
    }
  }
  aie::set_rounding(saved_rounding);
}
#endif
#endif

#ifdef EPILOGUE_ONLY
#ifndef WIN_R
#error "WIN_R (window rows) must be defined"
#endif
// Stage 9 dX epilogue.  Half hf (64 rows x 64 channels, 8-blocked
// [z][j][r][t]) of the output object becomes g = dz * (z > 0 ? 1 : slope),
// z = bf16(x * scale + shift); x comes as window rows row0.. (both halves
// of x in one window object).  Over the real pixels it also sums g and
// g * x per channel for the BatchNorm backward: est = {group, valid row
// bits[2], -, float sums[2][128] (g, then g*x)}.  C row r is padded pixel
// r + wp + 1.  pS holds per half (at hf * 4096) the prologue's parameter
// layout: bf16 scale and float shift per 8-channel block, int32 hdr[8] at
// byte 3072 = {wp, (H+2)*wp, m_total, slope bits, -, row0}.
static constexpr uint32_t kSpread4e[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu,
    0x00FFFF00u, 0x00FFFFFFu, 0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};
#ifdef EPI_BEGIN
void epilogue_begin(int32_t *__restrict est) {
  for (int i = 0; i < 260; ++i) est[i] = 0;
}
#elif defined(EPI_EMIT)
void epilogue_emit(bfloat16 *__restrict pC, const int32_t *__restrict est) {
  int32_t *__restrict o = reinterpret_cast<int32_t *>(pC);
  for (int i = 0; i < 256; ++i) o[i] = est[4 + i];
}
#else
void epilogue_half(const bfloat16 *__restrict win, const bfp16ebs8 *__restrict pS,
                   bfloat16 *__restrict pC, int32_t hf, int32_t row0,
                   const int32_t *__restrict rtp, int32_t *__restrict est) {
  const char *__restrict base = reinterpret_cast<const char *>(pS) + hf * 4096;
  const bfloat16 *__restrict scb = reinterpret_cast<const bfloat16 *>(base);
  const float *__restrict shb = reinterpret_cast<const float *>(base + 1024);
  const int32_t *__restrict hdr = reinterpret_cast<const int32_t *>(base + 3072);
  // Valid rows of this core's 64 output rows as a 64-bit map, built once per
  // group (half 0) by stepping the pixel position (one division).
  uint32_t *__restrict valid = reinterpret_cast<uint32_t *>(est + 1);
  if (hf == 0) {
    const int32_t wp = hdr[0], ip = hdr[1], m_total = hdr[2], hp = ip / wp;
    int32_t q = hdr[5] + est[0] * GROUP_OUT + rtp[RTP_CORE] + wp + 1;
    const int32_t t = q % ip;
    int32_t y = t / wp, x = t - y * wp;
    valid[0] = valid[1] = 0;
    for (int m = 0; m < 64; ++m, ++q) {
      if (q < m_total && y > 0 && y < hp - 1 && x > 0 && x < wp - 1)
        valid[m >> 5] |= 1u << (m & 31);
      if (++x == wp) {
        x = 0;
        if (++y == hp) y = 0;
      }
    }
  } else {
    est[0] += 1;
  }
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const uint16_t slope16 = static_cast<uint16_t>(static_cast<uint32_t>(hdr[3]) >> 16);
  bfloat16 slope;
  __builtin_memcpy(&slope, &slope16, 2);
  bfloat16 *__restrict c = pC + hf * DIM_M * DIM_N;
  float *__restrict sums = reinterpret_cast<float *>(est + 4);
  const aie::vector<bfloat16, 64> zeros = aie::zeros<bfloat16, 64>();
  for (int j = 0; j < 8; ++j) {
    const aie::vector<bfloat16, 64> vsc = aie::load_v<64>(scb + j * 64);
    const aie::vector<float, 64> vsh = aie::load_v<64>(shb + j * 64);
    const bfloat16 *__restrict px = win + j * WIN_R * 8 + row0 * 8;
    aie::accum<accfloat, 64> sg = aie::zeros<accfloat, 64>(), sgx = aie::zeros<accfloat, 64>();
    AIE_PREPARE_FOR_PIPELINING
    for (int zb = 0; zb < DIM_M / 8; ++zb) {
      const auto x = aie::load_unaligned_v<64>(px + zb * 64, 8);
      aie::accum<accfloat, 64> acc;
      acc.from_vector(vsh);
      acc = aie::mac(acc, x, vsc);
      const auto z = acc.template to_vector<bfloat16>();
      bfloat16 *__restrict pc = c + (zb * (DIM_N / 8) + j) * 64;
      const auto dz = aie::load_v<64>(pc);
      const auto ds = aie::mul(dz, slope).template to_vector<bfloat16>();
      const auto g = aie::select(ds, dz, aie::gt(z, zeros));
      aie::store_v(pc, g);
      const uint32_t bits = (valid[zb >> 2] >> ((zb & 3) * 8)) & 0xFFu;
      const auto m = aie::mask<64>::from_uint32(kSpread4e[bits & 15], kSpread4e[bits >> 4]);
      const auto gv = aie::select(zeros, g, m);
      sg = aie::add(sg, gv);
      sgx = aie::mac(sgx, gv, x);
    }
    // Fold the 8 rows of each lane group: lanes are [r][t].
    auto f1 = sg.template to_vector<float>(), f2 = sgx.template to_vector<float>();
    auto a32 = aie::add(f1.template extract<32>(0), f1.template extract<32>(1));
    auto b32 = aie::add(f2.template extract<32>(0), f2.template extract<32>(1));
    auto a16 = aie::add(a32.template extract<16>(0), a32.template extract<16>(1));
    auto b16 = aie::add(b32.template extract<16>(0), b32.template extract<16>(1));
    auto a8 = aie::add(a16.template extract<8>(0), a16.template extract<8>(1));
    auto b8 = aie::add(b16.template extract<8>(0), b16.template extract<8>(1));
    float *__restrict s0 = sums + hf * 64 + j * 8;
    float *__restrict s1 = sums + 128 + hf * 64 + j * 8;
    // est + 4 is only 16-byte aligned: unaligned accesses.
    aie::store_unaligned_v(s0, aie::add(aie::load_unaligned_v<8>(s0), a8));
    aie::store_unaligned_v(s1, aie::add(aie::load_unaligned_v<8>(s1), b8));
  }
  aie::set_rounding(saved_rounding);
}
#endif
#endif

#ifdef MATERIALIZE_ONLY
// Materialize mode (conv3x3w.py --mat): the window's central rows after the
// prologue, i.e. the rows of the core's 64 output pixels (from window row
// r0 = wp + 1), into half h of the C object in its [h][z][j][r][t] layout,
// so the C drain writes them as the conv output's rows.
void materialize_half(const bfloat16 *__restrict win, bfloat16 *__restrict pC, int32_t h,
                      int32_t r0) {
  bfloat16 *__restrict c = pC + h * DIM_M * DIM_N;
  for (unsigned z = 0; z < 8; ++z)
    for (unsigned j = 0; j < 8; ++j)
      aie::store_v(c + (z * 8 + j) * 64,
                   aie::load_unaligned_v<64>(win + j * WIN_R * 8 + (r0 + z * 8) * 8, 8));
}
#endif

#ifdef BN_PROLOGUE_ONLY
// P6: the input is a pending BatchNorm gradient, dx = A g + B x + C per
// channel.  The shim streams g[198][32], then x[198][32], for each core. The
// shared receive transpose sees 198 rows of 64 channels: g occupies virtual
// rows 0..98, x rows 99..197. Blocks 0..3 hold even pixels, 4..7 odd pixels.
// dx overwrites g in that layout; the K32 matmul gathers adjacent pixels.
// params (the chunk object's first 4608 bytes), per 8-channel block b of the
// chunk's 32 channels, each value repeated for 8 rows ([r][t] lanes): bf16
// A_hi, A_lo, B_hi, B_lo at bytes 0, 512, 1024, 1536 (+ 128 b), fp32 C at
// 2048 (+ 256 b), int32 hdr {wp, (H+2)*wp, m_total, -, apply, row0} at 4096.
// A and B as bf16 hi + lo pairs keep ~16 bits through four native bf16 MACs
// into fp32 (fp32 multiplies are emulated: 14x slower).
extern const uint32_t kSpread4[16];

void bn_backward_window(bfloat16 *__restrict win, const bfp16ebs8 *__restrict params,
                        const int32_t *__restrict rtp, int32_t *__restrict state) {
  const auto *__restrict cb = reinterpret_cast<const bfloat16 *>(params);
  const float *__restrict cf = reinterpret_cast<const float *>(params) + 512;
  const int32_t *__restrict hdr = reinterpret_cast<const int32_t *>(params) + 1024;
  const int32_t group = state[0];
  if (++state[1] == rtp[RTP_BN]) {
    state[1] = 0;
    state[0] = group + 1;
  }
  if (hdr[4] == 0) return;
  constexpr int rows = WIN_R / 2;            // virtual rows per block (99)
  constexpr int nvec = (rows + 7) / 8;       // 8-row vectors, the last overlapping
  // Padding rows per parity as 8-bit masks of each 8-row vector (vector
  // nvec - 1 starts at row rows - 8).  Window row q is actual pixel q.
  uint8_t pad[2][nvec] = {};
  {
    const int32_t wp = hdr[0], ip = hdr[1], m_total = hdr[2], hp = ip / wp;
    int32_t q = hdr[5] + group * GROUP_OUT + rtp[RTP_CORE];
    const int32_t t = q % ip;
    int32_t y = t / wp, x = t - y * wp;
    for (int r = 0; r < WIN_R; ++r, ++q) {
      if (q >= m_total || y == 0 || y == hp - 1 || x == 0 || x == wp - 1) {
        const int v = r >> 1, par = r & 1;
        if (v < 8 * (nvec - 1)) pad[par][v >> 3] |= 1u << (v & 7);
        if (v >= rows - 8) pad[par][nvec - 1] |= 1u << (v - (rows - 8));
      }
      if (++x == wp) {
        x = 0;
        if (++y == hp) y = 0;
      }
    }
  }
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto zeros = aie::zeros<bfloat16, 64>();
  for (int j = 0; j < 8; ++j) {
    const int b = j & 3, par = j >> 2;
    const auto ah = aie::load_v<64>(cb + b * 64), al = aie::load_v<64>(cb + 256 + b * 64);
    const auto bh = aie::load_v<64>(cb + 512 + b * 64), bl = aie::load_v<64>(cb + 768 + b * 64);
    const auto c = aie::load_v<64>(cf + b * 64);
    bfloat16 *__restrict pg = win + j * WIN_R * 8;
    const bfloat16 *__restrict px = pg + rows * 8;
    // The last vector overlaps the one before: keep its g before the loop
    // overwrites rows rows - 8 .. 8 (nvec - 1) - 1.
    const auto last_g = aie::load_unaligned_v<64>(pg + (rows - 8) * 8, 8);
    AIE_PREPARE_FOR_PIPELINING
    for (int v = 0; v < nvec; ++v) {
      const bool last = v == nvec - 1;
      const int r0 = last ? rows - 8 : 8 * v;
      const auto g = last ? last_g : aie::load_unaligned_v<64>(pg + r0 * 8, 8);
      const auto x = aie::load_unaligned_v<64>(px + r0 * 8, 8);
      aie::accum<accfloat, 64> acc;
      acc.from_vector(c);
      acc = aie::mac(acc, g, ah);
      acc = aie::mac(acc, g, al);
      acc = aie::mac(acc, x, bh);
      acc = aie::mac(acc, x, bl);
      const uint32_t bits = pad[par][v];
      const auto m = aie::mask<64>::from_uint32(kSpread4[bits & 15], kSpread4[bits >> 4]);
      aie::store_unaligned_v(pg + r0 * 8, aie::select(acc.to_vector<bfloat16>(), zeros, m), 8);
    }
  }
  aie::set_rounding(saved_rounding);
}
#endif

#ifdef ZERO_ONLY
void zero_kernel_bf16(bfloat16 *__restrict c) {
  zero_vectorized<bfloat16, DIM_M, 2 * DIM_N>(c);  // both halves
}
#endif
}
