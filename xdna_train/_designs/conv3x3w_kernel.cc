// XDNA2 conv3x3 window kernel: bf16 activations x bfp16ebs8 weights -> bf16.
// Microkernel derived from AMD mlir-aie's Peano ATB config1 k4/RNE kernel
// (2x2 output blocking, 4-stage K pump, round-to-nearest-even).
// Keeps config1's 4-way asymmetric C accumulation, but uses the generic
// Peano-compatible 2x2 mixed microkernel instead of Chess register-placement
// annotations. Derived from AMD mlir-aie aie_kernels/aie2p/mm_bfp_mixed.cc.

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include "bn_affine_packet.h"

template <typename T, int M, int N>
void zero_vectorized(T *__restrict c) {
  constexpr int r = 512 / (sizeof(T) * 8);
  static_assert((M * N) % r == 0);
  const aie::vector<T, r> zeros = aie::zeros<T, r>();
  const T *__restrict c_end = c + M * N;
  for (; c < c_end; c += r) aie::store_v(c, zeros);
}

// Header word 3 retains its BF16 slope and flags (bit 0 ReLU, bit 1
// divide). Bit 2 opts into an exact FP32 scalar in word 7. Old/manual
// headers have this bit clear and retain their original arithmetic.
// Keep the FP32 emulation in one body per object, including callers with a
// 16-lane tail. The multiply and all masks are lane-local.
inline __attribute__((noinline)) void exact_slope(bfloat16 *lanes, const int32_t *hdr,
                                                   unsigned count, bool activate,
                                                   const uint32_t *pad = nullptr,
                                                   bfloat16 pad_value = bfloat16(0.0f)) {
  constexpr unsigned N = 16;
  float slope;
  __builtin_memcpy(&slope, hdr + 7, 4);
  const uint16_t minus_zero_bits = 0x8000u;
  bfloat16 minus_zero;
  __builtin_memcpy(&minus_zero, &minus_zero_bits, 2);
  #pragma clang loop unroll(disable)
  for (unsigned i = 0; i < count; i += N) {
    const auto x = aie::load_v<N>(lanes + i);
    aie::accum<accfloat, N> input;
    input.from_vector(x);
    // Round the product in FP32 before the final BF16 RNE conversion, as
    // torch's BF16 leaky-ReLU does; never round the scalar to BF16.
    const auto product = aie::mul(input.to_vector<float>(),
                                  aie::broadcast<float, N>(slope)).to_vector<float>();
    aie::accum<accfloat, N> result;
    result.from_vector(product);
    auto out = result.to_vector<bfloat16>();
    // AIE accumulators can discard a zero product's sign, including when
    // a nonzero product rounds to BF16 zero. Restore it from the operands.
    const auto zero = aie::eq(out, aie::zeros<bfloat16, N>());
    auto negative = aie::lt(aie::vector_cast<int16_t>(x), aie::zeros<int16_t, N>());
    if (hdr[7] < 0) negative = ~negative;
    const auto signed_zero = aie::select(aie::zeros<bfloat16, N>(),
                                        aie::broadcast<bfloat16, N>(minus_zero), negative);
    out = aie::select(out, signed_zero, zero);
    if (activate) out = aie::select(out, x, aie::gt(x, aie::zeros<bfloat16, N>()));
    if (pad) {
      const unsigned row = i / 8;
      const uint32_t bits = pad[row >> 5] >> (row & 31);
      const uint32_t mask = ((0u - (bits & 1)) & 0x00ffu) |
                            ((0u - ((bits >> 1) & 1)) & 0xff00u);
      out = aie::select(out, aie::broadcast<bfloat16, N>(pad_value), aie::mask<N>::from_uint32(mask));
    }
    aie::store_v(lanes + i, out);
  }
}

template <unsigned N>
static inline aie::vector<bfloat16, N> exact_slope_vector(const aie::vector<bfloat16, N> &x,
                                                         const int32_t *hdr, bool activate) {
  static_assert(N % 16 == 0);
  alignas(64) bfloat16 lanes[N];
  aie::store_v(lanes, x);
  exact_slope(lanes, hdr, N, activate);
  return aie::load_v<N>(lanes);
}

static inline bfloat16 legacy_slope(const int32_t *hdr) {
  const uint16_t bits = uint32_t(hdr[3]) >> 16;
  bfloat16 slope;
  __builtin_memcpy(&slope, &bits, 2);
  return slope;
}

template <unsigned N>
static inline aie::vector<bfloat16, N> slope_activation(aie::vector<bfloat16, N> y,
                                                       const int32_t *hdr,
                                                       const aie::vector<bfloat16, N> &x,
                                                       const aie::vector<bfloat16, N> &scale,
                                                       const aie::vector<float, N> &shift) {
  // An activation-copy has identity affine parameters. Do not lose -0 in
  // x * 1 + 0 before applying its scalar activation.
  if (hdr[3] & 4) {
    y = aie::select(y, x, aie::eq(scale, aie::broadcast<bfloat16, N>(1.0f)) &
                         aie::eq(shift, aie::zeros<float, N>()));
    return exact_slope_vector(y, hdr, true);
  }
  return aie::max(y, aie::mul(y, legacy_slope(hdr)).template to_vector<bfloat16>());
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
          unsigned t, unsigned win_r, typename Output, bool ones_capable = false, bool spatial = false>
void matmul_window_scratch(const bfloat16 *__restrict pWin,
                           const bfp16ebs8 *__restrict pB,
                           Output *__restrict pC, unsigned nb, bool ones = false,
                           const int16_t* map = nullptr, unsigned active = colA) {
  constexpr unsigned sizeC = r * t;
  constexpr unsigned blk_stride = win_r * 8;
  alignas(64) static uint8_t scratch_bytes[2 * colA * 72];
  bfp16ebs8 *scratch = reinterpret_cast<bfp16ebs8 *>(scratch_bytes);

  for (unsigned z = 0; z < rowA; z += 2) {
    bool first_contiguous=false, second_contiguous=false;
    if constexpr (spatial) {
      // Classify each panel once for all its input-channel blocks.
      const auto* panel=map+z*8;
      bool live=false;
      first_contiguous=panel[0]>=0;
      second_contiguous=panel[8]>=0;
      for (unsigned j=0;j<8;++j) {
        live |= panel[j]>=0 || panel[j+8]>=0;
        first_contiguous &= panel[j]==panel[0]+int(j);
        second_contiguous &= panel[j+8]==panel[8]+int(j);
      }
      if (!live) continue;
    }
    {
      aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(scratch);
      const bfloat16 *__restrict pA1 = pWin + z * 64;
      const bfloat16 *__restrict pA2 = pWin + (z + 1) * 64;
      // Interleaved [k block][row block]: one input stream reads both rows
      // (three block streams in one loop crash Peano: "immediate operand
      // value -48 is not a multiple of 64").
      for (unsigned i = 0; i < (spatial ? active : colA); ++i) {
        aie::accum<accfloat, 64> a0, a1;
        if (ones_capable && ones) {
          // The bias coefficient object is sparse in k=0. Generate its
          // ones chunk rather than interrupting the repeating X DMA.
          const auto mask = aie::mask<64>::from_uint32(0x01010101u, 0x01010101u);
          const auto zero = aie::zeros<bfloat16, 64>();
          const auto x = i == 0 ? aie::select(zero, aie::broadcast<bfloat16, 64>(1.0f), mask) : zero;
          a0 = x;
          a1 = x;
        } else if constexpr (spatial) {
          const auto* block=pWin+i*blk_stride;
          const auto read=[&](const int16_t* panel, bool contiguous) -> aie::vector<bfloat16,64> {
            if (contiguous) return aie::load_unaligned_v<64>(block+panel[0]*8,8);
            alignas(64) bfloat16 gather[64];
            for (unsigned j=0;j<8;++j) {
              const int row=panel[j];
              const auto lanes=row<0 ? aie::zeros<bfloat16,8>() : aie::load_unaligned_v<8>(block+row*8,8);
              aie::store_v(gather+j*8,lanes);
            }
            return aie::load_v<64>(gather);
          };
          a0=read(map+z*8,first_contiguous);
          a1=read(map+(z+1)*8,second_contiguous);
        } else {
          a0 = aie::load_unaligned_v<64>(pA1, 8); pA1 += blk_stride;
          a1 = aie::load_unaligned_v<64>(pA2, 8); pA2 += blk_stride;
        }
        out.push(aie::block_vector<bfp16ebs8, 64>(::to_v64bfp16ebs8(a0)));
        out.push(aie::block_vector<bfp16ebs8, 64>(::to_v64bfp16ebs8(a1)));
      }
    }
    AIE_PREPARE_FOR_PIPELINING
    for (unsigned jj = 0; jj < nb; jj += 2) {
      // Weight block jj; output half jj / colB, block jj % colB of that half.
      const unsigned h = jj / colB, j = jj % colB;
      Output *__restrict pC1 = pC + h * (rowA * colB * sizeC) + (z * colB + j) * sizeC;
      Output *__restrict pC2 = pC1 + colB * sizeC;
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sA(scratch);
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pBstream(pB);
      pBstream.seek(jj * colA);

      aie::accum<accfloat, sizeC> c00(aie::load_v<sizeC>(pC1));
      aie::accum<accfloat, sizeC> c01(aie::load_v<sizeC>(pC1 + sizeC));
      aie::accum<accfloat, sizeC> c10(aie::load_v<sizeC>(pC2));
      aie::accum<accfloat, sizeC> c11(aie::load_v<sizeC>(pC2 + sizeC));
      for (unsigned i = 0; i < (spatial ? active : colA); i += 4) {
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
      aie::store_v(pC1, c00.template to_vector<Output>());
      aie::store_v(pC1 + sizeC, c01.template to_vector<Output>());
      aie::store_v(pC2, c10.template to_vector<Output>());
      aie::store_v(pC2 + sizeC, c11.template to_vector<Output>());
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


#ifdef SPATIAL_WINDOW_ONLY
// Separate link-time fragment. It owns legacy tap-offset words 6..23 and
// the unused phase/stats words 54..61 of its stream, never the ordinary
// window engine's live geometry. See spatial_window::Plan on the host.
void spatial_window_mac(const bfloat16 *__restrict pWin,
                        const bfp16ebs8 *__restrict pB,
                        bfloat16 *__restrict pC, int32_t tap, const int32_t* rtp, int32_t band) {
  static_assert(DIM_M%16==0 && DIM_K==64 && DIM_N==64);
  const int h=rtp[6], w=rtp[7], oh=rtp[8], ow=rtp[9], k=rtp[10];
  const int stride=rtp[11], pad=rtp[12], batch_count=rtp[17];
  const int first=rtp[13]+band*(32*DIM_M), period=(oh+2)*(ow+2);
  int batch=first/period;
  const int pixel=first-batch*period;
  int y=pixel/(ow+2)-1, x=pixel%(ow+2)-1;
  const auto* wave=rtp+54;
  int wave_start=0;
  while (band>=wave[0]) { wave_start=wave[0]; wave+=2; }
  const int anchor=wave[1]+(band-wave_start)*rtp[21];
  const int spacing=rtp[14];
  const int ty=tap/k, dy=ty*spacing-pad, dx=(tap-ty*k)*spacing-pad, pitch=w+2;
  const int valid_begin=dx<0 ? (-dx+stride-1)/stride : 0;
  const int valid_end=dx>=w ? 0 : std::min(ow,(w-1-dx)/stride+1);
  alignas(32) int16_t map[DIM_M];
  for (int i=0;i<DIM_M;i+=16)
    aie::store_v(map+i,aie::broadcast<int16_t,16>(-1));
  for (int i=0;i<DIM_M && batch<batch_count;) {
    const int run=std::min(DIM_M-i,ow+1-x);
    const int iy=y*stride+dy;
    if (y>=0 && y<oh && iy>=0 && iy<h) {
      const int lo=std::max(x,valid_begin);
      const int hi=std::min(x+run,valid_end);
      int row=(batch*(h+2)+iy+1)*pitch+lo*stride+dx+1-anchor;
      for (int ox=lo;ox<hi;++ox,row+=stride)
        if (row>=0 && row<WIN_R) map[i+(ox-x)]=row;
    }
    i+=run;
    x=-1;
    if (++y==oh+1) { y=-1; ++batch; }
  }
  const auto saved_rounding=aie::swap_rounding(aie::rounding_mode::conv_even);
  matmul_window_scratch<DIM_M/8,DIM_K/8,DIM_N/8,8,8,8,WIN_R,bfloat16,false,true>(
      pWin,pB,pC,rtp[19],false,map,rtp[18]);
  aie::set_rounding(saved_rounding);
}
#ifdef SPATIAL_BIAS
void spatial_window_bias(const bfloat16* window,const bfp16ebs8* bias,bfloat16* out,const int32_t* rtp) {
  const auto saved_rounding=aie::swap_rounding(aie::rounding_mode::conv_even);
  matmul_window_scratch<DIM_M/8,DIM_K/8,DIM_N/8,8,8,8,WIN_R,bfloat16,true>(window,bias,out,rtp[19],true);
  aie::set_rounding(saved_rounding);
}
#endif
#endif

#ifdef DENSE_WINDOW_ONLY
// A dense tile uses the same 16 KiB C allocation as conv: 32x128 FP32
// instead of 64x128 BF16. One iteration is one (out block, sample group).
static constexpr unsigned dense_rows = 32, dense_outputs = 128;
static constexpr unsigned dense_values = dense_rows * dense_outputs;

#ifdef DENSE_ZERO
void dense_window_zero(bfloat16 *__restrict raw) {
  zero_vectorized<float, dense_rows, dense_outputs>(reinterpret_cast<float *>(raw));
}
#endif

#ifdef DENSE_MAC
void dense_window_mac(const bfloat16 *__restrict a, const bfp16ebs8 *__restrict b,
                      bfloat16 *__restrict raw, int32_t ones) {
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  matmul_window_scratch<4, 8, 8, 8, 8, 8, dense_rows, float, true>(a, b, reinterpret_cast<float *>(raw), 16, ones != 0);
  aie::set_rounding(saved);
}
#endif

#ifdef DENSE_NARROW
// C is compressed in place in increasing order; staging each complete
// vector before its store prevents overwriting a subsequent FP32 load.
// The DMA reuses the usual 8x8 C block swizzle for the 32-row slab.
void dense_window_narrow(bfloat16 *out, int32_t valid_rows) {
  const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto *c = reinterpret_cast<const float *>(out);
  const auto zeros = aie::zeros<bfloat16, 32>();
  for (unsigned i = 0; i < dense_values; i += 32) {
    const aie::accum<accfloat, 32> a(aie::load_v<32>(c + i));
    auto values = a.template to_vector<bfloat16>();
    // [half][row8][co8][row lane][co lane]. Mask padded sample rows,
    // including a bias-only result and non-finite products on padding.
    if (valid_rows < int32_t(dense_rows)) {
      const auto row = int32_t((i % (dense_values / 2)) / 512 * 8 + i % 64 / 8);
      const auto n = valid_rows - row;
      if (n <= 0) values = zeros;
      else if (n < 4) {
        const auto mask = aie::mask<32>::from_uint32((uint32_t{1} << (n * 8)) - 1);
        values = aie::select(zeros, values, mask);
      }
    }
    aie::store_v(out + i, values);
  }
  aie::set_rounding(saved);
}
#endif
#endif

#ifdef WINDOW_ONLY
#ifndef WIN_R
#error "WIN_R (window rows) must be defined"
#endif
// DIM_N: channels per half (64) of the 64 x 128 output object; the weight
// object holds both halves' channels.  mode 2: channels [0, 64) to the first
// half and [64, 128) to the second; mode 0/1: channels [0, 64) to that half
// (a narrow stream, cout <= 64, whose halves are two groups).
#ifdef MAX_BODY
// Max mode (mode 3, fragment "max": a pool as a window reduce over the
// stream's taps): half 0 of the output object keeps the max of the 64
// channels over the taps seen so far, half 1 the window index of that max
// (bf16).  pB, per tap: int32 at 0 = 1 for the first tap of a group (the
// output starts there), bf16[64] at byte 64 = the tap's window index (ky K
// + kx).  Ties: the smallest index (torch's scan order, strict >), so the
// taps may arrive in any order (classes run phase by phase).
static void max_window(const bfloat16 *__restrict w, const bfp16ebs8 *__restrict pB, bfloat16 *__restrict pC) {
  const char *__restrict b = reinterpret_cast<const char *>(pB);
  const bool first = *reinterpret_cast<const int32_t *>(b) != 0;
  const aie::vector<bfloat16, 64> t = aie::load_v<64>(reinterpret_cast<const bfloat16 *>(b + 64));
  for (int rb = 0; rb < DIM_M / 8; ++rb)
    for (int j = 0; j < 8; ++j) {
      const auto x = aie::load_unaligned_v<64>(w + j * WIN_R * 8 + rb * 64, 8);
      bfloat16 *__restrict o = pC + rb * 512 + j * 64;
      if (first) {
        aie::store_v(o, x);
        aie::store_v(o + DIM_M * DIM_N, t);
        continue;
      }
      const auto m = aie::load_v<64>(o), i = aie::load_v<64>(o + DIM_M * DIM_N);
      const auto take = aie::gt(x, m) | (aie::eq(x, m) & aie::lt(t, i));
      aie::store_v(o, aie::select(m, x, take));
      aie::store_v(o + DIM_M * DIM_N, aie::select(i, t, take));
    }
}
#endif
void matmul_window(const bfloat16 *__restrict pWin,
                   const bfp16ebs8 *__restrict pB,
                   bfloat16 *__restrict pC, int32_t tap_rows, int32_t mode) {
#ifdef MAX_ONLY
  // A max-only program uses the tap walker but needs no matmul code.
  max_window(pWin + tap_rows * 8, pB, pC);
#else
#ifdef MAX_BODY
  if (mode == 3) {
    max_window(pWin + tap_rows * 8, pB, pC);
    return;
  }
#endif
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  constexpr unsigned r = 8, s = 8, t = 8;
  static_assert(DIM_M % 16 == 0 && DIM_K == 64 && DIM_N % 16 == 0);
  constexpr unsigned half = DIM_M * DIM_N;
  matmul_window_scratch<DIM_M / r, DIM_K / s, DIM_N / t, r, s, t, WIN_R>(
      pWin + tap_rows * 8, pB, pC + (mode == 1 ? half : 0),
      mode == 2 ? 2 * (DIM_N / t) : DIM_N / t);
  aie::set_rounding(saved_rounding);
#endif
}
#endif


#ifdef MAX_MASK
// A max pool's output rows at the grid's padding pixels hold the max of
// whatever its taps read there. Zeroed (both halves: max and index), the
// rows are zero-padded, so a conv's dW reads them in place as X (the
// forward consumer's prologue zeroes them anyway). Mode 3 tiles only;
// geometry and group from prologue_window (state[3..7], max programs).
// C row r of the core's 64 rows is padded pixel r + wp + 1 of the window.
static constexpr uint32_t kSpread4m[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu,
    0x00FFFF00u, 0x00FFFFFFu, 0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};
extern "C" void max_mask(bfloat16 *__restrict pC, const int32_t *__restrict rtp,
                         const int32_t *__restrict state) {
  const int32_t wp = state[4];
  if (rtp[RTP_MODE] != 3 || wp == 0) return;
  const int32_t ip = state[5], m_total = state[6], hp = ip / wp;
  int32_t q = state[7] + state[3] * rtp[RTP_PSTEP] + rtp[RTP_CORE] + wp + 1;
  const int32_t t = q - (q / ip) * ip;
  int32_t y = t / wp, x = t - y * wp;
  uint32_t valid[2] = {0, 0};
  for (int m = 0; m < 64; ++m, ++q) {
    if (q < m_total && y > 0 && y < hp - 1 && x > 0 && x < wp - 1) valid[m >> 5] |= 1u << (m & 31);
    if (++x == wp) {
      x = 0;
      if (++y == hp) y = 0;
    }
  }
  const aie::vector<bfloat16, 64> zeros = aie::zeros<bfloat16, 64>();
  for (int zb = 0; zb < DIM_M / 8; ++zb) {
    const uint32_t bits = (valid[zb >> 2] >> ((zb & 3) * 8)) & 0xFFu;
    const auto m = aie::mask<64>::from_uint32(kSpread4m[bits & 15], kSpread4m[bits >> 4]);
    for (int hf = 0; hf < 2; ++hf)
      for (int j = 0; j < DIM_N / 8; ++j) {
        bfloat16 *__restrict o = pC + hf * DIM_M * DIM_N + (zb * (DIM_N / 8) + j) * 64;
        aie::store_v(o, aie::select(zeros, aie::load_v<64>(o), m));
      }
  }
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
// m_total, BF16 slope/flags, enable, row0, pad, FP32 slope}. Word 3 bit 2
// enables word 7; otherwise the upper 16 bits of word 3 are the slope.
// pad: the bf16 bits padding rows get (0; a max pool's -inf), read only in programs with the max fragment
// (PRO_PAD: elsewhere every pad is 0).  A row's place in the padded grid
// follows from the dispatch's first grid row (row0: a conv split into pieces
// runs each as its own dispatch over the same stream), the core's first row
// (rtp[RTP_CORE]) and the group number, which `state` counts (state[0]
// group, state[1] prologue window within the group: rtp[RTP_PWIN] each).
#ifdef PROLOGUE_BEGIN
void prologue_begin(int32_t *__restrict state) {
  // state[3..7]: the output geometry max_mask reads (wp 0: none yet).
  for (int i = 0; i < 8; ++i) state[i] = i == 2 ? state[2] : 0;
}
#else
// 4 row bits -> 32 lane bits (8 lanes per row).
static constexpr uint32_t kSpread4[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu,
    0x00FFFF00u, 0x00FFFFFFu, 0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};

#ifdef PRO_DIV
// Divide mode (bit 1 of the slope word; programs with the divide fragment):
// x / c as torch computes it, round_bf16(fl32(x / c)). The host picks an fp32
// r near 1 / c with bf16(fl32(x * r)) == that for every finite bf16 x and
// splits it into three bf16 pieces p1 (scale slot) + p2 + p3 (bf16 at bytes
// 1024 and 2048, the shift slot: a division has no shift). x * p1 + x * p2
// holds at most 24 significant bits, so the fp32 accumulator rounds once, at
// + x * p3: the result is fl32(x * r). Zero and infinite x are handled
// apart (the accumulator gives +0 for every zero, and inf * a zero piece is
// NaN).
// Subnormal inputs and partial products flush to zero, as in all NPU
// arithmetic (TODO(number model): quotients below 2^-110 differ from torch).
extern "C++" {  // the kernels below are extern "C"
template <unsigned N>
static inline aie::vector<bfloat16, N> divide(const aie::vector<bfloat16, N> &x, const aie::vector<bfloat16, N> &p1,
                                              const aie::vector<bfloat16, N> &p2, const aie::vector<bfloat16, N> &p3) {
  const auto bits = aie::vector_cast<int16_t>(x);
  const auto zero16 = aie::zeros<int16_t, N>();
  const auto inf = aie::eq(bits, aie::broadcast<int16_t, N>(int16_t(0x7F80))) |
                   aie::eq(bits, aie::broadcast<int16_t, N>(int16_t(-128)));
  // inf * a zero piece is NaN: infinite x takes x * p1 only (+-inf).
  const auto rest = aie::select(x, aie::zeros<bfloat16, N>(), inf);
  aie::accum<accfloat, N> acc = aie::mul(x, p1);
  acc = aie::mac(acc, rest, p2);
  acc = aie::mac(acc, rest, p3);
  // The accumulator gives +0 for -0 products (measured); torch's zero
  // quotient of a zero x has the sign of x xor r, so zero x selects +0 or -0
  // by that sign. -0 (0x8000) is the only bits value below -32767: the SDK's
  // eq(bits, -32768) adds 0x8000, which LLVM turns into a bf16 vector negate
  // Peano cannot lower.
  const auto zero = aie::eq(bits, zero16) | aie::lt(bits, aie::broadcast<int16_t, N>(int16_t(-32767)));
  const auto x_negative = aie::lt(bits, zero16);
  const auto r_negative = aie::lt(aie::vector_cast<int16_t>(p1), zero16);
  const auto negative = (x_negative & ~r_negative) | (r_negative & ~x_negative);
  const uint16_t minus_zero_bits = 0x8000u;
  bfloat16 minus_zero;
  __builtin_memcpy(&minus_zero, &minus_zero_bits, 2);
  const auto signed_zero = aie::select(aie::zeros<bfloat16, N>(), aie::broadcast<bfloat16, N>(minus_zero), negative);
  return aie::select(acc.template to_vector<bfloat16>(), signed_zero, zero);
}
}
#endif

void prologue_window(bfloat16 *__restrict win, const bfp16ebs8 *__restrict pS,
                     const int32_t *__restrict rtp, int32_t *__restrict state) {
  const char *__restrict base = reinterpret_cast<const char *>(pS);
  const bfloat16 *__restrict scb = reinterpret_cast<const bfloat16 *>(base);
  const float *__restrict shb = reinterpret_cast<const float *>(base + 1024);
  const int32_t *__restrict hdr = reinterpret_cast<const int32_t *>(base + 3072);
  const int32_t group = state[0];
  if (++state[1] == rtp[RTP_PWIN]) {
    state[1] = 0;
#ifdef RTP_BLOCK_GROUPS
    // Plain block replay walks the same raster for every output block.
    // This RTP word is zero outside block replay for convolution/sums.
    state[0] = group + 1 == rtp[RTP_BLOCK_GROUPS] ? 0 : group + 1;
#else
    state[0] = group + 1;
#endif
  }
#ifdef PRO_PAD
  // Max programs: this window's group and grid for max_mask, which zeroes
  // the group's output rows at padding pixels (before the enable check:
  // the geometry is always written).
  state[3] = group;
  state[4] = hdr[0];
  state[5] = hdr[1];
  state[6] = hdr[2];
  state[7] = hdr[5];
#endif
  if (hdr[4] == 0) return;
  // Padding rows of this window as a bitmap.  They come in runs (a whole
  // top/bottom image row, or one border column), so jump from run to run.
  // A wide grid's window (rtp[RTP_SEG] = wp > 66) is 3 segments of WIN_R / 3
  // rows, segment s from grid row s * wp of the window (the host's shim
  // pattern): walk each from its own position.
  uint32_t pad[(WIN_R + 31) / 32 + 1] = {};
  const int nseg = rtp[RTP_SEG] ? 3 : 1;
  for (int sg = 0; sg < nseg; ++sg) {
    const int32_t wp = hdr[0], ip = hdr[1], m_total = hdr[2], hp = ip / wp;
    const int end = (sg + 1) * (WIN_R / nseg);
    int32_t q = hdr[5] + group * rtp[RTP_PSTEP] + rtp[RTP_CORE] + sg * rtp[RTP_SEG];
    const int32_t t = q - (q / ip) * ip;
    int32_t y = t / wp, x = t - y * wp;
    int r = sg * (WIN_R / nseg);
    while (r < end) {
      int run;
      if (q >= m_total) {
        run = end - r;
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
      if (run > end - r) run = end - r;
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
  constexpr int full = WIN_R / 8 * 8;
#ifdef PRO_PAD
  bfloat16 padv;
  const uint16_t pad16 = static_cast<uint16_t>(hdr[6]);
  __builtin_memcpy(&padv, &pad16, 2);
#else
  const bfloat16 padv = 0.0f;
#endif
  const aie::vector<bfloat16, 64> zeros = aie::broadcast<bfloat16, 64>(padv);
  // Windows start on 32-byte boundaries, WIN_R is even and every stored
  // row starts at an even row index. Understating that alignment makes the
  // SDK preserve/write the next 32 bytes, racing DMA into the adjacent B slot.
  static_assert(WIN_R % 2 == 0, "window channel blocks must stay 32-byte aligned");
#ifdef PRO_DIV
  if (hdr[3] & 2) {
    // No activation: only scalar operations divide.
    const bfloat16 *__restrict p2b = reinterpret_cast<const bfloat16 *>(base + 1024);
    const bfloat16 *__restrict p3b = reinterpret_cast<const bfloat16 *>(base + 2048);
    for (int i = 0; i < 8; ++i) {
      const aie::vector<bfloat16, 64> p1 = aie::load_v<64>(scb + i * 64);
      const aie::vector<bfloat16, 64> p2 = aie::load_v<64>(p2b + i * 64);
      const aie::vector<bfloat16, 64> p3 = aie::load_v<64>(p3b + i * 64);
      bfloat16 *__restrict p = win + i * WIN_R * 8;
      for (int r = 0; r < full; r += 8) {
        const auto y = divide<64>(aie::load_unaligned_v<64>(p + r * 8, 8), p1, p2, p3);
        const uint32_t bits = (pad[r >> 5] >> (r & 31)) & 0xFFu;
        const auto m = aie::mask<64>::from_uint32(kSpread4[bits & 15], kSpread4[bits >> 4]);
        aie::store_unaligned_v(p + r * 8, aie::select(y, zeros, m), 16);
      }
      for (int r = full; r < WIN_R; r += 2) {
        const auto y = divide<16>(aie::load_unaligned_v<16>(p + r * 8, 8), p1.template extract<16>(0),
                                  p2.template extract<16>(0), p3.template extract<16>(0));
        const uint32_t bits = (pad[r >> 5] >> (r & 31)) & 0x3u;
        const auto m = aie::mask<16>::from_uint32(kSpread4[bits] & 0xFFFFu);
        aie::store_unaligned_v(p + r * 8, aie::select(y, zeros.template extract<16>(0), m), 16);
      }
    }
    aie::set_rounding(saved_rounding);
    return;
  }
#endif
  const bool exact = hdr[3] & 4;
  const bfloat16 slope = legacy_slope(hdr);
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
      auto y = acc.template to_vector<bfloat16>();
      if (exact) {
        y = aie::select(y, x, aie::eq(vsc, aie::broadcast<bfloat16, 64>(1.0f)) &
                             aie::eq(vsh, aie::zeros<float, 64>()));
      } else {
        y = aie::max(y, aie::mul(y, slope).template to_vector<bfloat16>());
        const uint32_t bits = (pad[r >> 5] >> (r & 31)) & 0xFFu;
        const auto m = aie::mask<64>::from_uint32(kSpread4[bits & 15], kSpread4[bits >> 4]);
        y = aie::select(y, zeros, m);
      }
      aie::store_unaligned_v(p + r * 8, y, 16);
    }
    for (int r = full; r < WIN_R; r += 2) {
      const auto x = aie::load_unaligned_v<16>(p + r * 8, 8);
      aie::accum<accfloat, 16> acc;
      acc.from_vector(vsh.template extract<16>(0));
      acc = aie::mac(acc, x, vsc.template extract<16>(0));
      auto y = acc.template to_vector<bfloat16>();
      if (exact) {
        y = aie::select(y, x, aie::eq(vsc.template extract<16>(0), aie::broadcast<bfloat16, 16>(1.0f)) &
                             aie::eq(vsh.template extract<16>(0), aie::zeros<float, 16>()));
      } else {
        y = aie::max(y, aie::mul(y, slope).template to_vector<bfloat16>());
        const uint32_t bits = (pad[r >> 5] >> (r & 31)) & 0x3u;
        const auto m = aie::mask<16>::from_uint32(kSpread4[bits] & 0xFFFFu);
        y = aie::select(y, zeros.template extract<16>(0), m);
      }
      aie::store_unaligned_v(p + r * 8, y, 16);
    }
    // No affine vectors are live across this call. In exact mode this also
    // applies padding after activation, preserving custom pad and -0 bits.
    if (exact) exact_slope(p, hdr, WIN_R * 8, true, pad, padv);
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
// byte 3072 = {wp, (H+2)*wp, m_total, BF16 slope/flags, -, row0, eq,
// FP32 slope}. Word 3 bit 2 enables word 7; legacy slopes use word 3's
// upper 16 bits. Word 3 bit 0 retains the ReLU backward mask.
// eq != 0 (the max pool backward's select): g = z == 0 ? dz : 0, x being
// the pool's index rows and shift -p for phase p (scale 1).
// The stored g is 0 at padding positions (outside the valid map), so a
// reader without a prologue (the dW's dY) can take the rows as they are.
// The mask follows torch exactly, also for NaN z: LeakyReLU's backward
// (leaky_relu_backward) takes dz where z > 0, else dz * slope (a NaN z
// included); ReLU's (threshold_backward, flag bit 0 of the slope word) takes
// dz where z > 0 or z is NaN, else exactly 0 (not dz * 0, NaN for an
// infinite dz).  z is classified by its bf16 bits with signed integer
// compares, whose NaN behaviour is exact: positive NaNs are above 0x7F80,
// negative NaNs (0xFF81..0xFFFF) lie in [-127, -1].
// Narrow stream (rtp[RTP_NPASS] == 2): the halves are two consecutive groups
// of the same 64 channels, so each half has its own valid map, both use the
// parameters at 0 and sum into channels 0-63.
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
// phase 1 (rtp[RTP_EPID], --epi-dot): win is a second tensor x2; the object
// already holds g (phase 0 ran on this group), so only sum g * x2 (phase 0
// then skips its g * x sums).
void epilogue_half(const bfloat16 *__restrict win, const bfp16ebs8 *__restrict pS,
                   bfloat16 *__restrict pC, int32_t hf, int32_t row0, int32_t phase,
                   const int32_t *__restrict rtp, int32_t *__restrict est) {
#ifdef STUB_BODY  // left out of this phase program
  return;
#endif
  const bool narrow = rtp[RTP_NPASS] == 2;
  const int32_t ph = narrow ? 0 : hf;  // parameter and sum half
  const char *__restrict base = reinterpret_cast<const char *>(pS) + ph * 4096;
  const bfloat16 *__restrict scb = reinterpret_cast<const bfloat16 *>(base);
  const float *__restrict shb = reinterpret_cast<const float *>(base + 1024);
  const int32_t *__restrict hdr = reinterpret_cast<const int32_t *>(base + 3072);
  // Valid rows of this core's 64 output rows as a 64-bit map, built once per
  // group (wide: half 0; narrow: each half, a group of its own) by stepping
  // the pixel position (one division).  est[0] counts the groups done.
  // Phase 1 keeps phase 0's map; narrow rebuilds it (it holds the last half's).
  uint32_t *__restrict valid = reinterpret_cast<uint32_t *>(est + 1);
  if (phase ? narrow : hf == 0 || narrow) {
    const int32_t grp = phase ? est[0] - 2 + hf : est[0];
    const int32_t wp = hdr[0], ip = hdr[1], m_total = hdr[2], hp = ip / wp;
    int32_t q = hdr[5] + grp * GROUP_OUT + rtp[RTP_CORE] + wp + 1;
    const int32_t t = q - (q / ip) * ip;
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
  }
  if (!phase && (hf == 1 || narrow)) est[0] += 1;
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  // Phase 1 retains the legacy multiply-by-one arithmetic.
  const bfloat16 slope = phase ? bfloat16(1.0f) : legacy_slope(hdr);
  const bool exact = !phase && (hdr[3] & 4);
  const bool sum_g = phase == 0, sum_gx = phase != 0 || rtp[RTP_EPID] == 0;
  const auto eqm = aie::mask<64>::from_uint32(hdr[6] ? ~0u : 0u, hdr[6] ? ~0u : 0u);
  const bool relu = !phase && (hdr[3] & 1);
  const auto relum = aie::mask<64>::from_uint32(relu ? ~0u : 0u, relu ? ~0u : 0u);
  const aie::vector<int16_t, 64> izero = aie::zeros<int16_t, 64>();
  const aie::vector<int16_t, 64> pinf = aie::broadcast<int16_t, 64>(int16_t(0x7F80));
  const aie::vector<int16_t, 64> nnan_low = aie::broadcast<int16_t, 64>(int16_t(-128));
  bfloat16 *__restrict c = pC + hf * DIM_M * DIM_N;
  float *__restrict sums = reinterpret_cast<float *>(est + 4);
  const aie::vector<bfloat16, 64> zeros = aie::zeros<bfloat16, 64>();
  alignas(64) bfloat16 exact_products[DIM_M * 8];
  for (int j = 0; j < 8; ++j) {
    // Exact products are independent of the affine predicate and sums.
    // Stage one channel block before those vectors are live.
    if (exact) {
      #pragma clang loop unroll(disable)
      for (int zb = 0; zb < DIM_M / 8; ++zb)
        aie::store_v(exact_products + zb * 64,
                     aie::load_v<64>(c + (zb * (DIM_N / 8) + j) * 64));
      exact_slope(exact_products, hdr, DIM_M * 8, false);
    }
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
      const auto product = exact ? aie::load_v<64>(exact_products + zb * 64)
                                 : aie::mul(dz, slope).template to_vector<bfloat16>();
      const auto ds = aie::select(product, zeros, relum);
      const auto zi = aie::vector_cast<int16_t>(z);
      const auto above = aie::gt(zi, izero);  // z > 0 or a positive NaN
      const auto positive = above & ~aie::gt(zi, pinf);
      const auto nan_or_positive = above | (aie::gt(zi, nnan_low) & aie::lt(zi, izero));
      const auto pass = (positive & ~relum) | (nan_or_positive & relum);
      // Both masks and a lane mask pick one: a branch here would copy the loop.
      const auto g = aie::select(ds, dz, (aie::eq(z, zeros) & eqm) | (pass & ~eqm));
      const uint32_t bits = (valid[zb >> 2] >> ((zb & 3) * 8)) & 0xFFu;
      const auto m = aie::mask<64>::from_uint32(kSpread4e[bits & 15], kSpread4e[bits >> 4]);
      const auto gv = aie::select(zeros, g, m);
      aie::store_v(pc, gv);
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
    float *__restrict s0 = sums + ph * 64 + j * 8;
    float *__restrict s1 = sums + 128 + ph * 64 + j * 8;
    // est + 4 is only 16-byte aligned: unaligned accesses.
    if (sum_g) aie::store_unaligned_v(s0, aie::add(aie::load_unaligned_v<8>(s0), a8));
    if (sum_gx) aie::store_unaligned_v(s1, aie::add(aie::load_unaligned_v<8>(s1), b8));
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
// Sum mode: acc != 0 adds the rows to the half instead (bf16 sum), and n
// halves come from one window, half h + i from rows r0 + 64 i.
void materialize_half(const bfloat16 *__restrict win, bfloat16 *__restrict pC, int32_t h,
                      int32_t r0, int32_t acc, int32_t n) {
  // The default float -> bf16 conversion truncates; torch rounds to nearest
  // even.  Restore the mode: the conv's matmul runs with the default.
  const aie::rounding_mode rm = aie::get_rounding();
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int32_t i = 0; i < n; ++i) {
    bfloat16 *__restrict c = pC + (h + i) * DIM_M * DIM_N;
    const bfloat16 *__restrict src = win + (r0 + i * DIM_M) * 8;
    for (unsigned z = 0; z < 8; ++z)
      for (unsigned j = 0; j < 8; ++j) {
        bfloat16 *__restrict o = c + (z * 8 + j) * 64;
        aie::vector<bfloat16, 64> w = aie::load_unaligned_v<64>(src + j * WIN_R * 8 + z * 64, 8);
        if (acc) {
          aie::accum<accfloat, 64> a(aie::load_v<64>(o));
          w = aie::add(a, w).template to_vector<bfloat16>();
        }
        aie::store_v(o, w);
      }
  }
  aie::set_rounding(rm);
}
#endif

#ifdef BN_DX_ONLY
// C first holds unmodified BF16 dy; the second source supplies z with one
// existing B object of FP32 statistics. Only the final dx store is narrowed.
void bn_dx_tile(const bfloat16 *__restrict win, const bfp16ebs8 *__restrict packet,
                bfloat16 *__restrict tile, const int32_t *__restrict rtp,
                int32_t ordinal, int32_t source, int32_t *__restrict est, int32_t collect) {
  const int32_t r0 = rtp[RTP_MATR];
  if (source == 0) {
    for (unsigned half = 0; half < 2; ++half)
      for (unsigned z = 0; z < 8; ++z)
        for (unsigned j = 0; j < 8; ++j) {
          auto w = aie::load_unaligned_v<64>(win + j * WIN_R * 8 + (r0 + half * DIM_M) * 8 + z * 64, 8);
          aie::store_v(tile + half * DIM_M * DIM_N + (z * 8 + j) * 64, w);
        }
    return;
  }
  const auto* bytes = reinterpret_cast<const char*>(packet);
  const auto* hdr = reinterpret_cast<const int32_t*>(bytes + bn_affine_packet::dx_geometry_byte);
  const auto* coeff = reinterpret_cast<const float*>(bytes);
  const int32_t wp = hdr[0], ip = hdr[1], hp = ip / wp;
  int32_t q = hdr[5] + ordinal / (rtp[RTP_PWIN] / 2) * rtp[RTP_PSTEP] + rtp[RTP_CORE] + r0;
  const int32_t pos = q % ip;
  int32_t y = pos / wp, x = pos % wp;
  bool valid[2 * DIM_M];
  for (unsigned r = 0; r < 2 * DIM_M; ++r, ++q) {
    valid[r] = q < hdr[2] && y > 0 && y < hp - 1 && x > 0 && x < wp - 1;
    if (++x == wp) { x = 0; if (++y == hp) y = 0; }
  }
  const auto round = aie::get_rounding();
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (unsigned j = 0; j < 8; ++j) {
    const auto* p = coeff + j * 8;
    const auto scale = aie::load_v<8>(p), mean_g = aie::load_v<8>(p + 64), mean_z = aie::load_v<8>(p + 128);
    const auto invstd = aie::load_v<8>(p + 192), dot = aie::load_v<8>(p + 256);
    float* sum = collect ? reinterpret_cast<float*>(est + 4 + (ordinal % (rtp[RTP_PWIN] / 2))*64 + j*8) : nullptr;
    auto subtotal = collect ? aie::load_unaligned_v<8>(sum) : aie::zeros<float,8>();
    for (unsigned half = 0; half < 2; ++half)
      for (unsigned z = 0; z < 8; ++z)
        for (unsigned row = 0; row < 8; ++row) {
          const unsigned r = half * DIM_M + z * 8 + row;
          auto* out = tile + half * DIM_M * DIM_N + (z * 8 + j) * 64 + row * 8;
          if (!valid[r]) {
            aie::store_v(out, aie::zeros<bfloat16, 8>());
            continue;
          }
          const auto dy = aie::accum<accfloat, 8>(aie::load_v<8>(out)).to_vector<float>();
          const auto zf = aie::accum<accfloat, 8>(aie::load_v<8>(win + j * WIN_R * 8 + (r0 + r) * 8)).to_vector<float>();
          const auto xhat = aie::mul(aie::sub(zf, mean_z), invstd).to_vector<float>();
          const auto correction = aie::mul(xhat, dot).to_vector<float>();
          const auto centered = aie::sub(aie::sub(dy, mean_g), correction);
          const auto dx = aie::mul(scale, centered);
          if (collect) subtotal = aie::add(subtotal, dx.to_vector<float>());
          aie::store_v(out, dx.to_vector<bfloat16>());
        }
    if (collect) aie::store_unaligned_v(sum, subtotal);
  }
  aie::set_rounding(round);
}
#endif

#ifdef COMBINE_ONLY
// Combine engine broadcast, in place on the acquired window (the core owns it
// until release): each of `rows` rows from `row0` (the source's first
// 8-channel block) gets channel 0 in channels 0..count-1 and 0 elsewhere, in
// every block. Integer moves keep every bit (a -0 too). Scalar and out of
// line: only small tensors (a 1-channel mask) broadcast, and code is the
// limit; the combine loop then reads it like any source.
__attribute__((noinline)) static void broadcast_channel(bfloat16 *__restrict row0, int32_t rows,
                                                        uint32_t count) {
  uint16_t *__restrict w = reinterpret_cast<uint16_t *>(row0);
#pragma clang loop unroll(disable) vectorize(disable)
  for (int32_t r = 0; r < rows; ++r) {
    const uint16_t v = w[r * 8];
#pragma clang loop unroll(disable) vectorize(disable)
    for (unsigned k = 0; k < 64; ++k) {
      const unsigned j = k / 8, c = k % 8;
      w[j * WIN_R * 8 + r * 8 + c] = j == 0 && c < count ? v : 0;
    }
  }
}
// Combine engine (conv3x3w.py --combine): the sum engine's loop (see
// materialize_half: n halves from one window, source index acc > 0 combines)
// with a per-source operation. Byte acc of `ops` (sources 4.. use 0): bits
// 0-1 the operation (0: add, 1: multiply, 2: subtract, acc - source; source
// 0 always copies), bits 2-5 a
// broadcast count b (0 = none): the source is one channel, read as channel 0,
// into channels 0..b-1 (b <= 8). Both round once to nearest even from the
// exact fp32 result, as torch does. A separate symbol: programs without a
// combine keep materialize_half's code.
void combine_half(const bfloat16 *__restrict win, bfloat16 *__restrict pC, int32_t h,
                      int32_t r0, int32_t acc, int32_t n, int32_t ops) {
  // The default float -> bf16 conversion truncates; torch rounds to nearest
  // even.  Restore the mode: the conv's matmul runs with the default.
  const aie::rounding_mode rm = aie::get_rounding();
  aie::set_rounding(aie::rounding_mode::conv_even);
  const uint32_t mode = acc < 4 ? (uint32_t(ops) >> (8 * acc)) & 0xffu : 0;
  const uint32_t count = (mode >> 2) & 15u;
  const uint32_t op = acc ? mode & 3u : 0;
  if (count) broadcast_channel(const_cast<bfloat16 *>(win) + r0 * 8, n * DIM_M, count);
  for (int32_t i = 0; i < n; ++i) {
    bfloat16 *__restrict c = pC + (h + i) * DIM_M * DIM_N;
    const bfloat16 *__restrict src = win + (r0 + i * DIM_M) * 8;
    for (unsigned z = 0; z < 8; ++z)
      for (unsigned j = 0; j < 8; ++j) {
        bfloat16 *__restrict o = c + (z * 8 + j) * 64;
        aie::vector<bfloat16, 64> w = aie::load_unaligned_v<64>(src + j * WIN_R * 8 + z * 64, 8);
        if (acc) {
          const auto x = aie::load_v<64>(o);
          // A subtraction is exact in fp32 like the sum, then one rounding:
          // torch's a - b also when b's prologue is no affine (a ReLU).
          w = (op == 1   ? aie::mul(x, w)
               : op == 2 ? aie::sub(aie::accum<accfloat, 64>(x), w)
                         : aie::add(aie::accum<accfloat, 64>(x), w))
                  .template to_vector<bfloat16>();
        }
        aie::store_v(o, w);
      }
  }
  aie::set_rounding(rm);
}
#endif

#ifdef PHASE_ONLY
#ifndef WIN_R
#error "WIN_R (window rows) must be defined"
#endif
// Phase mode (conv3x3w.py --phase): space to depth for a stride-2 consumer,
// on the NPU.  Unit u of this core (state[2] counts them; u = n * 32 + core)
// is 64 consecutive positions Q0.. of the standard half grid (wph = W/2 + 2
// columns, H/2 + 2 rows per image) of row phase a = u / rtp[RTP_PU], both
// column phases: object half h holds column phase h.  A real position
// (b, y, x) is full grid row b (H+2) wp + (2y + a + 1) wp + 2x + h + 1 of the
// input; pads are 0.  The input arrives as rtp[RTP_PNW] windows of WIN_R rows
// from the unit's base row (phase_base, as conv3x3w.py computes it), each
// call copying the positions window w holds; after the last one the
// prologue (B object: bf16 scale, float shift per 8-channel block; header
// {wp, (H+2) wp, m_total, BF16 slope/flags, enable, row0, pad, FP32 slope}
// at byte 3072) applies to the real positions. Word 3 bit 2 enables word 7;
// otherwise the upper 16 bits of word 3 are the slope.
// Copies are integer moves: no float until the vector
// affine.
static constexpr uint32_t kSpread4p[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu,
    0x00FFFF00u, 0x00FFFFFFu, 0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};
#define PNOUNROLL _Pragma("clang loop unroll(disable)")
// Signed arithmetic: shares the division routine prologue_window links.
void phase_unit(const bfloat16 *__restrict win, const bfp16ebs8 *__restrict pS, bfloat16 *__restrict pC,
                const int32_t *__restrict rtp, int32_t *__restrict state, int32_t w) {
#ifdef STUB_BODY  // left out of this program
  return;
#endif
  if (rtp[RTP_QCH]) return;  // pool mode (pool_unit)
  const char *__restrict base_p = reinterpret_cast<const char *>(pS);
  const int32_t *__restrict hdr = reinterpret_cast<const int32_t *>(base_p + 3072);
  const int32_t wp = hdr[0], ip = hdr[1], nb = hdr[2] / ip;
  const int32_t full_h=ip/wp-2,full_w=wp-2;
  const int32_t hh=(full_h+1)/2,wph=(full_w+1)/2+2,per=(hh+2)*wph;
  const int32_t U = rtp[RTP_PU];
  const int32_t u = state[2] * 32 + rtp[RTP_CORE] / 64;
  const int32_t a = u / U, q0 = (u - a * U) * 64;
  const int32_t b0 = q0 / per, yh0 = (q0 - b0 * per) / wph, xh0 = q0 - b0 * per - yh0 * wph;
  const int32_t first = 2 * yh0 - 1 + a;
  const int32_t lo = b0 * ip + (first > 0 ? first : 0) * wp + w * WIN_R;
  uint32_t valid[2][2] = {};
  PNOUNROLL for (int32_t h = 0; h < 2; ++h) {
    int32_t b = b0, yh = yh0, xh = xh0;
    PNOUNROLL for (int32_t m = 0; m < 64; ++m) {
      bfloat16 *__restrict orow = pC + h * 4096 + (m / 8) * 512 + (m % 8) * 8;
      const int32_t yy=2*(yh-1)+a,xx=2*(xh-1)+h;
      const bool real=b<nb && yy>=0 && yy<full_h && xx>=0 && xx<full_w;
      const int32_t p=b*ip+(yy+1)*wp+xx+1-lo;
      if(real)valid[h][m>>5]|=1u<<(m&31);
      if (real && p >= 0 && p < WIN_R) {
        const bfloat16 *__restrict irow = win + p * 8;
        PNOUNROLL for (int32_t j = 0; j < 8; ++j)
          aie::store_v(orow + j * 64, aie::load_v<8>(irow + j * WIN_R * 8));
      } else if (!real && w == 0) {
        PNOUNROLL for (int32_t j = 0; j < 8; ++j) aie::store_v(orow + j * 64, aie::zeros<bfloat16, 8>());
      }
      if (++xh == wph) {
        xh = 0;
        if (++yh == hh + 2) {
          yh = 0;
          ++b;
        }
      }
    }
  }
  if (w + 1 != rtp[RTP_PNW]) return;
  state[2] = state[2] + 1 == rtp[RTP_PIT] ? 0 : state[2] + 1;
  if (hdr[4] == 0) return;
  // The prologue's affine and activation on the real positions (as
  // prologue_window); pads stay 0.
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *__restrict scb = reinterpret_cast<const bfloat16 *>(base_p);
  const float *__restrict shb = reinterpret_cast<const float *>(base_p + 1024);
  const aie::vector<bfloat16, 64> zeros = aie::zeros<bfloat16, 64>();
  PNOUNROLL for (int32_t j = 0; j < 8; ++j) {
    const aie::vector<bfloat16, 64> vsc = aie::load_v<64>(scb + j * 64);
    const aie::vector<float, 64> vsh = aie::load_v<64>(shb + j * 64);
    PNOUNROLL for (int32_t hz = 0; hz < 16; ++hz) {
      const int32_t z = hz & 7;
      bfloat16 *__restrict p = pC + (hz >> 3) * 4096 + z * 512 + j * 64;
      const auto x = aie::load_v<64>(p);
      aie::accum<accfloat, 64> acc;
      acc.from_vector(vsh);
      acc = aie::mac(acc, x, vsc);
      const auto y = acc.template to_vector<bfloat16>();
      const auto av = slope_activation(y, hdr, x, vsc, vsh);
      const uint32_t bits=(valid[hz>>3][z>>2]>>((z&3)*8))&0xFFu;
      const auto mk = aie::mask<64>::from_uint32(kSpread4p[bits & 15], kSpread4p[bits >> 4]);
      aie::store_v(p, aie::select(zeros, av, mk));
    }
  }
  aie::set_rounding(saved_rounding);
}
#endif

#ifdef POOL_ONLY
#ifndef WIN_R
#error "WIN_R (window rows) must be defined"
#endif
#ifndef PNOUNROLL
#define PNOUNROLL _Pragma("clang loop unroll(disable)")
#endif
// Pool mode (conv3x3w.py --pool): 2x2 stride-2 max pool on the NPU.  Unit u
// of this core (state[2] counts them; u = n * 32 + core) is 64 consecutive
// positions q0.. of the standard half grid (wph = W/2 + 2 columns, H/2 + 2
// rows per image).  A real position (b, yh, xh) pools the full grid pixels
// p, p + 1, p + wp, p + wp + 1, p = b ip + (2 yh - 1) wp + 2 xh - 1.  The
// input arrives as rtp[RTP_PNW] windows of WIN_R rows, window w from the
// unit's base (the row of its first real p) + w S, S = 2 wp (WIN_R / 2 wp):
// whole row pairs, so a position's 4 pixels lie in the window holding p
// (conv3x3w.py pool_plan; a window the unit does not need holds nothing).
// Each pixel goes through the prologue first (B object, prologue_window's
// layout and rounding; its padding mask is not needed: no real position
// reads a pad).  Half 0 of the object gets the max, half 1 the first max's
// index (0-3, torch's scan order: strict >, dy then dx) as bf16; padding
// positions 0.  Lanes: 16-lane loads of 2 rows (the parameters' first 16
// lanes are the same 8 channels twice); lane l < 8 is channel l of the first.
// TODO: 8 positions per vector (filter_even of 16 rows) if pools show up
// in the NPU-resident profile.
void pool_unit(const bfloat16 *__restrict win, const bfp16ebs8 *__restrict pS, bfloat16 *__restrict pC,
               const int32_t *__restrict rtp, int32_t *__restrict state, int32_t w) {
#ifdef STUB_BODY  // left out of this program
  return;
#endif
  if (!rtp[RTP_QCH]) return;  // phase mode (phase_unit)
  const char *__restrict base_p = reinterpret_cast<const char *>(pS);
  const bfloat16 *__restrict scb = reinterpret_cast<const bfloat16 *>(base_p);
  const float *__restrict shb = reinterpret_cast<const float *>(base_p + 1024);
  const int32_t *__restrict hdr = reinterpret_cast<const int32_t *>(base_p + 3072);
  const int32_t wp = hdr[0], ip = hdr[1], nb = hdr[2] / ip;
  const int32_t hh = (ip / wp - 2) / 2, wph = (wp - 2) / 2 + 2, per = (hh + 2) * wph;
  const int32_t S = 2 * wp * (WIN_R / (2 * wp));
  const int32_t batches = -rtp[RTP_QCH];
  const bool raster = batches > 0;
  int32_t q0 = (state[2] * 32 + rtp[RTP_CORE] / 64) * 64;
  const bool suffix = raster && state[2] / batches >= (hh + 33) / 32;
  if (raster && !suffix) {
    const int32_t band = state[2] / batches, b = state[2] % batches;
    const int32_t y = (band * 32 < hh + 2 - 32 ? band * 32 : hh + 2 - 32) + rtp[RTP_CORE] / 64;
    q0 = b * per + y * wph;
  }
  int32_t b0 = q0 / per, yh0 = (q0 - b0 * per) / wph, xh0 = q0 - b0 * per - yh0 * wph;
  // The unit's base: the row of its first real position.
  int32_t base = 0;
  {
    int32_t b = b0, yh = yh0, xh = xh0;
    PNOUNROLL for (int32_t m = 0; m < 64; ++m) {
      if (b < nb && yh != 0 && yh != hh + 1 && xh != 0 && xh != wph - 1) {
        base = b * ip + (2 * yh - 1) * wp;
        break;
      }
      if (++xh == wph) {
        xh = 0;
        if (++yh == hh + 2) {
          yh = 0;
          ++b;
        }
      }
    }
  }
  if (raster) {
    const int32_t start = (2 * yh0 - 1) * wp;
    base = b0 * ip + (start < 0 ? 0 : start > ip - WIN_R ? ip - WIN_R : start);
  }
  const int32_t lo = base + w * S;
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const bool on = hdr[4] != 0;
  const aie::vector<bfloat16, 16> i0 = aie::zeros<bfloat16, 16>();
  const aie::vector<bfloat16, 16> i1 = aie::broadcast<bfloat16, 16>(1.0f);
  const aie::vector<bfloat16, 16> i2 = aie::broadcast<bfloat16, 16>(2.0f);
  const aie::vector<bfloat16, 16> i3 = aie::broadcast<bfloat16, 16>(3.0f);
  int32_t b = b0, yh = yh0, xh = xh0;
  PNOUNROLL for (int32_t m = 0; m < 64; ++m) {
    bfloat16 *__restrict orow = pC + (m / 8) * 512 + (m % 8) * 8;
    const bool real = !suffix && (!raster || m < wph) && b < nb && yh != 0 && yh != hh + 1 && xh != 0 && xh != wph - 1;
    const int32_t p = b * ip + (2 * yh - 1) * wp + 2 * xh - 1 - lo;
    if (real && p >= 0 && p < S) {
      PNOUNROLL for (int32_t j = 0; j < 8; ++j) {
        const bfloat16 *__restrict r0 = win + j * WIN_R * 8 + p * 8;
        const aie::vector<bfloat16, 16> vsc = aie::load_v<16>(scb + j * 64);
        const aie::vector<float, 16> vsh = aie::load_v<16>(shb + j * 64);
        auto act = [&](const bfloat16 *__restrict q) {
          const auto x = aie::load_unaligned_v<16>(q, 8);
          if (!on) return x;
          aie::accum<accfloat, 16> acc;
          acc.from_vector(vsh);
          acc = aie::mac(acc, x, vsc);
          const auto y = acc.template to_vector<bfloat16>();
          return slope_activation(y, hdr, x, vsc, vsh);
        };
        const auto va = act(r0), vb = act(r0 + 8), vc = act(r0 + wp * 8), vd = act(r0 + wp * 8 + 8);
        const auto mx = aie::max(aie::max(va, vc), aie::max(vb, vd));
        auto idx = aie::select(i3, i2, aie::eq(vc, mx));
        idx = aie::select(idx, i1, aie::eq(vb, mx));
        idx = aie::select(idx, i0, aie::eq(va, mx));
        aie::store_v(orow + j * 64, mx.template extract<8>(0));
        aie::store_v(orow + 4096 + j * 64, idx.template extract<8>(0));
      }
    } else if (!real && w == 0) {
      PNOUNROLL for (int32_t j = 0; j < 8; ++j) {
        aie::store_v(orow + j * 64, aie::zeros<bfloat16, 8>());
        aie::store_v(orow + 4096 + j * 64, aie::zeros<bfloat16, 8>());
      }
    }
    if (++xh == wph) {
      xh = 0;
      if (++yh == hh + 2) {
        yh = 0;
        ++b;
      }
    }
  }
  aie::set_rounding(saved_rounding);
  if (w + 1 == rtp[RTP_PNW]) state[2] = state[2] + 1 == rtp[RTP_PIT] ? 0 : state[2] + 1;
}
#endif

#ifdef ZERO_ONLY
void zero_kernel_bf16(bfloat16 *__restrict c) {
  zero_vectorized<bfloat16, DIM_M, 2 * DIM_N>(c);  // both halves
}
#endif
}

#ifdef STATS_ONLY
// Stats mode (conv3x3w.py --stats): BatchNorm forward statistics of the
// conv output.  geo = {wp, (H+2)*wp, m_total, row0} from the header of a B
// object (prologue layout, byte 3072: {wp, (H+2)*wp, m_total, -, -, row0}).
// est as the epilogue's: {group, -, -, -, float sums[2][128] (z, then z*z)}.
// C row r of the core's 64 output rows is padded pixel r + wp + 1.
// Narrow stream (rtp[RTP_NPASS] == 2): the halves are two consecutive groups
// of channels 0-63 (own valid maps, sums into channels 0-63).
// Sum stream (rtp[RTP_MINNER] == 2, one or two 64-channel planes with their
// prologues, compiled with -DSUM_STATS by the reduce fragment):
// the halves are the tile's two adjacent 64-pixel halves of its plane's
// channels, summed into channels 64 * plane.
// Tile t of the core starts at padded pixel row0 + t * rtp[RTP_PSTEP] +
// rtp[RTP_CORE] (both doubled already, as the prologue reads them) + wp + 1.
extern "C" {
#ifdef STATS_BEGIN
void stats_begin(const bfp16ebs8 *__restrict pS, int32_t *__restrict geo) {
#ifdef STUB_BODY  // left out of this phase program
  return;
#endif
  const int32_t *__restrict hdr =
      reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(pS) + 3072);
  geo[0] = hdr[0];
  geo[1] = hdr[1];
  geo[2] = hdr[2];
  geo[3] = hdr[5];
}
#else
static constexpr uint32_t kSpread4s[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu,
    0x00FFFF00u, 0x00FFFFFFu, 0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};
void stats_group(const bfloat16 *__restrict pC, const int32_t *__restrict rtp,
                 int32_t *__restrict est, const int32_t *__restrict geo) {
#ifdef STUB_BODY  // left out of this phase program
  return;
#endif
  const int32_t wp = geo[0], ip = geo[1], m_total = geo[2], hp = ip / wp;
  const bool narrow = rtp[RTP_NPASS] == 2;
#ifdef SUM_STATS
  // The reduce fragment (sum statistics): h = 1 for a sum stream
  // (rtp[RTP_MINNER] is 2 there, 1 elsewhere), one expression for both
  // origins. A conv's rtp[RTP_PSTEP] is GROUP_OUT.
  const int32_t h = rtp[RTP_MINNER] - 1;
  // A 128-channel sum (two 64-channel planes, rtp[RTP_PWIN] = planes *
  // sources): a group's tiles are its planes, so tile t is group t >> 1,
  // plane t & 1, summed into channels 64 * plane.
  const int32_t two = h & int32_t(rtp[RTP_PWIN] != rtp[RTP_MSRC]);
#else
  // Conv streams only: images without a mean keep their code (a whole-step
  // image had 48 bytes of program memory left).
  constexpr int32_t h = 0, two = 0;
#endif
  uint32_t valid[2] = {0, 0};
  int32_t plane = 0;
  float *__restrict sums = reinterpret_cast<float *>(est + 4);
  const aie::vector<bfloat16, 64> zeros = aie::zeros<bfloat16, 64>();
  for (int hf = 0; hf < 2; ++hf) {
    if (hf == 0 || narrow || h) {  // a new group: est[0] counts the groups (sum: halves) done
#ifdef SUM_STATS
      const int32_t tile = est[0] >> h;
      plane = tile & two;
      // A shifted sum already includes its pixel origin in RTP_CORE.
      const int32_t first_row = h ? rtp[RTP_MATR] : wp + 1;
      int32_t q = geo[3] + (tile >> two) * rtp[RTP_PSTEP] + (est[0] & h) * 64 + rtp[RTP_CORE] + first_row;
#else
      int32_t q = geo[3] + est[0] * GROUP_OUT + rtp[RTP_CORE] + wp + 1;
#endif
      const int32_t t = q - (q / ip) * ip;
      int32_t y = t / wp, x = t - y * wp;
      valid[0] = valid[1] = 0;
      for (int m = 0; m < 64; ++m, ++q) {
        if (q < m_total && y > 0 && y < hp - 1 && x > 0 && x < wp - 1) valid[m >> 5] |= 1u << (m & 31);
        if (++x == wp) {
          x = 0;
          if (++y == hp) y = 0;
        }
      }
      est[0] += 1;
    }
    const int32_t ph = narrow ? 0 : h ? plane : hf;
    for (int j = 0; j < 8; ++j) {
      aie::accum<accfloat, 64> s1 = aie::zeros<accfloat, 64>(), s2 = aie::zeros<accfloat, 64>();
      for (int zb = 0; zb < DIM_M / 8; ++zb) {
        const auto v = aie::load_v<64>(pC + hf * DIM_M * DIM_N + (zb * (DIM_N / 8) + j) * 64);
        const uint32_t bits = (valid[zb >> 2] >> ((zb & 3) * 8)) & 0xFFu;
        const auto m = aie::mask<64>::from_uint32(kSpread4s[bits & 15], kSpread4s[bits >> 4]);
        const auto vz = aie::select(zeros, v, m);
        s1 = aie::add(s1, vz);
        s2 = aie::mac(s2, vz, vz);
      }
      // Fold the 8 rows of each lane group: lanes are [r][t].
      auto f1 = s1.template to_vector<float>(), f2 = s2.template to_vector<float>();
      auto a32 = aie::add(f1.template extract<32>(0), f1.template extract<32>(1));
      auto b32 = aie::add(f2.template extract<32>(0), f2.template extract<32>(1));
      auto a16 = aie::add(a32.template extract<16>(0), a32.template extract<16>(1));
      auto b16 = aie::add(b32.template extract<16>(0), b32.template extract<16>(1));
      auto a8 = aie::add(a16.template extract<8>(0), a16.template extract<8>(1));
      auto b8 = aie::add(b16.template extract<8>(0), b16.template extract<8>(1));
      float *__restrict p1 = sums + ph * 64 + j * 8;
      float *__restrict p2 = sums + 128 + ph * 64 + j * 8;
      aie::store_unaligned_v(p1, aie::add(aie::load_unaligned_v<8>(p1), a8));
      aie::store_unaligned_v(p2, aie::add(aie::load_unaligned_v<8>(p2), b8));
    }
  }
}
#endif
}
#endif

#ifdef COEF_ONLY
// Coefficient mode (conv3x3w.py --coef): chunk c = col * 4 + row of a
// BatchNorm.  win: the 32 producer cores' per-channel sum pairs, gathered as
// [p 33][r 8][48] (p < 32 real), stored 8-channel blocked [8][WIN_R][8].  Of
// producer p's emit (de-blocked), float f of the chunk's half (f < 64) is the
// bf16 pair at gather channels 8 (f / 32) + 2 (f % 4) + {0, 1}, row
// (f % 32) / 4; its second sum 32 channels later.
// Param object: float gamma[256] at 0; forward: float beta[256] at 1024;
// backward: chunk c's saved float mean[64], invstd[64] at 1024 + 512 c;
// {1/count, eps (float), backward (int)} at 2048; the header of the objects
// it writes at 3072.
// Forward (sums of z, z*z from a --stats conv), C stream elements:
//   [0, 2048)    prologue object (bf16 scale, float shift per 8-channel
//                block, each 8 values x 8 rows, header at 1536)
//   [2048, 4096) the same again (the dX epilogue's half-object)
//   [4096, 4352) float mean[64], invstd[64]
// Backward (sums of g, g*x from an --epilogue dX; x = z, the BN input):
//   dz = gamma invstd (g - mean(g) - xhat mean(g xhat)) = (A g - A mean(g))
//   + (Bx x - Bx mean), A = gamma invstd, Bx = -A invstd^2 (mean(g x) -
//   mean mean(g)): a sum stream applies it with one prologue per source.
//   [0, 2048)    source g's prologue object (scale A, shift -A mean(g))
//   [2048, 4096) source x's (scale Bx, shift -Bx mean)
//   [4096, 4352) float dgamma[64], dbeta[64]
// Stream element e is object index [h][z][j][r][t] of (h, row, col) =
// (e / 4096, e % 4096 / 64, e % 64).
// Vector float math only: scalar float would pull in the soft-float library
// (program memory).  Runs once per BatchNorm: loops stay rolled.
// TODO: mean(g x) - mean mean(g) and E[z^2] - mean^2 cancel when |mean| >>
// std; revisit (shifted sums) if a network shows it.
#define NOUNROLL _Pragma("clang loop unroll(disable)")
extern "C" {
// Out of line, unsigned: program memory (signed % calls __modsi3).
__attribute__((noinline)) static void put_e(uint16_t *__restrict o, unsigned e, uint32_t v) {
  const unsigned h = e / 4096, row = (e % 4096) / 64, col = e % 64;
  o[h * 4096 + (row / 8) * 512 + (col / 8) * 64 + (row % 8) * 8 + col % 8] = uint16_t(v);
}
// A float's bits as two stream elements.
__attribute__((noinline)) static void put_w(uint16_t *__restrict o, unsigned e, uint32_t w) {
  put_e(o, e, w & 0xFFFFu);
  put_e(o, e + 1, w >> 16);
}
// Channel ch's scale u (float bits, rounded to bf16 nearest even) and shift v
// into the object at stream element base.
__attribute__((noinline)) static void put_obj(uint16_t *__restrict o, unsigned base, unsigned ch,
                                              uint32_t u, uint32_t v) {
  const uint32_t sb = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
  NOUNROLL for (unsigned r = 0; r < 8; ++r) {
    const unsigned fi = bn_affine_packet::coefficient_word(ch, r);
    put_e(o, base + fi, sb);
    put_w(o, base + bn_affine_packet::shift_bytes / 2 + 2 * fi, v);
  }
}
__attribute__((noinline)) static void copy16(uint32_t *__restrict d, const uint32_t *__restrict s) {
  NOUNROLL for (int l = 0; l < 16; ++l) d[l] = s[l];
}
using vf16 = aie::vector<float, 16>;
static inline vf16 ldf(const uint32_t *p) { return aie::vector_cast<float>(aie::load_v<16>(p)); }
static inline void stf(uint32_t *p, vf16 v) { aie::store_v(reinterpret_cast<float *>(p), v); }
// The math runs as memory-to-memory ops on 16-float rows: no vector stays
// live across a call, so no spills.  The stack (0xA00; data memory is full)
// must hold main + coef_chunk + one op.  Float multiply is emulated (large
// code): one copy, in vop.
enum { kMul, kSub, kAdd, kMax };
__attribute__((noinline)) static void vop(uint32_t *__restrict d, const uint32_t *__restrict a,
                                          const uint32_t *__restrict b, int op) {
  const vf16 x = ldf(a), y = ldf(b);
  vf16 r;
  if (op == kMul)
    r = aie::mul(x, y).template to_vector<float>();
  else if (op == kSub)
    r = aie::sub(x, y);
  else if (op == kAdd)
    r = aie::add(x, y);
  else
    r = aie::max(x, y);
  stf(d, r);
}
__attribute__((noinline)) static void vfill(uint32_t *__restrict d, float v) {
  stf(d, aie::broadcast<float, 16>(v));
}
// d = x rounded to bf16 (nearest even, as put_obj writes a scale), as float
// bits: integer ops only.  A shift computed with the rounded scale makes
// scale * v + shift remove the mean exactly; with the float scale the
// prologue would leave (bf16(scale) - scale) * mean in every element, a
// per-channel offset growing with |mean| (BatchNorm backward: dz biased,
// visible in the gradients of the layers before it).
__attribute__((noinline)) static void vround(uint32_t *__restrict d, const uint32_t *__restrict x) {
  NOUNROLL for (int l = 0; l < 16; ++l) d[l] = (x[l] + 0x7FFFu + ((x[l] >> 16) & 1u)) & 0xFFFF0000u;
}
// d = 1 / sqrt(x): bit-trick guess, 4 Newton steps, iterated in d itself
// (d never aliases x) to keep this frame small.
__attribute__((noinline)) static void vrsqrt(uint32_t *__restrict d, const uint32_t *__restrict x) {
  alignas(64) uint32_t hx[16], t[16], c[16];
  uint32_t *__restrict y = d;
  stf(y, aie::vector_cast<float>(aie::sub(aie::broadcast<int32_t, 16>(0x5f3759df),
                                          aie::downshift(aie::load_v<16>(reinterpret_cast<const int32_t *>(x)), 1))));
  vfill(c, 0.5f);
  vop(hx, x, c, kMul);
  vfill(c, 1.5f);
  NOUNROLL for (int it = 0; it < 4; ++it) {
    vop(t, y, y, kMul);
    vop(t, hx, t, kMul);
    vop(t, c, t, kSub);
    vop(y, y, t, kMul);
  }
}
// The BatchNorm math of 16 channels on io rows (float bits).  In: io[0]
// sum, io[1] second sum, io[2] gamma, io[3] beta (forward) or mean
// (backward), io[4] invstd (backward).  Out: io[2..7] (see coef_chunk).
// io[8..11] are scratch.
__attribute__((noinline)) static void bn_forward(uint32_t (*__restrict io)[16], const float *__restrict par) {
  vfill(io[8], par[0]);
  vop(io[6], io[0], io[8], kMul);   // mean
  vop(io[9], io[1], io[8], kMul);   // E[z^2]
  vop(io[10], io[6], io[6], kMul);
  vop(io[9], io[9], io[10], kSub);
  vfill(io[10], 0.f);
  vop(io[9], io[9], io[10], kMax);  // var
  vfill(io[10], par[1]);
  vop(io[9], io[9], io[10], kAdd);
  vrsqrt(io[7], io[9]);             // invstd
  vop(io[9], io[2], io[7], kMul);   // scale
  vround(io[9], io[9]);
  vop(io[10], io[6], io[9], kMul);
  vop(io[3], io[3], io[10], kSub);  // shift = beta - mean scale
  copy16(io[2], io[9]);
  copy16(io[4], io[9]);
  copy16(io[5], io[3]);
}
__attribute__((noinline)) static void bn_backward(uint32_t (*__restrict io)[16], const float *__restrict par,
                                                  bool stable) {
  vfill(io[8], par[0]);
  vop(io[9], io[2], io[4], kMul);    // A = gamma invstd
  vop(io[10], io[0], io[8], kMul);   // mean(g)
  vop(io[11], io[1], io[8], kMul);   // mean(g x)
  vop(io[8], io[3], io[10], kMul);
  vop(io[11], io[11], io[8], kSub);  // d = mean(g x) - mean mean(g)
  vop(io[8], io[3], io[0], kMul);
  vop(io[8], io[1], io[8], kSub);
  vop(io[6], io[4], io[8], kMul);    // unchanged dgamma
  if (stable) {
    // Retain FP32 scale, mean(g), mean(x), invstd and mean(g xhat).
    vop(io[11], io[11], io[4], kMul);
    copy16(io[7], io[0]);
    return;
  }
  vop(io[8], io[4], io[4], kMul);
  vop(io[11], io[8], io[11], kMul);
  vop(io[11], io[9], io[11], kMul);  // -Bx = A invstd^2 d
  vround(io[9], io[9]);
  vround(io[11], io[11]);
  vop(io[8], io[9], io[10], kMul);   // A mean(g)
  vfill(io[10], 0.f);
  vop(io[5], io[11], io[3], kMul);   // -Bx mean
  vop(io[4], io[10], io[11], kSub);  // Bx
  vop(io[3], io[10], io[8], kSub);   // -A mean(g)
  copy16(io[7], io[0]);              // dbeta
  copy16(io[2], io[9]);
}

void coef_chunk(const bfloat16 *__restrict win, const bfp16ebs8 *__restrict pS,
                bfloat16 *__restrict pC, const int32_t *__restrict rtp) {
#ifdef STUB_BODY  // left out of this phase program
  return;
#endif
  // Cores past the BatchNorm's chunks compute a dummy (drained to scratch);
  // chunk & 1 keeps their parameter reads inside the object.
  const int chunk = (rtp[RTP_CORE] / 64) & 1;
  const char *__restrict ps = reinterpret_cast<const char *>(pS);
  const int32_t bwd = reinterpret_cast<const int32_t *>(ps + 2048)[2];
  const uint32_t *__restrict gamma = reinterpret_cast<const uint32_t *>(ps) + chunk * 64;
  const uint32_t *__restrict aux = reinterpret_cast<const uint32_t *>(ps + 1024) + chunk * (bwd ? 128 : 64);
  const float *__restrict par = reinterpret_cast<const float *>(ps + 2048);
  const uint32_t *__restrict hdr = reinterpret_cast<const uint32_t *>(ps + 3072);
  const uint16_t *__restrict w16 = reinterpret_cast<const uint16_t *>(win);
  uint16_t *__restrict o = reinterpret_cast<uint16_t *>(pC);
  // The gather rows live in io's scratch rows 8 / 9, unused until the BN math:
  // 128 frame bytes less (core data binds images with exports), 48 code bytes
  // more (the whole-step image has the margin since frame cursors stopped
  // calling __modsi3).
  alignas(64) uint32_t io[12][16];
  uint32_t *__restrict t1 = io[8], *__restrict t2 = io[9];
  const bool bias_fold = rtp[RTP_COMB] == (2 << 16);
  NOUNROLL for (unsigned q = 0; q < 4; ++q) {  // channels 16 q + l, l < 16
    aie::accum<accfloat, 16> s1 = aie::zeros<accfloat, 16>(), s2 = aie::zeros<accfloat, 16>();
    NOUNROLL for (unsigned p = 0; p < 32; ++p) {
      NOUNROLL for (unsigned l = 0; l < 16; ++l) {
        // f = 16 q + l: row (q % 2) * 4 + l / 4, gather channel 8 (q / 2) + 2 (l % 4).
        const unsigned e = p * 384 + ((q % 2) * 4 + l / 4) * 48 + 8 * (q / 2) + 2 * (l % 4);
        const unsigned e2 = e + 32;
        const unsigned i1 = ((e % 64) / 8) * WIN_R * 8 + (e / 64) * 8 + e % 8;
        const unsigned i2 = ((e2 % 64) / 8) * WIN_R * 8 + (e2 / 64) * 8 + e2 % 8;
        t1[l] = uint32_t(w16[i1]) | (uint32_t(w16[i1 + 1]) << 16);
        t2[l] = uint32_t(w16[i2]) | (uint32_t(w16[i2 + 1]) << 16);
      }
      // In the bias tail each of the 32 partial vectors is visited once,
      // in ascending column, then row order, before a single BF16 store.
      s1 = aie::add(s1, ldf(t1));
      if (!bias_fold) s2 = aie::add(s2, ldf(t2));
    }
    if (bias_fold) {
      const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
      alignas(32) uint16_t narrowed[16];
      aie::store_v(narrowed, aie::vector_cast<uint16_t>(s1.to_vector<bfloat16>()));
      aie::set_rounding(rounding);
      // C is a tiled window until the output DMA transposes it. Write the
      // stream positions with the same mapping as the coefficient objects.
      NOUNROLL for (unsigned lane = 0; lane < 16; ++lane)
        put_e(o, 16*q + lane, narrowed[lane]);
      continue;
    }
    stf(io[0], s1.template to_vector<float>());
    stf(io[1], s2.template to_vector<float>());
    copy16(io[2], gamma + 16 * q);
    copy16(io[3], aux + 16 * q);  // forward beta, backward mean
    copy16(io[4], aux + 64 + 16 * q);
    if (bwd)
      bn_backward(io, par, bwd == bn_affine_packet::stable_backward);
    else
      bn_forward(io, par);
    NOUNROLL for (unsigned l = 0; l < 16; ++l) {
      const unsigned ch = 16 * q + l;
      if (bwd == bn_affine_packet::stable_backward) {
        const unsigned fields[bn_affine_packet::dx_fields] = {9, 10, 3, 4, 11};
        NOUNROLL for (unsigned field = 0; field < bn_affine_packet::dx_fields; ++field)
          put_w(o, 2048 + 2 * (64 * field + ch), io[fields[field]][l]);
      } else {
        put_obj(o, 0, ch, io[2][l], io[3][l]);
        put_obj(o, 2048, ch, io[4][l], io[5][l]);
      }
      put_w(o, 4096 + 2 * ch, io[6][l]);
      put_w(o, 4224 + 2 * ch, io[7][l]);
    }
  }
  if (bias_fold) return;
  NOUNROLL for (unsigned i = 0; i < 16; ++i) {
    const uint32_t v = (i & 1) ? hdr[i / 2] >> 16 : hdr[i / 2] & 0xFFFFu;
    put_e(o, 1536 + i, v);
    put_e(o, 2048 + 1536 + i, v);
  }
}
}
#endif
