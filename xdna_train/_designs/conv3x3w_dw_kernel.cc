// XDNA2 conv3x3 weight-gradient window kernel: bf16 x bf16 -> fp32.
//
// dW[dy][dx][ci][co] = sum_p X[p + dy*(W+2) + dx][ci] * dY[p][co] over
// padded-grid pixels p.  A core owns one kernel row dy, 64 input channels
// and 32 output channels, and keeps that tile's fp32 sums in L1 across the
// whole dispatch (a bf16 running sum over ~50k pixels would lose the
// gradient).  Per call it adds one 64-pixel step:
//   win: X rows p0+dy*(W+2) .. +66, 8-channel blocked [8][66][8]; tap dx
//        is a 1-row shift, read with unaligned loads (aligned loads drop the
//        low address bits).
//   dy:  dY rows p0 .. +64, 8-channel blocked [4][64][8]: each 8x8 block is
//        directly the mmul B operand [8 p][8 co].
//   acc: [3 dx][8 ci blk][4 co blk][8 ci][8 co] fp32.
// The reduction runs over pixels, so the X block [8 p][8 ci] is transposed
// to the mmul A operand [8 ci][8 p]; each transpose feeds 4 MACs.

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>

#ifndef WIN_R
#define WIN_R 66
#endif

extern "C" {

#ifdef ZERO_ONLY
void zero_dw_f32(float *__restrict acc) {
  const aie::vector<float, 32> zeros = aie::zeros<float, 32>();
  for (unsigned i = 0; i < 3 * 8 * 4 * 64; i += 32) aie::store_v(acc + i, zeros);
}
#endif

#ifdef DW_ONLY
// AIE2P has no native exact-bf16 matmul (aie_api emulates it with element-wise
// MACs, ~16 MAC/cycle); bfp16ebs8 blocks run at 512.  Both operands are
// converted with their 8-element blocks along the pixel (reduction) axis:
// A = X^T [8 ci][8 p], B = dY^T [8 co][8 p] (mac_8x8_8x8T takes B as [n][k]).
// dY blocks are converted once per call into `dyb` and reused by all 24
// (dx, ci block) tiles; each X block is converted once and feeds 4 MACs.
void dw_mac_window(const bfloat16 *__restrict win,
                   float *__restrict acc, const bfp16ebs8 *__restrict dyb) {
#ifdef DW_NOP
  return;
#endif
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  for (unsigned dx = 0; dx < 3; ++dx) {
    AIE_PREPARE_FOR_PIPELINING
    for (unsigned i = 0; i < 8; ++i) {
      const bfloat16 *__restrict pa = win + i * WIN_R * 8 + dx * 8;
      float *__restrict pc = acc + (dx * 8 + i) * 4 * 64;
      aie::accum<accfloat, 64> c0(aie::load_v<64>(pc));
      aie::accum<accfloat, 64> c1(aie::load_v<64>(pc + 64));
      aie::accum<accfloat, 64> c2(aie::load_v<64>(pc + 128));
      aie::accum<accfloat, 64> c3(aie::load_v<64>(pc + 192));
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> bs(dyb);
      for (unsigned z = 0; z < 8; ++z) {
        aie::accum<accfloat, 64> at;
        at = aie::transpose(aie::load_unaligned_v<64>(pa + z * 64, 8), 8, 8);
        const aie::block_vector<bfp16ebs8, 64> a(::to_v64bfp16ebs8(at));
        c0 = mac_8x8_8x8T(a, bs.pop(), c0);
        c1 = mac_8x8_8x8T(a, bs.pop(), c1);
        c2 = mac_8x8_8x8T(a, bs.pop(), c2);
        c3 = mac_8x8_8x8T(a, bs.pop(), c3);
      }
      aie::store_v(pc, c0.template to_vector<float>());
      aie::store_v(pc + 64, c1.template to_vector<float>());
      aie::store_v(pc + 128, c2.template to_vector<float>());
      aie::store_v(pc + 192, c3.template to_vector<float>());
    }
  }
  aie::set_rounding(saved_rounding);
}
#endif
#ifdef DY_PREPARE_ONLY
void prepare_dy(const bfloat16 *__restrict dy, bfp16ebs8 *__restrict dyb) {
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(dyb);
  for (unsigned z = 0; z < 8; ++z)
    for (unsigned j = 0; j < 4; ++j) {
      aie::accum<accfloat, 64> a;
      a = aie::transpose(aie::load_v<64>(dy + j * 512 + z * 64), 8, 8);
      out << a;
    }
  aie::set_rounding(saved_rounding);
}
#endif

#ifdef BN_PARAMS_ONLY
// A small parameter object uses the same receive transpose as dY. The host
// applies its inverse to the upload, so these coefficient/header words are
// contiguous in core memory. No floating-point interpretation during copy.
// Words: bf16 A_hi, A_lo, B_hi, B_lo [32] at 0, 16, 32, 48, fp32 C [32] at
// 64, int32 {wp, (H+2)*wp, m_total, first output pixel} at 96; word 100
// counts the steps.
void load_bn_params(const bfloat16 *__restrict object, int32_t *__restrict state) {
  const int32_t *__restrict words = reinterpret_cast<const int32_t *>(object);
  for (int i = 0; i < 100; ++i) state[i] = words[i];
  state[100] = 0;
}
#endif

#ifdef BN_DY_PREPARE_ONLY
static constexpr uint32_t spread4[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu,
    0x00FFFF00u, 0x00FFFFFFu, 0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu};

// Reuse the two existing D FIFO objects and the existing converted-dY scratch.
// dY = A g + B x + C per channel (P6, a pending BatchNorm gradient) stays in
// vector registers, then goes straight into BFP conversion.  A and B as bf16
// hi + lo pairs: four native bf16 MACs into fp32 (fp32 multiplies are
// emulated, ~14x slower).
void prepare_bn_dy(const bfloat16 *__restrict grad, const bfloat16 *__restrict saved,
                    bfp16ebs8 *__restrict dyb, int32_t *__restrict state) {
  const auto *__restrict cb = reinterpret_cast<const bfloat16 *>(state);
  const float *__restrict cf = reinterpret_cast<const float *>(state) + 64;
  const int32_t wp = state[96], ip = state[97], total = state[98], hp = ip / wp;
  int32_t q = state[99] + state[100] * 64;
  state[100] += 1;
  int32_t t = q % ip, y = t / wp, x = t - y * wp;
  uint32_t valid[2] = {};
  for (int r = 0; r < 64; ++r, ++q) {
    if (q < total && y > 0 && y < hp - 1 && x > 0 && x < wp - 1)
      valid[r >> 5] |= 1u << (r & 31);
    if (++x == wp) {
      x = 0;
      if (++y == hp) y = 0;
    }
  }
  const auto saved_rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
  const auto zeros = aie::zeros<bfloat16, 64>();
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(dyb);
  for (int z = 0; z < 8; ++z)
    for (int j = 0; j < 4; ++j) {
      const auto g = aie::load_v<64>(grad + j * 512 + z * 64);
      const auto x = aie::load_v<64>(saved + j * 512 + z * 64);
      aie::accum<accfloat, 64> acc;
      acc.from_vector(aie::load_unaligned_v<8>(cf + j * 8).grow_replicate<64>());
      acc = aie::mac(acc, g, aie::load_unaligned_v<8>(cb + j * 8).grow_replicate<64>());
      acc = aie::mac(acc, g, aie::load_unaligned_v<8>(cb + 32 + j * 8).grow_replicate<64>());
      acc = aie::mac(acc, x, aie::load_unaligned_v<8>(cb + 64 + j * 8).grow_replicate<64>());
      acc = aie::mac(acc, x, aie::load_unaligned_v<8>(cb + 96 + j * 8).grow_replicate<64>());
      const auto dx = acc.to_vector<bfloat16>();
      const uint32_t bits = (valid[z >> 2] >> ((z & 3) * 8)) & 255u;
      const auto mask = aie::mask<64>::from_uint32(spread4[bits & 15], spread4[bits >> 4]);
      const auto value = aie::select(zeros, dx, mask);
      aie::accum<accfloat, 64> converted;
      converted = aie::transpose(value, 8, 8);
      out << converted;
    }
  aie::set_rounding(saved_rounding);
}
#endif


}
