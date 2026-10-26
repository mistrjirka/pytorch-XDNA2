#pragma once
#include <cstdint>

// One channel range of a lazy value, as the conv3x3w pack and the materialize
// kernel read it (built from XdnaLazySegment in torch_xdna_device.cpp):
// channels [c0, c0 + channels) of the value are
// act(up(src) * scale + shift), with up() a nearest upsample by an integer
// factor.  A plain tensor is one segment with up 1 and no pointwise.
// The stride-2 conv pack reads phase (pa, pb) of the value (space to depth):
// target pixel (y, x) is value pixel (down * y + pa, down * x + pb), so the
// value is down x the target size (the materialize kernel needs down 1).
struct XdnaPackSegment {
  const uint16_t* src;  // NCHW bf16 [B][channels][H * down / up][W * down / up]
  int c0, channels;
  int up;
  int down, pa, pb;
  const float* scale;   // per segment channel, nullptr: no affine
  const float* shift;
  int act;              // 0 none, 1 LeakyReLU with slope, 2 ReLU (XdnaAct)
  float slope;
  // Stage 4: when rows is set, the source is kept in conv rows (src unused):
  // grid rows in the strip layout of a (H / up) x (W / up) image, channel k
  // of grid row r at rows[(k / 128) * block_stride + r * row_stride + k % 128].
  const uint16_t* rows;
  long block_stride, row_stride;  // elements
  int rows_s, rows_so, rows_wp;
  // An im2col tap (a 3x3 conv with few input channels as a 1x1 conv): target
  // pixel (y, x) reads source pixel (y + dy, x + dx), zero outside the
  // image.  Only for up == down == 1 and NCHW sources (src, not rows).
  int dy, dx;
};

// The grid of a tensor kept in conv rows (stage 4): B x C x H x W in the strip
// layout of conv3x3w_strips(W) (S strips of So columns, padded row width wp).
struct XdnaRowsGeom {
  int B, C, H, W, S, So, wp;
};

// One tensor in rows of a grid: channel k of grid row r at
// p[(k / 128) * block_stride + r * row_stride + k % 128].  The NPU writes
// 128-channel blocks (row_stride 128); host-written rows are NHWC
// (block_stride 128, row_stride >= C).  Inputs are only read through p.
struct XdnaRowsRef {
  uint16_t* p;
  long block_stride, row_stride;
};

// A lazy elementwise value over one [B][C][H][W] piece of equally shaped
// tensors (a loss over flattened feature maps): postfix code over leaves,
// every op rounded to bf16 as its eager op rounds.  Codes: leaf (push
// leaves[leaf]), add, sub, mul (pop b, a; push a op b), square (a * a),
// mul_scalar (a * alpha).
enum { kEwLeaf = 0, kEwAdd = 1, kEwSub = 2, kEwMul = 3, kEwSquare = 4, kEwMulScalar = 5 };
struct XdnaEwInstr {
  int code, leaf;
  float alpha;
};
// A leaf: conv rows (rows.p set; grid S, So, wp) with the lazy per-channel
// pointwise of its value applied, NCHW planes (nchw set), sample b at
// nchw + b * sample_stride, or else the constant `value`.
struct XdnaEwLeaf {
  XdnaRowsRef rows;
  int S, So, wp;
  const uint16_t* nchw;
  long sample_stride;
  const float* scale;
  const float* shift;
  int act;
  float slope;
  float value;
};

extern "C" {
// Groups [g0, g0 + ng) of the packed conv3x3w input (strip layout) of the
// value the segments describe; see xdna_conv3x3w_pack_input_strips_range_bf16.
void xdna_conv3x3w_pack_segments_bf16(
    const XdnaPackSegment* segs, int nsegs, uint16_t* dst, int B, int C, int H, int W, int S,
    int So, int halo_zero, int chunks, int g0, int ng);
// Unpack of conv3x3w output rows [p0, p1) (strip layout) into channels
// [c_start, c_start + cout_valid) of NCHW dst; with sum / sumsq set, also adds
// the per-channel sum and sum of squares of those outputs.  dst may be null.
// c has rows of row_stride elements (128 for an NPU output block).
void xdna_conv3x3w_unpack_output_strips_range_stats_bf16(
    const uint16_t* c, uint16_t* dst, int B, int H, int W, int S, int So, int cout_valid,
    int C_total, int c_start, int p0, int p1, double* sum, double* sumsq, long row_stride);
// OIHW bf16 -> the conv3x3w B operand (atb-shuffled bfp16ebs8) for output
// channels [128 * n_block, +128), K laid out by a plan: K rows [64 kb, +64)
// are input channels [c0[kb], +64) at tap index tap[kb] (dy * 3 + dx) of w,
// or zero where c0[kb] < 0.  The dense conv is kb = (chunk, tap) with
// c0 = 64 chunk; a stride-2 conv lists its tap classes (conv3x3w.TAPS).
void xdna_conv3x3w_pack_weights_plan_bfp16(
    const uint16_t* w, uint8_t* dst, int Cout, int Cin, int nkb, const int* c0, const int* tap,
    int n_block);
// Elementwise and BatchNorm backward on tensors kept in rows of the same grid
// (stage 4).  Only valid rows are read or written; padding rows stay as they
// are.  A pointwise (scale/shift: per channel, nullptr = none) applies to x.
// mode 1: LeakyReLU backward, dx = dy * (z > 0 ? 1 : slope), z = affine(x).
// mode 2: ReLU backward (threshold_backward on relu(z)), dx = z <= 0 ? 0 : dy.
// xdna_rows_act_backward_bf16 that also sums, per channel, the written
// gradient (sum) and gradient * x (dot): x is the activation input's raw
// source, so a BatchNorm backward of x skips its statistics pass.
void xdna_rows_act_backward_stats_bf16(
    const XdnaRowsGeom* g, const XdnaRowsRef* dy, const XdnaRowsRef* x, const XdnaRowsRef* dx,
    const float* scale, const float* shift, int mode, float slope, double* sum, double* dot);
void xdna_rows_act_backward_bf16(
    const XdnaRowsGeom* g, const XdnaRowsRef* dy, const XdnaRowsRef* x, const XdnaRowsRef* dx,
    const float* scale, const float* shift, int mode, float slope);
// ATen's training BatchNorm backward: per channel sum(dy) and
// sum((x - mean) * dy) (double here), dx = (dy - sum/N - (x - mean) * k) *
// invstd * w with k = dotp * invstd^2 / N.  w may be null (1); dx->p may be null.
void xdna_rows_bn_backward_bf16(
    const XdnaRowsGeom* g, const XdnaRowsRef* dy, const XdnaRowsRef* x, const XdnaRowsRef* dx,
    const float* mean, const float* invstd, const float* w, float* dgamma, float* dbeta,
    const double* pre_sum, const double* pre_dot);
// The BatchNorm backward coefficients of xdna_rows_bn_backward_bf16 from its
// channel sums (sum dy, sum (x - mean) dy) over n pixels, so a fused NPU
// consumer and the CPU kernel use the same k and grad_mean.  dgamma, dbeta
// may be null.
void xdna_bn_backward_coeffs(int C, double n, const double* sum, const double* dotp,
                             const float* invstd, float* k, float* grad_mean, float* dgamma,
                             float* dbeta);
// The conv3x3w --bn-rs dX B operand for output channels [128 * n_block, +128):
// per 32-channel input chunk five objects of 9216 bytes.  Object 0 holds the
// BN parameters (bytes [0, 4608), left for the caller) and then tap 0; object
// i > 0 holds taps 2i - 1 and 2i.  Each tap is a 32-row K block of the dX
// weight (as xdna_conv3x3w_pack_weights_dx_bfp16 reads w).
void xdna_conv3x3w_pack_weights_dx_k32_bfp16(const uint16_t* w, uint8_t* dst, int Cout_fwd,
                                             int Cin_fwd, int n_block);
// out = pw_a(a) + pw_b(b), each rounded to bf16 first (the lazy add).
void xdna_rows_add_bf16(
    const XdnaRowsGeom* g, const XdnaRowsRef* a, const float* a_scale, const float* a_shift,
    int a_act, float a_slope, const XdnaRowsRef* b, const float* b_scale, const float* b_shift,
    int b_act, float b_slope, const XdnaRowsRef* out);
// gi (rows on grid gs, B x C x H x W) = upsample_nearest2d_backward of go (rows
// on grid gb, B x C x 2H x 2W): each 2x2 block summed in fp32 in raster order,
// as the eager kernel does.
void xdna_rows_upsample2x_backward_bf16(
    const XdnaRowsGeom* gb, const XdnaRowsRef* go, const XdnaRowsGeom* gs, const XdnaRowsRef* gi);
// Depth to space of a stride-2 conv's input gradient: src on grid g holds the
// four 2x2 phases (channel ph * C + c, ph = 2a + b, g->C = 4C) at half size;
// dst is NCHW [B][C][2H][2W] with pixel (2y + a, 2x + b) from phase (a, b).
void xdna_rows_depth_to_space_bf16(const XdnaRowsGeom* g, const XdnaRowsRef* src, uint16_t* dst);
// One phase ph = (a, b) of it: src holds that phase's C channels (g->C);
// dst[b][c][2y + a][2x + b'] = src at the valid row of (y, x).
// 2x2 / stride 2 max-pool of rows (x on grid gi, its lazy pointwise applied
// first) on the pooled grid go: mode 0 values into y, 1 ATen's flat indices
// into idx (NCHW int64), 2 the backward of dy into dx (rows of gi).
void xdna_rows_maxpool2x2_bf16(const XdnaRowsGeom* gi, const XdnaRowsRef* x, const float* scale,
                               const float* shift, int act, float slope, const XdnaRowsGeom* go,
                               int mode, const XdnaRowsRef* y, int64_t* idx, const XdnaRowsRef* dy,
                               const XdnaRowsRef* dx);
// In place on NCHW planes p[b][c0 + k], k < n: act(x * scale[k] + shift[k]).
void xdna_pointwise_planes_bf16(uint16_t* p, int B, int C, int c0, int n, long hw, const float* scale,
                                const float* shift, int act, float slope);
void xdna_rows_depth_to_space_phase_bf16(const XdnaRowsGeom* g, const XdnaRowsRef* src, int ph,
                                         uint16_t* dst);
// Runs the program over every element of the piece.  rows_out set: writes the
// results into those rows (its grid S, So, wp).  Else dst set: writes them as
// NCHW, sample b at dst + b * dst_sample_stride.  Both null: returns the fp64
// sum of the results (fp32 per tile, so the order differs from ATen's sum),
// else 0.
double xdna_ew_eval_bf16(const XdnaEwInstr* code, int ncode, const XdnaEwLeaf* leaves, int B, int C,
                         int H, int W, uint16_t* dst, long dst_sample_stride, const XdnaEwLeaf* rows_out);
// dst (contiguous NCHW [B][C][H][W] bf16) = the value the segments describe.
void xdna_lazy_segments_write_bf16(
    const XdnaPackSegment* segs, int nsegs, uint16_t* dst, int B, int C, int H, int W);
}
