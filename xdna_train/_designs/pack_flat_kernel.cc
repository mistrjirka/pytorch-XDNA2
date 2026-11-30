// Reuse the exact integer quantizer of native-state packing. No *_ONLY
// entry-point macro is set here, so this does not add Adam or pack_half bodies.
#include "adam_kernel.cc"
#include "fp32_bf16_bits.h"
#include "adaptive_pool_bits.h"
#include "gradient_norm_leaf.h"

// Norm folds are unsigned magnitudes. Use the same exact FP32 adder as
// bias gathering, clearing signs as the norm's positive-only adder does.
static inline uint32_t add_norm(uint32_t a,uint32_t b) {
  return exact_float_bits::add(a&0x7fffffffu,b&0x7fffffffu);
}

// The control map selects payload halfwords, not floating-point values. Keep
// NaNs, signed zero and subnormals intact when writing canonical input rows.
static inline void write_gathered_state_rows(const uint16_t* input, uint16_t* output) {
  constexpr int count = 256, control = 32, data = control + count;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < count; ++i) {
    const uint16_t index = input[control + i];
    output[i] = index == 0xffff ? 0 : input[data + index];
  }
}

// Input: sixteen int32 fields, then aligned BF16 envelopes. Mapped mode
// adds128 uint16 source indices, so transformed coefficients share the exact
// consumer exponent group before quantization rather than permuting records.
// Consumer object-slot placement remains DMA metadata.
#ifdef XDNA_PARAMETER_BIAS
extern "C" void pack_bias_half(const bfloat16* in, bfloat16* out,
                                int first, int valid) {
  // Same Cin1 records and quantizer as pack_flat, written into consumer
  // order here instead of scattering 72-byte pieces with host DMA.
  auto* dst=reinterpret_cast<uint8_t*>(out);
  const auto* bits=reinterpret_cast<const int16_t*>(in);
  for(int i=0;i<4608;++i)dst[i]=0;
  alignas(64) int16_t lane[16]={},q[9][16];
  aie::vector<int16_t,16> rows[8];
  for(auto& row:rows)row=aie::load_v<16>(lane);
  #pragma clang loop unroll(disable)
  for(int tile=0;tile<8 && first+tile*8<valid;++tile) {
    #pragma clang loop unroll(disable)
    for(int i=0;i<8;++i) {
      const int at=first+tile*8+i;
      lane[i]=at<valid?bits[at]:0;
    }
    rows[0]=aie::load_v<16>(lane);
    quantize16(rows,q);
    const int at=tile/2*1152+(tile%2)*72;
    #pragma clang loop unroll(disable)
    for(int i=0;i<8;++i)for(int j=0;j<9;++j)dst[at+9*i+j]=uint8_t(q[j][i]);
  }
}

#endif
#ifdef XDNA_PARAMETER_PACK
extern "C" void pack_flat(const bfloat16 *__restrict in, bfloat16 *__restrict out) {
  const int32_t* h = reinterpret_cast<const int32_t*>(in);
  if (h[14] == 5 || h[14] == 6) {
    // All partials remain in private device buffers; only the final scalar
    // is synchronized by the scalar norm boundary. Counts are checked by
    // the matching physical stream recipe, including unused zero workers.
    auto* result = reinterpret_cast<uint32_t*>(out);
    if (h[14] == 6) {
      const auto* partial = reinterpret_cast<const uint32_t*>(in) + 16;
      uint32_t sum = 0;
      for (int i = 0; i < h[0]; ++i) sum = add_norm(sum,partial[i]);
      result[0] = sum;
    } else if (h[1]) {
      const auto* value = reinterpret_cast<const uint16_t*>(in) + 32;
      result[0] = h[0] ? uint32_t(*value&0x7fffu)<<16 : 0;
    } else {
      result[0] = gradient_norm_bits::vector_leaf<add_norm>(
          reinterpret_cast<const uint16_t*>(in) + 32, h[0]);
    }
    return;
  }
  if (h[14] == 7) {
    const auto* input = reinterpret_cast<const uint16_t*>(in);
    auto* output = reinterpret_cast<uint16_t*>(out);
    // Existing paired raw gather layout, followed by a separate, exact
    // logical BF16 bias vector. Both regions are populated by device DMA.
    // A missing raw lane is padding, not a bias-only output.
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 256; ++i) {
      const uint16_t index = input[32 + i];
      if (index == 0xffff) output[i] = 0;
      else {
        const uint32_t raw = uint32_t(input[288 + index]) |
                             (uint32_t(input[288 + index + 1]) << 16);
        output[i] = fp32_bf16_bits::narrow(adaptive_pool_bits::add(raw, uint32_t(input[4864 + i]) << 16));
      }
    }
    return;
  }
  if (h[14] == 4) {
    const auto* input = reinterpret_cast<const uint16_t*>(in);
    auto* output = reinterpret_cast<uint16_t*>(out);
    // Checked controls address the even low halfword of one FP32 pair.
    // Both halves are retained in the same aligned source envelope.
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 256; ++i) {
      const uint16_t index = input[32 + i];
      if (index == 0xffff) output[i] = 0;
      else output[i] = fp32_bf16_bits::narrow(uint32_t(input[288 + index]) |
                                             (uint32_t(input[288 + index + 1]) << 16));
    }
    return;
  }
  if (h[14] == 3) {
    write_gathered_state_rows(reinterpret_cast<const uint16_t*>(in), reinterpret_cast<uint16_t*>(out));
    return;
  }
  // Field mode (parameter_pack.ParameterField): h[0] BF16 values widened
  // exactly to FP32 (bits << 16), zeros up to h[1] outputs. This is the
  // consumer's coefficient-object field, so no host reads P to build it.
  if (h[14] == 2) {
    const auto* bits = reinterpret_cast<const uint16_t*>(in) + 32;
    auto* words = reinterpret_cast<uint32_t*>(out);
    const int values = h[0], width = h[1];
    for (int i = 0; i < width; ++i) words[i] = i < values ? uint32_t(bits[i]) << 16 : 0u;
    return;
  }
  const int cin = h[0], cout = h[1], kernel = h[2], transpose = h[3];
  const int co = h[4], ci = h[5], ci_tile = h[7];
  const int tap = h[8], ntaps = h[9], row_words = h[10], split = h[11];
  const bool mapped = h[14] == 1;
  const bool eight = h[12] == 8;
  const int nstep = eight ? 8 : 4, k_groups = eight ? 2 : 1;
  const int records = mapped ? 16 : nstep * k_groups;
  const int taps = kernel * kernel;
  const auto* values = reinterpret_cast<const int16_t*>(in) + 32;
  auto* bytes = reinterpret_cast<uint8_t*>(out);
  alignas(64) int16_t lanes[8][16];
  alignas(64) int16_t q[9][16];
  for (int t = 0; t < ntaps; ++t) {
    #pragma clang loop unroll(disable)
    for (int l = 0; l < 8; ++l) {
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 16; ++j) {
        int16_t bits = 0;
        if (mapped) {
          const auto* words = reinterpret_cast<const uint16_t*>(in);
          const uint16_t index = words[32 + l * 16 + j];
          if (index != 0xffff) bits = int16_t(words[160 + index]);
        } else if (j < records) {
          const int group = eight ? j >> 3 : j >> 2;
          const int n = eight ? j & 7 : j & 3;
          const int c = transpose ? group * 8 + l : n;
          const int i = transpose ? n : group * 8 + l;
          if (co + c < cout && ci + i < cin) {
            const int logical = ((co + c) * cin + ci + (split ? i : 0)) * taps + tap;
            const int row = split ? c * ci_tile + i : c;
            const int column = (logical & 15) + (split ? 0 : i * taps) + t;
            bits = values[row * row_words + column];
          }
        }
        lanes[l][j] = bits;
      }
    }
    aie::vector<int16_t,16> rows[8];
    for (int l = 0; l < 8; ++l) rows[l] = aie::load_v<16>(lanes[l]);
    quantize16(rows,q);
    for (int j = 0; j < records; ++j)
      for (int s = 0; s < 9; ++s) bytes[(t * records + j) * 9 + s] = uint8_t(q[s][j]);
  }
}
#endif
