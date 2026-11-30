#pragma once
#include "float_loss_bits.h"
#include "loss_reduce_bits.h"
#if defined(__AIE_ARCH__)
#include "vector_exp_bits.h"
#endif
#include "bn_stats_bits.h"
#include "bn_running_blend_bits.h"

// Each frame has 1024 uint32 words. Header words 0..7 are mode, count,
// reduction, total element count, upstream gradient bits, carry bits, first,
// and last. FP32 payloads x, y and gradient start at words 64, 192 and
// 320. Widen's x and narrow's result are packed uint16 at the same start.
// Results occupy at most the first 128 words of a 256-word core output frame.
// All frame payloads are private device buffers; carry is FP32, never BF16.
// tracked_bn: word 1 is channel count (1 or 2), word 2 must be 0,
// word 3 is the exact sample count [1, 2^20], word 4 low half is BF16
// momentum. Words 8 and 9 pack the running means and variances, respectively,
// channel 0 in the low half. FP32 partial sums for channels 0/1 occupy words
// 64..95/96..127; sumsq occupy 128..159/160..191, each in read_sums order.
// Output words 0 and 1 pack updated means and variances in the same order;
// the unused high half is zero for one channel. Transfers use whole words.
namespace float_loss_frame {
constexpr unsigned values=128, input_words=1024, output_words=256;
enum Mode : uint32_t { widen=0, narrow=1, mse_forward=2, mse_backward=3,
                       bf16_mse_sum=4, bf16_mse_backward=5, bf16_mse_fold=6,
                       tracked_bn=7, sub_element=8, abs_element=9, sign_element=10,
                       mul_element=11, div_count=12, mean_element=13, fill_element=14,
                       sigmoid_element=15, log_sigmoid_element=16 };
enum Reduction : uint32_t { none=0, mean=1, sum=2 };
static inline void evaluate(const uint32_t* input,uint32_t* output) {
  using namespace float_loss_bits;
  const uint32_t mode=input[0], count=input[1], reduction=input[2];
#if defined(XDNA_FLOAT_FRAME_FAMILY) && XDNA_FLOAT_FRAME_FAMILY == 0
  if(mode>bf16_mse_fold)return;
#elif defined(XDNA_FLOAT_FRAME_FAMILY) && XDNA_FLOAT_FRAME_FAMILY == 1
  if(mode!=tracked_bn)return;
#elif defined(XDNA_FLOAT_FRAME_FAMILY) && XDNA_FLOAT_FRAME_FAMILY == 2
  if(mode<sub_element || mode>log_sigmoid_element)return;
#endif
  if(!count || count>values || mode>log_sigmoid_element || reduction>sum ||
      ((mode==mse_forward || mode==mse_backward || (mode>=bf16_mse_sum && mode<=bf16_mse_fold)) && reduction==mean && !input[3]))return;
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 1
  if(mode==tracked_bn) {
    if(count>2 || reduction!=none || !input[3] || input[3]>bn_running_blend_bits::max_count)return;
    uint32_t means=0, variances=0;
    for(unsigned c=0;c<count;++c) {
      bn_stats_bits::result stats;
      if(!bn_stats_bits::compute(input+64+32*c,input+128+32*c,input[3],stats,true))return;
      bn_running_blend_bits::result updated;
      if(!bn_running_blend_bits::blend(stats.mean_bf16,stats.variance_bf16,
          uint16_t(input[8]>>(16*c)),uint16_t(input[9]>>(16*c)),input[3],uint16_t(input[4]),updated))return;
      means |= uint32_t(updated.mean)<<(16*c);
      variances |= uint32_t(updated.variance)<<(16*c);
    }
    output[0]=means; output[1]=variances;
    return;
  }
#endif
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 0
  if(mode==bf16_mse_sum || mode==bf16_mse_backward) {
    const unsigned channels=input[8],lanes=input[9];
    if(!channels || channels>4 || lanes<channels || lanes>4 || (lanes&1))return;
    const auto* x=reinterpret_cast<const uint16_t*>(input+64);
    const auto* y=reinterpret_cast<const uint16_t*>(input+320);
    auto* out=reinterpret_cast<uint16_t*>(output);
    const auto round_bf=[](uint32_t x){return uint32_t(fp32_bf16_bits::narrow(x))<<16;};
    const uint32_t norm=round_bf(divide_integer(bits(2.f),input[3]));
    const uint32_t upstream=(input[4]&0xffffu)<<16;
    uint32_t sum=0;
    for(unsigned p=0;p<count;++p)for(unsigned c=0;c<lanes;++c) {
      if(c>=channels){if(mode==bf16_mse_backward)out[p*lanes+c]=0;continue;}
      const uint32_t lhs=uint32_t(x[p*lanes+c])<<16, rhs=uint32_t(y[c*values+p])<<16;
      if(mode==bf16_mse_sum)sum=add(sum,loss_reduce_bits::square_difference(lhs,rhs,true));
      else {
        const auto diff=round_bf(sub(lhs,rhs));
        out[p*lanes+c]=fp32_bf16_bits::narrow(multiply(round_bf(multiply(norm,diff)),upstream));
      }
    }
    if(mode==bf16_mse_sum)output[0]=sum;
    return;
  }
  if(mode==bf16_mse_fold) {
    uint32_t sum=0;for(unsigned i=0;i<count;++i)sum=add(sum,input[64+i]);
    output[0]=input[7]?uint32_t(fp32_bf16_bits::narrow(divide_integer(sum,input[3]))):sum;
    return;
  }
#endif
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 0
  if(mode==narrow && (count&1))reinterpret_cast<uint16_t*>(output)[count]=0;
#endif
  uint32_t acc=input[6]?0:input[5];
#if defined(__AIE_ARCH__) && defined(FLOAT_SIGMOID_VECTOR)
  // Only the sigmoid engine has the vector math fragment. Pad its final
  // lanes and keep the same exp/log approximation for all live elements.
  if(mode==sigmoid_element || mode==log_sigmoid_element) {
    alignas(64) uint32_t tail[16]{}, eval[16], num[16], den[16], outv[16];
    const auto ascalar=aie::broadcast<uint32_t,16>(input[8]?input[64]:0);
    for (unsigned i=0;i<count;i+=16) {
      const unsigned live=count-i<16?count-i:16;
      if (!input[8] && live<16) __builtin_memcpy(tail,input+64+i,live*sizeof(uint32_t));
      const auto a=input[8]?ascalar:aie::load_v<16>(live==16?input+64+i:tail);
      const auto magnitude=aie::bit_and(0x7fffffffu,a);
      const auto negative=aie::ge(a,0x80000000u);
      aie::store_v(eval,aie::bit_or(0x80000000u,magnitude));
      vector_float_bits::exp_nonpositive16(eval,eval);
      const auto exponential=aie::load_v<16>(eval);
      if(mode==sigmoid_element) {
        aie::store_v(num,aie::select(aie::broadcast<uint32_t,16>(one),exponential,negative));
        const auto rounding=aie::swap_rounding(aie::rounding_mode::floor);
        const auto saturation=aie::swap_saturation(aie::saturation_mode::none);
        aie::store_v(den,vector_float_bits::add_softplus_magnitudes(aie::broadcast<uint32_t,16>(one),exponential));
        aie::set_saturation(saturation);
        aie::set_rounding(rounding);
        vector_float_bits::vector_div_arrays16(num,den,outv);
      } else {
        // ATen's auxiliary output is exp(-abs(x)), not log(1+exp(-abs(x))).
        __builtin_memcpy(output+values+i,eval,live*sizeof(uint32_t));
        vector_float_bits::log1p16(eval,eval);
        const auto zero=aie::zeros<uint32_t,16>();
        const auto rounding=aie::swap_rounding(aie::rounding_mode::floor);
        const auto saturation=aie::swap_saturation(aie::saturation_mode::none);
        const auto abs_result=vector_float_bits::add_softplus_magnitudes(aie::select(zero,magnitude,negative),
                                                                        aie::load_v<16>(eval));
        aie::set_saturation(saturation);
        aie::set_rounding(rounding);
        // +0 and canonical NaN retain their signs; other results are negative.
        const auto live_sign=aie::gt(abs_result,0u)&aie::le(abs_result,0x7f800000u);
        aie::store_v(outv,aie::select(abs_result,aie::bit_or(0x80000000u,abs_result),live_sign));
      }
      __builtin_memcpy(output+i,outv,live*sizeof(uint32_t));
    }
    return;
  }
#endif
  for(unsigned i=0;i<count;++i) {
    const uint32_t x=input[64+i], y=input[192+i];
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 0
    if(mode==widen) output[i]=uint32_t(reinterpret_cast<const uint16_t*>(input+64)[i])<<16;
    else if(mode==narrow) reinterpret_cast<uint16_t*>(output)[i]=fp32_bf16_bits::narrow(x);
#if !defined(XDNA_FLOAT_FRAME_FAMILY)
    else
#endif
#endif
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 2
    if(mode>=sub_element) {
      const uint32_t a=input[8]?input[64]:x, b=input[9]?input[192]:y;
      if(mode==sub_element) output[i]=sub(a,b);
      else if(mode==abs_element) output[i]=a&0x7fffffffu;
      else if(mode==sign_element) {
        const auto magnitude=a&0x7fffffffu;
        output[i]=(!magnitude || magnitude>inf)?0:(one|(a&0x80000000u));
      } else if(mode==mul_element) output[i]=multiply(a,b);
      else if(mode==div_count) output[i]=divide_integer(a,input[3]);
      else if(mode==mean_element) acc=add(acc,a);
      else if(mode==fill_element) output[i]=input[4];
      else {
        const uint32_t magnitude=a&0x7fffffffu;
        const uint32_t exponential=exp_nonpositive(magnitude|0x80000000u);
        if(mode==sigmoid_element) {
          const uint32_t denominator=add(one,exponential);
          output[i]=divide((a&0x80000000u)?exponential:one,denominator);
        } else {
          output[i]=sub((a&0x80000000u)?a:0,log_positive(add(one,exponential)));
          output[values+i]=exponential;
        }
      }
    }
#if !defined(XDNA_FLOAT_FRAME_FAMILY)
    else
#endif
#endif
#if defined(XDNA_FLOAT_FRAME_FAMILY) && XDNA_FLOAT_FRAME_FAMILY == 0
    else
#endif
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 0
    {
      if(mode==mse_forward) {
        const uint32_t square=loss_reduce_bits::square_difference(x,y,false);
        if(reduction==none)output[i]=square;
        else acc=add(acc,square);
      } else {
        const uint32_t scale=reduction==mean?divide_integer(bits(2.0f),input[3]):bits(2.0f);
        const uint32_t upstream=reduction==none?input[320+i]:input[4];
        output[i]=multiply(multiply(scale,sub(x,y)),upstream);
      }
    }
#endif
  }
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 2
  if(mode==mean_element) output[0]=input[7]?divide_integer(acc,input[3]):acc;
#endif
#if !defined(XDNA_FLOAT_FRAME_FAMILY) || XDNA_FLOAT_FRAME_FAMILY == 0
  if(mode==mse_forward && reduction!=none) {
    if(input[7] && reduction==mean)acc=divide_integer(acc,input[3]);
    output[0]=acc;
  }
#endif
}
} // namespace float_loss_frame
