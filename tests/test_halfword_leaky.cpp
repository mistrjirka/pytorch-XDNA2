#include <bit>
#include <cstdint>
#include <cstdio>
#include <limits>

extern "C" void halfword_leaky(const uint16_t*, uint16_t*, unsigned, unsigned, unsigned, uint32_t);

static uint16_t reference(uint16_t bf, float slope) {
  const auto x = std::bit_cast<float>(uint32_t(bf) << 16);
  const uint32_t bits = std::bit_cast<uint32_t>(x > 0.f ? x : x * slope);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  const uint32_t top = bits >> 16;
  const uint32_t tail = bits & 65535;
  return uint16_t(top + (tail > 32768 || (tail == 32768 && (top & 1))));
}

int main() {
  const float slopes[]{0.2f, 0.01f, -0.2f, -0.f, 0.f, 1.f, 1.3f,
                       std::numeric_limits<float>::denorm_min(),std::numeric_limits<float>::max()};
  for (auto slope : slopes) for (unsigned bf = 0; bf < 65536; ++bf) {
    const uint16_t source[]{0xcafe,uint16_t(bf)};
    uint16_t target[]{0xa5a5,0xb6b6};
    halfword_leaky(source,target,1,1,0,std::bit_cast<uint32_t>(slope));
    if (target[0] != reference(uint16_t(bf),slope) || target[1] != 0xb6b6) {
      std::fprintf(stderr,"BF16=%x slope=%g got=%x want=%x\n",bf,slope,target[0],reference(uint16_t(bf),slope));
      return 1;
    }
  }
}
