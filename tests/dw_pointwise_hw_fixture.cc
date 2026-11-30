// Isolated hardware fixture for the production exact integer arithmetic.
#include "../xdna_train/_designs/dw_pointwise_kernel.cc"

extern "C" void dw_pointwise_fixture(const uint8_t* x,uint16_t* out,uint32_t slope) {
  for (unsigned i=0; i<16; ++i) {
    const uint8_t* bands=x+192*i;
#ifdef DW_POINTWISE_LEAKY
    dw_pointwise_leaky16
#else
    dw_pointwise_relu16
#endif
        (reinterpret_cast<const uint16_t*>(bands),reinterpret_cast<const uint32_t*>(bands+64),
         reinterpret_cast<const uint32_t*>(bands+128),out+16*i,slope);
  }
}
