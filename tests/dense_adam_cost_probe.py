"""Compute controls for the isolated H1/FC2 fused Adam hardware gate."""
from pathlib import Path


def diagnostic_source(path, control):
    if control not in ('transport','pack-stub'):
        raise ValueError('invalid dense Adam cost control')
    kernel = Path(__file__).resolve().parents[1]/'xdna_train/_designs/adam_kernel.cc'
    path = path/'dense_adam_control.cc'
    if control == 'transport':
        rename = '#define adam_chunk_g16 diagnostic_unused_adam'
        copy = '''
#ifdef DENSE_ADAM_ONLY
#undef adam_chunk_g16
extern "C" void adam_chunk_g16(bfloat16 *quad, bfloat16 *out, const float *, int slot) {
  const auto *src = quad + slot * 4096;
  for (int i = 0; i < 3072; i += 32)
    aie::store_v(out + i, aie::load_v<32>(src + i));
}
#endif
'''
    else:
        rename, copy = '', ''
    path.write_text(f'''{rename}
#undef pack_half
#define pack_half diagnostic_unused_pack
#include "{kernel}"
{copy}
#ifdef PACK_ONLY
#undef pack_half
extern "C" void dense_adam_pack_half(const bfloat16 *, bfloat16 *out, int) {{
  auto *raw = reinterpret_cast<int16_t *>(out);
  const auto pattern = aie::broadcast<int16_t,32>(0x4260);
  for (int i = 0; i < 2304; i += 32)
    aie::store_v(raw + i, pattern);
}}
#endif
''')
    return path
