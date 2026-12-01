#pragma once

namespace depthwise_dw {
// This positional tree is part of the numeric contract. Hardware and the
// host check use the same tree; partials stay FP32 through both levels.
template <class Value, class Add>
inline Value combine(const Value& a, const Value& b, const Value& c, const Value& d, Add add) {
  const Value lo = add(a, b);
  const Value hi = add(c, d);
  return add(lo, hi);
}
}
