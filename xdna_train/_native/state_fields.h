#pragma once

#include "dense_linear.h"
#include <cstddef>
#include <cstdint>
#include <variant>

namespace state_fields {
enum class Field : size_t { Parameter, FirstMoment, SecondMoment };
struct Flat {};
struct Native { int64_t cin, cout; };
using Dense = dense_linear::WeightLayout;
using Order = std::variant<Flat, Native, Dense>;

inline bool same_order(const Order& a, const Order& b) {
  if (a.index() != b.index()) return false;
  if (const auto* dense = std::get_if<Dense>(&a)) return dense->same_order(std::get<Dense>(b));
  if (const auto* native = std::get_if<Native>(&a)) {
    const auto& other = std::get<Native>(b);
    return native->cin == other.cin && native->cout == other.cout;
  }
  return true;
}

// The owner lookup checks the allocation stamp before returning each
// field. This second check requires the three versions to share one arena
// slice and the persisted physical order.
template<class Fields>
inline bool same_dense_arena(const Dense& order, const Fields& fields) {
  for (size_t role = 0; role < 3; ++role) {
    const auto& owner = fields[role];
    if (!owner || owner->field != Field(role) || !same_order(owner->order, order) ||
        (role && (owner->state != fields[0]->state || owner->first != fields[0]->first))) return false;
  }
  return true;
}

// Host materialization only, or an address oracle. Dense F/D consumers read
// the published device field itself; this loop is not a steady-step pack.
template<class F>
inline void for_each_dense_value(const Dense& order, int64_t first, F&& visit) {
  for (int64_t co = 0, logical = 0; co < order.o; ++co)
    for (int64_t ci = 0; ci < order.k; ++ci, ++logical) {
      const auto physical = order.cell(co, order.physical_column(ci));
      visit((first + physical.chunk) * adam_layout::kInObj, physical.lane, logical);
    }
}
}  // namespace state_fields
