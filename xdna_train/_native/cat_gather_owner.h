#pragma once

namespace cat_gather {
// A bitwise gather may only read a value that has actually been produced.
// A segment can retain a raw BO whose contents precede its activation,
// coefficient, or spatial transform. The presence of rows is not enough.
enum class Owner { FinishedRows, PendingTransform, MissingRows };

template<class VirtualValue>
constexpr Owner owner(const VirtualValue& value) {
  if (!value.segments.empty() || value.composite != VirtualValue::Composite::None)
    return Owner::PendingTransform;
  return value.rows ? Owner::FinishedRows : Owner::MissingRows;
}
}
