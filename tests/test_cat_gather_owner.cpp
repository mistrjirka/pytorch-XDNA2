#include "cat_gather_owner.h"
#include <array>

namespace {
struct Segment { enum class Act { LeakyReLU }; Act act; };
template<unsigned N> struct Value {
  enum class Composite { None, Elementwise };
  std::array<Segment,N> segments;
  Composite composite;
  bool rows;
};
using cat_gather::Owner;
using cat_gather::owner;
// Even with a backing raster, its bytes precede the pending LeakyReLU.
static_assert(owner(Value<1>{{Segment{Segment::Act::LeakyReLU}},Value<1>::Composite::None,true})==Owner::PendingTransform);
static_assert(owner(Value<0>{{},Value<0>::Composite::None,true})==Owner::FinishedRows);
static_assert(owner(Value<0>{{},Value<0>::Composite::None,false})==Owner::MissingRows);
static_assert(owner(Value<0>{{},Value<0>::Composite::Elementwise,true})==Owner::PendingTransform);
}
