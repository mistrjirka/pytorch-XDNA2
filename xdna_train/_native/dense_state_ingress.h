#pragma once

#include "dense_linear.h"
#include <array>

namespace dense_state_ingress {
enum class Mode { ParameterOnly, ParameterMoments };
// A BO extent and byte offset; the caller owns source-version validation and
// retains the buffers through the drained submission. A final odd BF16 lane
// needs its enclosing word to be physically accessible, but not initialized.
struct Span { const void* bo; int64_t offset, extent; };
inline constexpr std::array<unsigned, 3> source_slots{0, 1, 3};
inline constexpr unsigned state_slot = 2;

class Recipe {
 public:
  Recipe(dense_linear::WeightLayout layout, Mode mode) : layout_(std::move(layout)), mode_(mode) {
    if (mode != Mode::ParameterOnly && mode != Mode::ParameterMoments)
      throw std::invalid_argument("invalid dense ingress mode");
    const auto step = layout_.fold ? layout_.fold->pixels() : 1;
    if ((layout_.k & 1 ? layout_.k : layout_.k / 2) > dense_linear::kShimStrideWords ||
        (step & 1 ? step : step / 2) > dense_linear::kShimStrideWords)
      throw std::invalid_argument("dense ingress source stride exceeds shim word field");
    (void)source_bytes();
  }
  int64_t source_bytes() const {
    return dense_linear::round_up(dense_linear::layout_product(layout_.k, layout_.o), 2) * 2;
  }
  int64_t state_bytes() const { return layout_.state_bytes(); }
  std::string key() const {
    auto v = options();
    return "dense_ingress_k" + v[0] + "_o" + v[1] + "_c" + v[2] + "_p" + v[3] + "_m" + v[4];
  }
  std::string args() const {
    auto v = options();
    return "--dense-ingress-k " + v[0] + " --dense-ingress-o " + v[1] +
        " --dense-ingress-channels " + v[2] + " --dense-ingress-pixels " + v[3] +
        " --dense-ingress-moments " + v[4];
  }
  void validate(const std::array<std::optional<Span>,3>& sources, Span state) const {
    check(state, state_bytes());
    for (size_t i = 0; i < sources.size(); ++i) {
      if (bool(sources[i]) != (i == 0 || mode_ == Mode::ParameterMoments))
        throw std::invalid_argument("dense ingress requires P alone or all of P/M/V");
      if (sources[i]) {
        const auto src = *sources[i];
        check(src, source_bytes());
        if (src.bo == state.bo && src.offset < state.offset + state_bytes() && state.offset < src.offset + source_bytes())
          throw std::invalid_argument("dense ingress overlaps its compact source");
      }
    }
  }

 private:
  dense_linear::WeightLayout layout_;
  Mode mode_;
  std::array<std::string,5> options() const {
    return {std::to_string(layout_.k), std::to_string(layout_.o),
            std::to_string(layout_.fold ? layout_.fold->channels() : 0),
            std::to_string(layout_.fold ? layout_.fold->pixels() : 0),
            std::to_string(mode_ == Mode::ParameterMoments)};
  }
  static void check(Span span, int64_t bytes) {
    if (!span.bo || span.offset < 0 || span.offset % 4 || span.offset > span.extent || bytes > span.extent - span.offset)
      throw std::invalid_argument("dense ingress needs a bounded word-aligned BO span");
  }
};
}  // namespace dense_state_ingress
