#pragma once

#include "dw_operand_geometry.h"
#include "dw_stream.h"
#include "gradient_sources.h"

namespace dw_execution {
struct Native {
  dw_operand_geometry::Request request;
  program_stream::Required<dw_stream::Plan> work;
};
using Recipe = std::variant<Native, dw_operand_geometry::Choices>;
struct Declaration {
  int node;
  gradient_source::DxOperands inputs;
  Recipe recipe;
};
template <class Strips>
inline std::optional<Native> declare_native(const dw_operand_geometry::Request& request, Strips&& strips,
                                           const program_stream::Catalogue& catalogue) {
  if (request.transposed || request.padding != 1 || (request.stride != 1 && request.stride != 2))
    return std::nullopt;
  auto geometry = dw_stream::geometry(request.input, request.gradient, request.weight, request.stride == 2,
                                      std::forward<Strips>(strips));
  if (!geometry) return std::nullopt;
  auto required = dw_stream::require_program(dw_stream::recipe(*geometry), catalogue);
  return Native{request, {std::move(*geometry), std::move(required.needs)}};
}
inline const dw_stream::Plan* native_geometry(const std::optional<Recipe>& recipe,
                                             const dw_operand_geometry::Request& request) {
  const auto* native = recipe ? std::get_if<Native>(&*recipe) : nullptr;
  return native && dw_operand_geometry::same_request(native->request, request) ? &native->work.recipe : nullptr;
}
inline const dw_operand_geometry::Choices* transformed_operands(const std::optional<Recipe>& recipe,
                                                               const dw_operand_geometry::Request& request) {
  const auto* transformed = recipe ? std::get_if<dw_operand_geometry::Choices>(&*recipe) : nullptr;
  return transformed && dw_operand_geometry::same_request(transformed->request, request) ? transformed : nullptr;
}
}  // namespace dw_execution
