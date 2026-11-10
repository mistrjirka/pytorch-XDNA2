#pragma once

#include "dw_operand_geometry.h"
#include "dw_stream.h"
#include "gradient_sources.h"

namespace dw_execution {
struct Native {
  dw_operand_geometry::Request request;
  program_stream::Required<dw_stream::Plan> work;
};
struct UnsupportedGeometry {};
using Geometry = std::variant<UnsupportedGeometry, Native>;
struct Transformed {
  dw_operand_geometry::Choices operands;
  Geometry primary;
  std::optional<Geometry> stem;
  std::optional<Geometry> padded;  // dw_operand_geometry::Choices::padded
};
using Recipe = std::variant<Native, Transformed>;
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
template <class Strips>
inline Transformed declare_transformed(dw_operand_geometry::Choices operands, Strips&& strips,
                                       const program_stream::Catalogue& catalogue) {
  auto geometry = [&](const dw_operand_geometry::Plan& effective) -> Geometry {
    if (auto native = declare_native({effective.input, effective.gradient, effective.weight, 1, 1, false}, strips, catalogue))
      return std::move(*native);
    // The logical transform still exists. This is missing engine coverage,
    // not absent gradient work or a verified program-resource conflict.
    return UnsupportedGeometry{};
  };
  auto primary = geometry(operands.primary);
  std::optional<Geometry> stem;
  if (operands.stem) stem = geometry(*operands.stem);
  std::optional<Geometry> padded;
  if (operands.padded) padded = geometry(*operands.padded);
  return {std::move(operands), std::move(primary), std::move(stem), std::move(padded)};
}
inline const dw_stream::Plan* native_geometry(const std::optional<Recipe>& recipe,
                                             const dw_operand_geometry::Request& request) {
  const auto* native = recipe ? std::get_if<Native>(&*recipe) : nullptr;
  return native && dw_operand_geometry::same_request(native->request, request) ? &native->work.recipe : nullptr;
}
inline const dw_operand_geometry::Choices* transformed_operands(const std::optional<Recipe>& recipe,
                                                               const dw_operand_geometry::Request& request) {
  const auto* transformed = recipe ? std::get_if<Transformed>(&*recipe) : nullptr;
  return transformed && dw_operand_geometry::same_request(transformed->operands.request, request) ? &transformed->operands : nullptr;
}
inline const dw_stream::Plan* transformed_geometry(const std::optional<Recipe>& recipe,
                                                  const dw_operand_geometry::Request& request) {
  const auto* transformed = recipe ? std::get_if<Transformed>(&*recipe) : nullptr;
  if (!transformed) return nullptr;
  for (const Geometry* candidate : {&transformed->primary, transformed->stem ? &*transformed->stem : nullptr,
                                    transformed->padded ? &*transformed->padded : nullptr}) {
    const auto* native = candidate ? std::get_if<Native>(candidate) : nullptr;
    if (native && dw_operand_geometry::same_request(native->request, request)) return &native->work.recipe;
  }
  return nullptr;
}
}  // namespace dw_execution
