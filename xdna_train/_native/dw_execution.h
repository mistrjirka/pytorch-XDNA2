#pragma once

#include "dw_operand_geometry.h"
#include "dw_stream.h"
#include "gradient_sources.h"
#include "pixel_linear.h"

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
struct Pixel {
  dw_operand_geometry::Request request;
  pixel_columns::Layout columns;
  program_stream::Required<dw_stream::Plan> work;
};
using Recipe = std::variant<Native, Transformed, Pixel>;
struct Declaration {
  int node;
  gradient_source::DxOperands inputs;
  Recipe recipe;
};
inline std::optional<program_stream::Required<dw_stream::Map1x1>> declare_map_1x1(
    const dw_operand_geometry::Request& request, const program_stream::Catalogue& catalogue) {
  const auto rows = dw_operand_geometry::map_rows(request);
  if (!rows) return std::nullopt;
  try {
    dw_stream::Map1x1 geometry{*rows, request.input[1], request.gradient[1]};
    auto selection = catalogue.select("conv3x3w_dw", std::nullopt);
    return program_stream::Required<dw_stream::Map1x1>{geometry, std::move(selection.needs)};
  } catch (const std::invalid_argument&) {
    return std::nullopt;
  }
}
inline bool can_attach_bias(const Recipe& recipe) {
  if (const auto* t = std::get_if<Transformed>(&recipe))
    return !std::holds_alternative<dw_operand_geometry::TransposedPhases>(t->operands.primary.transform) &&
           (std::holds_alternative<Native>(t->primary) || (t->stem && std::holds_alternative<Native>(*t->stem)) ||
            (t->padded && std::holds_alternative<Native>(*t->padded)));
  return true;
}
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
template <class Strips>
inline std::optional<Pixel> declare_pixel(const dw_operand_geometry::Request& request,
                                         pixel_columns::Layout columns, Strips&& strips,
                                         const program_stream::Catalogue& catalogue) {
  if (request.stride!=1 || request.padding!=0 || request.transposed) return std::nullopt;
  try {
    const pixel_linear::Matrix matrix(request.weight,columns,pixel_linear::Direction::Forward);
    if (matrix.output_shape(request.input)!=request.gradient) return std::nullopt;
  } catch (const std::invalid_argument&) { return std::nullopt; }
  const dw_stream::Shape effective{request.weight[0],columns.physical_columns(),3,3};
  auto geometry=dw_stream::geometry(request.input,request.gradient,effective,false,std::forward<Strips>(strips),
                                    dw_stream::kMaxDirectInputChunks);
  if (!geometry) return std::nullopt;
  auto required=dw_stream::require_program(dw_stream::recipe(*geometry),catalogue);
  return Pixel{request,std::move(columns),{std::move(*geometry),std::move(required.needs)}};
}
inline const dw_stream::Plan* pixel_geometry(const std::optional<Recipe>& recipe,
                                             const dw_operand_geometry::Request& request,
                                             const pixel_columns::Layout& columns) {
  const auto* pixel=recipe?std::get_if<Pixel>(&*recipe):nullptr;
  return pixel && dw_operand_geometry::same_request(pixel->request,request) && pixel->columns.same(columns)
      ? &pixel->work.recipe : nullptr;
}
inline std::optional<dw_stream::FlatGradient> flat_output(const Recipe& recipe, const dw_stream::Shape& weight) {
  if (const auto* pixel=std::get_if<Pixel>(&recipe)) {
    if (pixel->request.weight!=weight) return std::nullopt;
    dw_stream::FlatGradient output(weight[1],weight[0],dw_stream::PixelFlat{pixel->columns});
    output.validate(pixel->work.recipe);
    return output;
  }
  if (const auto* native = std::get_if<Native>(&recipe)) {
    if (native->request.weight != weight) return std::nullopt;
    dw_stream::FlatGradient output(weight[1], weight[0], native->request.stride == 2
        ? dw_stream::FlatProjection{dw_stream::PhaseFlat{}} : dw_stream::FlatProjection{dw_stream::NativeFlat{}});
    output.validate(native->work.recipe);
    return output;
  }
  const auto& transformed = std::get<Transformed>(recipe);
  const auto& operands = transformed.operands;
  if (operands.request.weight != weight) return std::nullopt;
  if (weight[2] == 1 && weight[3] == 1 &&
      (std::holds_alternative<dw_operand_geometry::Center>(operands.primary.transform) ||
       std::holds_alternative<dw_operand_geometry::Phase00>(operands.primary.transform))) {
    const auto* primary = std::get_if<Native>(&transformed.primary);
    if (!primary) return std::nullopt;
    dw_stream::FlatGradient output(weight[1], weight[0], dw_stream::CenterFlat{});
    output.validate(primary->work.recipe);
    return output;
  }
  if (std::holds_alternative<dw_operand_geometry::Columns>(operands.primary.transform)) {
    if (const auto* primary = std::get_if<Native>(&transformed.primary)) {
      dw_stream::FlatGradient output(weight[1], weight[0], dw_stream::ColumnFlat{weight[2]});
      output.validate(primary->work.recipe);
      return output;
    }
    if (transformed.stem)
      if (const auto* source = std::get_if<Native>(&*transformed.stem)) {
        dw_stream::FlatGradient output(weight[1], weight[0], dw_stream::StemFlat{
            weight[2], operands.request.stride, operands.request.padding});
        output.validate(source->work.recipe);
        return output;
      }
  }
  if (weight[2] == 4 && weight[3] == 4 &&
      (std::holds_alternative<dw_operand_geometry::Phases>(operands.primary.transform) ||
       std::holds_alternative<dw_operand_geometry::TransposedPhases>(operands.primary.transform))) {
    for (const auto* candidate : {&transformed.primary, transformed.padded ? &*transformed.padded : nullptr}) {
      const auto* source = candidate ? std::get_if<Native>(candidate) : nullptr;
      if (!source) continue;
      dw_stream::FlatGradient output(weight[1], weight[0], dw_stream::FourTapFlat{source->work.recipe.cin / 4});
      output.validate(source->work.recipe);
      return output;
    }
  }
  return std::nullopt;
}

struct SampledInput {std::array<int64_t,4> steps;};
struct PhaseInput {int64_t channels;};
struct ColumnInput {int64_t kernel,stride,padding;};
using FieldInputMap=std::variant<SampledInput,PhaseInput,ColumnInput>;
enum class FieldInputOrder { Original, Transposed };
struct FieldInputs {
  const Native& geometry;
  FieldInputMap input_map;
  FieldInputOrder order=FieldInputOrder::Original;
  const Native* padded=nullptr;
  const Native* stem=nullptr;  // Its input must come from an actual stem-row publisher.
};
inline std::optional<FieldInputs> field_inputs(const Recipe& recipe) {
  const SampledInput identity{{1,1,1,1}};
  if (const auto* native=std::get_if<Native>(&recipe))
    return FieldInputs{*native,native->work.recipe.stride2 ? FieldInputMap{PhaseInput{native->work.recipe.real_cin}} : FieldInputMap{identity}};
  const auto* transformed=std::get_if<Transformed>(&recipe);
  if (!transformed) return std::nullopt;
  const auto* primary=std::get_if<Native>(&transformed->primary);
  const auto& original=transformed->operands.request;
  if (!primary) return std::nullopt;
  const auto& transform=transformed->operands.primary.transform;
  const bool swapped=std::holds_alternative<dw_operand_geometry::TransposedPhases>(transform);
  if (std::holds_alternative<dw_operand_geometry::Phases>(transform) || swapped) {
    const auto& input=swapped ? original.gradient : original.input;
    const auto& gradient=swapped ? original.input : original.gradient;
    if (!dw_operand_geometry::valid_shape(input) || input[2]%2 || input[3]%2 || input[1]>INT64_MAX/4 ||
        primary->request.input!=dw_operand_geometry::Shape{input[0],4*input[1],input[2]/2,input[3]/2} ||
        primary->request.gradient!=gradient) return std::nullopt;
    const auto* padded=transformed->padded ? std::get_if<Native>(&*transformed->padded) : nullptr;
    if (padded && (padded->request.gradient!=gradient || padded->request.input[0]!=input[0] ||
        padded->request.input[2]!=input[2]/2 || padded->request.input[3]!=input[3]/2 ||
        padded->request.input[1]%4 || padded->request.input[1]<4*input[1])) return std::nullopt;
    return FieldInputs{*primary,PhaseInput{input[1]},swapped ? FieldInputOrder::Transposed : FieldInputOrder::Original,padded};
  }
  if (primary->request.gradient!=original.gradient) return std::nullopt;
  if (std::holds_alternative<dw_operand_geometry::Columns>(transform)) {
    const auto& input=original.input;
    const auto k=original.weight[2];
    if (!dw_operand_geometry::valid_shape(input) || k<=0 || k>INT64_MAX/k || input[1]>INT64_MAX/k/k ||
        primary->request.input!=dw_operand_geometry::Shape{input[0],input[1]*k*k,original.gradient[2],original.gradient[3]})
      return std::nullopt;
    try {
      if (conv_input_geometry::output_axis(input[2],k,original.stride,original.padding)!=original.gradient[2] ||
          conv_input_geometry::output_axis(input[3],k,original.stride,original.padding)!=original.gradient[3]) return std::nullopt;
    } catch (const std::invalid_argument&) { return std::nullopt; }
    const auto* stem=transformed->stem ? std::get_if<Native>(&*transformed->stem) : nullptr;
    if (stem && (!transformed->operands.stem || stem->request.input!=transformed->operands.stem->input ||
        stem->request.gradient!=original.gradient || stem->request.weight!=transformed->operands.stem->weight)) return std::nullopt;
    return FieldInputs{*primary,ColumnInput{k,original.stride,original.padding},FieldInputOrder::Original,nullptr,stem};
  }
  // Center selects result taps. Phase00 also samples the original input.
  if (std::holds_alternative<dw_operand_geometry::Center>(transform)) {
    if (primary->request.input!=original.input) return std::nullopt;
    return FieldInputs{*primary,identity};
  }
  if (!std::holds_alternative<dw_operand_geometry::Phase00>(transform) ||
      !dw_operand_geometry::valid_shape(original.input)) return std::nullopt;
  const auto& input=original.input;
  const dw_operand_geometry::Shape sampled{input[0],input[1],(input[2]-1)/2+1,(input[3]-1)/2+1};
  if (primary->request.input!=sampled) return std::nullopt;
  return FieldInputs{*primary,SampledInput{{1,1,2,2}}};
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
