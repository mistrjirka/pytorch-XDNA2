#pragma once

#include "bf16_gradient_layout.h"

namespace field_gradient_layout {
struct Source {
  int64_t values;
  state_fields::Field field;
  state_fields::Order order;

  Source(int64_t count,state_fields::Field role,state_fields::Order layout):values(count),field(role),order(layout) {
    if(values<=0 || size_t(field)>=3) throw std::invalid_argument("gradient gather needs a real state field");
    if(const auto* native=std::get_if<state_fields::Native>(&order)) {
      if(native->cin<=0 || native->cout<=0 || native->cin%128 || native->cout%128 ||
         adam_layout::layout_product(adam_layout::layout_product(native->cin,native->cout),9)!=values)
        throw std::invalid_argument("gradient source differs from its native state order");
    }
    if(const auto* dense=std::get_if<state_fields::Dense>(&order))
      if(adam_layout::layout_product(dense->k,dense->o)!=values)
        throw std::invalid_argument("gradient source differs from its Dense state order");
    (void)bytes();
  }
  size_t bytes() const {
    if(const auto* dense=std::get_if<state_fields::Dense>(&order)) return size_t(dense->state_bytes());
    return size_t(adam_layout::layout_product((values-1)/adam_layout::kChunk+1,adam_layout::kInObj*2));
  }
  size_t word(int64_t logical) const {
    if(logical<0 || logical>=values) throw std::invalid_argument("gradient index exceeds its field");
    if(const auto* dense=std::get_if<state_fields::Dense>(&order))
      return size_t(dense->cell(logical/dense->k,dense->physical_column(logical%dense->k)).state_element(2+size_t(field)));
    const auto* native=std::get_if<state_fields::Native>(&order);
    const auto ordinal=native ? parameter_matrix::state_ordinal(native->cin,native->cout,3,logical,
        parameter_matrix::StateOrder::Tiled) : logical;
    return parameter_pack::parameter_word(ordinal)+size_t(field)*adam_layout::kChunk;
  }
  void validate_target(const state_fields::Order&) const {}
  std::string option_prefix() const { return "gradient-field"; }
  std::string key_prefix() const {
    if(std::holds_alternative<state_fields::Dense>(order)) throw std::invalid_argument("legacy field gather cannot encode Dense source");
    const auto* native=std::get_if<state_fields::Native>(&order);
    return "field_gradient_v"+std::to_string(values)+"_f"+std::to_string(size_t(field))+
        "_a"+std::to_string(native?native->cin:0)+"-"+std::to_string(native?native->cout:0);
  }
  std::string args_prefix() const {
    if(std::holds_alternative<state_fields::Dense>(order)) throw std::invalid_argument("legacy field gather cannot encode Dense source");
    const auto* native=std::get_if<state_fields::Native>(&order);
    return "--gradient-field-values "+std::to_string(values)+" --gradient-field-role "+std::to_string(size_t(field))+
        " --gradient-field-source-cin "+std::to_string(native?native->cin:0)+
        " --gradient-field-source-cout "+std::to_string(native?native->cout:0);
  }
};
// Both regions are real interleaved device fields, populated by the existing
// bit-copy mover before this gather. The old root is never modified in place.
struct OverlaySource {
  Source root, updated;
  state_field_view::View selection;
  int64_t values;
  std::vector<int64_t> inverse;
  OverlaySource(Source old,Source next,state_field_view::View view)
      :root(std::move(old)),updated(std::move(next)),selection(std::move(view)),values(root.values),
       inverse(selection.inverse()) {
    if(selection.root_values!=values || selection.values!=updated.values)
      throw std::invalid_argument("state overlay differs from its checked selection");
    (void)adam_layout::layout_sum(int64_t(root.bytes()),int64_t(updated.bytes()));
  }
  size_t bytes() const {return root.bytes()+updated.bytes();}
  size_t word(int64_t logical) const {
    if(logical<0 || logical>=values) throw std::out_of_range("state overlay index exceeds root");
    const auto selected=inverse[size_t(logical)];
    return selected<0 ? root.word(logical) : root.bytes()/2+updated.word(selected);
  }
  void validate_target(const state_fields::Order&) const {}
  std::string option_prefix() const {return root.option_prefix();}
  std::string descriptor() const {
    if(std::holds_alternative<state_fields::Dense>(updated.order)) throw std::invalid_argument("legacy overlay cannot encode Dense successor");
    const auto* native=std::get_if<state_fields::Native>(&updated.order);
    std::string text=std::to_string(size_t(updated.field))+","+std::to_string(native?native->cin:0)+","+
        std::to_string(native?native->cout:0)+","+std::to_string(selection.sizes.size())+","+std::to_string(selection.offset);
    for(auto n:selection.sizes)text+=","+std::to_string(n);
    for(auto n:selection.strides)text+=","+std::to_string(n);
    return text;
  }
  std::string key_prefix() const {return root.key_prefix()+"_oh"+parameter_matrix::compact_key(descriptor());}
  std::string args_prefix() const {return root.args_prefix()+" --gradient-field-overlay "+descriptor();}
};
using Window=bf16_gradient::Window<Source>;
} // namespace field_gradient_layout
