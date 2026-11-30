#pragma once

#include "optimizer_execution.h"
#include "row_declarations.h"
#include "state_fields.h"
#include "state_field_view.h"
#include <array>

namespace state_field_reads {
inline state_fields::Order root_order(const step_graph::FieldRoot& root) {
  if (root.dense_k || root.dense_o || root.dense_c || root.dense_pixels) {
    if (root.cin || root.cout || bool(root.dense_c) != bool(root.dense_pixels))
      throw std::invalid_argument("inconsistent dense field metadata");
    std::optional<pixel_columns::Layout> fold;
    if (root.dense_c) fold.emplace(root.dense_c, root.dense_pixels);
    state_fields::Dense dense(root.dense_k, root.dense_o, fold);
    if (adam_layout::layout_product(dense.k,dense.o)!=root.values)
      throw std::invalid_argument("dense field metadata changes its logical value count");
    return dense;
  }
  if (root.cin || root.cout) return state_fields::Native{root.cin, root.cout};
  return state_fields::Flat{};
}
inline std::vector<int64_t> root_shape(const state_fields::Order& order, int64_t values) {
  if (const auto* dense = std::get_if<state_fields::Dense>(&order)) return {dense->o, dense->k};
  if (const auto* native = std::get_if<state_fields::Native>(&order)) return {native->cout,native->cin,3,3};
  return {values};
}
// A future format declaration, never a completed value or buffer owner.
struct Produced {
  size_t producer, parameter;
  state_fields::Field field;
  state_fields::Order order;
};
struct Declaration {Produced writer;step_graph::Tensor parent;};
struct Projected {Produced writer;state_field_view::View source;};
struct ReadValue {Produced writer;std::optional<state_field_view::View> view;};

// A functional unary value must name its real fresh output and one exact
// source read. An aliased result is not authority for the old input field.
inline const step_graph::Read* fresh_unary_input(const step_graph::Dataflow& flow,const step_graph::Read& read) {
  if (!read.producer || *read.producer>=flow.reads.size() || *read.producer>=flow.writes.size()) return nullptr;
  const auto node=*read.producer;
  if (flow.reads[node].size()!=1 || flow.writes[node].size()!=1 || read.view.offset ||
      !step_graph::contiguous(read.view)) return nullptr;
  const auto& write=flow.writes[node].front();
  const auto* output=std::get_if<step_graph::Output>(&write.origin);
  const auto* input=flow.read(node,0);
  return output && output->index==0 && row_declarations::same_view(write.view,read.view) && input &&
      input->view.sid!=read.view.sid && input->view.sizes==read.view.sizes && input->view.xdna &&
      input->view.dtype=="BFloat16" && read.view.dtype==input->view.dtype && read.view.xdna &&
      (!input->producer || *input->producer<node) ? input : nullptr;
}

template<class Selection,class Matches>
inline std::optional<Declaration> declared_field(const step_graph::Dataflow& flow,
    const Selection& invocation,const step_graph::Read& read,Matches matches) {
  if (!read.producer || *read.producer>=flow.writes.size() || read.view.sid<0 ||
      !read.view.xdna || read.view.dtype!="BFloat16") return std::nullopt;
  std::optional<Declaration> result;
  bool ambiguous=false;
  auto inspect=[&](size_t parameter,const optimizer_execution::StateInputs& inputs,state_fields::Order order) {
    const std::array<const step_graph::Read*,3> fields{&inputs.parameter,&inputs.first_moment,&inputs.second_moment};
    for (size_t role=0;role<fields.size();++role) {
      const auto& input=*fields[role];
      if (input.view.sid!=read.view.sid)continue;
      auto parent=input.view;
      auto published_order=order;
      // Partial writes publish a separately overlaid COMPLETE root in its
      // original order. Only real owner metadata can authorize that root.
      if(input.view.field_root) {
        const auto& root=*input.view.field_root;
        try {
          const state_field_view::View selection{root.values,input.view.offset,input.view.sizes,input.view.strides};
          selection.check_one_to_one();
          if(!selection.identity()) {
            published_order=root_order(root);
            parent.offset=0;
            parent.sizes=root_shape(published_order, root.values);
            parent.strides.resize(parent.sizes.size());
            int64_t stride=1;
            for(size_t axis=parent.sizes.size();axis--;) {parent.strides[axis]=stride;stride*=parent.sizes[axis];}
          }
        } catch(const std::invalid_argument&) {continue;}
          catch(const std::overflow_error&) {continue;}
      }
      if(!matches(parent,published_order))continue;
      const bool written=std::any_of(flow.writes[*read.producer].begin(),flow.writes[*read.producer].end(),[&](const auto& write) {
        const auto* argument=std::get_if<step_graph::Argument>(&write.origin);
        if (const auto* alias=std::get_if<step_graph::AliasedOutput>(&write.origin)) argument=&alias->argument;
        return argument && argument->index==input.argument.index && argument->elements==input.argument.elements &&
            write.view.sid==read.view.sid && row_declarations::same_view(write.view,input.view);
      });
      if (!written) continue;
      if (result) ambiguous=true;
      else result=Declaration{{*read.producer,parameter,state_fields::Field(role),published_order},std::move(parent)};
    }
  };
  for (const auto& parameter:invocation.parameters)
    inspect(parameter.index,parameter.inputs,state_fields::Native{parameter.initial.recipe.cin,parameter.initial.recipe.cout});
  for (const auto& parameter:invocation.flat) inspect(parameter.index,parameter.inputs,state_fields::Flat{});
  return ambiguous ? std::nullopt : result;
}
template<class Selection>
inline std::optional<Produced> declared_write(const step_graph::Dataflow& flow,
    const Selection& invocation,const step_graph::Read& read) {
  if (read.view.sizes.size()!=read.view.strides.size() || read.view.offset || !step_graph::contiguous(read.view) ||
      std::any_of(read.view.sizes.begin(),read.view.sizes.end(),[](int64_t size){return size<=0;})) return std::nullopt;
  const auto declared=declared_field(flow,invocation,read,[&](const auto& parent,const auto&) {
    return row_declarations::same_view(parent,read.view);
  });
  return declared ? std::optional<Produced>{declared->writer} : std::nullopt;
}
inline std::optional<state_field_view::View> projected_view(const step_graph::Tensor& parent,const step_graph::Tensor& read,
                                                         const state_fields::Order& order) {
  if (!parent.xdna || parent.dtype!="BFloat16" || parent.offset || !step_graph::contiguous(parent) ||
      !read.xdna || read.dtype!=parent.dtype || read.sid!=parent.sid || read.sizes.size()!=read.strides.size())
    return std::nullopt;
  try {
    int64_t values=1;
    for (auto size:parent.sizes) {
      if (size<=0) return std::nullopt;
      values=adam_layout::layout_product(values,size);
    }
    if (!std::holds_alternative<state_fields::Flat>(order) && parent.sizes != root_shape(order, values))
      return std::nullopt;
    return state_field_view::View(values,read.offset,read.sizes,read.strides);
  } catch (const std::invalid_argument&) {return std::nullopt;}
    catch (const std::overflow_error&) {return std::nullopt;}
}
template<class Selection>
inline std::optional<Projected> declared_view(const step_graph::Dataflow& flow,
    const Selection& invocation,const step_graph::Read& read) {
  const auto declared=declared_field(flow,invocation,read,[&](const auto& parent,const auto& order) {
    return projected_view(parent,read.view,order).has_value();
  });
  if (!declared) return std::nullopt;
  return Projected{declared->writer,*projected_view(declared->parent,read.view,declared->writer.order)};
}
template<class Selection>
inline std::optional<ReadValue> declared_read(const step_graph::Dataflow& flow,const Selection& invocation,
                                            const step_graph::Read& read) {
  if (const auto whole=declared_write(flow,invocation,read)) return ReadValue{*whole,{}};
  const auto projected=declared_view(flow,invocation,read);
  if (!projected) return std::nullopt;
  const bool whole=projected->source.identity() &&
      (std::holds_alternative<state_fields::Flat>(projected->writer.order) ||
      projected->source.sizes==root_shape(projected->writer.order, projected->source.root_values));
  return ReadValue{projected->writer,whole ? std::nullopt : std::optional<state_field_view::View>{projected->source}};
}
inline bool same_order(const state_fields::Order& declared,const state_fields::Order& actual) {
  return state_fields::same_order(declared,actual);
}
} // namespace state_field_reads
