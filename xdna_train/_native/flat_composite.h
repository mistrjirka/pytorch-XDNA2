#pragma once
#include "value_views.h"
#include "state_field_view.h"

namespace flat_composite {
// Logical per-batch partitions. Shape comes from real source roots, never
// from a flattened view's strides or backing allocation capacity.
struct Layout {
  int64_t batch=0,row=0;
  std::vector<std::array<int64_t,4>> shapes;
  std::vector<int64_t> starts;
  explicit Layout(std::vector<std::array<int64_t,4>> parts):shapes(std::move(parts)) {
    if(shapes.empty())throw std::invalid_argument("composite has no pieces");
    batch=shapes.front()[0];
    for(const auto& shape:shapes) {
      if(shape[0]!=batch || batch<=0)throw std::invalid_argument("composite batch differs");
      int64_t count=1;
      for(size_t axis=1;axis<4;++axis) {
        if(shape[axis]<=0)throw std::invalid_argument("composite piece is empty");
        count=adam_layout::layout_product(count,shape[axis]);
      }
      starts.push_back(row);row=adam_layout::layout_sum(row,count);
    }
    (void)adam_layout::layout_product(batch,row);
  }
  bool whole(const step_graph::Tensor& view) const {
    return view.xdna && view.dtype=="BFloat16" && view.offset==0 && step_graph::contiguous(view) &&
        (view.sizes==std::vector<int64_t>{batch,row} || view.sizes==std::vector<int64_t>{batch,row,1,1});
  }
  bool same(const Layout& other) const {return shapes==other.shapes;}
  std::optional<size_t> piece(const step_graph::Tensor& read) const {
    if(!read.xdna || read.dtype!="BFloat16" || read.sizes.size()!=4)return {};
    for(size_t i=0;i<shapes.size();++i) {
      const auto& shape=shapes[i];
      if(read.sizes!=std::vector<int64_t>(shape.begin(),shape.end()) || read.offset!=starts[i])continue;
      const std::vector<int64_t> strides{row,adam_layout::layout_product(shape[2],shape[3]),shape[3],1};
      if(read.strides==strides)return i;
    }
    return {};
  }
};
struct Source {
  step_graph::Read read;
  step_graph::Tensor parent; // independently declared full 4-D source root
  std::optional<size_t> piece; // completed logical-root source, not row geometry
};
struct Operand {Layout layout;std::vector<Source> sources;};
struct Operation {
  size_t node;
  Layout layout;
  std::array<std::vector<Source>,2> sources;
  std::array<step_graph::Read,2> roots;
  int64_t combine=0;
  bool subtract=false;
};
using Operations=std::map<size_t,Operation>;
inline std::optional<Operand> operand(const step_graph::Graph& graph,const step_graph::Dataflow& flow,
    const step_graph::Read& read,const value_views::Catalogue& catalogue,const Operations& operations) {
  try {
    const auto completed=read.producer?operations.find(*read.producer):operations.end();
    if(completed!=operations.end()) {
      const auto& layout=completed->second.layout;
      if(!layout.whole(read.view))return {};
      std::vector<Source> sources;
      for(size_t i=0;i<layout.shapes.size();++i)sources.push_back({read,{},i});
      return Operand{layout,std::move(sources)};
    }
    if(!read.producer || *read.producer>=graph.size())return {};
    const auto node=*read.producer;
    const auto rule=catalogue.find(graph[node].op);
    const auto* cat=rule==catalogue.end()?nullptr:std::get_if<value_views::Concat>(&rule->second);
    if(!cat || cat->input>=graph[node].args.size() || cat->dimension>=graph[node].args.size())return {};
    const auto& values=graph[node].args[cat->input];
    const auto& dimension=graph[node].args[cat->dimension];
    if(values.kind!=step_graph::Value::List || values.list.size()<2 || dimension.kind!=step_graph::Value::Scalar ||
        (dimension.num!=1 && dimension.num!=-1))return {};
    std::vector<std::array<int64_t,4>> shapes;
    std::vector<Source> sources;
    for(size_t i=0;i<values.list.size();++i) {
      const auto* source=flow.read(node,cat->input,{i});
      if(!source || !source->view.xdna || source->view.dtype!="BFloat16" || source->view.offset ||
          source->view.sizes.size()!=2 || !step_graph::contiguous(source->view))return {};
      const auto* written=flow.output_write(*source);
      auto parent=written?written->view:source->view;
      if(!written) {
        if(source->view.row_root_shape.size()!=4)return {};
        parent.sizes=source->view.row_root_shape;
        parent.strides.resize(4);int64_t stride=1;
        for(size_t axis=4;axis--;) {parent.strides[axis]=stride;stride=adam_layout::layout_product(stride,parent.sizes[axis]);}
      }
      if(parent.sizes.size()!=4 || parent.offset || !step_graph::contiguous(parent) ||
          parent.sid!=source->view.sid || parent.dtype!="BFloat16" || !parent.xdna)return {};
      const std::array<int64_t,4> shape{parent.sizes[0],parent.sizes[1],parent.sizes[2],parent.sizes[3]};
      const auto count=adam_layout::layout_product(adam_layout::layout_product(shape[1],shape[2]),shape[3]);
      if(source->view.sizes!=std::vector<int64_t>{shape[0],count})return {};
      shapes.push_back(shape);sources.push_back({*source,std::move(parent),{}});
    }
    Layout layout{std::move(shapes)};
    if(!layout.whole(read.view))return {};
    return Operand{std::move(layout),std::move(sources)};
  } catch(const std::invalid_argument&) {return {};}
    catch(const std::overflow_error&) {return {};}
}
} // namespace flat_composite
