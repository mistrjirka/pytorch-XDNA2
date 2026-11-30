#pragma once

#include "row_initialization.h"

namespace captured_row_parents {
// Captures record the ready owner's shape on the argument itself. Rebuild
// only raster geometry; the dataflow read still names the value and writer.
inline row_initialization::ReadyParents whole_copy_sources(const step_graph::Graph& graph,
    const step_graph::Dataflow& flow,const channel_writes::Catalogue& writes) {
  row_initialization::ReadyParents result;
  for (size_t node=0;node<graph.size();++node) {
    const auto rule=writes.find(graph[node].op);
    const auto* copy=rule==writes.end() ? nullptr : std::get_if<channel_writes::Copy>(&rule->second);
    if (!copy) continue;
    const auto* target=flow.read(node,copy->target.index,copy->target.elements);
    const auto* source=flow.read(node,copy->source.index,copy->source.elements);
    if (!target || target->view.sizes.size()==4 || !source || source->producer || source->view.pending ||
        !source->argument.elements.empty() || source->view.row_root_shape.size()!=4) continue;
    const auto witness=channel_writes::reshape_witness(flow,target->view);
    if (!witness || witness->sizes!=source->view.row_root_shape) continue;
    // The witnessed shape has already passed dense_planes (positive extents
    // and checked total size), so its canonical strides cannot overflow.
    step_graph::Tensor parent;
    parent.sid=source->view.sid;
    parent.sizes=source->view.row_root_shape;
    parent.dtype=source->view.dtype;
    parent.xdna=source->view.xdna;
    parent.strides.resize(4);
    int64_t stride=1;
    for (size_t axis=4;axis-- > 0;) {
      parent.strides[axis]=stride;
      stride*=parent.sizes[axis];
    }
    if (channel_writes::whole_reshape(source->view,parent))
      result.emplace(row_declarations::Boundary{node,source->argument.index},std::move(parent));
  }
  return result;
}
} // namespace captured_row_parents
