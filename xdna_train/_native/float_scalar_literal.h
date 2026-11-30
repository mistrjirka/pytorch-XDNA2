#pragma once
#include "channel_writes.h"
#include "float_device_layout.h"

// A scalar tensor written by a catalogue-declared literal fill may cross the
// scalar boundary. This is not permission to upload a tensor-derived result.
namespace float_scalar_literal {
inline std::optional<size_t> producer(const step_graph::Graph& graph,const step_graph::Dataflow& flow,
                                      const channel_writes::Catalogue& catalogue,const step_graph::Read& read) {
  if(!read.producer || *read.producer>=graph.size() || !read.view.sizes.empty() ||
      !read.view.xdna || read.view.offset!=0 || !step_graph::contiguous(read.view) ||
      (read.view.dtype!="Float" && read.view.dtype!="BFloat16"))return std::nullopt;
  const auto writer=*read.producer;
  const auto& node=graph[writer];
  const auto found=catalogue.find(node.op);
  if(found==catalogue.end())return std::nullopt;
  const auto* fill=std::get_if<channel_writes::Fill>(&found->second);
  if(!fill || !fill->target.elements.empty() || !fill->scalar.elements.empty() ||
      fill->scalar.index>=node.args.size() || node.args[fill->scalar.index].kind!=step_graph::Value::Scalar)
    return std::nullopt;
  const auto* target=flow.read(writer,fill->target.index);
  if(!target || !channel_writes::same_view(target->view,read.view) ||
      !channel_writes::writes_only(flow,writer,fill->target,read.view))return std::nullopt;
  return writer;
}
} // namespace float_scalar_literal
