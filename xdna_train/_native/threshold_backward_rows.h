#pragma once

#include "channel_writes.h"
#include "window_inputs.h"
#include "output_storage.h"
#include "dw_stream.h"
#include <array>

namespace threshold_backward_rows {
constexpr size_t frame_bytes=1024;
constexpr size_t region_bytes=size_t(1)<<28;
constexpr size_t max_frames=region_bytes/frame_bytes;

inline std::optional<size_t> plane_frames(int64_t rows,int64_t lanes) {
  const auto bytes=window_inputs::rows_bytes(rows,lanes);
  if (!bytes || *bytes>max_frames*frame_bytes) return std::nullopt;
  // Keep every plane on a complete two-slot ring boundary.
  return ((*bytes-1)/(2*frame_bytes)+1)*2;
}

// This is the physical extent from the DMA base, not the number of
// logical pixels. The untouched suffix is cleared before publication.
inline int64_t direct_extent(int64_t groups,int64_t wp) {
  return groups*dw_stream::kGroupOutRows+dw_stream::direct_tail(wp);
}

struct Plane {size_t offset,stride;};
inline std::optional<Plane> plane(const window_inputs::RowStorage& rows,int64_t wp,int64_t raster_rows,
                                 int64_t lanes,size_t blocks,size_t frames) {
  if (!blocks || !frames || frames>max_frames || frames%2 || rows.row_stride!=lanes ||
      rows.margin!=wp+1 || rows.block_stride<=0 || uint64_t(rows.block_stride)>region_bytes/2) return std::nullopt;
  const auto offset=window_inputs::read_offset(rows,{wp,raster_rows,lanes,raster_rows,0});
  const size_t stride=size_t(rows.block_stride)*2, prefix=frames*frame_bytes;
  if (!offset || *offset%4 || stride%4 || prefix>stride || prefix>rows.bytes-*offset ||
      blocks-1>(rows.bytes-*offset-prefix)/stride || blocks-1>(region_bytes-prefix)/stride) return std::nullopt;
  return Plane{*offset,stride};
}

struct Stream {
  size_t frames,planes;
  std::array<size_t,3> strides;
  std::string geometry() const {
    return std::to_string(frames)+"x"+std::to_string(planes)+"x"+std::to_string(strides[0])+"x"+
        std::to_string(strides[1])+"x"+std::to_string(strides[2]);
  }
  std::string key() const {return "bf16threshold"+geometry();}
  std::string args() const {return "--bf16-threshold-backward "+geometry();}
};

inline bool ready_image(const step_graph::Read& read) {
  return !read.producer && !read.view.pending && read.view.row_root_shape==read.view.sizes;
}
inline bool ready_mask(const step_graph::Read& read) {
  return ready_image(read) || (!read.producer && !read.view.pending && read.view.ready_relu_mask);
}
// An original bare ReLU of a plain linear result can use its producer's
// signs. Bind the actual mask at execution; do not strip a BN affine.
inline bool declared_relu_mask(const step_graph::Graph& graph, const step_graph::Dataflow& flow,
                               const step_graph::Read& mask) {
  if (ready_mask(mask)) return true;
  if (!mask.producer || graph.at(*mask.producer).op != "aten::relu_.") return false;
  const auto* source = flow.read(*mask.producer, 0);
  if (!source || !source->producer || source->view.sid != mask.view.sid) return false;
  const auto& op = graph.at(*source->producer).op;
  return op == "aten::convolution_overrideable." || op == "xdna::_dense_linear.";
}
inline bool direct_dense_gradient(const step_graph::Dataflow& flow, const step_graph::Read& grad) {
  const auto* write = flow.output_write(grad);
  const auto* output = write ? std::get_if<step_graph::Output>(&write->origin) : nullptr;
  return output && output->index == 0 && channel_writes::whole_reshape(write->view, grad.view);
}
inline bool same_image(const step_graph::Tensor& view,const step_graph::Tensor& rows) {
  return view.xdna && rows.xdna && view.dtype=="BFloat16" && view.dtype==rows.dtype &&
      view.offset==0 && rows.offset==0 && view.sizes.size()==4 && view.sizes==rows.sizes &&
      output_storage::same_element_offsets(view.sizes,view.strides,rows.strides);
}
// An original-event publication may be an aliased out= writer or a fresh
// output; neither a matching shape nor any later write is authority.
inline bool direct_gradient(const step_graph::Dataflow& flow,const step_graph::Read& grad,
                            std::optional<size_t> output_argument) {
  const auto* write=flow.output_write(grad);
  if (!write || !same_image(grad.view,write->view)) return false;
  if (!output_argument) {
    const auto* fresh=std::get_if<step_graph::Output>(&write->origin);
    return fresh && fresh->index==0;
  }
  const auto* alias=std::get_if<step_graph::AliasedOutput>(&write->origin);
  return alias && alias->index==0 && alias->argument.index==*output_argument && alias->argument.elements.empty();
}

// Look through the exact clone event to prove residency, not to replace
// the gradient's identity. The caller still binds the clone's own storage.
template <class WrittenRows>
bool finished_gradient(const step_graph::Graph& graph,const step_graph::Dataflow& flow,
                       const step_graph::Read& grad,WrittenRows&& written_rows) {
  if (ready_image(grad)) return true;
  if (!grad.producer) return false;
  const size_t clone=*grad.producer;
  const auto& node=graph.at(clone);
  if (node.op!="aten::clone." || node.args.size()!=2) return false;
  const auto& format=node.args[1];
  if (format.kind!=step_graph::Value::None &&
      (format.kind!=step_graph::Value::Scalar || (format.num!=0 && format.num!=1))) return false;
  const auto* old=flow.read(clone,0);
  const auto* output=flow.output_write(grad);
  if (!old || !old->producer || *old->producer>=clone || !output ||
      !std::holds_alternative<step_graph::Output>(output->origin) || old->view.sid==grad.view.sid) return false;
  const auto* image=written_rows(*old->producer);
  if (!image || !same_image(grad.view,*image) || !channel_writes::whole_reshape(old->view,*image)) return false;
  auto raster=*image;
  raster.sid=grad.view.sid;
  return channel_writes::whole_reshape(output->view,raster);
}
} // namespace threshold_backward_rows
