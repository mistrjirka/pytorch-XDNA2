#pragma once
#include "step_graph.h"
#include "../_designs/max_pool_stripe.h"
#include <array>
#include <climits>

namespace max_pool_plan {
struct Operation {
  int64_t batch, channels;
  max_pool_stripe::Axis y,x;
  bool backward;
  auto fields() const {return std::array<int64_t,15>{batch,channels,y.input,x.input,y.output,x.output,
      y.kernel,x.kernel,y.stride,x.stride,y.padding,x.padding,y.dilation,x.dilation,backward};}
  auto signature() const {auto f=fields();f.back()=0;return f;}
};
inline bool whole(const step_graph::Tensor& t,const char* dtype) {
  return t.xdna && t.dtype==dtype && t.offset==0 && t.sizes.size()==4 && step_graph::contiguous(t) &&
      std::all_of(t.sizes.begin(),t.sizes.end(),[](auto v){return v>0 && v<=INT_MAX;});
}
inline std::optional<Operation> describe(const step_graph::Node& n,bool back) {
  const size_t base=back?2:1;
  if(n.args.size()!=(back?8:6) || n.out.size()!=(back?1:2) || !n.out[0] ||
      n.out_alias!=std::vector<int>(n.out.size(),-1))return {};
  const auto& input=n.args[back?1:0];
  if(input.kind!=step_graph::Value::Tensor_ || !whole(input.t,"BFloat16") || !whole(*n.out[0],"BFloat16"))return {};
  const auto pair=[&](size_t i)->std::array<int64_t,2> {
    const auto& a=n.args[base+i];
    if(a.kind!=step_graph::Value::Ints || a.ints.empty() || a.ints.size()>2)return {-1,-1};
    return {a.ints[0],a.ints.back()};
  };
  const auto k=pair(0),s=n.args[base+1].kind==step_graph::Value::Ints && n.args[base+1].ints.empty()?k:pair(1);
  const auto p=pair(2),d=pair(3);
  if(n.args[base+4].kind!=step_graph::Value::Bool)return {};
  Operation o{input.t.sizes[0],input.t.sizes[1],{},{},back};
  const auto ceil=n.args[base+4].b;
  for(size_t j=0;j<2;++j) {
    auto& a=j?o.x:o.y;
    if(k[j]<1||s[j]<1||p[j]<0||d[j]<1||k[j]>INT_MAX||s[j]>INT_MAX||p[j]>k[j]/2||d[j]>INT_MAX)return {};
    a={input.t.sizes[j+2],0,k[j],s[j],p[j],d[j]};
    if((k[j]-1)*d[j]+a.input+2*p[j]+s[j]>INT_MAX)return {};
    a.output=max_pool_stripe::output_size(a,ceil);
    if(a.output<1 || a.output>INT_MAX)return {};
  }
  const std::vector<int64_t> pooled{o.batch,o.channels,o.y.output,o.x.output};
  if(back) {
    if(n.args[0].kind!=step_graph::Value::Tensor_ || !whole(n.args[0].t,"BFloat16") || n.args[0].t.sizes!=pooled ||
       n.args[7].kind!=step_graph::Value::Tensor_ || !whole(n.args[7].t,"Long") || n.args[7].t.sizes!=pooled ||
       n.out[0]->sizes!=input.t.sizes)return {};
  } else if((n.out[1] && (!whole(*n.out[1],"Long") || n.out[1]->sizes!=pooled)) || n.out[0]->sizes!=pooled)return {};
  return o;
}
inline bool candidate_raster(const step_graph::Read* read,bool backward) {
  return read && (read->producer || (!read->view.pending &&
      (read->view.row_root_shape==read->view.sizes || (!backward && read->view.ready_relu_mask))));
}
inline bool compact_forward(const Operation& o) {
  const auto alignment=o.x.output%2?4:2;
  return !o.backward && o.channels%alignment==0 && o.x.input%2==0 &&
      o.y.input<=(int64_t(1)<<21)/o.x.input;
}
inline bool fits(const Operation& o) {
  // Use the minimum aligned slab here. The emitter selects the largest
  // width after it knows the physical channel planes. An odd output width
  // requires four lanes to align the packed i64 payload / backward slots.
  const int64_t lanes=o.x.output%2 ? 4 : 2;
  using namespace max_pool_stripe;
  const auto rows=retained_rows(o.y,o.backward);
  const auto ingress=2*(o.backward?o.x.output:o.x.input);
  const auto egress=o.backward?2*o.x.input:10*o.x.output;
  const auto retained=o.backward?10*o.x.output:2*o.x.input;
  // Reject impossible BOs before building grids; divide before multiplying
  // so valid int32 dimensions cannot overflow host size arithmetic here.
  constexpr int64_t port_bytes=int64_t(1)<<30;
  const auto port_fits=[&](int64_t h,int64_t w,int64_t elem) {
    return o.batch<=port_bytes/elem/o.channels/h/w;
  };
  return o.x.input<=1023 && o.x.output<=1023 &&
      port_fits(o.y.input,o.x.input,2) && port_fits(o.y.output,o.x.output,8) &&
      o.batch<=INT_MAX/((o.channels+1)/2) && lanes*ingress<=row_bytes && lanes*egress<=result_bytes &&
      (!o.backward || lanes*8*o.x.output<=index_bytes) && 128+rows*lanes*retained<=carry_bytes &&
      (o.backward || (o.y.output-1)*o.y.stride-o.y.padding+(o.y.kernel-1)*o.y.dilation+1>0);
}
} // namespace max_pool_plan
