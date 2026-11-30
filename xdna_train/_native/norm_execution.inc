// Scalar reductions are ordinary prepared submissions in the whole-step plan.
// No graph flush, image choice or producer-read authority is introduced here.
#include "gradient_norm.h"
#include "loss_reduce_stream.h"
#include "logical_norm_read.h"

namespace norm_exec {
using namespace chain_exec;
const ExecutorContract contract{"gradient norm", "npu_norm.metadata", "npu_norm.prepare", "npu_norm",
                               [] { return true; }};
struct Exec final : ExecBase {
  size_t index;
  step_graph::Read read;
  int64_t values=0;
  std::optional<size_t> logical_output;
  std::optional<state_field_view::View> raw_view;
  std::vector<std::shared_ptr<Conv3x3wPacked>> buffers;
  WeightUpdateOwners owners;
  std::shared_ptr<Conv3x3wPacked> final;

  Exec(size_t node,const std::vector<std::shared_ptr<DeferredNode>>& order,
       std::shared_ptr<const step_graph::Dataflow> flow)
      :ExecBase(order,1,norm_exec::contract,std::move(flow)),index(node) {}
  void declare_values(row_declarations::Table&) const override {}
  bool prepare_metadata() override {
    const auto* declared=provenance->read(index,0);
    if(!declared || !declared->argument.elements.empty() || declared->view.dtype!="BFloat16" || !declared->view.xdna)
      return skip("norm needs its declared BF16 operand");
    read=*declared;
    values=1;
    for(const auto size:read.view.sizes) {
      if(size<0 || (size && values>INT64_MAX/size)) return skip("norm extent exceeds checked arithmetic");
      values*=size;
    }
    // Empty reductions have no tensor data and keep the ordinary scalar
    // fallback's validation/zero behavior. There is no device source to claim.
    if(!values)return false;
    if(values>INT32_MAX)return skip("norm count exceeds the streaming RTP");
    (void)adam_layout::layout_product((values-1)/adam_layout::kChunk+1,adam_layout::kInObj*2);
    if(read.producer) {
      if(*read.producer>=index)return skip("norm source is not before its read event");
      const auto& producer=*order.at(*read.producer);
      if(const auto slot=provenance->output(read);slot && producer.logical_bf16_outputs.count(*slot)) {
        const auto* root=provenance->output_write(read);
        if(root && logical_norm_read::range(read.view,root->view))logical_output=slot;
      }
      const auto* lowering=step_plan::catalogue().find(producer.op.schema().name()+"."+producer.op.schema().overload_name());
      if(!logical_output && lowering && !lowering->deferred_batch.empty() && producer.dw_recipe &&
         lowering->deferred_output && provenance->output(read)==lowering->deferred_output) {
        // A compatible contiguous range requests the producer's flat BF16
        // drain before preparation. Do not substitute the tiled raw gather
        // for a view that has no such directly readable publication.
        return skip("norm needs a directly readable logical BF16 dW output");
      }
    }
    // Non-affine legacy layouts may still require a prepared device gather.
    if(!logical_output)program_stages.emplace_back(program_stream::catalogue().select("parameter_pack",std::nullopt).needs,true);
    program_stages.emplace_back(program_stream::catalogue().select_handler("float_reduce","norm").needs);
    return true;
  }
  void append_raw(const adam_engine::RawDwOperand& operand,const raw_gradient_layout::Source& root,
                  const at::Tensor& tensor,const std::shared_ptr<Conv3x3wPacked>& destination) {
    const auto& raw=adam_engine::complete_raw_dw_read(operand);
    TORCH_CHECK(raw.buffer && raw.offset<=raw.buffer->bytes && root.bytes()<=raw.buffer->bytes-raw.offset,
                "norm raw source slice exceeds its immutable owner");
    const bf16_gradient::ReadSource<raw_gradient_layout::Source> source{root,raw_view};
    const size_t tiles=(size_t(values)+255)/256;
    auto staging=adam_engine::own_buffer(32*256*4);
    auto workspace=adam_engine::own_buffer(33*state_rows::kInputWords*2);
    for(size_t first=0;first<tiles;first+=32) {
      gradient_norm::RawWindow window{source,first,std::min<size_t>(32,tiles-first)};
      auto headers=adam_engine::own_buffer(window.controls.size()*2);
      std::memcpy(headers->ptr,window.controls.data(),window.controls.size()*2);sync(headers);
      const auto dest=window.target_view();
      for(const auto& phase:window.phases()) {
        const auto input=window.source_view(phase);
        TORCH_CHECK(input.offset<=root.bytes() && input.bytes<=root.bytes()-input.offset &&
                    dest.offset<=destination->bytes && dest.bytes<=destination->bytes-dest.offset &&
                    adam_engine::raw_dw_operand_current(operand) && tensor_view_matches(tensor,read.view),
                    "norm raw source/version or private destination changed before binding");
        const auto selected=window.stream(phase);
        stream.push_back({"parameter_pack",program_stream::catalogue().submission_key("parameter_pack",selected.first),selected.second,{}});
        targets.push_back({{0,{{raw.buffer->bo,raw.offset+input.offset}}},{1,{{headers->bo,0}}},
                           {2,{{staging->bo,0},{destination->bo,dest.offset}}},{3,{{workspace->bo,0}}}});
      }
      buffers.push_back(std::move(headers));
    }
    buffers.push_back(std::move(staging));buffers.push_back(std::move(workspace));buffers.push_back(raw.buffer);
  }
  bool run() override {
    execution_pipeline::CostScope cost_scope(contract.prepare_label);
    TORCH_CHECK(read_event && *read_event==index,"norm ran outside its declared read event");
    auto& node=*order.at(index);
    torch::jit::Stack arguments;
    if(!node_arguments(node,arguments))return false;
    const auto& tensor=adam_engine::tensor_argument_at(read.argument,arguments,0);
    TORCH_CHECK(tensor_view_matches(tensor,read.view),"norm operand changed after declaration");
    if(tensor.is_neg() || tensor.is_conj())return false;
    struct ScalarTarget { at::Tensor tensor; XdnaAllocation* allocation; allocation_version::Stamp stamp; };
    std::optional<ScalarTarget> output;
    if(node.out_meta.at(0).alias_arg>=0) {
      const auto alias=size_t(node.out_meta.at(0).alias_arg);
      const auto* declared=provenance->read(index,alias);
      if(alias!=5 || alias>=arguments.size() || !arguments[alias].isTensor() || !declared)return false;
      const auto& target=arguments[alias].toTensor();
      auto* allocation=is_xdna(target)?xdna_allocation_of(target.storage().unsafeGetStorageImpl()):nullptr;
      if(!allocation || target.is_neg() || target.is_conj() || !tensor_view_matches(target,declared->view) ||
         !gradient_norm::whole_scalar_output(prepared_output_view(target),target.storage().nbytes(),allocation->bytes))
        return skip("norm out is not its whole declared scalar storage");
      output=ScalarTarget{target,allocation,allocation_stamp(*allocation)};
    }
    if(read.producer)TORCH_CHECK(order.at(*read.producer)->done,"norm reached its event before original producer registration");
    std::shared_ptr<Conv3x3wPacked> input;
    size_t offset=0;
    int source_field=0;
    if(logical_output) {
      const size_t producer=*read.producer;
      const auto* publication=logical_dw_output(*order.at(producer),producer,*logical_output,tensor);
      const auto* expected=provenance->output_write(read);
      if(!publication || !expected || !row_declarations::same_view(expected->view,publication->view))
        return skip("norm lost its stamped logical BF16 dW output");
      const auto slice=logical_norm_read::range(read.view,expected->view);
      if(!slice || !publication->owner || !publication->owner->bo ||
         !logical_norm_read::fits(*slice,publication->owner->bytes,publication->offset,publication->bytes))
        return skip("norm logical dW source does not own the final DMA word");
      input=publication->owner;
      offset=publication->offset+slice->offset;
    } else {
    auto field=adam_engine::gradient_field_input(tensor);
    auto rows=!field?adam_engine::row_gradient_input(tensor):std::nullopt;
    if(!field && !rows)return skip("norm source has no completed device row/field owner");
    const size_t chunks=(size_t(values)-1)/adam_layout::kChunk+1;
    const size_t state_chunk=adam_layout::kInObj*2;
    source_field=1;
    if(field && !field->view && std::holds_alternative<state_fields::Flat>(field->source->order)) {
      const auto& source=*field->source;
      input=source.state;offset=size_t(source.first)*state_chunk;source_field=1+int(source.field);
    } else {
      input=adam_engine::own_buffer(chunks*state_chunk);
      const auto program=selected_kernels.at(0);
      if(field) {
        const auto& source=*field->source;
        const bf16_gradient::ReadSource<field_gradient_layout::Source> layout{{source.values,source.field,source.order},field->view};
        adam_engine::append_gradient_gather_input(layout,*source.state,size_t(source.first)*state_chunk,
            source.stamp,tensor,state_fields::Flat{},0,values,input,program,stream,targets,owners,buffers,state_fields::Field::Parameter);
      } else {
        adam_engine::append_gradient_gather_input(rows->source,*rows->rows->npu,0,rows->stamp,tensor,state_fields::Flat{},
            0,values,input,program,stream,targets,owners,buffers,state_fields::Field::Parameter);
      }
    }
    TORCH_CHECK(offset<=input->bytes && chunks*state_chunk<=input->bytes-offset,
                "streaming norm source exceeds its immutable allocation");
    }
    buffers.push_back(input);
    using K=loss_reduce_stream::Kind;
    const loss_reduce_stream::Plan reduction(values,values==1?K::Singleton:K::Norm,source_field);
    final=adam_engine::own_buffer(128);
    const auto& catalogue=program_stream::catalogue();
    stream.push_back({"float_reduce",catalogue.submission_key("float_reduce",reduction.key()),reduction.args(),{}});
    targets.push_back({{0,{{input->bo,offset}}},{2,{{final->bo,0}}}});
    scratch=acquire_npu_out(kScratchBytes);
    if(!load_selected_stream(0))return false;
    dispatch();
    // Scalar-only host boundary. In particular, never sync the private
    // BF16 image or any array of partials; even the final BO is read by word.
    auto* scalar=final->sub(0,sizeof(float));
    float sum=0;
    TORCH_CHECK(shim_bo_sync_from_device(scalar)==0 && shim_bo_read(scalar,&sum,sizeof(sum),0)==0,
                "failed to read final gradient-norm scalar: ",shim_last_error());
    const float result=values==1?sum:std::sqrt(sum);
    if(output) {
      // Same original-event publication protocol as prepared writes, narrowed
      // to an entire 0D scalar allocation. Never retag a sliced parent field.
      const auto recheck=[](const ScalarTarget& target) {
        auto* allocation=xdna_allocation_of(target.tensor.storage().unsafeGetStorageImpl());
        TORCH_CHECK(allocation && allocation==target.allocation && allocation_matches(target.stamp,*allocation) &&
                    !target.tensor.is_neg() && !target.tensor.is_conj() &&
                    gradient_norm::whole_scalar_output(prepared_output_view(target.tensor),target.tensor.storage().nbytes(),allocation->bytes),
                    "norm scalar out changed before its write event");
      };
      std::vector<float> scalars{result};
      prepared_results::publish_at_event(scalars,
          [&](size_t,const float&) {recheck(*output);return *output;},
          [&](ScalarTarget& target) {
            recheck(target);wait_pending_host_write(target.allocation);recheck(target);
            materialize_dependents(target.allocation);
          },recheck,
          [&](ScalarTarget& target,float value) {
            *cpu_alias_unchecked(target.tensor).data_ptr<c10::BFloat16>()=c10::BFloat16(value);
            mark_host_dirty(target.tensor);
          });
      finish_node(node,{});
    } else {
      std::vector<at::Tensor> outputs;
      outputs.push_back(host_result(node.out_meta.at(0),&result)); // BF16 rounds before global norm
      finish_node(node,std::move(outputs));
    }
    return true;
  }
};
inline std::unique_ptr<ExecBase> prepare(size_t node,const std::vector<std::shared_ptr<DeferredNode>>& order,
                                      std::shared_ptr<const step_graph::Dataflow> provenance) {
  return chain_exec::prepare<Exec>(contract,node,order,std::move(provenance));
}
} // namespace norm_exec
