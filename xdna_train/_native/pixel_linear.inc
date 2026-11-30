// Functional private operations retain original coefficient order. Their
// schemas describe pixel-major activations explicitly, not a fake conv node.
pixel_linear::Matrix pixel_linear_matrix(const at::Tensor& input, const at::Tensor& weight,
                                        int64_t channels, int64_t pixels, bool transpose) {
  TORCH_CHECK(input.dim()==4 && weight.dim()==4 && input.device()==weight.device() &&
              !input.is_neg() && !input.is_conj() && !weight.is_neg() && !weight.is_conj() &&
              input.scalar_type()==weight.scalar_type() &&
              (input.scalar_type()==at::kBFloat16 || input.scalar_type()==at::kFloat),
              "pixel Linear needs matching BF16 or FP32 four-dimensional tensors");
  pixel_linear::Matrix matrix({weight.size(0),weight.size(1),weight.size(2),weight.size(3)},
      pixel_columns::Layout(channels,pixels), transpose?pixel_linear::Direction::Transpose:pixel_linear::Direction::Forward);
  matrix.output_shape({input.size(0),input.size(1),input.size(2),input.size(3)});
  return matrix;
}
at::Tensor pixel_linear_meta(const at::Tensor& input, const at::Tensor& weight, const std::optional<at::Tensor>& bias,
                             int64_t channels, int64_t pixels, bool transpose) {
  const auto matrix=pixel_linear_matrix(input,weight,channels,pixels,transpose);
  TORCH_CHECK(!bias || (!transpose && bias->dim()==1 && bias->size(0)==matrix.output_channels() &&
                         bias->scalar_type()==input.scalar_type()),"pixel Linear bias has incompatible geometry");
  return at::empty({input.size(0),matrix.output_channels(),1,1},input.options().device(at::kMeta));
}
at::Tensor pixel_linear_xdna(const at::Tensor& input, const at::Tensor& weight, const std::optional<at::Tensor>& bias,
                             int64_t channels, int64_t pixels, bool transpose) {
  const auto matrix=pixel_linear_matrix(input,weight,channels,pixels,transpose);
  ensure_host_current(input);ensure_host_current(weight);
  const pixel_linear::Matrix forward({weight.size(0),weight.size(1),1,1},matrix.columns(),pixel_linear::Direction::Forward);
  const auto coefficients=pixel_linear_weight_cpu(cpu_alias(weight),forward).reshape({weight.size(0),matrix.columns().physical_columns()});
  const auto rows=cpu_alias(input).reshape({input.size(0),matrix.input_channels()});
  const auto right=transpose?coefficients:coefficients.transpose(0,1);
  at::Tensor values;
  if (bias) {
    TORCH_CHECK(!transpose && bias->dim()==1 && bias->size(0)==matrix.output_channels() &&
                bias->scalar_type()==input.scalar_type(),"pixel Linear bias has incompatible geometry");
    ensure_host_current(*bias);
    values=at::addmm(cpu_alias(*bias),rows,right);
  } else values=at::matmul(rows,right);
  return adopt_or_copy(values.reshape({input.size(0),matrix.output_channels(),1,1}));
}

pixel_linear::Matrix pixel_gradient_matrix(const at::Tensor& gradient, const at::Tensor& input,
                                          const at::Tensor& weight, int64_t channels, int64_t pixels) {
  auto matrix=pixel_linear_matrix(input,weight,channels,pixels,false);
  TORCH_CHECK(gradient.dim()==4 && gradient.device()==input.device() &&
              !gradient.is_neg() && !gradient.is_conj() && gradient.scalar_type()==input.scalar_type() &&
              gradient.size(0)==input.size(0) && gradient.size(1)==matrix.output_channels() &&
              gradient.size(2)==1 && gradient.size(3)==1,"pixel gradient has incompatible compact rows");
  return matrix;
}
at::Tensor pixel_weight_gradient_meta(const at::Tensor& gradient, const at::Tensor& input,
                                      const at::Tensor& weight, int64_t channels, int64_t pixels) {
  pixel_gradient_matrix(gradient,input,weight,channels,pixels);
  return at::empty(weight.sizes(),weight.options().device(at::kMeta));
}
at::Tensor pixel_weight_gradient_xdna(const at::Tensor& gradient, const at::Tensor& input,
                                      const at::Tensor& weight, int64_t channels, int64_t pixels) {
  const auto matrix=pixel_gradient_matrix(gradient,input,weight,channels,pixels);
  auto& runtime=conv3x3w_dw_runtime_slot();
  auto program=planned_dw_program();
  if (runtime && program && g_npu_mode.load(std::memory_order_relaxed)>1 && input.scalar_type()==at::kBFloat16 &&
      input.is_contiguous() && gradient.is_contiguous() && weight.is_contiguous() &&
      !input.storage_offset() && !gradient.storage_offset() && !weight.storage_offset() &&
      !input.is_neg() && !input.is_conj() && !gradient.is_neg() && !gradient.is_conj()) {
    const dw_operand_geometry::Request request{{input.size(0),input.size(1),1,1},
        {gradient.size(0),gradient.size(1),1,1},{weight.size(0),weight.size(1),1,1},1,0,false};
    const auto* retained=g_lazy_running?dw_execution::pixel_geometry(g_lazy_running->dw_recipe,request,matrix.columns()):nullptr;
    auto declared=retained?std::optional<dw_execution::Pixel>{}:dw_execution::declare_pixel(
        request,matrix.columns(),conv3x3w_strips,program_stream::catalogue());
    if (retained || declared) {
      auto plan=retained?*retained:declared->work.recipe;
      auto input_rows=runtime->prepare_row_inputs(plan,input,gradient);
      runtime->describe_passes(plan);
      auto job=std::make_shared<Conv3x3wDwJob>();
      job->producer=planned_deferred_producer("dw");job->program=std::move(program);
      if (job->producer) g_planned_dw_job_origins.fetch_add(1,std::memory_order_relaxed);
      job->x_rows=std::move(input_rows.input);job->d_rows=std::move(input_rows.gradient);
      runtime->pack_operands({dw_operand(input,job->x_rows),dw_operand(gradient,job->d_rows)},plan,*job);
      auto result=xdna_empty_like_shape(weight.sym_sizes(),weight.scalar_type());
      auto* destination=static_cast<uint16_t*>(cpu_alias(result).data_ptr());
      auto rows=std::make_shared<DeferredDwRows>();
      auto* rt=runtime.get();
      auto computation=std::make_shared<DeferredHostJob>([job,rt]{run_dw_batch(rt,job.get());});
      computation->inputs=deferred_jobs::Known{{{computation->id,job->producer}}};
      auto value=std::make_shared<const RawDwDeviceValue>(computation,rows,
          std::make_shared<const Conv3x3wDwPlan>(plan),
          dw_stream::FlatGradient(weight.size(1),weight.size(0),dw_stream::PixelFlat{matrix.columns()}));
      auto reader=std::make_shared<DeferredHostJob>([value,destination]{
        value->computation->run_or_wait();
        const auto& raw=value->rows->rows();
        TORCH_CHECK(raw.passes==value->plan->passes.size(),"pixel gradient raw pass count changed");
        ScopedMappedCpu unpack("npu_conv3x3w.dw.unpack");
        const auto* source=static_cast<const uint8_t*>(raw.buffer->ptr)+raw.offset;
        const auto& columns=std::get<dw_stream::PixelFlat>(value->gradient.projection).columns;
        for (size_t pass=0;pass<raw.passes;++pass) {
          const auto* values=reinterpret_cast<const float*>(source+pass*XdnaConv3x3wDwRuntime::kPassBytes);
          XdnaConv3x3wDwRuntime::describe_output_pass(*value->plan,pass).for_each_pixel_value(columns,
              [&](int64_t from,int64_t to){destination[to]=c10::BFloat16(values[from]).x;});
        }
      });
      reader->inputs=computation->inputs;reader->value=std::move(value);
      set_pending_host_write(result,reader);
      register_pending_dw({computation,rt,std::move(plan),job,RawDwOutput{std::move(rows)}});
      if (async_dw_enabled()) DeferredJobLauncher::instance().add(computation);
      return result;
    }
  }
  // Only real host readers/fallback need the original channel-major matrix.
  // The weight argument supplies its actual shape, not coefficient data.
  ensure_host_current(input);ensure_host_current(gradient);
  const auto& columns=matrix.columns();
  auto logical=cpu_alias(input).reshape({input.size(0),pixels,columns.physical_columns()/pixels})
      .narrow(2,0,channels).permute({0,2,1}).contiguous().reshape({input.size(0),columns.logical_columns()});
  auto dy=cpu_alias(gradient).reshape({gradient.size(0),gradient.size(1)});
  return adopt_or_copy(at::matmul(dy.transpose(0,1),logical).reshape(weight.sizes()));
}
