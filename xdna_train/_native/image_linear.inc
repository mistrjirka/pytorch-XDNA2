// Public logical image-root operation. Admission/layout authority is separate
// from engine matrices; CPU implementation is only the ordinary unselected
// fallback, never a selected COMMON prefix or internal value bridge.
image_linear::Plan image_linear_operation(const at::Tensor& input,const std::optional<at::Tensor>& other,
    const std::optional<at::Tensor>& bias,c10::IntArrayRef shape,int64_t outputs,int64_t direction) {
  TORCH_CHECK(shape.size()==4 && direction>=0 && direction<=3,"invalid logical image Linear geometry");
  image_linear::Plan plan{{{shape[0],shape[1],shape[2],shape[3]},outputs},image_linear::Direction(direction),bool(bias)};
  const auto whole=[&](const at::Tensor& tensor) {
    return tensor.device()==input.device() && tensor.scalar_type()==at::kBFloat16 && tensor.is_contiguous() &&
        !tensor.storage_offset() && !tensor.is_neg() && !tensor.is_conj();
  };
  TORCH_CHECK(whole(input),"image Linear requires a canonical whole BF16 input");
  const std::vector<int64_t> compact{shape[0],outputs,1,1},image(shape.begin(),shape.end());
  TORCH_CHECK(input.sizes()==c10::IntArrayRef(direction==0?image:compact),"image Linear input differs from its declared root");
  if(direction<3) {
    TORCH_CHECK(other && whole(*other),"image Linear requires its original whole BF16 operand");
    const std::vector<int64_t> expected=direction==2?image:std::vector<int64_t>{outputs,plan.root.columns.logical_columns()};
    TORCH_CHECK(other->sizes()==c10::IntArrayRef(expected),"image Linear operand differs from independently declared geometry");
  } else TORCH_CHECK(!other,"bias gradient has no coefficient value input");
  if(bias)TORCH_CHECK(direction==0 && whole(*bias) && bias->dim()==1 && bias->size(0)==outputs,
      "image Linear bias differs from its declared logical BF16 vector");
  return plan;
}
std::vector<int64_t> image_linear_shape(const image_linear::Plan& plan) {
  const auto& root=plan.root;
  if(plan.direction==image_linear::Direction::Forward)return {root.image[0],root.outputs,1,1};
  if(plan.direction==image_linear::Direction::InputGradient)return {root.image.begin(),root.image.end()};
  if(plan.direction==image_linear::Direction::WeightGradient)return {root.outputs,root.columns.logical_columns()};
  return {root.outputs};
}
at::Tensor image_linear_meta(const at::Tensor& input,const std::optional<at::Tensor>& other,
    const std::optional<at::Tensor>& bias,c10::IntArrayRef shape,int64_t outputs,int64_t direction) {
  const auto operation=image_linear_operation(input,other,bias,shape,outputs,direction);
  return at::empty(image_linear_shape(operation),input.options().device(at::kMeta));
}
at::Tensor image_linear_xdna(const at::Tensor& input,const std::optional<at::Tensor>& other,
    const std::optional<at::Tensor>& bias,c10::IntArrayRef shape,int64_t outputs,int64_t direction) {
  const auto operation=image_linear_operation(input,other,bias,shape,outputs,direction);
  ScopedMappedCpu phase("image_linear.cpu_mapped");
  ensure_host_current(input);if(other)ensure_host_current(*other);if(bias)ensure_host_current(*bias);
  const auto x=cpu_alias(input);at::Tensor result;
  if(direction==0) {
    const auto left=x.reshape({shape[0],operation.root.columns.logical_columns()}),right=cpu_alias(*other).transpose(0,1);
    result=bias?at::addmm(cpu_alias(*bias),left,right):at::matmul(left,right);
  } else if(direction==1)result=at::matmul(x.reshape({shape[0],outputs}),cpu_alias(*other));
  else if(direction==2)result=at::matmul(x.reshape({shape[0],outputs}).transpose(0,1),
      cpu_alias(*other).reshape({shape[0],operation.root.columns.logical_columns()}));
  else result=x.reshape({shape[0],outputs}).sum(0);
  return adopt_or_copy(result.reshape(image_linear_shape(operation)));
}
