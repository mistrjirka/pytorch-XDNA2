// Included in torch_xdna_device.cpp after node_arguments and graph capture.
step_graph::Tensor prepared_output_view(const at::Tensor& tensor) {
  return {0, tensor.sizes().vec(), tensor.strides().vec(), tensor.storage_offset(),
          c10::toString(tensor.scalar_type()), is_xdna(tensor), false};
}

std::shared_ptr<RowWriteVersion> declare_row_write_version(DeferredNode& node, size_t graph_node,
    const step_graph::Argument& argument, const step_graph::Tensor& view,
    RowWriteVersion::Basis basis = RowWriteVersion::Zero{}) {
  TORCH_CHECK(!node.done && !node.optimizer && channel_writes::dense_planes(view) &&
              step_graph::contiguous(view) && view.offset == 0,
              "XDNA row write version: invalid writer or full view");
  const auto* rows = std::get_if<RowWriteVersion::Rows>(&basis);
  TORCH_CHECK(!rows || channel_writes::channel_offset(rows->part, view),
              "XDNA row write version: invalid written slice");
  if (const auto& previous = node.row_write_version) {
    TORCH_CHECK(previous->node == graph_node && previous->sequence == node.seq &&
                channel_writes::same_argument(previous->argument, argument) &&
                channel_writes::same_view(previous->view, view) && previous->basis.index() == basis.index() &&
                (!rows || channel_writes::same_view(previous->written_view(), rows->part)),
                "XDNA row write version: conflicting declaration for one writer");
    return previous;
  }
  auto result = std::make_shared<RowWriteVersion>(RowWriteVersion{
      graph_node, node.seq, argument, view, std::nullopt, std::move(basis)});
  node.row_write_version = result;
  return result;
}

struct RowWriteTarget { std::shared_ptr<RowWriteVersion> version; at::Tensor tensor; };
std::optional<RowWriteTarget> prepare_row_write_version(DeferredNode& node, const torch::jit::Stack& stack) {
  const auto& version = node.row_write_version;
  if (!version) return std::nullopt;
  TORCH_CHECK(version->sequence == node.seq && !version->completed, "XDNA row write version: writer was reused");
  const auto& tensor = adam_engine::tensor_argument_at(version->argument, stack, 0);
  auto* allocation = is_xdna(tensor) ? xdna_allocation_of(tensor.storage().unsafeGetStorageImpl()) : nullptr;
  TORCH_CHECK(allocation && !tensor.is_neg() && !tensor.is_conj() && tensor_view_matches(tensor, version->written_view()) &&
              prepared_results::whole_alias(version->view, version->view, tensor.storage().nbytes(), allocation->bytes),
              "XDNA row write version: destination is not the declared whole storage");
  return RowWriteTarget{version, tensor};
}

void complete_row_write_version(DeferredNode& node, const std::optional<RowWriteTarget>& target) {
  if (!target) {
    TORCH_CHECK(!node.row_write_version, "XDNA row write version: declaration arrived after its writer started");
    return;
  }
  const auto& version = target->version;
  auto* allocation = xdna_allocation_of(target->tensor.storage().unsafeGetStorageImpl());
  TORCH_CHECK(version == node.row_write_version && !version->completed && version->sequence == node.seq && allocation &&
              !target->tensor.is_neg() && !target->tensor.is_conj() && tensor_view_matches(target->tensor, version->written_view()) &&
              prepared_results::whole_alias(version->view, version->view, target->tensor.storage().nbytes(), allocation->bytes),
              "XDNA row write version: destination changed during its writer");
  RowWriteVersion::Completed completed{target->tensor.storage().getWeakStorageImpl(), allocation_stamp(*allocation)};
  static_assert(std::is_nothrow_move_assignable_v<std::optional<RowWriteVersion::Completed>>);
  version->completed = std::move(completed);
  node.row_write_version.reset();
}

void discard_row_write_version(DeferredNode& node) {
  if (node.row_write_version) node.row_write_version->completed.reset();
  node.row_write_version.reset();
}

bool whole_copy_target_matches(const row_initialization::CopyWrite& copy,const at::Tensor& target) {
  const auto* whole=copy.whole_target();
  auto* allocation=is_xdna(target) ? xdna_allocation_of(target.storage().unsafeGetStorageImpl()) : nullptr;
  return whole && allocation && !target.is_neg() && !target.is_conj() &&
      (channel_writes::same_view(whole->view,copy.value.view) ||
       channel_writes::whole_reshape(whole->view,copy.value.view)) && tensor_view_matches(target,whole->view) &&
      prepared_results::whole_reshape_alias(copy.value.view,prepared_output_view(target),target.storage().nbytes(),allocation->bytes);
}

struct GraphWriteOrigin {
  size_t node;
  uint64_t sequence;
  std::optional<size_t> output;
};
struct PreparedPreviousWrite {
  const step_graph::Tensor* view;
  const step_graph::Tensor* written;
  const RowWriteVersion::Completed* completed;
  std::variant<GraphWriteOrigin,row_declarations::Boundary> origin;
  bool zero;
};
std::optional<PreparedPreviousWrite> inspect_prepared_write(const PreparedWriteVersion& version) {
  return std::visit([](const auto& value) -> std::optional<PreparedPreviousWrite> {
    if constexpr(std::is_same_v<std::decay_t<decltype(value)>,std::shared_ptr<const RowWriteVersion>>) {
      if (!value) return std::nullopt;
      return PreparedPreviousWrite{&value->view,&value->written_view(),value->completed ? &*value->completed : nullptr,
          GraphWriteOrigin{value->node,value->sequence,std::nullopt},std::holds_alternative<RowWriteVersion::Zero>(value->basis)};
    } else if constexpr(std::is_same_v<std::decay_t<decltype(value)>,PublishedWriteVersion>) {
      return PreparedPreviousWrite{&value.view,&value.view,&value.completed,
          GraphWriteOrigin{value.node,value.sequence,value.output.index},false};
    } else {
      return PreparedPreviousWrite{&value.view,&value.view,&value.completed,value.source,false};
    }
  },version);
}
bool prepared_alias_matches(const PreparedNodeResults::Rows& rows, const at::Tensor& tensor, XdnaAllocation& allocation) {
  if (const auto* whole=std::get_if<PreparedNodeResults::Whole>(&rows.scope))
    return (!whole->written || tensor_view_matches(tensor,*whole->written)) &&
        (!whole->allocation || (whole->allocation->lock() && whole->allocation->lock() == allocation.identity)) &&
        (whole->written ? prepared_results::whole_reshape_alias(rows.view,prepared_output_view(tensor),tensor.storage().nbytes(),allocation.bytes)
                        : prepared_results::whole_alias(rows.view,prepared_output_view(tensor),tensor.storage().nbytes(),allocation.bytes));
  const auto& scope = std::get<PreparedNodeResults::WriteBased>(rows.scope);
  const auto previous=inspect_prepared_write(scope.previous);
  if (!previous || !previous->completed || !channel_writes::channel_offset(scope.part, *previous->view) ||
      !tensor_view_matches(tensor, scope.part)) return false;
  const auto owner = previous->completed->storage.lock();
  return owner && owner.get() == tensor.storage().unsafeGetStorageImpl() &&
      allocation_matches(previous->completed->allocation, allocation) &&
      prepared_results::whole_alias(rows.view, *previous->view, tensor.storage().nbytes(), allocation.bytes);
}

// Called only after the producer's completion fence. Staging is not a logical
// write: old readers and storage epochs stay unchanged until execute_node.
void stage_node_results(DeferredNode& node, std::vector<at::Tensor> results) {
  TORCH_CHECK(!node.done && !node.optimizer && !node.prepared_results && !results.empty() && results.size() == node.out_meta.size(),
              "XDNA prepared output: invalid node or result count");
  PreparedNodeResults prepared;
  prepared.values.reserve(results.size());
  for (size_t output = 0; output < results.size(); ++output) {
    auto& result = results[output];
    const auto& meta = node.out_meta[output];
    XdnaAllocation* allocation = nullptr;
    if (result.defined()) {
      TORCH_CHECK(is_xdna(result) && !marker_of(result.storage().unsafeGetStorageImpl()),
                  "XDNA prepared output: result is not an owned XDNA value");
      allocation = xdna_allocation_of(result.storage().unsafeGetStorageImpl());
      TORCH_CHECK(allocation && !allocation->pending_value.load(std::memory_order_acquire),
                  "XDNA prepared output: result is not ready");
      std::lock_guard<std::mutex> guard(allocation->pending_mutex);
      TORCH_CHECK(!allocation->pending_host_write, "XDNA prepared output: result has pending host work");
    }
    if (meta.alias_arg < 0) {
      TORCH_CHECK(result.defined() == meta.defined && (!result.defined() ||
          (is_xdna(result) && result.scalar_type() == meta.dtype && result.sizes().vec() == meta.sizes &&
           result.strides().vec() == meta.strides && !result.is_neg() && !result.is_conj() &&
           !marker_of(result.storage().unsafeGetStorageImpl()))),
          "XDNA prepared output: fresh result does not match its declaration");
      if (result.defined()) {
        const auto* storage = result.storage().unsafeGetStorageImpl();
        for (const auto& write : node.weak_writes)
          for (const auto& view : write.views)
            if (const auto owner = view.storage.lock())
              TORCH_CHECK(owner.get() != storage, "XDNA prepared output: fresh result owns an alias destination");
        for (const auto& returned : node.out_meta)
          if (returned.alias_arg >= 0 && size_t(returned.alias_arg) < node.inputs.size() && node.inputs[size_t(returned.alias_arg)].isTensor()) {
            const auto& target = node.inputs[size_t(returned.alias_arg)].toTensor();
            TORCH_CHECK(!target.defined() || target.storage().unsafeGetStorageImpl() != storage,
                        "XDNA prepared output: fresh result owns an in-place destination");
          }
      }
      prepared.values.emplace_back(std::move(result));
      continue;
    }
    TORCH_CHECK(is_xdna(result) && result.scalar_type() == at::kBFloat16 && result.dim() == 4 &&
                result.is_contiguous() && result.storage_offset() == 0 && !result.is_neg() && !result.is_conj(),
                "XDNA prepared output: alias source is not whole BF16 rows");
    std::shared_ptr<XdnaVirtualValue> snapshot;
    {
      std::lock_guard<std::mutex> guard(allocation->virtual_mutex);
      const auto& value = allocation->virtual_value;
      TORCH_CHECK(value && value->rows && value->rows->buffer && value->rows->npu && value->rows->npu->bo &&
                  value->segments.empty() && value->operands.empty() && value->composite == XdnaVirtualValue::Composite::None &&
                  value->sizes == result.sizes().vec() && value->strides == result.strides().vec() &&
                  value->storage_offset == 0 && value->dtype == result.dtype(),
                  "XDNA prepared output: alias source is not an immutable row value");
      snapshot = std::make_shared<XdnaVirtualValue>(*value);
      snapshot->rows = std::make_shared<XdnaConvRows>(*value->rows);
    }
    prepared.values.emplace_back(PreparedNodeResults::Rows{std::move(snapshot), prepared_output_view(result)});
  }
  node.prepared_results = std::move(prepared);
}

void stage_channel_copy(DeferredNode& node, size_t graph_node, at::Tensor result,
                        const row_initialization::CopyWrite& copy, PreparedWriteVersion previous_version) {
  const auto previous=inspect_prepared_write(previous_version);
  const auto& value=copy.value;
  TORCH_CHECK(previous && !value.assignments.empty() && node.out_meta.size() == 1 && node.out_meta[0].alias_arg >= 0 &&
              channel_writes::same_view(*previous->view, value.view) && tensor_view_matches(result, value.view),
              "XDNA prepared copy: missing full predecessor or copy result");
  const auto& assignment = value.assignments.back();
  if (const auto* ready=copy.ready_target()) {
    const auto* boundary=std::get_if<row_declarations::Boundary>(&previous->origin);
    TORCH_CHECK(boundary && boundary->node==graph_node && boundary->argument==ready->argument.index &&
                ready->argument.elements.empty() && !ready->producer && !ready->view.pending &&
                size_t(node.out_meta[0].alias_arg)==ready->argument.index && value.assignments.size()==1 &&
                !previous->zero && channel_writes::same_view(ready->view,assignment.target) &&
                channel_writes::same_view(*previous->written,value.view),
                "XDNA prepared copy: boundary does not match the original target read");
  } else {
    const auto* origin=std::get_if<GraphWriteOrigin>(&previous->origin);
    const bool first_copy = value.assignments.size() == 1;
    const size_t root=std::visit([](const auto& item){return item.node;},copy.preserved().root);
    const size_t predecessor=first_copy ? root : value.assignments[value.assignments.size()-2].node;
    const auto& predecessor_view=first_copy ? value.view : value.assignments[value.assignments.size()-2].target;
    const auto* output=std::get_if<step_graph::Output>(&copy.preserved().basis.origin);
    const auto* output_root=std::get_if<row_initialization::OutputRoot>(&copy.preserved().root);
    TORCH_CHECK(origin && origin->sequence<node.seq && origin->node<graph_node &&
                origin->node==predecessor && copy.preserved().basis.node==predecessor &&
                (!first_copy || !output_root || (output && output->index==output_root->output)) &&
                !copy.reads_previous_rows()==previous->zero &&
                origin->output==(output ? std::optional<size_t>{output->index} : std::nullopt) &&
                channel_writes::same_view(copy.preserved().basis.view,predecessor_view) &&
                channel_writes::same_view(*previous->written,predecessor_view),
                "XDNA prepared copy: predecessor does not match the ordered assignments");
  }
  const auto first = channel_writes::channel_offset(assignment.target, value.view);
  TORCH_CHECK(assignment.node == graph_node && first && *first == assignment.first &&
              assignment.channels == assignment.target.sizes[1] && assignment.source.view.sizes == assignment.target.sizes &&
              channel_writes::dense_planes(assignment.source.view) && assignment.source.view.sid != value.view.sid &&
              (!assignment.source.producer || *assignment.source.producer < assignment.node),
              "XDNA prepared copy: assignment does not match its write");
  PreparedNodeResults::WriteBased scope{std::move(previous_version), assignment.target};
  static_assert(std::is_nothrow_move_assignable_v<PreparedNodeResults::Scope>);
  std::vector<at::Tensor> results;
  results.push_back(std::move(result));
  stage_node_results(node, std::move(results));
  std::get<PreparedNodeResults::Rows>(node.prepared_results->values[0]).scope = std::move(scope);
}

void publish_prepared_node_results(DeferredNode& node, torch::jit::Stack& stack) {
  TORCH_CHECK(node.prepared_results, "XDNA prepared output: missing results");
  auto prepared = std::move(*node.prepared_results);
  node.prepared_results.reset();
  TORCH_CHECK(prepared.values.size() == node.out_meta.size(), "XDNA prepared output: result count changed");
  struct Target {
    at::Tensor tensor;
    XdnaAllocation* allocation = nullptr;
    std::optional<allocation_version::Stamp> stamp;
    // Points into the local prepared vector, which stays fixed through commit.
    const PreparedNodeResults::Rows* rows = nullptr;
  };
  torch::jit::Stack completed;
  completed.reserve(prepared.values.size());
  std::vector<const c10::StorageImpl*> aliases;
  aliases.reserve(prepared.values.size());
  const auto recheck = [](const Target& target) {
    if (!target.allocation) return;
    auto* allocation = xdna_allocation_of(target.tensor.storage().unsafeGetStorageImpl());
    TORCH_CHECK(allocation == target.allocation && allocation && !target.tensor.is_neg() && !target.tensor.is_conj() &&
                allocation_matches(target.stamp, *allocation) && target.rows &&
                prepared_alias_matches(*target.rows, target.tensor, *allocation),
                "XDNA prepared output: destination changed during its read barrier");
  };
  prepared_results::publish_at_event(prepared.values,
      [&](size_t output, const auto& result) {
        const int alias = node.out_meta[output].alias_arg;
        if (alias < 0) {
          TORCH_CHECK(std::holds_alternative<at::Tensor>(result), "XDNA prepared output: wrong fresh result role");
          return Target{};
        }
        TORCH_CHECK(size_t(alias) < stack.size() && stack[size_t(alias)].isTensor(),
                    "XDNA prepared output: missing alias argument");
        const auto& tensor = stack[size_t(alias)].toTensor();
        const auto* rows = std::get_if<PreparedNodeResults::Rows>(&result);
        TORCH_CHECK(rows && rows->value && is_xdna(tensor) && !tensor.is_neg() && !tensor.is_conj(),
                    "XDNA prepared output: wrong alias result role");
        auto* storage = tensor.storage().unsafeGetStorageImpl();
        auto* allocation = xdna_allocation_of(storage);
        TORCH_CHECK(allocation && prepared_alias_matches(*rows, tensor, *allocation),
                    "XDNA prepared output: alias lacks a current whole-view or zero-based write proof");
        if (rows->preserved) {
          const auto& saved=*rows->preserved;
          const auto& snapshot=saved.snapshot;
          auto* owner=is_xdna(snapshot) ? xdna_allocation_of(snapshot.storage().unsafeGetStorageImpl()) : nullptr;
          const auto value=owner ? virtual_value_peek(snapshot) : nullptr;
          bool pending=false;
          if (owner) {
            std::lock_guard<std::mutex> guard(owner->pending_mutex);
            pending=bool(owner->pending_host_write);
          }
          TORCH_CHECK(owner && owner!=allocation && allocation_matches(saved.stamp,*allocation) &&
                      !snapshot.is_neg() && !snapshot.is_conj() && snapshot.dtype()==tensor.dtype() &&
                      snapshot.sizes()==tensor.sizes() && snapshot.strides()==tensor.strides() && snapshot.storage_offset()==0 &&
                      value && ready_row_value(*value) && !pending && !owner->pending_value.load(std::memory_order_acquire),
                      "XDNA prepared output: old input is not an independent completed whole-root snapshot");
        }
        TORCH_CHECK(std::find(aliases.begin(), aliases.end(), storage) == aliases.end(),
                    "XDNA prepared output: overlapping output destinations");
        aliases.push_back(storage);
        return Target{tensor, allocation, allocation_stamp(*allocation), rows};
      },
      [&](Target& target) {
        if (!target.allocation) return;
        recheck(target);
        if (target.rows->preserved) {
          // A declared input prefix already copied the old whole value. Its
          // immutable rows preserve saved reads without executing the obsolete
          // canonical host reader that this original-event overwrite replaces.
          const auto& saved=*target.rows->preserved;
          TORCH_CHECK(allocation_matches(saved.stamp,*target.allocation),
                      "XDNA prepared output: preserved input changed before its read barrier");
          materialize_dependents(target.allocation,[&](const at::Tensor&) -> SavedSnapshot {return saved.snapshot;});
        } else {
          wait_pending_host_write(target.allocation);
          recheck(target);
          materialize_dependents(target.allocation);
        }
      }, recheck,
      [&](Target& target, auto&& result) {
        if (!target.allocation) {
          completed.emplace_back(std::move(std::get<at::Tensor>(result)));
          return;
        }
        auto& rows = std::get<PreparedNodeResults::Rows>(result);
        // Old readers have been preserved at the event. A completed old host
        // job must not mask the new device rows from subsequent consumers.
        release_pending_host_write(target.allocation);
        {
          std::lock_guard<std::mutex> guard(target.allocation->virtual_mutex);
          target.allocation->virtual_value = std::move(rows.value);
          target.allocation->channel_stats.reset();
          target.allocation->pool_index.reset();
          target.allocation->stem_rows.reset();
          target.allocation->phase_rows.reset();
          target.allocation->pending_value.store(false, std::memory_order_release);
          ++target.allocation->write_epoch;
        }
        retire_observed_device_value(target.allocation);
        completed.emplace_back(std::move(target.tensor));
      });
  stack = std::move(completed);
}
