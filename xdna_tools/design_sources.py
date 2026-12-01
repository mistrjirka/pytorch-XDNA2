"""Source dependencies of compiler entry points, without importing their runtimes."""
from pathlib import Path


# Keep the old entry-point/kernel ordering for families without extracted
# modules, so unrelated design caches stay valid. Add every transitive local
# import here: omitting one can run new instruction streams on stale code.
_DESIGN_MODULES = {
    "conv3x3w": ("dma_tasks.py", "engine_catalogue.py", "kernel_declarations.py", "program_build.py",
                 "program_resources.py", "window_dataflow.py", "window_fragments.py", "window_kernels.py",
                 "window_program.py", "window_worker.py", "window_taps.py", "bn_affine_packet.h"),
    "conv3x3w_dw": ("core_stages.py", "dw_engine.py", "kernel_declarations.py", "program_build.py", "program_resources.py"),
    "adam": ("adam_engine.py", "core_stages.py", "kernel_declarations.py", "program_build.py", "program_resources.py"),
}


for _family, _modules in _DESIGN_MODULES.items():
    _DESIGN_MODULES[_family] = tuple(dict.fromkeys((*_modules, "program_catalogue.py", "engine_catalogue.py")))


# Programs without a kernel file of their own list every source.
_PROGRAM_SOURCES = {
    "window_shared": ("conv3x3w.py", "conv3x3w_kernel.cc", *_DESIGN_MODULES["conv3x3w"],
                      "arena_port.py", "broadcast_split_dataflow.py", "dma_program.py", "dma_resources.py",
                      "split_transfers.py", "stage_storage.py", "window_stage.py", "stage_barriers.py", "window_stream.py", "window_pool_raster.py",
                      "window_sigmoid_replay.py",
                      # Tagged output exports, loaded when a selection requests them.
                      "window_output.py", "window_output_control.cc", "unary_fragments.py", "unary_export_kernel.cc",
                      "unary_math.h", "unary_bits.h", "sigmoid_backward_vector.h", "halfword_leaky_vector.h", "unary_tile_geometry.h", "channel_reduction.h", "channel_reduction_bits.h", "log_sigmoid.h", "log_sigmoid_backward.h", "log_sigmoid_gradient_bits.h", "channel_placement.h", "../_native/unary_export_packet.h"),
    "weight_update": ("adam.py", "adam_engine.py", "adam_kernel.cc", "weight_quantize16.h", "arena_port.py", "broadcast_split_dataflow.py",
                      "conv3x3w_dw.py", "conv3x3w_dw_kernel.cc", "core_stages.py", "dma_program.py",
                      "dma_resources.py", "dw_engine.py", "kernel_declarations.py", "program_build.py",
                      "program_resources.py", "split_transfers.py", "stage_storage.py", "program_catalogue.py", "engine_catalogue.py"),
}

# The generic image can contain any registered engine. Source identity and
# stream ABI include the complete adapter/compiler dependency set.
_PROGRAM_SOURCES["shared_program"] = tuple(dict.fromkeys((
    "shared_engines.py", "program_catalogue.py", "program_streams.py", "spatial_window.py", "spatial_dw.py", "dw_spatial_kernel.cc", "dilated_dw.py", "dilated_dw_kernel.cc", "grouped_spatial.py", "grouped_spatial_kernel.cc", "depthwise_partial_combine.cc", "depthwise_partial_order.h", "dw_flat_output.py", "raw_flat_copy.py", "state_parameter_input.py", "state_gradient_input.py", "state_input_copy.py", "row_copy.py", "flat_weight_pack.py", "mapped_weight_pack.py", "parameter_pack.py", "state_rows.py", "row_gradient.py", "field_gradient.py", "bf16_gradient.py", "raw_gradient.py", "image_linear_transport.py", "gradient_norm.py", "gradient_norm_bits.h", "fp32_bf16_bits.h", "pack_flat_kernel.cc", "program_outcome.py", "window_shared.py", *_PROGRAM_SOURCES["window_shared"],
    "dense_state_order.py", "dense_state_ingress.py", "dense_state_ingress_kernel.cc",
    "halfword_copy.py", "halfword_copy_kernel.cc", "halfword_leaky_vector.h", "halfword_bits.h", "affine_word_copy.py",
    "adaptive_pool_stream_bits.h", "adaptive_pool_sweep.h", "adaptive_pool_sweep.py", "copy_engine.py", "dma_zero.py", "halfword_copy_rows.py", "halfword_raster_rows.py",
    "dw_logical_words.h", "dw_logical_project.py", "dw_logical_project_kernel.cc",
    "compact_phase_split.py", "compact_phase_split_kernel.cc", "dw_pointwise_bits.h", "dw_pointwise_kernel.cc",
    "dense_sample_order.py", "dense_sample_fold.py", "dense_sample_fold_kernel.cc", "dense_sample_stream.py",
    "dense_sample_stream_kernel.cc", "dense_weight_pack.py", "dense_adam_fused.py", "conv_adam_fused.py", "conv4_adam_fused.py", "dense_window_layout.py",
    "dense_window_stream.py", "dense_window_worker.py", "float_bn.py",
    "loss_reduce_bits.h", "loss_reduce_stream.py", "gradient_norm_leaf.h",
    # adaptive_pool_bits.h is also a pack_flat_kernel dependency: raw Linear
    # bias is added in FP32 before the single BF16 narrowing.
    "adaptive_pool.py", "adaptive_pool_kernel.cc", "adaptive_pool_bits.h", "float_loss_bits.h", "exact_float_bits.h",
    "column_workers.py", "column_bias_nchw.py", "column_bias_ordered.py", "column_bias_raster.py",
    "float_loss.py", "float_bf16_rows.py", "float_loss_kernel.cc", "float_elementwise_kernel.cc", "float_sigmoid_kernel.cc", "float_bn_kernel.cc", "float_loss_frame.h", "bn_stats_bits.h", "bn_running_blend_bits.h",
    "bf16_sigmoid_bits.h", "max_pool_stripe.py", "max_pool_stripe_dma.py", "max_pool_stripe_transport.py", "max_pool_stripe_rows.py",
    "max_pool_stripe_kernel.cc", "max_pool_stripe_forward.cc", "max_pool_stripe_backward.cc",
    "max_pool_stripe_kernel_impl.h",
    "max_pool_stripe.h", "bn_affine_packet.h",
    "float_ce.py", "float_ce_kernel.cc", "float_ce_frame.h",
    "float_ce_sweeps.py", "float_ce_nll.py", "float_ce_nll_rows.h", "float_ce_nll_sideband.h",
    "weight_update.py", *_PROGRAM_SOURCES["weight_update"])))


def design_sources(directory: Path, name: str) -> tuple[Path, ...]:
    if name in _PROGRAM_SOURCES:
        return tuple(directory / source for source in (f"{name}.py", *_PROGRAM_SOURCES[name]))
    return tuple(directory / source for source in
                 (f"{name}.py", f"{name}_kernel.cc", *_DESIGN_MODULES.get(name, ())))


def program_source_identity(directory: Path) -> str:
    """One source/toolchain identity for native requests and compiler results."""
    import hashlib
    from .toolchain import toolchain_id

    digest = hashlib.sha256(toolchain_id().encode())
    for path in design_sources(directory, "shared_program"):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]
