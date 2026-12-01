"""Adam and weight-packing stages on their shared state data path."""
from kernel_declarations import KernelSpec, declare_kernels
from core_stages import CoreStage


def declare_adam_kernels(source, types, include, *, native_pack=True):
    flags = ("-Oz", "-I{include}",)
    specs = (
        KernelSpec("adam_chunk", ("state", "output", "params"), flags + ("-DADAM_ONLY",)),
        KernelSpec("adam_params", ("state", "params"), flags + ("-DPARAMS_ONLY",)),
    )
    if native_pack:
        specs += (KernelSpec("pack_half", ("state", "output", "i32"), flags + ("-DPACK_ONLY",)),)
    return declare_kernels(source, types, {"include": include}, specs, shared=True)


def adam_stages(in_state, out_state, kernels, params):
    # The same handles are intentional: creating a second consumer would
    # change routing and allocate another FIFO rather than reuse its storage.
    return (
        CoreStage("adam", (in_state, out_state, kernels["adam_chunk"], kernels["adam_params"], params),
                  (0,), emit_adam),
        CoreStage("pack", (in_state, out_state, kernels["pack_half"]), (1, 2), emit_pack),
    )


def emit_adam(in_state, out_state, step, load_params, params, rounds):
    from aie.iron.controlflow import range_

    state = in_state.acquire(1)
    load_params(state, params)
    in_state.release(1)
    for _ in range_(rounds):
        state = in_state.acquire(1)
        output = out_state.acquire(1)
        step(state, output, params)
        in_state.release(1)
        out_state.release(1)


# RTP word 2: explicit shared-image dispatch without an Adam scalar frame.
PACK_ONLY = -4


def emit_shared_adam(in_state, out_state, step, load_params, params, rounds, dispatch_kind):
    from aie.dialects import arith, scf
    from aie.ir import InsertionPoint, IntegerType

    # Legacy updates own a scalar frame even when their round count is zero.
    pack_only = arith.constant(IntegerType.get_signless(32), PACK_ONLY)
    update = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, dispatch_kind, pack_only))
    with InsertionPoint(update.then_block):
        emit_adam(in_state, out_state, step, load_params, params, rounds)
        scf.yield_([])


def emit_pack(in_state, out_state, pack, forward_rounds, backward_rounds, *, forward_mode=0):
    from aie.iron.controlflow import range_

    # The runtime drains all updated state before supplying pack inputs.
    # That full-tensor barrier is still required with a shared worker.
    for _ in range_(forward_rounds):
        state = in_state.acquire(1)
        output = out_state.acquire(1)
        pack(state, output, forward_mode)
        in_state.release(1)
        out_state.release(1)
    for _ in range_(backward_rounds):
        state = in_state.acquire(1)
        output = out_state.acquire(1)
        pack(state, output, 1)
        in_state.release(1)
        out_state.release(1)
