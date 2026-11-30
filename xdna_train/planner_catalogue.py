"""The step planner's engine catalogue: which graph ops each engine stage
lowers, and the code fragments a stage adds to its program.

The planner core (torch_xdna_device.cpp step_plan) is generic over these
entries: it dispatches each graph node to the lowering of its op, places the
stage into a submission, and picks the program from the union of fragments.
Constraints that are not plain data (shape rules, the gradient producers an
attached epilogue can follow) are named checks implemented once in C++
beside the loader; an entry references them by name, and the loader rejects
an unknown name. Adding an op with an existing stage kind is a data change
here; a new stage kind or check is engine work in C++.

Engine and fragment names follow the compiler side (`_designs/engine_catalogue.py`,
`_designs/window_program.py`); a test keeps them in step. This module is not
a compiler input, so changing it does not invalidate built programs.
"""
from __future__ import annotations

import json

from ._designs.program_outcome import load_program_candidate, program_requirement

# Program fragments of the window (conv) family, in program-name order.
FRAGMENTS = ("stats", "coef", "epilogue", "phase", "pool", "max")

# One entry per lowering. stages: the stage kinds its check may make (the C++
# executors run them);
# executor: what runs it (EXECUTORS: "fwd" or "bwd": the chain executors,
# "weight_update": the optimizer node itself); needs: fragments
# the stage always adds; check: the named C++ rule that accepts the node and
# fills the stage (its own reasons when it does not); link (optional): the
# argument the stage reads from another stage, the stage kinds that may make
# it, whether that stage must share the submission, the label of its
# reasons (the planner then links and places it generically), and optionally
# the argument whose grid it runs on, a second optional argument (arg2:
# either or both operands may be boundary inputs) and its own reason texts.
LOWERINGS = (
    {"name": "convolution", "ops": ("aten::convolution_overrideable.",), "stages": ("conv",), "executor": "fwd",
     "needs": (), "check": "convolution"},
    # The max mode needs the max fragment; the 2x2 pool run does not (the
    # check reports which).
    {"name": "max_pool", "ops": ("aten::max_pool2d_with_indices.",), "stages": ("pool",), "executor": "fwd",
     "needs": (), "check": "max_pool"},
    {"name": "max_pool_backward", "ops": ("aten::max_pool2d_with_indices_backward.",), "stages": ("epi",),
     "executor": "bwd", "needs": (), "check": "max_pool_backward"},
    # Its statistics are the producing conv's epilogue: that conv must be in
    # the same submission.
    {"name": "batch_norm", "ops": ("aten::native_batch_norm.",), "stages": ("bn",), "executor": "fwd",
     "needs": ("stats", "coef"), "check": "batch_norm",
     # Weight and bias reach the coef stage as optimizer-written fields of
     # its parameter objects (parameter_pack Field), not through the host.
     "coefficient_fields": (1, 2),
     "link": {"arg": 0, "producers": ("conv",), "local": True, "label": "BN"}},
    # tanh / sigmoid / clamp of a conv's output or of a channel range of it:
    # a tagged export of that conv's stream (conv3x3w exports), placed beside
    # the conv. The check links it itself (a channel slice is not a whole
    # stage output) and needs a selected image (the export fragments).
    {"name": "unary", "ops": ("aten::tanh.out", "aten::sigmoid.out", "aten::clamp.out", "aten::abs.out", "aten::sgn.out",
                                "aten::log_sigmoid_forward."),
     "stages": ("unary",),
     "executor": "fwd", "needs": (), "check": "unary", "completed_inputs": (0,) },
    # Per-pixel channel reduction is a tile export, not spatial statistics.
    {"name": "channel_sum", "ops": ("aten::sum.IntList_out",), "stages": ("unary",),
     "executor": "fwd", "needs": (), "check": "channel_sum", "completed_inputs": (0,) },
    {"name": "channel_init", "ops": ("aten::_copy_from.",), "stages": ("layout",),
     "executor": "fwd", "needs": (), "check": "channel_init", "value_dependencies": (0,)},
    {"name": "float_cast", "ops": ("aten::_to_copy.",), "stages": (),
     "executor": "float_loss", "needs": (), "check": "float_cast", "completed_inputs": (0,), "value_dependencies": (0,)},
    {"name": "float_log_softmax", "ops": ("aten::_log_softmax.", "aten::_log_softmax_backward_data."), "stages": (),
     "executor": "float_ce", "needs": (), "check": "float_log_softmax", "completed_inputs": (0, 1)},
    {"name": "float_nll", "ops": ("aten::nll_loss_forward.", "aten::nll_loss_backward."), "stages": (),
     "executor": "float_ce", "needs": (), "check": "float_nll", "completed_inputs": (0, 1, 2, 3, 6)},
    {"name": "float_mse", "ops": ("aten::mse_loss.", "aten::mse_loss_backward."), "stages": (),
     "executor": "float_loss", "needs": (), "check": "float_mse", "completed_inputs": (0, 1, 2)},
    {"name": "pixel_weight_gradient", "ops": ("xdna::_pixel_weight_gradient.",), "stages": ("dw",),
     "executor": "weight_update", "needs": (), "check": "pixel_weight_gradient",
     "deferred_batch": "dw", "deferred_output": 0},
    {"name": "pixel_linear", "ops": ("xdna::_pixel_linear.",), "stages": ("conv",),
     "executor": "fwd", "needs": (), "check": "pixel_linear"},
    {"name": "dense_linear", "ops": ("xdna::_dense_linear.", "xdna::_dense_linear_backward."), "stages": (),
     "executor": "dense_linear", "needs": (), "check": "dense_linear", "completed_inputs": (0, 1, 2, 3)},
    {"name": "image_linear", "ops": ("xdna::_image_linear.",), "stages": (),
     "executor": "image_linear", "needs": (), "check": "image_linear", "completed_inputs": (0, 1, 2)},

    {"name": "fold_pixels", "ops": ("xdna::_fold_pixels.",), "stages": ("fold",),
     "executor": "fwd", "needs": (), "check": "fold_pixels"},
    {"name": "broadcast_pixels", "ops": ("xdna::_broadcast_pixels.out",), "stages": ("broadcast",),
     "executor": "fwd", "needs": (), "check": "broadcast_pixels"},
    {"name": "unfold_pixels", "ops": ("xdna::_unfold_pixels.",), "stages": ("broadcast",),
     "executor": "fwd", "needs": (), "check": "unfold_pixels"},
    {"name": "constant_init", "ops": ("aten::fill_.Scalar", "aten::zero_."), "stages": ("layout",),
     "executor": "fwd", "needs": (), "check": "constant_init"},
    # A sum/combine producer collects the mean's statistics in its own tile.
    # Unary exports need a following reduction pass over their published rows,
    # because exports and statistics cannot share that producer's output tile.
    # sum(x, dtype=float32): the same sums, published as the fp32 total (a
    # flat perceptual loss's per-part sums, flat_parts.inc).
    {"name": "adaptive_average", "ops": ("aten::_adaptive_avg_pool2d.", "aten::_adaptive_avg_pool2d_backward."),
     "stages": (), "executor": "adaptive_pool", "needs": (), "check": "adaptive_average", "completed_inputs": (0,)},
    {"name": "gradient_l2_norm", "ops": ("aten::linalg_vector_norm.", "aten::linalg_vector_norm.out"), "stages": (),
     "executor": "gradient_norm", "needs": (), "check": "scalar_norm", "completed_inputs": (0,)},
    {"name": "mean", "ops": ("aten::mean.", "aten::sum."), "stages": ("mean",), "executor": "fwd", "needs": ("stats",),
     "check": "mean", "completed_inputs": (0,), "link": {"arg": 0, "producers": ("add", "unary"), "local": True, "label": "mean"}},
    # The consumer's prologue applies it: its input is a stage's output. When a
    # dW reads it as X, an add stage (a copy through the activation) writes it.
    {"name": "activation", "ops": ("aten::leaky_relu.", "aten::relu.", "aten::leaky_relu_.", "aten::relu_."),
     "stages": ("act", "add"), "executor": "fwd", "needs": (), "check": "activation",
     "completed_inputs": (0,), "value_dependencies": (0,),
     "link": {"arg": 0, "producers": ("conv", "bn", "add"), "local": True, "label": "act"}},
    # An activation backward is an epilogue of the stage that made its
    # gradient. gradient_forms: per sum of gradient terms (the planner's
    # gradient_terms, sorted) the source that builds the stage; a "rows" or
    # "stage" term may also be read as a finished tensor ("outside") when its
    # exact form is not listed. The planner also builds, without an entry: a
    # sum of finished terms (one a stage's rows) as one identity sum; one dX
    # plus finished terms as that dX with extra identity sources; a listed
    # form (slice, up, dx2, pool, dx, skip) inside adds of finished terms,
    # those as extra identity sources; else a sum as its top-level add's two
    # operands ("outside+outside"). No form: an identity pass.
    # order (first match wins); "outside" (an identity pass) is the fallback.
    # tanh / sigmoid backward take the same gradient forms; their derivative
    # from the saved output is a tagged unary export instead of the epilogue.
    {"name": "activation_backward", "ops": ("aten::leaky_relu_backward.", "aten::threshold_backward.",
                                            "aten::tanh_backward.grad_input", "aten::sigmoid_backward.grad_input"),
     "stages": ("epi",), "executor": "bwd", "needs": ("epilogue",), "check": "activation_backward",
     "gradient_forms": (
         {"terms": ("rows",), "source": "slice"},
         {"terms": ("dx",), "source": "dx"},
         {"terms": ("dx_outside",), "source": "dx_outside"},
         {"terms": ("up",), "source": "up"},
         {"terms": ("dx", "stage"), "source": "skip"},
         {"terms": ("dx2",), "source": "dx2"},
         {"terms": ("dxt",), "source": "dxt"},
         {"terms": ("dx2", "dx2_1x1"), "source": "dx2_pair"},
         {"terms": ("pool",), "source": "pool"},
         {"terms": ("outside", "pool"), "source": "pool"},
         {"terms": ("dx2", "outside"), "source": "add"},
         {"terms": ("outside", "outside"), "source": "add"},
     ),
     "outside_terms": ("rows", "stage")},
    # Only an actual dense dX tile can replace the finished gradient here.
    # Identity sums would requantize BF16 operands. Finished sums instead use
    # the exact materialize producer, with both saved reads retained.
    {"name": "log_sigmoid_backward", "ops": ("aten::log_sigmoid_backward.", "aten::log_sigmoid_backward.grad_input"),
     "stages": ("epi",), "executor": "bwd", "needs": (), "check": "activation_backward",
     "gradient_forms": (
         {"terms": ("dx",), "source": "dx"},
         {"terms": ("dx_outside",), "source": "dx_outside"},
     ), "outside_terms": ()},
    # A second BatchNorm backward of one gradient adds an identity pass with
    # the epilogue (an "epi" stage) before its own stage.
    # Its sums come from the act-backward epilogue that made its gradient
    # (same submission); it runs on the grid of its input z (argument 1).
    {"name": "batch_norm_backward", "ops": ("aten::native_batch_norm_backward.",), "stages": ("bnb", "epi"), "executor": "bwd",
     "needs": ("coef",), "check": "batch_norm_backward",
     "coefficient_fields": (2,),
     "link": {"arg": 0, "producers": ("epi",), "local": True, "label": "BN backward", "grid_arg": 1,
              "why_producer": "gradient not from an NPU act-backward epilogue",
              "why_place": "its gradient in another submission"}},
    # A forward residual add, or a backward skip sum no activation backward
    # takes. The forward add can open on boundary operands. Exact read versions
    # and mutation barriers decide when it can join later NPU consumers.
    # A product of two such operands is the same stage with a combine
    # operation (the combine engine), a 1-channel operand broadcast; a
    # difference negates its second operand's prologue; an operation with a
    # constant (x + c, x * c, x / c, c - x) is x's prologue times ones.
    {"name": "add", "ops": ("aten::add.Tensor", "aten::add_.Tensor", "aten::mul.Tensor", "aten::mul.out",
                            "aten::sub.Tensor", "aten::sub.out", "aten::div.Tensor", "aten::div.out",
                            "aten::pow.Tensor_Scalar", "aten::pow.Tensor_Scalar_out", "aten::neg.", "aten::neg.out"),
     "stages": ("add", "sum"), "executor": "fwd",
     "needs": (), "check": "add", "completed_predicate": "scalar_combine", "value_dependencies": (0, 1),
     "link": {"arg": 0, "arg2": 1, "producers": ("conv", "bn", "act", "add", "pool", "unary", "dx", "epi", "layout", "broadcast"), "local": False,
              "label": "add",
              "why_producer": "no NPU forward input", "why_place": "inputs not ready"}},
    # Upsample and conv backward stages only when a cat's backward reads
    # their result as channel slices; otherwise an attached epilogue takes them.
    {"name": "upsample_backward", "ops": ("aten::upsample_nearest2d_backward.",), "stages": ("up",), "executor": "bwd",
     "needs": (), "check": "upsample_backward"},
    {"name": "convolution_backward", "ops": ("aten::convolution_backward_overrideable.",), "stages": ("dx",),
     "executor": "bwd", "needs": (), "check": "convolution_backward", "deferred_batch": "dw", "deferred_output": 1,
     "completed_predicate": "dw_gradient"},
    # The optimizer step of the parameters the engine steps, with the dW of
    # each one a conv backward of the step made: one weight-update
    # submission after every dX (the weight_update program: dW, Adam, packs).
    {"name": "optimizer", "ops": ("aten::_fused_adam_.", "aten::_fused_adamw_."), "stages": ("opt", "dw"),
     "executor": "weight_update", "needs": (), "check": "optimizer"},
)

STAGE_KINDS = ("conv", "bn", "act", "add", "pool", "unary", "mean", "layout", "fold", "broadcast", "epi", "bnb", "sum", "dx", "up", "dw", "opt")

# Data-path profiles. A program's static configuration (FIFOs, routes, DMA
# channels) belongs to one profile; submissions of two profiles cannot share a
# program (a data-path boundary). "window": the conv family's static FIFOs, its
# program chosen from the union of the stages' fragments (conv3x3w-<set>.xclbin,
# checked against the build's resource reports). "shared": the finite-task
# profile; every engine of it is built into one image, and `families` names
# the IRON family whose streams run there and its stage subcommand. The window
# port (plan A1) moves the window engines onto "shared".
PROFILES = {
    "window": {},
    "shared": {"image": "weight_update", "families": {"conv3x3w_dw": "dw", "adam": "adam"}},
}

# The native executors (code, not data) and the profile each one's
# submissions run on.
EXECUTORS = {
    "fwd": {"profile": "window"},
    "bwd": {"profile": "window"},
    "gradient_norm": {"profile": "shared"},
    "adaptive_pool": {"profile": "shared"},
    "float_loss": {"profile": "shared"},
    "float_ce": {"profile": "shared"},
    "image_linear": {"profile": "shared"},
    "dense_linear": {"profile": "shared"},
    "weight_update": {"profile": "shared", "consumes_batches": ("dw",), "node_handler": "optimizer.adam"},
}

# Both normal stage families use registered handlers. Prerequisite recipes
# and family-specific state adapters still need the unified stage protocol.
STAGE_HANDLERS = {"fwd": {"conv": "window.conv", "bn": "window.coef", "act": "window.affine",
                          "add": "window.sum", "pool": "window.max", "unary": "window.unary",
                          "mean": "window.mean", "layout": "window.channel_layout", "fold": "window.fold", "broadcast": "window.broadcast"},
                  "bwd": {"epi": "window.epilogue", "bnb": "window.backward_coef", "sum": "window.gradient_sum",
                          "dx": "window.dx", "up": "window.upsample"}}

# Static data reads; link slots are the current primary/secondary stage links.
# Selected backward operands and masks declare their reads separately.
STAGE_READS = {
    "conv": ({"argument": 0, "link": 0}, {"argument": 1}, {"argument": 2}),
    "bn": ({"argument": 1}, {"argument": 2}),
    "act": (),
    "add": ({"argument": 0, "link": 0}, {"argument": 1, "link": 1}),
    "fold": ({"argument": 0},),
    "broadcast": ({"argument": 0},),
    "pool": ({"argument": 0},),
    "unary": ({"argument": 0, "link": 0},),
    "mean": ({"argument": 0, "link": 0},),
    "layout": (),  # exact source and zero-target reads come from the retained initialization
    "epi": (), "bnb": tuple({"argument": a} for a in (1, 2, 5, 6)),
    "sum": (), "dx": (), "up": (),
}

# Logical value views do not place a new engine or execute a host read.
VALUE_VIEWS = {
    "aten::cat.": {"kind": "concat", "input": 0, "dimension": 1},
    "aten::upsample_nearest2d.": {"kind": "nearest2x", "input": 0, "size": 1, "scales": [2, 3]},
}

# Read dependencies of logical aliases with no engine lowering. Dependencies
# carry exact read versions; they do not authorize a layout change or execution.
VALUE_DEPENDENCIES = {"aten::clone.": (0,)}

# Mutation semantics describe logical values. They do not authorize placement
# or removal of the original write events.
VALUE_WRITES = {
    "aten::zero_.": {"kind": "zero", "target": 0},
    "aten::_copy_from.": {"kind": "copy", "source": 0, "target": 1},
    "aten::fill_.Scalar": {"kind": "fill", "target": 0, "scalar": 1},
}

# In-place ops whose written self a later reader takes as the stage's output.
IN_PLACE_OUTPUTS = ("aten::relu_.", "aten::leaky_relu_.", "aten::add_.Tensor")


def shared_image(family: str) -> tuple[str, str]:
    """The image a family's streams are built into and its stage subcommand,
    or ("", "") when the family has its own program."""
    for profile in PROFILES.values():
        if family in profile.get("families", {}):
            return profile["image"], profile["families"][family]
    return "", ""


def _argument_roles(arguments, label):
    if (not isinstance(arguments, (tuple, list)) or
            any(type(a) is not int or not 0 <= a <= 2**31-1 for a in arguments) or
            len(set(arguments)) != len(arguments)):
        raise ValueError(f"{label}: expected distinct nonnegative argument indices")
    return list(arguments)


def catalogue() -> dict:
    from ._designs.program_catalogue import catalogue as programs

    program_data = programs()
    engines = set(program_data["engines"])
    ops = [op for entry in LOWERINGS for op in entry["ops"]]
    if len(ops) != len(set(ops)):
        raise ValueError("an op has two lowerings")
    for entry in LOWERINGS:
        if "deferred_batch" in entry and (not isinstance(entry["deferred_batch"], str) or entry["deferred_batch"] not in engines):
            raise ValueError(f"{entry['name']}: unknown deferred batch")
        if "deferred_batch" in entry:
            output = entry.get("deferred_output")
            if type(output) is not int or not 0 <= output <= 2**31 - 1:
                raise ValueError(f"{entry['name']}: deferred output needs a nonnegative integer index")
        elif "deferred_output" in entry:
            raise ValueError(f"{entry['name']}: deferred output requires a deferred batch")
        if "coefficient_fields" in entry:
            fields = entry["coefficient_fields"]
            if (not isinstance(fields, tuple) or not fields or len(set(fields)) != len(fields) or
                    any(type(f) is not int or not 0 <= f <= 2**31 - 1 for f in fields)):
                raise ValueError(f"{entry['name']}: coefficient fields need distinct nonnegative argument indices")
        for role in ("completed_inputs", "value_dependencies"):
            _argument_roles(entry.get(role, ()), f"{entry['name']}: {role}")
        if entry.get("completed_predicate", "") not in ("", "scalar_combine", "dw_gradient"):
            raise ValueError(f"{entry['name']}: unknown completed-input predicate")
        if entry["executor"] not in EXECUTORS:
            raise ValueError(f"{entry['name']}: unknown executor {entry['executor']}")
        if unknown_kinds := set(entry["stages"]) - set(STAGE_KINDS):
            raise ValueError(f"{entry['name']}: unknown stage kinds {sorted(unknown_kinds)}")
        if unknown := set(entry["needs"]) - set(FRAGMENTS):
            raise ValueError(f"{entry['name']}: unknown fragments {sorted(unknown)}")
        if unknown := set(entry.get("link", {}).get("producers", ())) - set(STAGE_KINDS):
            raise ValueError(f"{entry['name']}: unknown producer kinds {sorted(unknown)}")
    node_executors = {entry["executor"] for entry in LOWERINGS if entry["check"] == "optimizer"}
    for name, executor in EXECUTORS.items():
        handler = executor.get("node_handler")
        if name in node_executors:
            if not isinstance(handler, str) or not handler:
                raise ValueError(f"executor {name}: optimizer node handler required")
        elif "node_handler" in executor:
            raise ValueError(f"executor {name}: unexpected optimizer node handler")
        if executor["profile"] not in PROFILES:
            raise ValueError(f"executor {name}: unknown profile {executor['profile']}")
        batches = executor.get("consumes_batches", ())
        if (not isinstance(batches, (tuple, list)) or any(not isinstance(batch, str) for batch in batches) or
                len(set(batches)) != len(batches) or not set(batches) <= engines):
            raise ValueError(f"executor {name}: unknown or duplicate consumed batch")

    handler_kinds = {"fwd": set(STAGE_KINDS[:STAGE_KINDS.index("epi")]),
                     "bwd": set(STAGE_KINDS[STAGE_KINDS.index("epi"):STAGE_KINDS.index("dw")])}
    if set(STAGE_HANDLERS) != set(handler_kinds):
        raise ValueError("stage handlers must cover forward and backward executors")
    for executor, kinds in handler_kinds.items():
        if set(STAGE_HANDLERS[executor]) != kinds:
            raise ValueError(f"{executor} stage handlers must cover every stage kind")
        if any(not isinstance(handler, str) or not handler for handler in STAGE_HANDLERS[executor].values()):
            raise ValueError("stage handler must be a nonempty name")

    read_kinds = set().union(*handler_kinds.values())
    if not isinstance(STAGE_READS, dict) or set(STAGE_READS) != read_kinds:
        raise ValueError("stage reads must cover every handler kind")
    stage_reads = {}
    for kind, rules in STAGE_READS.items():
        if not isinstance(rules, (tuple, list)):
            raise ValueError("stage reads must be argument rules")
        arguments = set()
        for rule in rules:
            if not isinstance(rule, dict) or set(rule) not in ({"argument"}, {"argument", "link"}):
                raise ValueError("stage read needs argument and optional link")
            argument = rule["argument"]
            if type(argument) is not int or not 0 <= argument <= 2**31 - 1 or argument in arguments:
                raise ValueError("stage reads need distinct nonnegative integer arguments")
            if "link" in rule and (type(rule["link"]) is not int or rule["link"] not in (0, 1)):
                raise ValueError("stage read needs a valid link slot")
            arguments.add(argument)
        stage_reads[kind] = [dict(rule) for rule in rules]

    value_views = {}
    for op, view in VALUE_VIEWS.items():
        if not isinstance(op, str) or not op or not isinstance(view, dict):
            raise ValueError("value view needs an op and rule")
        if view.get("kind") == "concat" and set(view) == {"kind", "input", "dimension"}:
            arguments = [view["input"], view["dimension"]]
        elif view.get("kind") == "nearest2x" and set(view) == {"kind", "input", "size", "scales"}:
            if not isinstance(view["scales"], list) or len(view["scales"]) != 2:
                raise ValueError("value view needs two scale arguments")
            arguments = [view["input"], view["size"], *view["scales"]]
        else:
            raise ValueError("unknown or malformed value view")
        if any(type(argument) is not int or argument < 0 for argument in arguments) or len(set(arguments)) != len(arguments):
            raise ValueError("value view needs distinct nonnegative argument indices")
        value_views[op] = dict(view)
        if "scales" in view:
            value_views[op]["scales"] = list(view["scales"])

    value_dependencies = {}
    if not isinstance(VALUE_DEPENDENCIES, dict):
        raise ValueError('value dependencies must be an operation table')
    for op, arguments in VALUE_DEPENDENCIES.items():
        if not isinstance(op, str) or not op:
            raise ValueError('value dependency needs an operation name')
        value_dependencies[op] = _argument_roles(arguments, 'value dependencies')

    value_writes = {}
    if not isinstance(VALUE_WRITES, dict):
        raise ValueError("value writes must be an operation table")
    for op, rule in VALUE_WRITES.items():
        if not isinstance(op, str) or not op or not isinstance(rule, dict):
            raise ValueError("value write needs an op and rule")
        if rule.get("kind") == "zero" and set(rule) == {"kind", "target"}:
            arguments = [rule["target"]]
        elif rule.get("kind") == "copy" and set(rule) == {"kind", "source", "target"}:
            arguments = [rule["source"], rule["target"]]
        elif rule.get("kind") == "fill" and set(rule) == {"kind", "target", "scalar"}:
            arguments = [rule["target"], rule["scalar"]]
        else:
            raise ValueError("unknown or malformed value write")
        if (any(type(argument) is not int or not 0 <= argument <= 2**31 - 1 for argument in arguments) or
                len(set(arguments)) != len(arguments)):
            raise ValueError("value write needs distinct nonnegative integer arguments")
        value_writes[op] = dict(rule)

    return {"schema": 2, "value_views": value_views, "value_dependencies": value_dependencies, "value_writes": value_writes, "programs": program_data, "fragments": list(FRAGMENTS), "lowerings": [dict(e) for e in LOWERINGS],
            "in_place_outputs": list(IN_PLACE_OUTPUTS), "profiles": {k: dict(v) for k, v in PROFILES.items()},
            "executors": {k: dict(v) for k, v in EXECUTORS.items()},
            "stage_handlers": {k: dict(v) for k, v in STAGE_HANDLERS.items()}, "stage_reads": stage_reads}


def catalogue_json() -> str:
    return json.dumps(catalogue())


def merge_program_requests(requests: list[dict]) -> dict:
    """Canonical engine union. Shapes and scalar parameters stay in stage streams."""
    from ._designs.engine_catalogue import ENGINES, FRAGMENT_KERNELS
    from ._designs.program_catalogue import IMAGE_ENGINES, ProgramRequest, parse_engine

    if not requests:
        raise ValueError("a program union needs at least one request")
    merged = {}
    operations, fragments = set(), set()
    for value in requests:
        request = ProgramRequest.from_dict(value).to_dict()
        for engine in request["engines"]:
            name = engine["engine"]
            if name != "window" and name in merged and "fragments" in engine:
                previous = merged[name]["fragments"]
                variant = parse_engine(engine)
                supported = getattr(variant, "fragment_order", None)
                if supported is None:
                    supported = parse_engine({"engine": name}).fragments
                required = set(previous) | set(engine["fragments"])
                engine = {**engine, "fragments": [f for f in supported if f in required]}
            merged[name] = engine
            if name == "window":
                operations.update(engine["engines"])
                fragments.update(engine["fragments"])
    if "window" in merged:
        merged["window"] = {"engine": "window", "engines": [e for e in ENGINES if e in operations],
                            "fragments": [f for f in FRAGMENT_KERNELS if f in fragments]}
    engines = [merged[name] for name in IMAGE_ENGINES if name in merged]
    return ProgramRequest.from_dict({**request, "engines": engines}).to_dict()


def partition_program_requests(stages: list[dict], cache, source: str, choose) -> dict:
    """Propose only necessary compiler jobs, then choose over the whole step."""
    from ._designs.program_catalogue import ProgramRequest

    needs, primitives = [], {}
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) != {"request", "cut_before"} or type(stage["cut_before"]) is not bool:
            raise ValueError("a program stage needs a request and boolean cut_before")
        value = merge_program_requests([stage["request"]])
        primitives[ProgramRequest.from_dict(value).identity] = value
        needs.append({**program_requirement(value), "cut_before": stage["cut_before"]})
    requests = {}
    for value in primitives.values():
        additions = [value, *(merge_program_requests([other, value]) for other in requests.values())]
        for item in additions:
            requests[ProgramRequest.from_dict(item).identity] = item
    # Distinct requirements, not layers or shapes, bound this union closure.
    # Do not restrict proposals to adjacent stages: an existing image can serve
    # later submissions too. Unknown unions remain build proposals, not facts.
    candidates = [load_program_candidate(cache, source, value) for value in requests.values()]
    coverage = {c["identity"]: {i for i, s in enumerate(needs) if c["profile"] == s["profile"] and
                              set(s["capabilities"]) <= set(c["capabilities"])} for c in candidates}
    known = [c for c in candidates if c["outcome"]["status"] == "verified"]
    unbuilt = [c for c in candidates if c["outcome"]["status"] == "unbuilt"]

    def dominated(candidate, others):
        current = coverage[candidate["identity"]]
        return any(current <= coverage[other["identity"]] and
                   (current != coverage[other["identity"]] or other["identity"] < candidate["identity"])
                   for other in others)

    frontier = [c for c in candidates if c["outcome"]["status"] == "conflict"]
    frontier.extend(c for c in known if not dominated(c, known))
    frontier.extend(c for c in unbuilt if not dominated(c, unbuilt) and
                    not any(coverage[c["identity"]] <= coverage[other["identity"]] for other in known))
    result = choose(needs, frontier)
    if result["status"] == "needs_composition":
        # Keep exact boundary evidence even when a coverage-equivalent request
        # was removed from the optimistic frontier.
        result = choose(needs, candidates)
    if result["status"] in ("ready", "needs_build"):
        selected = set(result["programs"])
        result["requests"] = [{"identity": c["identity"], "request": requests[c["identity"].split("/")[-1]]}
                              for c in candidates if c["identity"] in selected]
    return result


def lowered_program_stages(submissions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Use emitted streams, not graph stage labels, as program requirements."""
    from ._designs.engine_catalogue import window_stream_requirements
    from ._designs.program_catalogue import IMAGE_ENGINES, PROFILE, TARGET, ProgramRequest

    if not isinstance(submissions, list):
        raise ValueError("lowered submissions must be a list")
    families = {entry.family: name for name, entry in IMAGE_ENGINES.items()}
    stages, streams = [], []
    for i, submission in enumerate(submissions):
        if (not isinstance(submission, dict) or set(submission) != {"program", "phase", "streams"} or
                any(not isinstance(submission[name], str) or not submission[name] for name in ("program", "phase")) or
                not isinstance(submission["streams"], list) or not submission["streams"]):
            raise ValueError("invalid lowered submission")
        for j, stream in enumerate(submission["streams"]):
            if (not isinstance(stream, dict) or set(stream) != {"family", "key", "arguments", "selectors", "request"} or
                    any(not isinstance(stream[name], str) or not stream[name] for name in ("family", "key", "arguments")) or
                    stream["family"] not in families or not isinstance(stream["selectors"], dict)):
                raise ValueError("invalid lowered stream")
            engine = {"engine": families[stream["family"]]}
            if engine["engine"] == "window":
                name, fragments = window_stream_requirements(stream["selectors"])
                engine.update(engines=[name], fragments=list(fragments))
            elif stream["selectors"]:
                raise ValueError("non-window stream has window selectors")
            request = ProgramRequest.from_dict({"schema": 1, "target": TARGET, "profile": PROFILE, "engines": [engine]}).to_dict()
            if ProgramRequest.from_dict(stream["request"]).to_dict() != request:
                raise ValueError("native stream requirement differs from compiler catalogue")
            # Generic streams finish with a full worker-tail barrier, including
            # DMA-only movers. Host submission breaks do not require image cuts.
            stages.append({"request": request, "cut_before": True})
            streams.append({"submission": i, "stream": j, "family": stream["family"], "key": stream["key"],
                            "arguments": stream["arguments"]})
    return stages, streams


def partition_lowered_streams(submissions: list[dict], cache, source: str, choose) -> dict:
    stages, streams = lowered_program_stages(submissions)
    return {**partition_program_requests(stages, cache, source, choose), "streams": streams}
