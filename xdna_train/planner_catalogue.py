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
# either operand may come from outside, at least one from a stage) and its
# own reason texts.
LOWERINGS = (
    {"name": "convolution", "ops": ("aten::convolution_overrideable.",), "stages": ("conv",), "executor": "fwd",
     "needs": (), "check": "convolution"},
    # The max mode needs the max fragment; the 2x2 pool run does not (the
    # check reports which).
    {"name": "max_pool", "ops": ("aten::max_pool2d_with_indices.",), "stages": ("pool",), "executor": "fwd",
     "needs": (), "check": "max_pool"},
    # Its statistics are the producing conv's epilogue: that conv must be in
    # the same submission.
    {"name": "batch_norm", "ops": ("aten::native_batch_norm.",), "stages": ("bn",), "executor": "fwd",
     "needs": ("stats", "coef"), "check": "batch_norm",
     "link": {"arg": 0, "producers": ("conv",), "local": True, "label": "BN"}},
    # The consumer's prologue applies it: its input is a stage's output.
    {"name": "activation", "ops": ("aten::leaky_relu.", "aten::relu.", "aten::leaky_relu_.", "aten::relu_."),
     "stages": ("act",), "executor": "fwd", "needs": (), "check": "activation",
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
    {"name": "activation_backward", "ops": ("aten::leaky_relu_backward.", "aten::threshold_backward."),
     "stages": ("epi",), "executor": "bwd", "needs": ("epilogue",), "check": "activation_backward",
     "gradient_forms": (
         {"terms": ("rows",), "source": "slice"},
         {"terms": ("dx",), "source": "dx"},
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
    # A second BatchNorm backward of one gradient adds an identity pass with
    # the epilogue (an "epi" stage) before its own stage.
    # Its sums come from the act-backward epilogue that made its gradient
    # (same submission); it runs on the grid of its input z (argument 1).
    {"name": "batch_norm_backward", "ops": ("aten::native_batch_norm_backward.",), "stages": ("bnb", "epi"), "executor": "bwd",
     "needs": ("coef",), "check": "batch_norm_backward",
     "link": {"arg": 0, "producers": ("epi",), "local": True, "label": "BN backward", "grid_arg": 1,
              "why_producer": "gradient not from an NPU act-backward epilogue",
              "why_place": "its gradient in another submission"}},
    # A forward residual add, or a backward skip sum no activation backward
    # takes. The forward add reads its operands from forward stages or from
    # outside, at least one from a stage (the link is the forward add's).
    {"name": "add", "ops": ("aten::add.Tensor", "aten::add_.Tensor"), "stages": ("add", "sum"), "executor": "fwd",
     "needs": (), "check": "add",
     "link": {"arg": 0, "arg2": 1, "producers": ("conv", "bn", "act", "add", "pool"), "local": False, "label": "add",
              "why_producer": "no NPU forward input", "why_place": "inputs not ready"}},
    # Upsample and conv backward stages only when a cat's backward reads
    # their result as channel slices; otherwise an attached epilogue takes them.
    {"name": "upsample_backward", "ops": ("aten::upsample_nearest2d_backward.",), "stages": ("up",), "executor": "bwd",
     "needs": (), "check": "upsample_backward"},
    {"name": "convolution_backward", "ops": ("aten::convolution_backward_overrideable.",), "stages": ("dx",),
     "executor": "bwd", "needs": (), "check": "convolution_backward"},
    # The optimizer step of the parameters the engine steps, with the dW of
    # each one a conv backward of the step made: one weight-update
    # submission after every dX (the weight_update program: dW, Adam, packs).
    {"name": "optimizer", "ops": ("aten::_fused_adam_.", "aten::_fused_adamw_."), "stages": ("opt", "dw"),
     "executor": "weight_update", "needs": (), "check": "optimizer"},
)

STAGE_KINDS = ("conv", "bn", "act", "add", "pool", "epi", "bnb", "sum", "dx", "up", "dw", "opt")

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
    "weight_update": {"profile": "shared"},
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


def catalogue() -> dict:
    ops = [op for entry in LOWERINGS for op in entry["ops"]]
    if len(ops) != len(set(ops)):
        raise ValueError("an op has two lowerings")
    for entry in LOWERINGS:
        if entry["executor"] not in EXECUTORS:
            raise ValueError(f"{entry['name']}: unknown executor {entry['executor']}")
        if unknown_kinds := set(entry["stages"]) - set(STAGE_KINDS):
            raise ValueError(f"{entry['name']}: unknown stage kinds {sorted(unknown_kinds)}")
        if unknown := set(entry["needs"]) - set(FRAGMENTS):
            raise ValueError(f"{entry['name']}: unknown fragments {sorted(unknown)}")
        if unknown := set(entry.get("link", {}).get("producers", ())) - set(STAGE_KINDS):
            raise ValueError(f"{entry['name']}: unknown producer kinds {sorted(unknown)}")
    for name, executor in EXECUTORS.items():
        if executor["profile"] not in PROFILES:
            raise ValueError(f"executor {name}: unknown profile {executor['profile']}")
    from ._designs.program_catalogue import catalogue as programs

    return {"schema": 2, "programs": programs(), "fragments": list(FRAGMENTS), "lowerings": [dict(e) for e in LOWERINGS],
            "in_place_outputs": list(IN_PLACE_OUTPUTS), "profiles": {k: dict(v) for k, v in PROFILES.items()},
            "executors": {k: dict(v) for k, v in EXECUTORS.items()}}


def catalogue_json() -> str:
    return json.dumps(catalogue())
