#!/usr/bin/env python3
"""Plan step 4: the step planner (_C.plan_step_graph, a pure function) on a
captured training step of a residual net (stem conv + 2 style_net
ResBlocks): one forward submission with every forward conv / BatchNorm /
activation / add, one backward submission with every activation backward and
BatchNorm backward, the conv dXs inside it, and only the loss, the optimizer
and BatchNorm's counters on the host.  Programs follow the fragments the
stages need (no BatchNorm: the base program).  No NPU work: the planner only reads
the graph.

Run: PYTHONPATH=<repo> python tests/run_step_planner.py
"""
import os
import copy
import sys

os.environ["XDNA_LAZY_GRAPH"] = "1"
os.environ["XDNA_NPU_MODE"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F
import xdna_train

xdna_train.register_xdna_device()
from xdna_train.device import _C  # noqa: E402


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.leaky_relu(self.norm1(self.conv1(x)), 0.2)
        return F.leaky_relu(self.norm2(self.conv2(y)) + x, 0.2)


torch.manual_seed(0)
net = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, bias=False), Block(128), Block(128)).to("xdna", torch.bfloat16)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
x = torch.randn(2, 128, 8, 8).bfloat16().to("xdna")


def step():
    opt.zero_grad(set_to_none=True)
    loss = net(x).float().square().mean()
    loss.backward()
    opt.step()
    return loss.item()


step()  # first calls run eagerly (they learn the output shapes)
with xdna_train.lazy_graph_capture() as nodes:
    step()
plan = _C.plan_step_graph(nodes)
failures = []


def check(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'} {detail}", flush=True)
    if not ok:
        failures.append(name)


subs = plan["submissions"]
kinds = [[s.split("#")[0] for s in sub["stages"]] for sub in subs]
# An activation a native stride-1 dW reads as X is a copy stage ("add", scalar
# "act": zero-padded rows the dW reads in place); the last one feeds the loss.
block = ["conv", "bn", "add", "conv", "bn", "add", "add"]
fwd = ["conv"] + block * 2
fwd[-1] = "act"
bwd = ["epi", "bnb", "epi", "bnb", "epi", "bnb", "epi", "bnb", "sum"]
check("one forward submission", [s["executor"] for s in subs] == ["fwd", "bwd", "weight_update"] and
      kinds[0] == fwd, str(kinds[:1]))
check("one backward submission", len(kinds) > 1 and kinds[1] == bwd, str(kinds[1:]))
grads = [s.split("/")[-1] for s in subs[1]["stages"] if s.startswith("epi")] if len(subs) > 1 else []
check("backward gradient sources", grads == ["out", "dx", "skip", "dx"], str(grads))
# dW and the optimizer step of every engine parameter (all five 128 x 128
# 3x3 weights) in one weight-update submission at the optimizer node; each
# data-path change states why (the window family's static FIFOs). Image
# splits inside a profile are the whole-step partition's, not the planner's.
check("one weight-update submission", len(kinds) > 2 and kinds[2] == ["dw"] * 5 + ["opt"], str(kinds[2:]))
check("data-path changes give their reason",
      [s["boundary"].split(":")[0] for s in subs] == ["data path", "", "data path"], str(subs))
host = {op for _, op, where in plan["placement"] if where.startswith("host")}
allowed = {"aten::add_.Tensor", "aten::_fused_adam_.", "aten::mean.", "aten::pow.Tensor_Scalar_out",
           "aten::mul.out", "aten::div.out", "aten::fill_.Scalar", "aten::_copy_from.", "aten::expand.",
           "aten::convolution_backward_overrideable."}  # the last: the stem's dW (its input needs no grad)
check("only loss, optimizer and counters on the host", host <= allowed, str(sorted(host - allowed)))
dx = [where for _, op, where in plan["placement"] if op == "aten::convolution_backward_overrideable."]
check("block conv dX inside the backward submission", sum(w.startswith("dX in") for w in dx) == 4, str(dx))
# Result effects are plan data, before tensor execution or optimizer state.
result_stages = [stage for stage in plan["stages"] if "result" in stage]
expected_publish = {"epi": "epilogue", "bnb": "batch_norm", "sum": "rows", "dx": "dx", "up": "rows"}
check("backward publication modes are explicit", all(
    stage["result"]["publish"] == ("none" if stage["kind"] == "epi" and stage["grad"] == "epi"
                                    else expected_publish[stage["kind"]]) for stage in result_stages))
expected_dx = sorted(seq for seq, op, where in plan["placement"]
                     if op == "aten::convolution_backward_overrideable." and where.startswith("dX in"))
planned_dx = sorted(effect["node"] for stage in result_stages for effect in stage["result"]["deferred"]
                    if effect["kind"] == "conv_dx")
check("every fused dX declares its lazy result exactly once", planned_dx == expected_dx, str(planned_dx))
check("timeline executes every graph node once", [e["node"] for e in plan["timeline"] if e["kind"] == "node"] ==
      [n["seq"] for n in nodes])
check("optimizer timeline keeps batch consumption at its node", not any(e["kind"] == "batch" for e in plan["timeline"]))
# The pure plan owns deferred batch timing. A consuming submission suppresses
# a separate start, while a backward-only flush starts after its last producer.
check("optimizer submission owns its dW batch", plan["batch_starts"] == [], str(plan["batch_starts"]))
without_optimizer = [n for n in nodes if not n["op"].startswith("aten::_fused_adam")]
backward_nodes = [n for n in without_optimizer if n["op"] == "aten::convolution_backward_overrideable."]
expected_batch = [{"after": backward_nodes[-1]["seq"], "engine": "dw"}]
check("deferred producer declarations need no runtime jobs", plan["deferred_producers"] ==
      [{"node": n["seq"], "engine": "dw"} for n in backward_nodes])
check("optimizer demand names preceding dW producers", plan["optimizer_steps"][0]["batches"] ==
      {"dw": [n["seq"] for n in backward_nodes]})
check("backward-only flush: one final producer barrier",
      _C.plan_step_graph(without_optimizer)["batch_starts"] == expected_batch, str(expected_batch))
backward_timeline = _C.plan_step_graph(without_optimizer)["timeline"]
batch_at = next(i for i, e in enumerate(backward_timeline) if e["kind"] == "batch")
check("timeline starts dW after its final producer", backward_timeline[batch_at - 1] ==
      {"kind": "node", "node": expected_batch[0]["after"]} and backward_timeline[batch_at]["engine"] == "dw")
tail = copy.deepcopy(without_optimizer[-1])
tail.update(op="test::host_tail.", seq=max(n["seq"] for n in without_optimizer) + 1)
check("host tail does not move the batch barrier",
      _C.plan_step_graph([*without_optimizer, tail])["batch_starts"] == expected_batch)
trailing_producer = copy.deepcopy(backward_nodes[-1])
trailing_producer["seq"] = max(n["seq"] for n in nodes) + 1
for output in trailing_producer["out"]:
    if isinstance(output, dict):
        output["s"] += 1000000
trailing_plan = _C.plan_step_graph([*nodes, trailing_producer])
check("earlier optimizer does not consume a later backward batch", trailing_plan["batch_starts"] ==
      [{"after": trailing_producer["seq"], "engine": "dw"}], str(trailing_plan["batch_starts"]))
check("later backward batch follows its node in the timeline", trailing_plan["timeline"][-1] ==
      {"kind": "batch", "node": trailing_producer["seq"], "engine": "dw"})
check("optimizer demand excludes a future producer", trailing_producer["seq"] not in
      trailing_plan["optimizer_steps"][0]["batches"]["dw"])
from xdna_train import planner_catalogue
original_catalogue = planner_catalogue.catalogue()
try:
    changed = copy.deepcopy(original_catalogue)
    for lowering in changed["lowerings"]:
        if lowering["check"] == "convolution_backward":
            lowering.pop("deferred_batch", None)
            lowering.pop("deferred_output", None)
        if lowering["check"] == "convolution":
            lowering["deferred_batch"] = "dw"
            lowering["deferred_output"] = 0
    _C.set_planner_catalogue(changed)
    forward_nodes = [n for n in without_optimizer if n["op"] == "aten::convolution_overrideable."]
    check("batch producer selection is catalogue data",
          _C.plan_step_graph(without_optimizer)["batch_starts"] == [{"after": forward_nodes[-1]["seq"], "engine": "dw"}])
    check("declared producers follow changed catalogue data", _C.plan_step_graph(without_optimizer)["deferred_producers"] ==
          [{"node": n["seq"], "engine": "dw"} for n in forward_nodes])
    changed["executors"]["fwd"]["consumes_batches"] = ["dw"]
    _C.set_planner_catalogue(changed)
    check("consumers cannot swallow later catalogue producers", _C.plan_step_graph(without_optimizer)["batch_starts"] ==
          [{"after": forward_nodes[-1]["seq"], "engine": "dw"}])
    changed["executors"]["fwd"]["consumes_batches"] = ["missing"]
    rejected = False
    try:
        _C.set_planner_catalogue(changed)
    except (RuntimeError, ValueError):
        rejected = True
    check("unknown batch runtime rejected", rejected)
finally:
    _C.set_planner_catalogue(original_catalogue)

# Read rules are catalogue data, and failed publication leaves old rules intact.
try:
    changed = copy.deepcopy(original_catalogue)
    changed["stage_reads"]["act"] = [{"argument": 0}]
    _C.set_planner_catalogue(changed)
    check("catalogue read rules control stage availability", _C.plan_step_graph(nodes)["submissions"] != plan["submissions"])
    _C.set_planner_catalogue(original_catalogue)
    for rules in ([{"argument": True}], [{"argument": -1}], [{"argument": 0, "link": 2}],
                  [{"argument": 0}, {"argument": 0}], [{"other": 0}]):
        changed = copy.deepcopy(original_catalogue)
        changed["stage_reads"]["conv"] = rules
        rejected = False
        try:
            _C.set_planner_catalogue(changed)
        except (RuntimeError, ValueError, TypeError):
            rejected = True
        check("invalid native stage read rejected", rejected, str(rules))
    check("rejected read rules preserve live catalogue", _C.plan_step_graph(nodes)["submissions"] == plan["submissions"])
finally:
    _C.set_planner_catalogue(original_catalogue)

# Registry contracts reject missing, unknown and wrong-kind handlers before
# replacing the live catalogue. No dispatch reaches a null or foreign handler.
try:
    cases = {"fwd": ({"conv": "missing"}, {"conv": "window.sum"}, {"pool": None}),
             "bwd": ({"epi": "missing"}, {"epi": "window.dx"}, {"bnb": None}, {"up": "window.conv"})}
    for executor, replacements in cases.items():
        for replacement in replacements:
            changed = copy.deepcopy(original_catalogue)
            for kind, handler in replacement.items():
                if handler is None:
                    changed["stage_handlers"][executor].pop(kind)
                else:
                    changed["stage_handlers"][executor][kind] = handler
            rejected = False
            try:
                _C.set_planner_catalogue(changed)
            except (RuntimeError, ValueError):
                rejected = True
            check(f"invalid {executor} handler rejected", rejected, str(replacement))

finally:
    _C.set_planner_catalogue(original_catalogue)

# Scheduled optimizer dispatch rejects invalid handler bindings before publication.
try:
    for executor, handler in (("weight_update", None), ("weight_update", "missing"),
                              ("weight_update", "window.conv"), ("weight_update", ""),
                              ("weight_update", True), ("fwd", "optimizer.adam")):
        changed = copy.deepcopy(original_catalogue)
        if handler is None:
            changed["executors"][executor].pop("node_handler")
        else:
            changed["executors"][executor]["node_handler"] = handler
        rejected = False
        try:
            _C.set_planner_catalogue(changed)
        except (RuntimeError, ValueError, TypeError):
            rejected = True
        check("invalid optimizer node handler rejected", rejected, str((executor, handler)))
    check("rejected optimizer bindings preserve live catalogue", _C.plan_step_graph(nodes) == plan)
    for output in (None, True, -1, 2**31, "1"):
        changed = copy.deepcopy(original_catalogue)
        lowering = next(entry for entry in changed["lowerings"] if entry["check"] == "convolution_backward")
        if output is None:
            lowering.pop("deferred_output")
        else:
            lowering["deferred_output"] = output
        rejected = False
        try:
            _C.set_planner_catalogue(changed)
        except (RuntimeError, ValueError, TypeError):
            rejected = True
        check("invalid deferred output rejected", rejected, str(output))
    changed = copy.deepcopy(original_catalogue)
    next(entry for entry in changed["lowerings"] if entry["check"] == "convolution")["deferred_output"] = 0
    rejected = False
    try:
        _C.set_planner_catalogue(changed)
    except (RuntimeError, ValueError, TypeError):
        rejected = True
    check("deferred output without batch rejected", rejected)
    check("rejected output roles preserve live catalogue", _C.plan_step_graph(nodes) == plan)
    changed = copy.deepcopy(original_catalogue)
    next(entry for entry in changed["lowerings"] if entry["check"] == "convolution_backward")["deferred_output"] = 0
    _C.set_planner_catalogue(changed)
    original_reads = [read for step in plan["optimizer_steps"] for read in step["gradients"]]
    changed_reads = [read for step in _C.plan_step_graph(nodes)["optimizer_steps"] for read in step["gradients"]]
    check("catalogue output slot controls direct optimizer gradients", any(read["kind"] == "dw" for read in original_reads) and
          not any(read["kind"] == "dw" for read in changed_reads))
finally:
    _C.set_planner_catalogue(original_catalogue)

# 64-channel handoffs (narrow rows) in the same submissions as 128-channel
# ones: stem 128 -> 64, a 64-channel block, a 64 -> 128 transition.
mixed = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False), Block(64),
                      nn.Conv2d(64, 128, 3, padding=1, bias=False), Block(128)).to("xdna", torch.bfloat16)
mopt = torch.optim.Adam(mixed.parameters(), lr=1e-3)


def mstep():
    mopt.zero_grad(set_to_none=True)
    loss = mixed(x).float().square().mean()
    loss.backward()
    mopt.step()
    return loss.item()  # the read runs (and so captures) the step


mstep()
with xdna_train.lazy_graph_capture() as nodes:
    mstep()
subs = _C.plan_step_graph(nodes)["submissions"]
kinds = [[s.split("#")[0] for s in sub["stages"]] for sub in subs]
check("mixed widths: one forward submission", kinds[:1] == [["conv"] + block + ["conv"] + block[:-1] + ["act"]], str(kinds[:1]))
check("mixed widths: one backward submission", kinds[1:2] == [["epi", "bnb", "epi", "bnb", "sum"] * 2], str(kinds[1:2]))
# Every conv's dW joins the weight update (the host-stepped 64-channel
# weights' too); only the 128-channel block's weights are engine parameters.
check("mixed widths: their dW and the step", kinds[2:] == [["dw"] * 6 + ["opt"]], str(kinds[2:]))

# A stride-2 transition: its forward runs in the half grid's submission (the
# phase run reads its input), its dX in the full grid's backward submission
# (FromDx2: phase convs + merge + identity epilogue).
s2net = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False), Block(64),
                      nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), Block(128)).to("xdna", torch.bfloat16)
s2opt = torch.optim.Adam(s2net.parameters(), lr=1e-3)


def s2step():
    s2opt.zero_grad(set_to_none=True)
    loss = s2net(x).float().square().mean()
    loss.backward()
    s2opt.step()
    return loss.item()


s2step()
with xdna_train.lazy_graph_capture() as nodes:
    s2step()
plan = _C.plan_step_graph(nodes)
subs = plan["submissions"]
kinds = [[s.split("#")[0] for s in sub["stages"]] for sub in subs]
check("stride 2: forward per grid", kinds[:2] == [["conv"] + block[:-1] + ["act"]] * 2, str(kinds[:2]))
grads = [s.split("/")[-1] for sub in subs for s in sub["stages"] if s.startswith("epi")]
dx = [where for _, op, where in plan["placement"] if op == "aten::convolution_backward_overrideable."]
check("stride 2: dX inside the backward", grads.count("dx2") == 1 and sum(w.startswith("dX in") for w in dx) == 5,
      f"{grads} {dx}")

# C > 128: stages on 128-channel blocks, still one forward and one backward
# submission.
w256 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1, bias=False), Block(256)).to("xdna", torch.bfloat16)
w256opt = torch.optim.Adam(w256.parameters(), lr=1e-3)


def w256step():
    w256opt.zero_grad(set_to_none=True)
    loss = w256(x).float().square().mean()
    loss.backward()
    w256opt.step()
    return loss.item()


w256step()
with xdna_train.lazy_graph_capture() as nodes:
    w256step()
subs = _C.plan_step_graph(nodes)["submissions"]
kinds = [[s.split("#")[0] for s in sub["stages"]] for sub in subs]
# 256 channels: the dW cannot read two-block rows in place, so no copy stages.
check("256 channels: one forward, one backward submission",
      kinds == [["conv", "conv", "bn", "act", "conv", "bn", "add", "act"], ["epi", "bnb", "epi", "bnb", "sum"], ["dw"] * 3 + ["opt"]], str(kinds))

# Without BatchNorm a forward submission needs no stats / coef fragment: it
# runs on the base program, the per-op convs' own (no program switch).
plain = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.LeakyReLU(0.2),
                      nn.Conv2d(128, 128, 3, padding=1, bias=False)).to("xdna", torch.bfloat16)
with torch.no_grad():
    plain(x).cpu()
    with xdna_train.lazy_graph_capture() as nodes:
        plain(x).cpu()
subs = _C.plan_step_graph(nodes)["submissions"]
check("no BatchNorm: one forward submission", [(s["executor"], len(s["stages"])) for s in subs] == [("fwd", 3)], str(subs))
# Read origins must survive catalogue form matching without sorting the
# execution inputs. Nested adds expose operand loss and order reversals.
def tensor(sid):
    return {"s": sid, "sh": [2, 128, 8, 8], "st": [8192, 64, 8, 1],
            "o": 0, "dt": "BFloat16", "x": 1}


def gradient_graph(reverse=False, inplace=False):
    first = [tensor(0), tensor(1)]
    if reverse:
        first.reverse()
    first_sum = tensor(0 if inplace else 2)
    return [
        {"op": "aten::add_.Tensor" if inplace else "aten::add.Tensor", "seq": 41,
         "args": [*first, 1], "w": [0] if inplace else [], "out": [first_sum]},
        {"op": "aten::add.Tensor", "seq": 47,
         "args": [first_sum, tensor(3), 1], "w": [], "out": [tensor(4)]},
        {"op": "aten::leaky_relu_backward.", "seq": 53,
         "args": [tensor(4), tensor(5), 0.2, False], "w": [], "out": [tensor(6)]},
        # A coefficient engine keeps this submission eligible. Identity-only
        # epilogues, even several together, deliberately stay per-op.
        {"op": "aten::native_batch_norm_backward.", "seq": 59,
         "args": [tensor(6), tensor(5), *[
             {"s": sid, "sh": [128], "st": [1], "o": 0, "dt": "BFloat16", "x": 1}
             for sid in range(10, 15)], True, 1e-5, [True, True, True]],
         "w": [], "out": [tensor(7),
             {"s": 15, "sh": [128], "st": [1], "dt": "BFloat16"},
             {"s": 16, "sh": [128], "st": [1], "dt": "BFloat16"}]},
    ]


for reverse, inplace in [(False, False), (True, False), (False, True)]:
    graph = gradient_graph(reverse, inplace)
    stages = _C.plan_step_graph(graph)["stages"]
    epi = next(s for s in stages if s["kind"] == "epi")
    check(f"nested gradient reads: reverse={reverse}, inplace={inplace}",
          epi["gradient_reads"] == [
              {"kind": "outside", "reader": 41, "operand": 0},
              {"kind": "outside", "reader": 41, "operand": 1},
              {"kind": "outside", "reader": 47, "operand": 1}], str(epi))
    check("gradient add origins stay outermost first", epi["gradient_adds"] == [47, 41], str(epi))
    check("finished-gradient fallback declares only lazy add effects",
          epi["result"]["publish"] == "epilogue" and
          bool(epi["result"]["deferred"]) and
          all(effect == {"node": 47, "kind": "add"} for effect in epi["result"]["deferred"]), str(epi["result"]))

# Global reads keep argument/list paths and views, even for host-only nodes.
wide_view = tensor(900)
wide_view.update(sh=[2, 256, 8, 8], st=[16384, 64, 8, 1])
prefix_view = tensor(900)
slice_view = tensor(900)
slice_view.update(sh=[2, 64, 8, 8], o=128)
view_graph = [
    {"seq": 81, "op": "test::views.", "args": [wide_view, prefix_view, [slice_view]], "w": [], "out": []},
    {"seq": 82, "op": "test::write.", "args": [prefix_view], "w": [0], "out": []},
    {"seq": 83, "op": "test::read.", "args": [slice_view], "w": [], "out": []},
]
reads = _C.plan_step_graph(view_graph)["value_reads"]
check("read ledger keeps different zero-offset views", reads[0]["storage"] == reads[1]["storage"] and
      reads[0]["offset"] == reads[1]["offset"] == 0 and reads[0]["shape"][1] == 256 and reads[1]["shape"][1] == 128)
check("read ledger keeps nested-list identity", reads[2]["argument"] == 2 and reads[2]["elements"] == [0] and
      reads[2]["offset"] == 128)
check("read ledger keeps mutation versions", reads[3]["producer"] == -1 and reads[4]["producer"] == 82)

# View interpretation is catalogue data. This host-only op name has no
# engine lowering, but can describe the same logical cat to its conv reader.
def view_image(sid, channels, side):
    return {"s": sid, "sh": [2, channels, side, side], "st": [channels * side * side, side * side, side, 1],
            "o": 0, "dt": "BFloat16", "x": 1}


def view_conv(seq, source, weight, output):
    return {"seq": seq, "op": "aten::convolution_overrideable.",
            "args": [view_image(source, 128, 8),
                     {"s": weight, "sh": [128, 128, 3, 3], "st": [1152, 9, 3, 1], "o": 0, "dt": "BFloat16", "x": 1},
                     None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1],
            "w": [], "out": [view_image(output, 128, 8)]}


composite_graph = [
    {"seq": 91, "op": "test::concat.", "args": [[view_image(901, 64, 4), view_image(902, 64, 4)], 1],
     "w": [], "out": [view_image(903, 128, 4)]},
    {"seq": 92, "op": "aten::upsample_nearest2d.", "args": [view_image(903, 128, 4), [8, 8], None, None],
     "w": [], "out": [view_image(904, 128, 8)]},
    view_conv(93, 904, 905, 906), view_conv(94, 906, 907, 908),
]
try:
    changed = copy.deepcopy(original_catalogue)
    changed["value_views"]["test::concat."] = {"kind": "concat", "input": 0, "dimension": 1}
    _C.set_planner_catalogue(changed)
    projected = next(value for value in _C.plan_step_graph(composite_graph)["value_parts"] if value["reader"] == 93)
    check("new compatible view is catalogue data", len(projected["parts"]) == 2 and
          all(part["channels"] == 64 and part["up"] == 2 for part in projected["parts"]), str(projected))
    check("boundary segment encoding stays explicit", not projected["fixed_parts"] and
          all(part["kind"] == "boundary" for part in projected["parts"]))
    for rule in ({"kind": "missing"}, {"kind": "concat", "input": True, "dimension": 1},
                 {"kind": "nearest2x", "input": 0, "size": 1, "scales": [2, 2]}):
        changed = copy.deepcopy(original_catalogue)
        changed["value_views"]["test::view."] = rule
        rejected = False
        try:
            _C.set_planner_catalogue(changed)
        except (RuntimeError, ValueError):
            rejected = True
        check("invalid native value view rejected", rejected, str(rule))
finally:
    _C.set_planner_catalogue(original_catalogue)

# Eligibility is plan data even before runtime state exists. An empty plan
# must not turn back into the runtime hook's independent parameter selection.
def optimizer_tensor(sid, channels=128):
    return {"s": sid, "sh": [128, channels, 3, 3], "st": [channels * 9, 9, 3, 1], "dt": "BFloat16"}


optimizer = {
    "seq": 71, "op": "aten::_fused_adam_.",
    "args": [[optimizer_tensor(100 + 10 * role), optimizer_tensor(101 + 10 * role, 64)]
             for role in range(4)] + [[], [None, None], 0.001, 0.9, 0.999, 0., 1e-8, False, False, None, None],
    "w": [0, 2, 3], "out": [],
}
selection = _C.plan_step_graph([optimizer])["optimizer_steps"]
check("optimizer plan: select by metadata without runtime state",
      len(selection) == 1 and selection[0]["node"] == 71 and selection[0]["parameters"] == [0], str(selection))
initial_states = selection[0]["initial_states"]
check("optimizer plan: executor comes from catalogue", selection[0]["handler"] ==
      original_catalogue["executors"]["weight_update"]["node_handler"], str(selection))
check("optimizer plan: initial storage exists before runtime state", len(initial_states) == 1 and
      initial_states[0]["parameter"] == 0 and initial_states[0]["cin"] == 128 and initial_states[0]["cout"] == 128 and
      initial_states[0]["state_bytes"] > 0 and initial_states[0]["forward_bytes"] > 0 and initial_states[0]["dx_bytes"] > 0,
      str(initial_states))
context_reads = initial_states[0]["reads"]
check("optimizer plan: parameter and moments have exact input reads", set(context_reads) ==
      {"parameter", "first_moment", "second_moment"} and all(
      context_reads[role]["argument"] == argument and context_reads[role]["elements"] == [0] and
      context_reads[role]["storage"] == optimizer["args"][argument][0]["s"] and context_reads[role]["producer"] == -1
      for role, argument in (("parameter", 0), ("first_moment", 2), ("second_moment", 3))), str(context_reads))
changed = copy.deepcopy(optimizer)
changed["args"][2][0]["s"] = 999
check("optimizer context follows declared moment identity without live state", _C.plan_step_graph([changed])["optimizer_steps"][0]
      ["initial_states"][0]["reads"]["first_moment"]["storage"] == 999)
expected_gradients = [{"parameter": index, "argument": 1, "elements": [index], "kind": "external"}
                      for index in range(2)]
check("optimizer plan: external gradient reads exist without runtime jobs", selection[0]["gradients"] == expected_gradients,
      str(selection[0]["gradients"]))
expected_writes = [{"argument": argument, "elements": [index]}
                   for argument in (0, 2, 3) for index in range(2)]
check("optimizer state recipes declare kernel needs before runtime state", all(
    state["needs"]["capabilities"] == ["state"] and state["needs"]["profile"]
    for state in selection[0]["initial_states"]))
check("optimizer plan: all write barriers exist without runtime state", selection[0]["writes"] == expected_writes,
      str(selection[0]["writes"]))
changed = copy.deepcopy(optimizer)
changed["w"] = [2]
check("optimizer write barriers follow graph declarations", _C.plan_step_graph([changed])["optimizer_steps"][0]["writes"] ==
      [write for write in expected_writes if write["argument"] == 2])
changed["w"] = []
check("optimizer without declared writes has no write barrier", _C.plan_step_graph([changed])["optimizer_steps"][0]["writes"] == [])
changed = copy.deepcopy(optimizer)
changed["args"][1][0]["o"] = 1
selection = _C.plan_step_graph([changed])["optimizer_steps"]
# Parameter 0's gradient read is unsupported (offset): it takes the host
# optimizer. Parameter 1 still steps in the flat arena.
check("optimizer plan: unsupported read leaves only that parameter on the host", selection == [{"node": 71, "handler": "optimizer.adam", "parameters": [], "initial_states": [], "flat": [1], "batches": {"dw": []}, "writes": expected_writes, "gradients": expected_gradients}], str(selection))
changed = copy.deepcopy(optimizer)
changed["args"][11] = True
check("optimizer plan: unsupported semantics stay on compatibility path",
      _C.plan_step_graph([changed])["optimizer_steps"] == [])

# Weight-gradient declarations do not require optimizer state or a placed dX.
weight4 = {"s": 913, "sh": [64, 32, 4, 4], "st": [512, 16, 4, 1], "o": 0, "dt": "BFloat16", "x": 1}
dw_node = {"seq": 81, "op": "aten::convolution_backward_overrideable.",
           "args": [view_image(911, 64, 6), view_image(912, 32, 12), weight4,
                    [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]],
           "w": [], "out": [view_image(914, 32, 12), {**weight4, "s": 915}, None]}
declarations = _C.plan_step_graph([dw_node])["dw_operands"]
check("dW operands without optimizer state or a dX stage", len(declarations) == 1, str(declarations))
if declarations:
    declared = declarations[0]
    check("dW effective phase shapes", declared["primary"] == {
        "transform": "phases", "input": [2, 128, 6, 6], "gradient": [2, 64, 6, 6], "weight": [64, 128, 3, 3]}, str(declared))
    check("dW exact operand reads", declared["reads"] == [{"reader": 81, "operand": i} for i in range(3)])
transformed_geometry = _C.plan_step_graph([dw_node])["transformed_dw_geometry"]
check("transformed dW has effective geometry before jobs", len(transformed_geometry) == 1, str(transformed_geometry))
if transformed_geometry:
    candidate = transformed_geometry[0]
    check("transformed dW native input geometry", candidate["primary"]["geometry"]["cin"] == 128 and
          candidate["primary"]["geometry"]["chunks"] == 2 and not candidate["primary"]["geometry"]["stride2"], str(candidate))
    check("transformed dW effective request does not alias original", candidate["primary"]["request"] == {
        "input": [2,128,6,6], "gradient": [2,64,6,6], "weight": [64,128,3,3],
        "stride": 1, "padding": 1, "transposed": False})
    check("transformed dW absent stem is not selected", candidate["stem"] is None)

changed = copy.deepcopy(dw_node)
changed["args"][9][1] = False
check("no declaration for an unrequested dW", _C.plan_step_graph([changed])["dw_operands"] == [])
changed = copy.deepcopy(dw_node)
changed["args"][0], changed["args"][1] = view_image(916, 32, 12), view_image(917, 64, 6)
changed["args"][6] = True
changed["out"][0] = view_image(918, 64, 6)
declarations = _C.plan_step_graph([changed])["dw_operands"]
check("transposed dW declaration uses reversed operands", len(declarations) == 1 and
      declarations[0]["primary"]["transform"] == "transposed_phases" and
      declarations[0]["primary"]["gradient"] == [2, 64, 6, 6], str(declarations))
changed["args"][7] = [1, 0]
check("unsupported output padding has no transformed declaration", _C.plan_step_graph([changed])["dw_operands"] == [])

# Native dW declarations remain when the corresponding dX stage is dropped.
weight3 = {"s": 943, "sh": [64, 64, 3, 3], "st": [576, 9, 3, 1], "o": 0, "dt": "BFloat16", "x": 1}
native_dw = {"seq": 82, "op": "aten::convolution_backward_overrideable.",
             "args": [view_image(941, 64, 12), view_image(942, 64, 12), weight3,
                      [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]],
             "w": [], "out": [view_image(944, 64, 12), {**weight3, "s": 945}, None]}
native_plan = _C.plan_step_graph([native_dw])
native_recipes = native_plan["native_dw_geometry"]
check("native dW geometry without optimizer state or placed dX", len(native_recipes) == 1, str(native_recipes))
if native_recipes:
    check("native dW exact scalar geometry", native_recipes[0]["geometry"] == {
        "batch": 2, "cin": 64, "cout": 64, "h": 12, "w": 12, "strips": 1, "strip_out": 12,
        "grid_w": 12, "groups": 1, "wp": 14, "chunks": 1, "cochunks": 1, "real_cin": 64, "stride2": False}, str(native_recipes))
    check("native dW exact source reads", native_recipes[0]["reads"] == [{"reader": 82, "operand": i} for i in range(3)])
    check("native dW has declared kernel needs", native_recipes[0]["needs"]["capabilities"] == ["dw"])
for label, argument, value in [("unrequested", 9, [True, False, False]), ("dilation", 5, [2, 2]),
                               ("output padding", 7, [1, 0]), ("groups", 8, 2)]:
    changed = copy.deepcopy(native_dw)
    changed["args"][argument] = value
    check("unsupported native dW " + label, _C.plan_step_graph([changed])["native_dw_geometry"] == [])
changed = copy.deepcopy(native_dw)
changed["args"][0]["dt"] = "Float"
unsupported = _C.plan_step_graph([changed])
check("native dW dtype guard", unsupported["native_dw_geometry"] == [])
check("missing native geometry does not erase logical batch producer", unsupported["deferred_producers"] == native_plan["deferred_producers"])

# Optional bias is a real data read. Its host producer separates submissions,
# not programs. Removing the bias or using an already available bias does not.
bias_tensor = {"s": 940, "sh": [128], "st": [1], "o": 0, "dt": "BFloat16", "x": 1}
bias_graph = [view_conv(10, 900, 910, 901), view_conv(20, 901, 911, 902),
              {"seq": 30, "op": "aten::mean.dim", "args": [view_image(902, 128, 8), [0, 2, 3], False, None],
               "w": [], "out": [bias_tensor]}, view_conv(40, 902, 912, 903), view_conv(50, 903, 913, 904)]
bias_graph[3]["args"][2] = bias_tensor
bias_plan = _C.plan_step_graph(bias_graph)
check("host bias producer separates forward submissions", len(bias_plan["submissions"]) == 2, str(bias_plan["submissions"]))
check("host bias needs no data-path change", all(not sub["boundary"] for sub in bias_plan["submissions"]))
check("bias consumer runs after the host producer", len(bias_plan["submissions"]) == 2 and
      bias_plan["submissions"][1]["start"] == 40)
for bias in (None, {**bias_tensor, "s": 941}):
    available = copy.deepcopy(bias_graph); available[3]["args"][2] = bias
    check("absent/available bias adds no artificial barrier", len(_C.plan_step_graph(available)["submissions"]) == 1)
try:
    missing_bias_read = copy.deepcopy(original_catalogue)
    missing_bias_read["stage_reads"]["conv"] = [rule for rule in missing_bias_read["stage_reads"]["conv"]
                                                   if rule["argument"] != 2]
    _C.set_planner_catalogue(missing_bias_read)
    check("catalogue bias read controls the dependency", len(_C.plan_step_graph(bias_graph)["submissions"]) == 1)
finally:
    _C.set_planner_catalogue(original_catalogue)

print("ALL OK" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
