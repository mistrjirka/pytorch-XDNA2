"""Record the zoo's actual lowered streams and propose whole-step cold programs."""
import json
from pathlib import Path
import shlex
import sys
import tempfile

import torch
import xdna_train
from xdna_train import device, planner_catalogue

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import model_zoo

xdna_train.register_xdna_device()
C = device._C
C.set_program_selection(False)  # exact comparison against the fixed programs
output = Path(sys.argv[1])
names = sys.argv[2:] or ["resnet18", "vgg11_128", "unet", "conv_autoencoder", "style_net"]
results = {}
for name in names:
    torch.manual_seed(0)
    model, batch, loss_fn = model_zoo.MODELS[name]()
    model = model.to("xdna", torch.bfloat16)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    x, y = batch(torch.Generator().manual_seed(0))
    x = x.to("xdna", torch.bfloat16) if x.is_floating_point() else x.to("xdna")
    y = y.to("xdna", torch.bfloat16) if y.is_floating_point() else y.to("xdna")
    losses, fingerprints, lowered, proposals = [], [], [], []
    before = C.allocator_stats()
    boundary_before = before["lazy_graph_boundary_source_snapshots"]
    dw_before = before["lazy_graph_dw_operand_uses"]
    geometry_before = before["lazy_graph_dw_geometry_uses"]
    transformed_geometry_before = before["lazy_graph_transformed_dw_geometry_uses"]
    merge_before = before["lazy_graph_merge_plans_used"]
    saved_before = before["lazy_graph_saved_source_bindings"]
    state_before = before["lazy_graph_optimizer_state_requests"]
    executions_before = before["lazy_graph_optimizer_executions"]
    origins_before = before["lazy_graph_dw_job_origins"]
    claims_before = before["lazy_graph_planned_dw_claims"]
    for step in range(4):
        C.record_submissions(step >= 2)
        C.record_program_streams(step >= 2)
        optimizer.zero_grad()
        loss = loss_fn(model(x).float(), y.float() if y.is_floating_point() else y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        fingerprints.append(C.record_submissions(False))
        records = C.record_program_streams(False)
        lowered.append(records)
        # Every kernel that ran must have been declared before any effect.
        declared = {(k["profile"], tuple(sorted(k["capabilities"]))) for flush in C.take_program_schedules() for k in flush}
        for record in records:
            for stream in record["streams"]:
                need = planner_catalogue.program_requirement(stream["request"])
                actual = (need["profile"], tuple(sorted(need["capabilities"])))
                assert actual in declared, (name, step, stream["key"], actual, sorted(declared))
        if not records:
            continue
        assert len(records) == len(fingerprints[-1])
        for index, record in enumerate(records):
            assert len(record["streams"]) == len(fingerprints[-1][index].splitlines()) - 1
            for stream in record["streams"]:
                tokens = shlex.split(stream["arguments"])
                assert len(tokens) % 2 == 0 and "--program" not in tokens, stream
                arguments = dict(zip(tokens[::2], tokens[1::2]))
                if stream["family"] == "conv3x3w":
                    for field, value in stream["selectors"].items():
                        flag = "max" if field == "maxp" else field.replace("_", "-")
                        assert value == int(arguments.get("--" + flag, 0)), (field, stream)
        with tempfile.TemporaryDirectory() as cache:
            proposal = planner_catalogue.partition_lowered_streams(records, cache, "0123456789abcdef", C.choose_programs)
        assert proposal["status"] == "needs_build" and len(proposal["requests"]) == 1, proposal
        stages, locations = planner_catalogue.lowered_program_stages(records)
        assert len(stages) == sum(len(s["streams"]) for s in records)
        assert proposal["requests"][0]["request"] == planner_catalogue.merge_program_requests([s["request"] for s in stages])
        assert proposal["streams"] == locations
        proposals.append(proposal)
    after = C.allocator_stats()
    boundary_snapshots = after["lazy_graph_boundary_source_snapshots"] - boundary_before
    dw_uses = after["lazy_graph_dw_operand_uses"] - dw_before
    geometry_uses = after["lazy_graph_dw_geometry_uses"] - geometry_before
    transformed_geometry_uses = after["lazy_graph_transformed_dw_geometry_uses"] - transformed_geometry_before
    merge_plans = after["lazy_graph_merge_plans_used"] - merge_before
    saved_bindings = after["lazy_graph_saved_source_bindings"] - saved_before
    state_requests = after["lazy_graph_optimizer_state_requests"] - state_before
    optimizer_executions = after["lazy_graph_optimizer_executions"] - executions_before
    origins = after["lazy_graph_dw_job_origins"] - origins_before
    claims = after["lazy_graph_planned_dw_claims"] - claims_before
    if name == "resnet18":
        assert geometry_uses > 0, "planned native dW geometry was not consumed"
        assert state_requests > 0, "planned optimizer state requests were not consumed"
        assert after["lazy_graph_declared_forward_windows"] > before["lazy_graph_declared_forward_windows"], "early internal-row streams were not consumed"
        assert after["lazy_graph_declared_backward_inputs"] > before["lazy_graph_declared_backward_inputs"], "early backward input declarations were not consumed"
        assert after["lazy_graph_declared_backward_windows"] > before["lazy_graph_declared_backward_windows"], "early backward window streams were not consumed"
        assert after["lazy_graph_declared_epilogue_windows"] > before["lazy_graph_declared_epilogue_windows"], "declared epilogue layouts were not consumed"
        assert optimizer_executions > 0, "optimizer did not use its planned node handler"
        assert origins > 0, "actual dW jobs did not retain planned producer identities"
        assert claims > 0, "optimizer did not claim declared dW producers"
    if name == "unet":
        assert merge_plans > 0, "graph-global merge output plans were not consumed"
        assert saved_bindings > 0, "bounded saved-source bindings were not validated"
    if name == "conv_autoencoder":
        assert transformed_geometry_uses > 0, "planned transformed dW geometry was not consumed"
        assert dw_uses > 0, "planned transformed dW operands were not consumed"
    if name == "style_net":
        assert boundary_snapshots > 0, "ready boundary source metadata was not exercised"
    results[name] = {"losses": losses, "subs": fingerprints, "lowered": lowered, "proposals": proposals}
    output.write_text(json.dumps(results, indent=0))
    print(name, "losses", losses, "lowered streams", [sum(len(s["streams"]) for s in step) for step in lowered],
          "ready boundary snapshots", boundary_snapshots, "planned dW operands", dw_uses, "native dW geometry", geometry_uses, "transformed dW geometry", transformed_geometry_uses, "global merge plans", merge_plans,
          "saved source bindings", saved_bindings, "optimizer state requests", state_requests, "optimizer executions", optimizer_executions, "planned dW origins", origins, "planned dW claims", claims, flush=True)
print("LOWERED WHOLE-STEP PROGRAM PROPOSALS OK", flush=True)
