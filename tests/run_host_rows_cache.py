"""Two whole zero-offset views of one storage must not share packed row layouts."""
import torch
import xdna_train
from xdna_train import device

C = device._C
torch.manual_seed(0)
convs = torch.nn.ModuleList([torch.nn.Conv2d(cin, 128, 3, padding=1, bias=False) for cin in (256, 128)])
with torch.no_grad():
    for index, conv in enumerate(convs):
        conv.weight.zero_()
        start = 128 if index == 0 else 0
        conv.weight[:, start:start + 128, 1, 1].copy_(torch.eye(128))
convs = convs.to("xdna", torch.bfloat16)


def image():
    return torch.cat([torch.full((1, 128, 8, 8), .125), torch.full((1, 128, 8, 8), .5)], 1).to("xdna", torch.bfloat16)


def check(x, expected):
    # Both views satisfy the planner's whole() rule, but they have different
    # shapes and packed row strides. The larger view goes first so the old
    # bug reads wrong rows within an allocation, not outside its extent.
    C.record_submissions(True)
    with torch.no_grad():
        y = convs[0](x) + convs[1](x[:, :128])
    xdna_train.synchronize()
    cpu = y.cpu()
    submissions = C.record_submissions(False)
    assert torch.equal(cpu, torch.full_like(cpu, expected)), (cpu.min().item(), cpu.max().item(), expected)
    return submissions


x = image()
for step in range(3):
    submissions = check(x, .625)
    if step >= 1:
        assert submissions, "view-cache check did not enter a planned submission"
with torch.no_grad():
    x.add_(.125)
assert check(x, .875), "updated source did not run in the planned path"
# Inference inputs have no TensorImpl version counter. Their allocation write
# epoch still participates in the common packed-input signature.
with torch.inference_mode():
    check(image(), .625)
print("ALIASED WHOLE VIEWS, SOURCE UPDATE AND INFERENCE INPUT ROW CACHE OK", flush=True)
