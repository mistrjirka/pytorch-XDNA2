import os, sys, json
import torch
sys.path.insert(0, os.environ["NIS_ROOT"])
from models import MyNet
from train import ImageGenLoss
import xdna_train
xdna_train.register_xdna_device()
from torch.profiler import profile, ProfilerActivity
dt = torch.bfloat16
torch.manual_seed(0)
dev = "xdna"
model = MyNet(3,3,5).to(dev, dt)
loss_fn = ImageGenLoss(4.0, 6.0, device=dev).to(dev, dt)
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
g = torch.Generator().manual_seed(1)
x = torch.randn(40,3,36,36,generator=g).to(dev).to(dt); y = torch.rand(40,3,36,36,generator=g).to(dev).to(dt)
def step():
    l = loss_fn(model(x), y); opt.zero_grad(); l.backward(); opt.step(); l.item()
for _ in range(10): step()
with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
    step()
prof.export_chrome_trace(sys.argv[1])
