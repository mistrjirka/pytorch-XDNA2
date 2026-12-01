#!/usr/bin/env python3
"""Verify completed spatial rasters feed existing forward stages without hardware."""
import os

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_NPU_MODE'] = '0'

import torch
from torch import nn

import xdna_train
from xdna_train.device import _C


def placement(unary):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 32, 4, bias=False), nn.ReLU(),
                        nn.Conv2d(32, 32, 4)).to('xdna', torch.bfloat16)
    x = torch.randn(2, 3, 16, 16).to('xdna', torch.bfloat16)
    with torch.no_grad(), xdna_train.lazy_graph_capture() as graph:
        y = unary(net(x))
        xdna_train.synchronize()
    return _C.plan_step_graph(graph)['placement']


def check(unary, name, stage):
    rows = placement(unary)
    spatial = [index for index, _, where in rows if where == 'completed direct spatial window']
    assert len(spatial) == 1, rows
    assert any(index > spatial[0] and op == name and where.endswith(f' {stage}')
               for index, op, where in rows), rows


if __name__ == '__main__':
    xdna_train.register_xdna_device()
    check(torch.sigmoid, 'aten::sigmoid.out', 'unary')
    check(torch.relu, 'aten::relu.', 'add')
    print('SPATIAL RASTER PLANNER OK')
