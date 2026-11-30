"""Strided lazy source reads stay correct through real CPU fallback consumers."""
import argparse
import os
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--boundary',action='store_true',help='Exercise real host-row preparation for an NPU consumer')
args=parser.parse_args()
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
os.environ['XDNA_LAZY_GRAPH']='1'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
import torch
import torch.nn.functional as F
import xdna_train

torch.set_num_threads(4)
reference=((torch.arange(48).reshape(2,4,2,3)%17)-8).bfloat16()/8
if args.boundary:
    xdna_train.set_npu_mode(2)
    parent=reference.to('xdna')
    weight=torch.full((1,2,1,1),.5,dtype=torch.bfloat16).to('xdna')
    before=xdna_train.allocator_stats()
    packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)
    output=F.conv2d(F.leaky_relu(parent[:,1:3],negative_slope=.25),weight)
    xdna_train.synchronize()
    after=xdna_train.allocator_stats()
    assert after['lazy_graph_chains']>before['lazy_graph_chains'],'boundary consumer did not run on NPU'
    assert after['lazy_materialized']==before['lazy_materialized'],'boundary expression materialized before its NPU reader'
    assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs==1,'expected one real boundary pack'
    wanted=F.conv2d(F.leaky_relu(reference[:,1:3],negative_slope=.25),torch.full((1,2,1,1),.5,dtype=torch.bfloat16))
    torch.testing.assert_close(output.cpu(),wanted,rtol=0,atol=0)
    print('STRIDED LAZY BOUNDARY OK: one host pack, exact NPU consumer',flush=True)
    raise SystemExit(0)
xdna_train.set_npu_mode(0)
parent=reference.to('xdna')
views=[(parent[:,1:3],reference[:,1:3]),
       (parent[:,:,::2,::2],reference[:,:,::2,::2]),
       (parent[:1,1:3].expand(2,-1,-1,-1),reference[:1,1:3].expand(2,-1,-1,-1))]
xdna_train.synchronize()
for source,expected in views:
    assert not source.is_contiguous()
    before=xdna_train.allocator_stats()
    output=F.leaky_relu(source,negative_slope=.25)
    xdna_train.synchronize()
    after=xdna_train.allocator_stats()
    assert after['lazy_created']>before['lazy_created'],'strided activation did not stay lazy'
    assert after['lazy_materialized']==before['lazy_materialized'],'expression creation read its source'
    torch.testing.assert_close(output.cpu(),F.leaky_relu(expected,negative_slope=.25),rtol=0,atol=0)
source,expected=views[0]
relu=F.relu(source)
other=F.leaky_relu(source,negative_slope=.25)
xdna_train.synchronize()
before=xdna_train.mapped_cpu_stats()
summed=relu+other
xdna_train.synchronize()
torch.testing.assert_close(summed.cpu(),F.relu(expected)+F.leaky_relu(expected,negative_slope=.25),rtol=0,atol=0)
after=xdna_train.mapped_cpu_stats()
assert after.get('aten::add.lazy',{}).get('calls',0)>before.get('aten::add.lazy',{}).get('calls',0),'CPU lazy add path was not exercised'
relu=F.relu(source)
xdna_train.synchronize()
gradient=torch.full(expected.shape,.5,dtype=torch.bfloat16)
before=xdna_train.mapped_cpu_stats()
actual=torch.ops.aten.threshold_backward(gradient.to('xdna'),relu,0)
xdna_train.synchronize()
torch.testing.assert_close(actual.cpu(),torch.ops.aten.threshold_backward(gradient,F.relu(expected),0),rtol=0,atol=0)
after=xdna_train.mapped_cpu_stats()
assert after.get('aten::threshold_backward.lazy',{}).get('calls',0)>before.get('aten::threshold_backward.lazy',{}).get('calls',0),'CPU lazy derivative path was not exercised'
# An actual write preserves the old strided read before replacing its parent.
saved=F.leaky_relu(source,negative_slope=.25)
xdna_train.synchronize()
parent.copy_(torch.full_like(reference,7).to('xdna'))
xdna_train.synchronize()
torch.testing.assert_close(saved.cpu(),F.leaky_relu(expected,negative_slope=.25),rtol=0,atol=0)
print('STRIDED LAZY CPU SOURCES OK: exact views, broadcast, add, derivative, old version',flush=True)
