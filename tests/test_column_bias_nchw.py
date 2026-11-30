"""Compact NCHW column transport and actual arithmetic, with odd BF16 envelopes."""
from pathlib import Path
import ctypes
import subprocess
import sys
from itertools import product

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'xdna_train/_designs'
sys.path.insert(0,str(DESIGN))
from column_bias_nchw import CompactNchw


@pytest.fixture(scope='module')
def kernel(tmp_path_factory):
    library=tmp_path_factory.mktemp('column')/'column.so'
    subprocess.run(['c++','-std=c++17','-shared','-fPIC','-O1','-DXDNA_FLOAT_TRANSPORT_ONLY',
                    str(DESIGN/'float_loss_kernel.cc'),'-o',str(library)],check=True)
    lib=ctypes.CDLL(str(library))
    lib.bf16_column_sum_begin.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
    lib.bf16_column_sum_nchw_step.argtypes=[ctypes.c_void_p]*2+[ctypes.c_uint32]*5
    lib.bf16_column_sum_finish.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
    lib.bf16_column_sum_nchw_combine.argtypes=[ctypes.c_void_p]*2+[ctypes.c_uint32]
    return lib


def addresses(frame):
    if not frame.dimensions:
        return range(frame.offset,frame.offset+frame.length)
    return (frame.offset+sum(i*s for i,(_,s) in zip(at,frame.dimensions,strict=True))
            for at in product(*(range(n) for n,_ in frame.dimensions)))


@pytest.mark.parametrize('shape',[(4,3,7,9),(3,5,1,1),(3,3,1,1),(4,1,1,1),(3,4,2,4),(3,3,1,4097)])
def test_exact_odd_neighbours_and_nd_feeds(kernel,shape):
    import torch

    n,c,h,w=shape
    layout=CompactNchw(*shape)
    # Small dyadic values: every FP32 partial is exact, regardless of torch
    # reduction order. Poison the unused last halfword if one exists.
    x=(torch.arange(n*c*h*w).reshape(shape).remainder(31).sub(15)/16).bfloat16()
    src=np.full(layout.source_bytes//2,0x7fc1,dtype=np.uint16)
    src[:x.numel()]=x.view(torch.int16).numpy().astype(np.uint16).ravel()
    result=[]
    for channel,active,envelope in layout.planes():
        frames=list(layout.feeds('source',0,n,channel,active,envelope))
        addr=np.fromiter((p for f in frames for p in addresses(f)),dtype=np.int64)
        assert addr.size==n*envelope*2 and addr.max()<layout.source_bytes
        records=src.view(np.uint8)[addr].view(np.uint16).reshape(n,envelope)
        out=np.full(2,0xffffffff,dtype=np.uint32)
        kernel.bf16_column_sum_begin(out.ctypes.data,active)
        for b in range(n):
            at,skip=layout.record(b,channel,active,envelope)
            np.testing.assert_array_equal(records[b,skip:skip+active*h*w],
                src[at//2+skip:at//2+skip+active*h*w])
            for first in range(0,envelope,256):
                kernel.bf16_column_sum_nchw_step(records[b,first:].ctypes.data,out.ctypes.data,
                    min(256,envelope-first),first,skip,h*w,active)
        kernel.bf16_column_sum_finish(out.ctypes.data,active)
        result.extend(out.view(np.uint16)[:active])
        if active==1: assert out.view(np.uint16)[1]==0
    np.testing.assert_array_equal(result,x.sum((0,2,3)).view(torch.int16).numpy().astype(np.uint16))


@pytest.mark.parametrize('shape,workers', [((16,3,128,128),32), ((3,5,3,7),17)])
def test_ordered_frame_combine_is_independent_of_worker_split(kernel,shape,workers):
    import torch

    layout=CompactNchw(*shape)
    x=torch.zeros(shape,dtype=torch.bfloat16)
    if workers==32:
        # Fold must see +large, -large, +1 in that order. Grouping the
        # second and third frames into the same worker subtotal loses +1.
        x.view(-1)[0]=2**27
        x.view(-1)[8192]=-2**27
        x.view(-1)[10241]=1
    else:
        x.copy_(torch.arange(x.numel()).reshape(shape).remainder(31).sub(15))
    src=np.zeros(layout.source_bytes//2,dtype=np.uint16)
    src[:x.numel()]=x.view(torch.int16).numpy().view(np.uint16).ravel()
    partials=np.empty((layout.partials_bytes//8,2),dtype=np.uint32)
    for c,active,envelope,fragment,first,count in layout.ordered_frames():
        def step(i,out):
            b,off=divmod(i,envelope//fragment)
            at,skip=layout.record(b,c,active,envelope)
            kernel.bf16_column_sum_nchw_step(src.ctypes.data+at+2*off*fragment,
                out.ctypes.data,fragment,off*fragment,skip,layout.spatial,active)
        serial=np.zeros(2,dtype=np.uint32)
        for i in range(count):
            step(i,serial)
        # Workers publish out of execution order into globally indexed pairs.
        for worker in reversed(range(workers)):
            for i in range(worker,count,workers):
                partials[first+i]=0
                step(i,partials[first+i])
        combined=np.zeros(2,dtype=np.uint32)
        for i in range(0,count,11):
            kernel.bf16_column_sum_nchw_combine(partials[first+i].ctypes.data,
                combined.ctypes.data,min(11,count-i))
        np.testing.assert_array_equal(combined,serial)
        kernel.bf16_column_sum_finish(combined.ctypes.data,active)
        np.testing.assert_array_equal(combined.view(np.uint16)[:active],
            x.sum((0,2,3)).view(torch.int16).numpy().view(np.uint16)[c:c+active])


def test_runtime_fallback_is_scoped_and_single_use(tmp_path):
    source=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
    a=source.index('struct ConvBiasFallbackScope {')
    b=source.index('std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>> dw_by_3x3(',a)
    hook=source[a:b]
    cpp=tmp_path/'claim.cpp'
    cpp.write_text(r'''
#include <cassert>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#define TORCH_INTERNAL_ASSERT(ok, ...) do { if(!(ok)) throw std::logic_error("duplicate"); } while(false)
namespace at { struct Tensor { int data=0; }; }
struct DeferredNode {};
struct Conv3x3wDwJob {};
thread_local const DeferredNode* g_lazy_running;
''' + hook + r'''
int main() {
  const DeferredNode first, nested;
  for (bool attached : {true,false}) {
    int npu=0;
    const auto dy=std::make_shared<const int>(7);
    const std::weak_ptr<const int> weak=dy;
    ConvBiasFallbackScope scope{&first,[dy,&npu]{ ++npu; return at::Tensor{*dy}; }};
    conv_bias_fallback=&scope;
    g_lazy_running=&nested;
    assert(run_selected_conv_bias_fallback().data==0 && npu==0 && scope.call);
    g_lazy_running=&first;
    if(!attached) {
      assert(run_selected_conv_bias_fallback().data==7 && npu==1 && !scope.call);
      bool rejected=false;
      try { run_selected_conv_bias_fallback(); } catch(const std::logic_error&) { rejected=true; }
      assert(rejected && npu==1);
    } else assert(npu==0 && scope.call);
    scope.call=nullptr; // attached path releases the unused retained source
    conv_bias_fallback=nullptr;
    assert(weak.use_count()==1);
  }
}
''')
    exe=tmp_path/'claim'
    subprocess.run(['c++','-std=c++17',str(cpp),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True,timeout=15)
