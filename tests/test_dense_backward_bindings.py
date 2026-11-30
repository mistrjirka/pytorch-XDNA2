"""Compile the production dW lowerer in a host-only BO recorder."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_paired_dense_dw_and_frozen_bias_bindings(tmp_path):
    native = ROOT / 'xdna_train/_native'
    source = (native / 'dense_linear_execution.inc').read_text()
    buffer = source[source.index('struct Buffer {'):source.index('// Compute the origin')]
    backward = source[source.index('inline void append_dw'):source.index('inline void append_gradient_add')]
    cpp = tmp_path / 'dense.cpp'
    cpp.write_text(r'''
#include "dw_stream.h"
#include "dense_linear.h"
#include "float_loss_plan.h"
#include <cassert>
#include <cstring>
#include <memory>
#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw std::invalid_argument("binding"); } while (false)
struct ShimBo {};
struct Conv3x3wPacked {
 ShimBo id;
 ShimBo* bo=&id;
 size_t bytes;
 std::vector<uint8_t> data;
 void* ptr;
 explicit Conv3x3wPacked(size_t n) : bytes(n),data(n),ptr(data.data()) {}
 ShimBo* sub(size_t offset,size_t n) { assert(offset+n<=bytes); return bo; }
};
auto acquire_npu_out(size_t n) { return std::make_shared<Conv3x3wPacked>(n); }
auto acquire_npu_out_fresh(size_t n) { return acquire_npu_out(n); }
int shim_bo_sync_to_device(ShimBo*) { return 0; }
namespace chain_exec {
struct Target { ShimBo* bo; uint64_t off; };
using Targets=std::map<int,std::vector<Target>>;
using StreamList=program_stream::StreamList;
}
''' + buffer + backward + r'''
int main() {
  auto& catalogue=program_stream::catalogue();
  catalogue.keys["conv3x3w_dw"]={"", "dw:"};
  catalogue.keys["float_loss"]={"", "rows:"};
  const dense_linear::WeightLayout root(189,129,pixel_columns::Layout(7,27));
  const int64_t b=1025;
  const Buffer x{acquire_npu_out(dense_linear::SampleRows{b,root.k_padded}.bytes())};
  const Buffer dy{acquire_npu_out(dense_linear::SampleRows{b,root.o_padded}.bytes())};
  chain_exec::StreamList streams;
  std::vector<chain_exec::Targets> targets;
  const auto paired=BackwardBuffers::lower(b,root,x,dy,true,true,streams,targets);
  assert(paired.g && paired.bias && streams.size()==1 && targets.size()==1);
  assert(streams[0].arguments.find(" --map-bias 1")!=std::string::npos);
  assert(targets[0].at(0).at(0).bo==x.owner->bo && targets[0].at(1).at(0).bo==dy.owner->bo);
  assert(targets[0].at(2).at(0).bo==paired.g->owner->bo && targets[0].at(3).at(0).bo==paired.bias->owner->bo);
  assert(paired.g->owner->bytes==size_t(root.state_chunks())*2048 && paired.bias->owner->bytes==512);
  const auto frozen=BackwardBuffers::lower(b,root,std::nullopt,dy,false,true,streams,targets);
  assert(!frozen.g && frozen.bias && streams.size()==2 && targets.size()==2);
  assert(streams[1].family=="float_loss" && targets[1].size()==2);
  assert(targets[1].at(0).at(0).bo==dy.owner->bo && targets[1].at(2).at(0).bo==frozen.bias->owner->bo);
  bool rejected=false;
  try { BackwardBuffers::lower(b,root,std::nullopt,dy,true,false,streams,targets); }
  catch (const std::invalid_argument&) { rejected=true; }
  assert(rejected && streams.size()==2 && targets.size()==2);
}
''')
    exe = tmp_path / 'dense'
    subprocess.run(['c++', '-std=c++17', '-I' + str(native), str(cpp), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=15)
