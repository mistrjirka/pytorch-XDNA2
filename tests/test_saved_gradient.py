"""Native state drains retain immutable raw G through the existing five-pointer ABI."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class SavedGradientTest(unittest.TestCase):
    def test_actual_native_snapshot_targets_and_pass_offsets(self):
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if compiler is None:
            self.skipTest('C++ compiler unavailable')
        root = Path(__file__).resolve().parents[1]
        native = (root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start = native.index('  void state_pass_entries(')
        method = native[start:native.index('  void compute_state(', start)].replace(
            'program_stream::catalogue()', 'fixture_catalogue()')
        source = r'''
#include "dw_stream.h"
#include <cassert>
#include <map>
#include <memory>
#include <string>
#include <vector>
struct ShimBo {};
struct Conv3x3wPacked {};
using Conv3x3wDwPlan=dw_stream::Plan;
struct Conv3x3wDwJob {
  std::shared_ptr<Conv3x3wPacked> x_buf,d_buf,x_rows,d_rows;
};
struct TestCatalogue {
  std::string submission_key(const char* family,const std::string& key) const {
    assert(std::string(family)=="conv3x3w_dw");return "dw:"+key;
  }
};
const TestCatalogue& fixture_catalogue(){static TestCatalogue c;return c;}
namespace chain_exec {
struct Target {ShimBo* bo;uint64_t off;};
using Targets=std::map<uint32_t,std::vector<Target>>;
struct Entry {std::string family,key,args;std::vector<int> selectors;};
using StreamList=std::vector<Entry>;
}
struct XdnaConv3x3wDwRuntime {
  static constexpr uint64_t kPassBytes=6*4*6144*4;
  ShimBo x,d;
  ShimBo* operand_bo(const Conv3x3wDwPlan&,const std::shared_ptr<Conv3x3wPacked>& buffer,
                    const std::shared_ptr<Conv3x3wPacked>&,int64_t,int64_t){return buffer?&x:&d;}
''' + method + r'''
};
int main(){
  XdnaConv3x3wDwRuntime rt;
  Conv3x3wDwPlan plan;plan.chunks=4;plan.cochunks=4;
  plan.passes=dw_stream::describe(dw_stream::Recipe(1,10,4,4,false),
      dw_stream::Inputs(dw_stream::DirectRows(128,10000),dw_stream::DirectRows(128,20000)));
  Conv3x3wDwJob job;job.x_buf=std::make_shared<Conv3x3wPacked>();
  ShimBo state,raw;
  for(bool snapshot:{false,true}){
    chain_exec::StreamList stream;std::vector<chain_exec::Targets> targets;
    const uint64_t base=(uint64_t(1)<<32)+64;
    rt.state_pass_entries(stream,targets,&state,plan,job,snapshot?&raw:nullptr,base);
    assert(stream.size()==4 && targets.size()==4);
    for(size_t i=0;i<4;++i){
      const auto expected=dw_stream::state_pass(plan.passes[i],snapshot);
      assert(stream[i].key=="dw:"+expected.key && stream[i].args==expected.args);
      assert(targets[i].size()==(snapshot?4:3));
      assert(targets[i].at(0)[0].bo==&rt.x && targets[i].at(1)[0].bo==&rt.d);
      assert(targets[i].at(2)[0].bo==&state && targets[i].at(2)[0].off==0);
      if(snapshot)assert(targets[i].at(3)[0].bo==&raw && targets[i].at(3)[0].off==base+i*rt.kPassBytes);
    }
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder)/'native_snapshot.cpp', Path(folder)/'native_snapshot'
            cpp.write_text(source)
            build = subprocess.run([compiler, '-std=c++17', '-O1', '-g', '-fsanitize=address,undefined',
                                    '-I', str(root/'xdna_train/_native'), str(cpp), '-o', str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
