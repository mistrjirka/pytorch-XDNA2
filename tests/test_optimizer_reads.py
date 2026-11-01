"""Old lazy state readers finish before pending fills are dropped or state changes."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class OptimizerReadsTest(unittest.TestCase):
    def test_actual_preservation_keeps_pending_reads_until_saved_values_finish(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        begin = native.index("void preserve_optimizer_readers(")
        preserve = native[begin:native.index("\n// A step of parameter q", begin)]
        source = r'''
#include <array>
#include <cassert>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
struct Saved {int value=-1;};
struct Allocation {
  int state=0,host=-1,reads=0;
  std::function<void()> pending;
  std::vector<std::weak_ptr<Saved>> dependents;
};
namespace at {struct Tensor {Allocation* allocation;};}
bool gradient_claimed=false,fail_read=false;
Allocation* allocation_from_tensor(const at::Tensor& tensor){return tensor.allocation;}
void materialize_dependents(Allocation* allocation){
  auto deps=std::move(allocation->dependents);
  for(const auto& weak:deps)if(auto saved=weak.lock()){
    assert(!gradient_claimed && allocation->pending);
    allocation->pending();saved->value=allocation->host;
  }
}
''' + preserve + r'''
int main(){
  for(int mode=0;mode<4;++mode){
    std::array<Allocation,3> allocations;
    std::array<std::shared_ptr<Saved>,3> saved;
    for(size_t i=0;i<3;++i){
      auto* a=&allocations[i];a->state=10+i;
      a->pending=[a]{if(fail_read)throw std::runtime_error("saved read failed");a->host=a->state;++a->reads;};
      if(mode!=1){saved[i]=std::make_shared<Saved>();a->dependents.push_back(saved[i]);}
      if(mode==2)saved[i].reset();
    }
    at::Tensor p{&allocations[0]},m{&allocations[1]},v{&allocations[2]};
    fail_read=mode==3;bool failed=false;
    try{preserve_optimizer_readers(p,m,v);}catch(const std::runtime_error&){failed=true;}
    assert(failed==(mode==3));
    if(failed){for(auto& a:allocations)assert(a.pending && a.state<20 && a.reads==0);continue;}
    gradient_claimed=true;
    for(auto& a:allocations){a.pending=nullptr;a.state=20;}
    for(size_t i=0;i<3;++i){
      if(mode==0)assert(saved[i]->value==10+int(i) && allocations[i].reads==1);
      else assert(allocations[i].reads==0);
    }
    gradient_claimed=false;
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "optimizer_reads.cpp", Path(folder) / "optimizer_reads"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", str(cpp), "-o", str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
