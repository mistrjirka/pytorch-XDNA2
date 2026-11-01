"""Saved G reads own only their buffer and geometry, not a parameter entry."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class SavedGradientTest(unittest.TestCase):
    def test_actual_read_after_parameter_collection(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        begin = native.index("template <class F>\nvoid for_each_value(")
        mapping = native[begin:native.index("\nbool eligible(", begin)]
        begin = native.index("void unpack_g(")
        unpack = native[begin:native.index("\n}  // namespace adam_engine", begin)]
        begin = native.index("      auto read = std::make_shared<DeferredHostJob>(", native.index("if (w3_dw_job) {\n    // Snapshot X"))
        callback = native[begin:native.index("\n      set_pending_host_write(gw, read);", begin)]
        source = r'''
#include "adam_layout.h"
#include "deferred_jobs.h"
#include <cassert>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
struct Buffer { bool fail=false; int syncs=0; };
struct Conv3x3wPacked {
  Buffer* bo;
  void* ptr;
  std::vector<uint16_t> data;
  Buffer buffer;
  explicit Conv3x3wPacked(size_t n):data(n){bo=&buffer;ptr=data.data();}
};
int shim_bo_sync_from_device(Buffer* b){++b->syncs;return b->fail ? -1 : 0;}
const char* shim_last_error(){return "test sync failure";}
struct ScopedMappedCpu {explicit ScopedMappedCpu(const char*){}};
#define TORCH_CHECK(ok, ...) do {if(!(ok))throw std::runtime_error("test sync failure");}while(false)
namespace c10 {
struct BFloat16 {
  uint16_t x;
  explicit BFloat16(float f){uint32_t bits;std::memcpy(&bits,&f,4);x=(bits+0x7fff+((bits>>16)&1))>>16;}
};
}
struct Param {
  int64_t cin,cout;
  std::shared_ptr<Conv3x3wPacked> s,f;
};
struct DeferredHostJob {
  std::function<void()> fn;
  deferred_jobs::Inputs inputs;
  DeferredHostJob(std::function<void()> f,deferred_jobs::Inputs i=deferred_jobs::Opaque{}):fn(std::move(f)),inputs(std::move(i)){}
  void run_or_wait(){auto work=std::move(fn);if(work)work();}
};
namespace adam_engine {
using namespace adam_layout;
''' + mapping + unpack + r'''
}
int main(){
  using namespace adam_layout;
  for(const auto dims:{std::array<int64_t,2>{128,256},{256,128}}){
    for(int mode=0;mode<4;++mode){
      auto owner=std::make_unique<Param>();auto* q=owner.get();
      q->cin=dims[0];q->cout=dims[1];
      q->s=std::make_shared<Conv3x3wPacked>(state_chunks(q->cin,q->cout)*kInObj);
      q->f=std::make_shared<Conv3x3wPacked>(1);
      std::weak_ptr<Conv3x3wPacked> saved=q->s,unrelated=q->f;
      std::vector<uint16_t> expected(q->cin*q->cout*9),output(expected.size(),0xffff);
      auto* gw_ptr=output.data();
      // Independent coordinate-to-state indexing catches wrong dimensions or tile order.
      for(int64_t co=0;co<q->cout;++co)for(int64_t ci=0;ci<q->cin;++ci)for(int64_t t=0;t<9;++t){
        const auto c=(((co/128)*(q->cin/64)+ci/64)*9+t)*8+2*((co%128)/32)+(ci%64)/32;
        const auto j=(((ci%32)/8)*4+(co%32)/8)*64+(ci%8)*8+co%8;
        const float f=float((co%23)*17+(ci%29)*3+t-200)/128;
        uint32_t bits;std::memcpy(&bits,&f,4);
        q->s->data[c*kInObj+2*j]=bits;
        q->s->data[c*kInObj+2*j+1]=bits>>16;
        expected[(co*q->cin+ci)*9+t]=c10::BFloat16(f).x;
      }
      bool computed=false;
      auto into_state=std::make_shared<DeferredHostJob>([s=q->s,&computed]{
        assert(s->buffer.syncs==0);computed=true;
      },deferred_jobs::Known{{{0,0}}});
''' + callback + r'''
      // Replacing a live entry must not redirect its old saved gradient either.
      if(mode==1)q->s=std::make_shared<Conv3x3wPacked>(1);
      if(mode==2)saved.lock()->buffer.fail=true;
      owner.reset();
      assert(unrelated.expired() && !saved.expired());
      assert(deferred_jobs::matches_producers(read->inputs,[](uint64_t producer){return producer==0;}));
      if(mode==3){
        read.reset();into_state.reset();
        assert(!computed && saved.expired());
        continue;
      }
      bool failed=false;
      try{read->run_or_wait();}catch(const std::runtime_error&){failed=true;}
      assert(computed && failed==(mode==2));
      if(mode!=2)assert(output==expected);
      read.reset();into_state.reset();
      assert(saved.expired());
    }
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "saved_gradient.cpp", Path(folder) / "saved_gradient"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                                    "-fno-omit-frame-pointer", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
