"""Exercise the real dW marker/repair/publication path before Adam's bias read."""
from pathlib import Path
import subprocess
import tempfile


def test_dw_prefix_fences_actual_repair_before_optimizer_read():
    root = Path(__file__).resolve().parents[1]
    native = (root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
    def part(start, end):
        i = native.index(start)
        return native[i:native.index(end,i)]
    marker = part('constexpr uint32_t kDrainMarker', '// The host passes\' entries')
    finish = part('std::exception_ptr finish_dw_batch(', 'void XdnaConv3x3wDwRuntime::compute_state(')
    source = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <exception>
#include <immintrin.h>
#include <memory>
#include <stdexcept>
#include <vector>
#define TORCH_CHECK(condition,...) do{if(!(condition))throw std::runtime_error("dW failure");}while(false)
struct XdnaConv3x3wDwRuntime {static constexpr int kRows=1,kCols=1,kAcc=16,kPassBytes=64;};
struct Buffer {alignas(64) uint32_t raw[16]{};void* ptr=raw;size_t bytes=64;void* bo=this;};
struct Rows {bool published=false;
  void validate(const auto& c,size_t,size_t){assert(c);}
  void publish(const auto&,size_t,size_t){published=true;}
};
struct DwBatch {
  struct Item { struct Entry {std::shared_ptr<Rows> output;struct Plan{std::vector<int> passes{1};} plan;} e;size_t off=0;};
  std::vector<Item> items;
  std::shared_ptr<Buffer> c;
};
auto saved_dw_rows(const auto& p){return p;}
struct ScopedMappedCpu {explicit ScopedMappedCpu(const char*){}};
int shim_bo_sync_from_device(void*){return 0;}
struct Counter {int value=0;void fetch_add(int,const auto&){++value;}} g_dw_drain_reissues;
namespace chain_exec {using StreamList=std::vector<int>;struct Targets{};}
using WeightUpdateOwners=std::vector<int>;
using namespace std;
int bias=0,flat_g=0,completions=0;
bool persistent_loss=false;
void host_pass_entries(DwBatch&,auto&,auto&,auto&){}
void submit_weight_update(auto&,auto&,auto&,void* c,const char*){
 auto* b=static_cast<Buffer*>(c);
 if(!persistent_loss)std::fill(std::begin(b->raw),std::end(b->raw),0);
 bias=7;flat_g=9;
}
void complete_dw_batch(DwBatch& b,std::exception_ptr){completions+=b.items.size();}
''' + marker + finish + r'''
int main(){
 for(int mode=0;mode<3;++mode){
  auto rows=std::make_shared<Rows>();auto raw=std::make_shared<Buffer>();
  DwBatch host{{{{rows},0}},raw},state;
  bias=mode?0:7;flat_g=mode?0:9;completions=0;g_dw_drain_reissues.value=0;
  if(mode)mark_drain_starts(host);
  persistent_loss=mode==2;
  bool failed=false;
  try{fence_optimizer_dw_prefix(host,state);}catch(const std::runtime_error&){failed=true;}
  assert(failed==persistent_loss && rows->published==!failed && completions==1 && host.items.empty());
  assert(g_dw_drain_reissues.value==int(mode!=0));
  if(!failed)assert(bias==7 && flat_g==9);
 }
}
'''
    with tempfile.TemporaryDirectory() as directory:
        exe=Path(directory)/'repair'
        subprocess.run(['g++','-std=c++20','-include','atomic','-x','c++','-','-o',str(exe)],input=source,text=True,check=True)
        subprocess.run([str(exe)],check=True)
