"""Exercise the actual executor gate using simulated BOs and native stamps."""
from pathlib import Path
import subprocess


NATIVE = Path(__file__).resolve().parents[1] / 'xdna_train/_native'


def test_direct_cast_owner_gate(tmp_path):
    source = (NATIVE / 'float_loss_execution.inc').read_text()
    gate = source.split('  void check_direct_cast_owners() const {', 1)[1].split('\n  bool bind()', 1)[0]
    cpp = r'''
#include "allocation_version.h"
#include <cassert>
#include <memory>
#include <stdexcept>
#include <vector>
#define TORCH_CHECK(ok, message) if (!(ok)) throw std::runtime_error(message)
using namespace allocation_version;
struct Allocation { std::shared_ptr<const Identity> id=std::make_shared<const Identity>(); unsigned epoch=2; };
struct Storage { Allocation a; };
struct StorageRef {Storage* p; Storage* unsafeGetStorageImpl()const{return p;}};
// Replace only the tensor/storage transport with a fixture; stamps are real.
struct T { Storage* p; int view;
  StorageRef storage()const{return {p};}
  bool is_alias_of(const T& t)const{return p==t.p;}
};
bool tensor_view_matches(const T& t,int v){return t.view==v;}
Allocation* allocation_from_tensor(const T& t){return &t.p->a;}
bool allocation_matches(const std::optional<Stamp>& s,Allocation& a){return matches(s,a.id,a.epoch);}
struct Rows { bool initialized_c3_word=true; std::shared_ptr<int> buffer=std::make_shared<int>(); int npu=3,base=9; };
struct Publication {int view; Stamp version; Rows rows;};
std::optional<Publication> publication;
auto capture_row_storage(Storage*) {return publication;}
bool published_rows_current(const T& t,const Publication& p){return p.version.matches(t.p->a.id,t.p->a.epoch);}
namespace chain_match {const T* tensor_arg(const T& t,int){return &t;}}
namespace row_declarations {bool same_view(int a,int b){return a==b;}}
struct FloatSource {int view; Stamp version;};
bool float_device_current(const T& t, int v,const FloatSource& s){return t.view==v&&s.version.matches(t.p->a.id,t.p->a.epoch);}
bool compact_device_current(const T& t,int v,const Stamp& stamp) {
  return tensor_view_matches(t,v) && allocation_matches(stamp,*allocation_from_tensor(t));
}
struct Exec {
  bool direct_cast=true; std::optional<Publication> rows;
  std::optional<std::pair<T,Stamp>> bf16_boundary;
  std::vector<std::pair<T,FloatSource>> floats;
  std::optional<Stamp> target_stamp; int node=0;
  struct {int output_argument=1;} operation;
  struct Read {int view;}; std::vector<Read> reads{{4}};
  std::vector<T*> order; T target;
  std::optional<int> output_view(int,int,int)const{return 4;}
  void check_direct_cast_owners() const { GATE
};
int main() {
 Storage input,output,recycled;
 T t{&input,4}, dest{&output,4};
 const Stamp source_stamp(input.a.id,2), target_stamp(output.a.id,2);
 Exec e; e.order={&t};e.target=dest;e.target_stamp=target_stamp;
 auto reject=[&]{try {e.check_direct_cast_owners();assert(false);}catch(const std::runtime_error&) {}};
 e.rows=Publication{4,source_stamp,{}};publication=e.rows;e.check_direct_cast_owners();
 publication->rows.buffer=std::make_shared<int>();reject();publication=e.rows;
 ++publication->rows.base;reject();publication=e.rows;
 ++publication->rows.npu;reject();publication=e.rows;
 publication->rows.initialized_c3_word=false;reject();publication=e.rows;
 ++input.a.epoch;reject();--input.a.epoch;
 t.view=5;reject();t.view=4;
 e.rows.reset();e.bf16_boundary=std::make_pair(t,source_stamp);e.check_direct_cast_owners();
 T alias=t;e.order={&alias};e.check_direct_cast_owners();e.order={&t};
 t.p=&recycled;reject();t.p=&input;
 e.target.p=&recycled;reject();e.target.p=&output;
 ++output.a.epoch;reject();--output.a.epoch;
 e.target.view=5;reject();e.target.view=4;
 e.bf16_boundary.reset();e.floats.push_back({t,{4,source_stamp}});e.check_direct_cast_owners();
 ++input.a.epoch;reject();
}
'''.replace('GATE', gate)
    binary = tmp_path / 'cast_owner_gate'
    subprocess.run(['c++', '-std=c++20', '-I', str(NATIVE), '-x', 'c++', '-', '-o', str(binary)],
                   input=cpp, text=True, check=True)
    subprocess.run([binary], check=True)
