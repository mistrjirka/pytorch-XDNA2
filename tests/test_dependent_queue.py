"""A failed saved-value read must not drop later write-barrier dependencies."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class DependentQueueTest(unittest.TestCase):
    def test_actual_barrier_preserves_unfinished_reads_on_failure(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        native=(ROOT/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        begin=native.index('void materialize_dependents(XdnaAllocation* allocation,')
        body=native[begin:native.index('\nvoid ensure_host_current(',begin)]
        declaration=next(line.strip() for line in native.splitlines() if line.strip().endswith('>> dependents;'))
        source=r'''
#include <algorithm>
#include <cassert>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
struct XdnaAllocation;
struct XdnaAffine {std::function<void()> work;void values(){work();}};
namespace c10 {
struct StorageImpl { XdnaAllocation* allocation; };
template<class T>using weak_intrusive_ptr=std::weak_ptr<T>;
}
struct XdnaAllocation {
  std::mutex virtual_mutex;
  DECLARATION
  std::list<std::weak_ptr<XdnaAffine>> affine_readers;
  std::function<void()> work;
  int attempts=0;
  bool preserved=false,fail_snapshot=false;
};
XdnaAllocation* xdna_allocation_of(c10::StorageImpl* storage){return storage->allocation;}
void materialize_virtual(c10::StorageImpl*,XdnaAllocation* allocation){
  ++allocation->attempts;
  if(allocation->work)allocation->work();
}
namespace at {struct Tensor {};}
using SavedValueFactory=std::function<at::Tensor(const at::Tensor&)>;
enum class ReadPreservation { AllReaders, DeviceOnly };
struct SavedValueVersion {};
bool preserve_saved_reader(XdnaAllocation*,c10::StorageImpl* storage,std::optional<SavedValueVersion>&,const SavedValueFactory&){
  if(storage->allocation->fail_snapshot)throw std::runtime_error("snapshot failed");
  return storage->allocation->preserved;
}
BODY
int main(){
  for(int fail_at=0;fail_at<3;++fail_at){
    XdnaAllocation root,children[4];
    std::vector<std::shared_ptr<c10::StorageImpl>> owners;
    std::vector<int> order;
    bool fail=true;
    // Expired dependents never become live work during restoration.
    {auto expired=std::make_shared<c10::StorageImpl>();root.dependents.push_back(expired);}
    for(int index=0;index<4;++index){
      owners.push_back(std::make_shared<c10::StorageImpl>(c10::StorageImpl{&children[index]}));
      if(index<3)root.dependents.push_back(owners.back());
      children[index].work=[&,index]{
        assert(root.virtual_mutex.try_lock());root.virtual_mutex.unlock();
        order.push_back(index);
        if(index==fail_at && fail){
          std::lock_guard<std::mutex> guard(root.virtual_mutex);
          root.dependents.push_back(owners[3]);
          throw std::runtime_error("saved read failed");
        }
      };
    }
    bool threw=false;
    try{materialize_dependents(&root);}catch(const std::runtime_error& error){
      threw=true;assert(std::string(error.what())=="saved read failed");
    }
    assert(threw);
    assert(root.dependents.size()==size_t(4-fail_at));
    fail=false;
    materialize_dependents(&root);
    assert(root.dependents.empty());
    for(int index=0;index<4;++index)assert(children[index].attempts==(index==fail_at?2:1));
    std::vector<int> expected;
    for(int index=0;index<=fail_at;++index)expected.push_back(index);
    for(int index=fail_at;index<4;++index)expected.push_back(index);
    assert(order==expected);
    materialize_dependents(&root);
    for(int index=0;index<4;++index)assert(children[index].attempts==(index==fail_at?2:1));
  }
  // Device-only preparation leaves unsupported and affine reads for the bound barrier.
  {
    XdnaAllocation source,children[3];std::vector<std::shared_ptr<c10::StorageImpl>> owners;
    auto affine=std::make_shared<XdnaAffine>();int affine_reads=0;affine->work=[&]{++affine_reads;};
    source.affine_readers.push_back(affine);
    for(auto& child:children){owners.push_back(std::make_shared<c10::StorageImpl>(c10::StorageImpl{&child}));source.dependents.push_back(owners.back());}
    children[1].preserved=true;children[2].fail_snapshot=true;
    bool threw=false;try{materialize_dependents(&source,{},ReadPreservation::DeviceOnly);}catch(const std::runtime_error&){threw=true;}
    assert(threw && source.dependents.size()==2 && source.affine_readers.size()==1 && affine_reads==0);
    assert(source.dependents.front().lock()==owners[0] && source.dependents.back().lock()==owners[2]);
    for(const auto& child:children)assert(child.attempts==0);
    children[2].fail_snapshot=false;
    materialize_dependents(&source,{},ReadPreservation::DeviceOnly);
    assert(source.dependents.size()==2 && affine_reads==0);
    materialize_dependents(&source);
    assert(source.dependents.empty() && affine_reads==1 && children[0].attempts==1 && children[1].attempts==0 && children[2].attempts==1);
  }
  // An affine failure preserves its own tail AND all ordinary readers.
  XdnaAllocation root,child;bool fail=true;std::vector<int> order;
  auto first=std::make_shared<XdnaAffine>(),second=std::make_shared<XdnaAffine>();
  first->work=[&]{assert(root.virtual_mutex.try_lock());root.virtual_mutex.unlock();order.push_back(1);};
  second->work=[&]{order.push_back(2);if(fail)throw std::runtime_error("affine read failed");};
  root.affine_readers={first,second};
  auto owner=std::make_shared<c10::StorageImpl>(c10::StorageImpl{&child});
  root.dependents.push_back(owner);child.work=[&]{order.push_back(3);};
  bool threw=false;try{materialize_dependents(&root);}catch(const std::runtime_error&){threw=true;}
  assert(threw && root.affine_readers.size()==1 && root.dependents.size()==1 && child.attempts==0);
  fail=false;materialize_dependents(&root);
  assert((order==std::vector<int>{1,2,2,3}) && root.affine_readers.empty() && root.dependents.empty());
}
'''.replace('DECLARATION',declaration).replace('BODY',body)
        with tempfile.TemporaryDirectory() as folder:
            cpp,binary=Path(folder)/'dependents.cpp',Path(folder)/'dependents'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++20','-O1','-g0','-fsanitize=address,undefined',
                                  '-no-pie',str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)


if __name__=='__main__':unittest.main()
