"""Exercise the dW bias BO pin with real c10 StorageImpl/DataPtr moves.

Only link libtorch's preinstalled libc10. Never import/build the XDNA backend.
"""
from importlib.util import find_spec
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_bias_bo_survives_adoption_and_independent_output_lifetimes(tmp_path):
    source = (ROOT / 'xdna_train/_native/torch_xdna_device.cpp').read_text()

    def span(first, last, start=0):
        i = source.index(first, start)
        return source[i:source.index(last, i)]

    owner = span('struct DwBiasBo {', 'struct XdnaAllocation {')
    release = span('    if (allocation->bo != nullptr) {', '    allocation->magic = 0;',
                   source.index('struct XdnaAllocator final'))
    typed = span('struct DwBiasDeviceValue final', 'void bind_dw_bias(') if 'struct DwBiasDeviceValue final' in source else ''
    install = span('  auto owner = std::make_shared<DwBiasBo>();', '  // Adopt a unique logical root,')
    pin = span('  if (!item.bias_pin)', '  if (const auto* state', source.index('void raw_pass_entries('))
    move = span('    const size_t nbytes = sr->nbytes();', '    // A local lazy value moved',
                source.index('void adopt_result('))
    fence = span('  auto reader = std::make_shared<DeferredHostJob>([computation]',
                 '\n}', source.index('void bind_dw_bias('))
    cpp = tmp_path / 'bias_lifetime.cpp'
    cpp.write_text(r'''
#include <c10/core/StorageImpl.h>
#include <cassert>
#include <functional>
#include <memory>
#include <utility>
#include <mutex>
namespace deferred_jobs {struct DeviceValue {virtual ~DeviceValue()=default;};}
namespace allocation_version {struct Stamp {int epoch;};}
struct ShimBo { int value; };
struct CachedBo { ShimBo* bo=nullptr; void* mapped=nullptr; size_t bytes=0; bool host_dirty=false; };
struct { int releases=0; bool dirty=false;
 void release(CachedBo b) { ++releases; dirty=b.host_dirty; delete b.bo; }
} cache;
auto& bo_cache() { return cache; }
''' + owner + r'''
struct DeferredHostJob {
 std::mutex m;
 std::shared_ptr<const deferred_jobs::DeviceValue> value;
 bool dropped=false, done=false;
 int inputs=0;
 std::function<void()> fn;
 explicit DeferredHostJob(std::function<void()> f) : fn(std::move(f)) {}
 void run_or_wait() { assert(!dropped); if(!done){fn();done=true;} }
 void release() { if(!done) { dropped=true; fn=nullptr; } }
};
enum class XdnaCoherency {Clean, HostDirty};
struct Allocation {
 ShimBo* bo=new ShimBo{47};
 void* mapped=bo;
 size_t bytes=256;
 std::shared_ptr<DwBiasBo> dw_bias_bo;
 std::shared_ptr<DeferredHostJob> fence;
 XdnaCoherency coherency=XdnaCoherency::Clean;
};
void release_pending_host_write(Allocation* a) { if(a->fence) a->fence->release(); }
void destroy(void* context) {
 auto* allocation=static_cast<Allocation*>(context);
''' + release + r'''
 delete allocation;
}
struct Job { std::weak_ptr<DwBiasBo> bias_target; };
void install(Allocation* allocation, Job& job) {
''' + install + r'''
}
struct Item { struct { Job* dw; } e; std::shared_ptr<DwBiasBo> bias_pin; };
ShimBo* pin(Item& item) {
''' + pin + r'''
 return bias_bo;
}
const auto cpu=c10::Device(c10::DeviceType::CPU);
auto storage(Allocation* a=nullptr) {
 return c10::make_intrusive<c10::StorageImpl>(c10::StorageImpl::use_byte_size_t{},
   c10::SymInt(a ? a->bytes : 0), at::DataPtr(a ? a->mapped : nullptr,a,a ? destroy : nullptr,cpu),nullptr,false);
}
void adopt(c10::StorageImpl* sr, c10::StorageImpl* so) {
 at::DataPtr old;
 struct { auto device() const { return cpu; } } r;
''' + move + r'''
}
void set_pending_host_write(Allocation* a, std::shared_ptr<DeferredHostJob> reader) { a->fence=std::move(reader); }
void mark_device_dirty(Allocation*) {}
struct Tensor { Allocation* a; int64_t channels; int64_t size(int) const {return channels;} operator Allocation*() const{return a;} };
Allocation* allocation_from_tensor(Tensor tensor) {return tensor.a;}
allocation_version::Stamp allocation_stamp(Allocation&) {return {1};}
''' + typed + r'''
void bind_bias_reader(Tensor bias, const std::shared_ptr<DeferredHostJob>& computation) {
''' + fence + r'''
 assert(bias.a->fence->value);
}
int main() {
 { // Adoption moves the real context, leaving a genuinely empty source.
   Job job;
   auto* a=new Allocation;
   install(a,job);
   auto source=storage(a), target=storage();
   auto original=a->bo;
   auto writer=std::make_shared<DeferredHostJob>([]{});
   bind_bias_reader({a,128},writer);
   adopt(source.get(),target.get());
   assert(source->data_ptr().get_context()==nullptr && target->data_ptr().get_context()==a);
   source.reset();
   Item flight{{&job},{}};
   assert(pin(flight)==original && cache.releases==0);
   a->coherency=XdnaCoherency::HostDirty;
   target.reset();
   assert(cache.releases==0 && original->value==47 && !writer->dropped);
   writer->run_or_wait(); // dW still operates after dbias is discarded
   flight.bias_pin.reset();
   assert(cache.releases==1 && cache.dirty);
   assert(pin(flight)==nullptr); // dead output is not rebound
 }
 { // dW reader may disappear without cancelling a surviving dbias reader.
   Job job;
   auto* a=new Allocation;
   auto bias=storage(a);
   install(a,job);
   int ran=0;
   auto writer=std::make_shared<DeferredHostJob>([&]{
     Item item{{&job},{}};
     assert(pin(item)==a->bo);
     ++ran;
   });
   bind_bias_reader({a,64},writer);
   auto dw_reader=std::make_shared<DeferredHostJob>([writer]{writer->run_or_wait();});
   writer.reset();
   dw_reader->release();
   dw_reader.reset();
   a->fence->run_or_wait();
   assert(ran==1);
   bias.reset();
   assert(cache.releases==2);
 }
 { // Expiration before the dW batch takes a pin has no target or BO retain.
   Job job;
   auto* a=new Allocation;
   auto unread=storage(a);
   install(a,job);
   unread.reset();
   Item item{{&job},{}};
   assert(pin(item)==nullptr && cache.releases==3);
 }
}
''')
    torch_root = Path(find_spec('torch').origin).parent
    target = tmp_path / 'bias_lifetime'
    subprocess.run(['c++', '-std=c++20', '-I' + str(torch_root / 'include'), str(cpp),
                    '-L' + str(torch_root / 'lib'), '-Wl,-rpath,' + str(torch_root / 'lib'),
                    '-lc10', '-o', str(target)], check=True)
    subprocess.run([str(target)], check=True, timeout=15)
