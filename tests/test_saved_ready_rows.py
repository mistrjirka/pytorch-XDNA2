"""Saved row readers own the actual completed buffer, not their mutable parent."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class SavedReadyRowsTest(unittest.TestCase):
    def test_actual_snapshot_factory_views_versions_and_lifetime(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        text=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        def section(start,end):
            at=text.index(start)
            return text[at:text.index(end,at)]
        factory=section('at::Tensor snapshot_ready_rows(', 'void clear_virtual_value(')
        preserve=section('struct SavedFieldRoot {','// Before any access to `allocation`')
        adoption=section('bool adopt_virtual_output_strides(', 'void adopt_result(')
        start=text.index('    auto* allocation = xdna_allocation_of(so.get());',text.index('void adopt_result('))
        registration=text[start:text.index('    g_lg_moved.fetch_add',start)]
        source=r'''
#include "allocation_version.h"
#include "output_storage.h"
#include "state_field_view.h"
#include <variant>
#include <atomic>
#include <cassert>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>
struct XdnaAllocation;
namespace c10 {struct StorageImpl {std::shared_ptr<XdnaAllocation> allocation;};using IntArrayRef=std::vector<int64_t>;
  template<class T>using weak_intrusive_ptr=std::weak_ptr<T>;}
namespace at {
constexpr int kBFloat16=0;
struct Sizes {std::vector<int64_t> values;bool equals(const Sizes& other)const{return values==other.values;}
  size_t size()const{return values.size();}int64_t operator[](size_t i)const{return values[i];}
  auto vec()const{return values;}
  bool operator!=(const std::vector<int64_t>& other)const{return values!=other;}};
struct Storage {std::shared_ptr<c10::StorageImpl> owner;auto* unsafeGetStorageImpl()const{return owner.get();}};
struct Steps:std::vector<int64_t>{using std::vector<int64_t>::vector;using std::vector<int64_t>::operator=;
  auto vec()const{return std::vector<int64_t>(begin(),end());}};
struct Tensor {
  std::shared_ptr<c10::StorageImpl> owner;std::vector<int64_t> shape{1,4,2,3};Steps stride{24,6,3,1};
  int64_t offset=0;int type=0;bool negative=false,conjugate=false,contiguous=true;
  bool defined()const{return bool(owner);}Storage storage()const{return {owner};}
  Sizes sizes()const{return {shape};}const auto& strides()const{return stride;}
  int64_t storage_offset()const{return offset;}int dtype()const{return type;}
  bool is_neg()const{return negative;}bool is_conj()const{return conjugate;}
  bool is_contiguous()const{return contiguous;}
  int dim()const{return int(shape.size());}int scalar_type()const{return type;}
  int64_t size(size_t axis)const{return shape.at(axis);}
  int64_t numel()const{int64_t count=1;for(auto size:shape)count*=size;return count;}
  Tensor as_strided(const Sizes& sizes,const std::vector<int64_t>& strides,int64_t first)const{
    auto result=*this;result.shape=sizes.values;result.stride=strides;result.offset=first;result.contiguous=true;
    int64_t expected=1;for(size_t axis=result.shape.size();axis--;){
      if(result.shape[axis]>1 && strides[axis]!=expected)result.contiguous=false;
      expected*=result.shape[axis];
    }
    return result;
  }
};
}
struct Rows {std::shared_ptr<int> buffer=std::make_shared<int>(1);void* npu=reinterpret_cast<void*>(1);const uint16_t* base=reinterpret_cast<uint16_t*>(2);};
struct Part {at::Tensor source;uint64_t source_epoch=7;int up=1,act=0;};
struct XdnaVirtualValue {
  enum class Composite{None,Other};Composite composite=Composite::None;
  std::shared_ptr<Rows> rows;std::vector<Part> segments,operands;
  std::vector<int64_t> sizes{1,4,2,3},strides{24,6,3,1};int64_t storage_offset=0;int dtype=0;
};
using XdnaConvRows=Rows;
struct XdnaAllocation {
  std::mutex virtual_mutex;std::atomic<uint64_t> write_epoch{7};std::atomic<bool> pending_value{false};
  std::shared_ptr<const allocation_version::Identity> identity=std::make_shared<const allocation_version::Identity>();
  std::shared_ptr<XdnaVirtualValue> virtual_value;std::optional<int> host_rows_copy;
  std::list<c10::weak_intrusive_ptr<c10::StorageImpl>> dependents;
};
XdnaAllocation* xdna_allocation_of(c10::StorageImpl* storage){return storage?storage->allocation.get():nullptr;}
XdnaAllocation* allocation_from_tensor(const at::Tensor& value){return xdna_allocation_of(value.storage().unsafeGetStorageImpl());}
allocation_version::Stamp allocation_stamp(XdnaAllocation& allocation){return {allocation.identity,allocation.write_epoch.load()};}
at::Tensor tensor(){return {std::make_shared<c10::StorageImpl>(c10::StorageImpl{std::make_shared<XdnaAllocation>()})};}
int allocations=0;bool fail=false;std::function<void()> during_allocation;
at::Tensor xdna_empty_like_layout(const at::Tensor& reference){
  if(fail)throw std::runtime_error("allocation failed");++allocations;
  auto result=tensor();result.shape=reference.shape;result.stride=reference.stride;
  if(during_allocation)during_allocation();return result;
}
void set_virtual_value(const at::Tensor& tensor,std::shared_ptr<XdnaVirtualValue> value){
  value->sizes=tensor.shape;value->strides=tensor.stride;value->storage_offset=tensor.offset;value->dtype=tensor.type;
  allocation_from_tensor(tensor)->virtual_value=std::move(value);
}
''' +factory+preserve+adoption+r'''
void register_moved_readers(const std::shared_ptr<c10::StorageImpl>& so){
''' +registration+r'''
}
int main(){
  // Equivalent singleton strides keep independent virtual view descriptions.
  auto result=tensor();result.shape={2,4,1,1};result.stride={4,1,4,4};
  auto old=std::make_shared<XdnaVirtualValue>();old->rows=std::make_shared<Rows>();set_virtual_value(result,old);
  auto* owned=allocation_from_tensor(result);owned->host_rows_copy=1;
  const std::vector<int64_t> canonical{4,1,1,1};
  assert(adopt_virtual_output_strides(result,canonical));
  assert(owned->virtual_value!=old && owned->virtual_value->rows==old->rows && owned->virtual_value->strides==canonical);
  assert((old->strides==std::vector<int64_t>{4,1,4,4}) && owned->write_epoch==7 && !owned->host_rows_copy);
  auto before=owned->virtual_value;owned->host_rows_copy=1;
  assert(!adopt_virtual_output_strides(result,canonical)); // Source record must still match its real view.
  assert(owned->virtual_value==before && owned->host_rows_copy);
  set_virtual_value(result,old);
  assert(!adopt_virtual_output_strides(result,std::vector<int64_t>{8,1,1,1}));
  assert(owned->virtual_value==old && owned->host_rows_copy);
  using V=std::vector<int64_t>;
  // The whole-reshape clone's real 4D view and its retained row metadata.
  assert(output_storage::same_element_offsets(V{8,4096,1,1},V{4096,1,1,1},V{4096,1,4096,4096}));
  assert(!output_storage::same_element_offsets(V{8,4096,1,1},V{4096,1,1,1},V{4097,1,4096,4096}));
  assert(output_storage::same_element_offsets(V{2,1,3},V{3,99,1},V{3,1,1}));
  assert(!output_storage::same_element_offsets(V{2,1,3},V{3,1,1},V{4,1,1}));
  assert(!output_storage::same_element_offsets(V{2,1,3},V{3,1},V{3,1,1}));
  assert(!output_storage::same_element_offsets(V{2,-1,3},V{3,1,1},V{3,1,1}));
  assert(output_storage::same_element_offsets(V{2,0,3},V{3,1,1},V{9,8,7}));
  auto segment=tensor(),operand=tensor(),moved=tensor();
  auto composed=std::make_shared<XdnaVirtualValue>();
  composed->segments={{segment,7}};composed->operands={{operand,7}};
  set_virtual_value(moved,composed);register_moved_readers(moved.owner);
  assert(allocation_from_tensor(segment)->dependents.front().lock()==moved.owner);
  assert(allocation_from_tensor(operand)->dependents.front().lock()==moved.owner);
  auto parent=tensor(),first=tensor(),second=tensor();auto root_owner=parent.owner->allocation;auto* root=root_owner.get();
  auto raw=std::make_shared<XdnaVirtualValue>();raw->rows=std::make_shared<Rows>();root->virtual_value=raw;
  auto reader=std::make_shared<XdnaVirtualValue>();reader->segments={{parent,7,2,3}};
  auto* target=allocation_from_tensor(first);target->virtual_value=reader;
  for(int bad=0;bad<9;++bad){
    auto input=std::make_shared<XdnaVirtualValue>(*reader);target->virtual_value=input;
    auto& part=input->segments[0];
    if(bad==0)++part.source_epoch;
    if(bad==1)++part.source.offset;
    if(bad==2)++part.source.shape[1];
    if(bad==3)++part.source.stride[0];
    if(bad==4)++part.source.type;
    if(bad==5)part.source.negative=true;
    if(bad==6)part.source.conjugate=true;
    if(bad==7)target->pending_value=true;
    if(bad==8)root->pending_value=true;
    std::optional<SavedValueVersion> saved;
    assert(!preserve_saved_reader(root,first.storage().unsafeGetStorageImpl(),saved));
    assert(target->virtual_value==input && allocations==0);
    target->pending_value=false;root->pending_value=false;
  }
  target->virtual_value=reader;
  std::optional<SavedValueVersion> saved;
  fail=true;bool rejected=false;
  try{preserve_saved_reader(root,first.storage().unsafeGetStorageImpl(),saved);}catch(const std::runtime_error&){rejected=true;}
  assert(rejected && target->virtual_value==reader && !saved);fail=false;
  assert(preserve_saved_reader(root,first.storage().unsafeGetStorageImpl(),saved));
  const auto snapshot=target->virtual_value->segments[0].source;
  assert(snapshot.owner!=parent.owner && allocation_from_tensor(snapshot)->virtual_value->rows==raw->rows);
  assert(target->virtual_value->segments[0].up==2 && target->virtual_value->segments[0].act==3 && allocations==1);
  auto other=std::make_shared<XdnaVirtualValue>();other->operands={{parent,7}};
  allocation_from_tensor(second)->virtual_value=other;
  assert(preserve_saved_reader(root,second.storage().unsafeGetStorageImpl(),saved));
  assert(allocation_from_tensor(second)->virtual_value->operands[0].source.owner==snapshot.owner && allocations==1);
  std::optional<SavedValueVersion> stale;
  target->virtual_value=reader;
  during_allocation=[&]{root->identity=std::make_shared<const allocation_version::Identity>();};
  assert(!preserve_saved_reader(root,first.storage().unsafeGetStorageImpl(),stale));
  assert(target->virtual_value==reader);during_allocation={};
  std::weak_ptr<c10::StorageImpl> original=parent.owner;
  target->virtual_value.reset();reader.reset();other.reset();parent.owner.reset();
  assert(original.expired());
  ++root->write_epoch;root->virtual_value.reset();
  assert(allocation_from_tensor(snapshot)->virtual_value->rows && raw->rows->buffer);
  // A typed field provider uses the same exact-reader publication barrier.
  auto field=tensor(),consumer=tensor();auto* field_root=allocation_from_tensor(field);
  auto expression=std::make_shared<XdnaVirtualValue>();expression->segments={{field,7,1,3}};
  auto* output=allocation_from_tensor(consumer);output->virtual_value=expression;
  int copies=0;std::optional<SavedValueVersion> field_saved;
  SavedValueFactory alias=[&](const at::Tensor& input){++copies;return input;};
  assert(!preserve_saved_reader(field_root,consumer.storage().unsafeGetStorageImpl(),field_saved,alias));
  assert(output->virtual_value==expression && !field_saved && copies==1);
  SavedValueFactory error=[](const at::Tensor&)->at::Tensor{throw std::runtime_error("field copy failed");};
  rejected=false;try{preserve_saved_reader(field_root,consumer.storage().unsafeGetStorageImpl(),field_saved,error);}
  catch(const std::runtime_error&){rejected=true;}
  assert(rejected && !field_saved && output->virtual_value==expression);
  SavedValueFactory ready=[&](const at::Tensor& input){++copies;return xdna_empty_like_layout(input);};
  assert(preserve_saved_reader(field_root,consumer.storage().unsafeGetStorageImpl(),field_saved,ready));
  assert(copies==2 && output->virtual_value->segments[0].source.owner!=field.owner);
  assert(output->virtual_value->segments[0].act==3);
  auto another=tensor();allocation_from_tensor(another)->virtual_value=expression;
  assert(preserve_saved_reader(field_root,another.storage().unsafeGetStorageImpl(),field_saved,ready));
  assert(copies==2 && allocation_from_tensor(another)->virtual_value->segments[0].source.owner==saved_snapshot_root(field_saved->snapshot).owner);
  // Different partial reads share one immutable root, not the first read's shape.
  auto partial=field;partial.shape={1,2,2,3};partial.offset=6;partial.contiguous=false;
  auto narrow=field;narrow.shape={1,1,2,3};narrow.offset=0;narrow.contiguous=false;
  auto projected=std::make_shared<XdnaVirtualValue>();projected->segments={{partial,7,1,3}};projected->operands={{narrow,7,1,2}};
  output->virtual_value=projected;std::optional<SavedValueVersion> projected_saved;int root_copies=0;
  SavedValueFactory root_alias=[&](const at::Tensor&)->SavedSnapshot{return SavedFieldRoot{field,24};};
  assert(!preserve_saved_reader(field_root,consumer.storage().unsafeGetStorageImpl(),projected_saved,root_alias));
  assert(!projected_saved && output->virtual_value==projected);
  SavedValueFactory root_copy=[&](const at::Tensor&)->SavedSnapshot{
    ++root_copies;auto root=tensor();root.shape={24};root.stride={1};return SavedFieldRoot{root,24};
  };
  assert(preserve_saved_reader(field_root,consumer.storage().unsafeGetStorageImpl(),projected_saved,root_copy));
  const auto projected_value=output->virtual_value;
  const auto& part=projected_value->segments[0].source;const auto& operand_view=projected_value->operands[0].source;
  assert(part.owner==operand_view.owner && part.owner!=field.owner && root_copies==1);
  assert(part.shape==partial.shape && part.stride==partial.stride && part.offset==6);
  assert(operand_view.shape==narrow.shape && operand_view.offset==0);
  auto third=tensor();allocation_from_tensor(third)->virtual_value=projected;
  assert(preserve_saved_reader(field_root,third.storage().unsafeGetStorageImpl(),projected_saved,root_copy) && root_copies==1);
  assert(allocation_from_tensor(third)->virtual_value->segments[0].source.owner==part.owner);
  auto invalid=std::make_shared<XdnaVirtualValue>(*projected);invalid->operands[0].source.offset=24;output->virtual_value=invalid;
  assert(!preserve_saved_reader(field_root,consumer.storage().unsafeGetStorageImpl(),projected_saved,root_copy));
  assert(output->virtual_value==invalid && root_copies==1);
  const auto& immutable=saved_snapshot_root(projected_saved->snapshot);
  assert(!saved_snapshot_view(SavedFieldRoot{immutable,23},partial).defined());
  auto negative=partial;negative.stride[1]=-1;
  assert(!saved_snapshot_view(projected_saved->snapshot,negative).defined());
  auto repeated=partial;repeated.shape={2,3,2,2};repeated.stride={0,0,0,0};repeated.offset=0;
  assert(saved_snapshot_view(projected_saved->snapshot,repeated).defined());
  for(const auto& shape:std::vector<std::vector<int64_t>>{{},{3},{2,3},{1,2,3},{1,1,1,2,3},{1,1,1,1,2,3}}) {
    auto alias=partial;alias.shape=shape;alias.stride.assign(shape.size(),0);alias.offset=23;alias.contiguous=false;
    auto saved_view=saved_snapshot_view(projected_saved->snapshot,alias);
    assert(saved_view.defined() && saved_view.shape==shape && saved_view.offset==23);
    alias.offset=24;assert(!saved_snapshot_view(projected_saved->snapshot,alias).defined());
  }
  assert(!saved_snapshot_view(SavedSnapshot{immutable},partial).defined());
  ++field_root->write_epoch;output->virtual_value=projected;
  assert(!preserve_saved_reader(field_root,consumer.storage().unsafeGetStorageImpl(),projected_saved,root_copy));
  assert(output->virtual_value==projected && root_copies==1);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'saved.cpp';path.write_text(source);binary=path.with_suffix('')
            built=subprocess.run([compiler,'-std=c++17','-O0','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I',str(root/'xdna_train/_native'),str(path),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=15)
            self.assertEqual(ran.returncode,0,ran.stderr)


if __name__=='__main__':unittest.main()
