"""Tensor-free dW row admission checks actual buffer geometry and extents."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class DwRowInputsTest(unittest.TestCase):
    def test_actual_tensor_or_captured_rows(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        first=native.index('struct Conv3x3wDwInputs {')
        operands=native[first:native.index('struct Conv3x3wDwJob {',first)]
        first=native.index('struct Conv3x3wDwJob {')
        job_type=native[first:native.index('using Conv3x3wDwPlan =',first)]
        first=native.index('std::shared_ptr<Conv3x3wDwJob> make_dw_job(')
        job_factory=native[first:native.index('struct DwInputPreparation;',first)]
        first=native.index('  static std::optional<dw_stream::DirectRows> describe_row_input(')
        admission=native[first:native.index('  // Actual published rows',first)]
        first=native.index('  static Conv3x3wDwInputs prepare_row_inputs(')
        capture=native[first:native.index('  static void describe_passes',first)]
        source=r'''
#include "dw_stream.h"
#include "adam_layout.h"
#include "allocation_version.h"
#include <cassert>
#include <memory>
#include <mutex>
#include <vector>
#include <atomic>
#define TORCH_CHECK(value,...) do{if(!(value))throw std::runtime_error("rejected captured rows");}while(false)
struct Packed {void* ptr;size_t bytes;};
using Conv3x3wPacked=Packed;
struct DwBiasBo;
struct XdnaConvRows {const uint16_t* base;Packed* npu;int64_t row_stride,margin,block_stride,strips,wp;};
namespace at {
struct Tensor {
  std::shared_ptr<XdnaConvRows> rows,phases;
  bool valid=true;
  bool defined()const{return valid;}
  bool is_contiguous()const{return true;}
  int storage_offset()const{return 0;}
  bool is_neg()const{return false;}
  bool is_conj()const{return false;}
  struct Sizes {bool equals(const std::vector<int64_t>&)const{return true;}};
  Sizes sizes()const{return {};}
};
}
struct Allocation {
  std::mutex packed_mutex;
  std::shared_ptr<XdnaConvRows> imported_raster;
  std::vector<int64_t> imported_raster_shape;
  std::optional<allocation_version::Stamp> imported_raster_stamp;
};
bool is_xdna(const at::Tensor&){return false;}
Allocation* allocation_from_tensor(const at::Tensor&){return nullptr;}
bool allocation_matches(const std::optional<allocation_version::Stamp>&,Allocation&){return false;}
'''+operands+r'''
int lookups=0,phase_queries=0;
std::shared_ptr<XdnaConvRows> conv_direct_input(const at::Tensor& tensor,bool){++lookups;return tensor.rows;}
using Conv3x3wDwPlan=dw_stream::Plan;
namespace program_selection {struct Program {};}
namespace deferred_batches {struct Bound {};}
'''+job_type+r'''
std::atomic<uint64_t> g_planned_dw_job_origins{0};
std::optional<uint64_t> planned_deferred_producer(const char*){return 0;}
std::shared_ptr<const program_selection::Program> planned_dw_program(){static auto p=std::make_shared<program_selection::Program>();return p;}
int packed_queries=0;
std::shared_ptr<Packed> take_packed(const at::Tensor&,int64_t){++packed_queries;return std::make_shared<Packed>();}
'''+job_factory+r'''
struct Runtime {
  static constexpr int64_t kGroupOutRows=dw_stream::kGroupOutRows,kKStep=dw_stream::kKStep;
  static at::Tensor direct_x(const Conv3x3wDwPlan& plan,const at::Tensor& tensor){
    ++phase_queries;return plan.stride2 ? at::Tensor{tensor.phases,{},bool(tensor.phases)} : tensor;
  }
'''+admission+capture+r'''
};
int main(){
  std::vector<uint16_t> data(1<<22);const int64_t span=(2048+dw_stream::direct_tail(4))*128;
  Packed storage{data.data(),data.size()*2};
  auto x=std::make_shared<XdnaConvRows>(XdnaConvRows{data.data()+5*128,&storage,128,5,span,1,4});
  auto y=std::make_shared<XdnaConvRows>(XdnaConvRows{data.data()+5*64,&storage,64,5,0,1,4});
  auto plan=[] {Conv3x3wDwPlan p;p.groups=1;p.wp=4;p.strips=1;p.cin=256;p.cout=64;p.chunks=4;p.cochunks=1;return p;};
  {
    auto p=plan();p.stride2=true;
    DwOperands sources{CapturedDwRows{x},CapturedDwRows{y}};
    auto captured=Runtime::prepare_row_inputs(p,sources);
    assert(lookups==0 && phase_queries==0 && captured.input==x && captured.gradient==y && p.x_rs==128 && p.x_bs==span && p.d_rs==64);
    auto job=make_dw_job(p,sources,captured);
    assert(job->x_rows==x && job->d_rows==y && job->producer==0 && job->program==planned_dw_program() && packed_queries==0);
    std::weak_ptr<XdnaConvRows> weak=x;sources.input=at::Tensor{};x.reset();captured.input.reset();assert(!weak.expired());
    x=job->x_rows;
  }
  {
    auto p=plan();lookups=phase_queries=0;
    auto captured=Runtime::prepare_row_inputs(p,{CapturedDwRows{x},at::Tensor{y}});
    assert(captured.input==x && captured.gradient==y && lookups==1 && phase_queries==0);
  }
  {
    auto p=plan();p.stride2=true;lookups=phase_queries=0;
    auto captured=Runtime::prepare_row_inputs(p,{at::Tensor{{},x},CapturedDwRows{y}});
    assert(captured.input==x && captured.gradient==y && lookups==1 && phase_queries==1);
  }
  {
    auto p=plan();++x->wp;bool rejected=false;
    try{Runtime::prepare_row_inputs(p,{CapturedDwRows{x},CapturedDwRows{y}});}catch(const std::runtime_error&){rejected=true;}
    assert(rejected);lookups=phase_queries=0;
    auto captured=Runtime::prepare_row_inputs(p,{at::Tensor{x},at::Tensor{y}});
    assert(!captured.input && captured.gradient==y && !p.x_rs && lookups==2);--x->wp;
  }
  {
    // Four padded phases share one physical split row, not four blocks.
    auto p=plan();
    auto split=std::make_shared<XdnaConvRows>(XdnaConvRows{data.data()+5*256,&storage,256,5,0,1,4});
    auto captured=Runtime::prepare_row_inputs(p,{CapturedDwRows{split},CapturedDwRows{y}});
    assert(captured.input==split && p.x_rs==256 && p.x_bs==0 && !p.x_host);
  }
  {
    auto p=plan();p.wp=100;
    auto captured=Runtime::prepare_row_inputs(p,{at::Tensor{},at::Tensor{}});
    assert(!captured.input && !captured.gradient && p.x_host && p.d_host && p.x_rs==256 && p.d_rs==64);
    p.x_rs=0;p.x_host=false;
    auto job=make_dw_job(p,{at::Tensor{},at::Tensor{}},captured);
    assert(job->x_buf && !job->x_rows && !job->d_rows && packed_queries==1 && g_planned_dw_job_origins==2);
    bool rejected=false;try{CapturedDwRows empty(nullptr);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'capture.cpp',Path(directory)/'capture'
            cpp.write_text(source)
            result=subprocess.run([compiler,'-std=c++17','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                '-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_actual_row_descriptor_and_bounds(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        native=(root/'xdna_train/_native/torch_xdna_device.cpp').read_text()
        start=native.index('  static std::optional<dw_stream::DirectRows> describe_row_input(')
        body=native[start:native.index('  // Actual published rows',start)]
        source=r'''
#include "dw_stream.h"
#include "adam_layout.h"
#include <cassert>
#include <climits>
#include <vector>
struct Packed {void* ptr;size_t bytes;};
struct XdnaConvRows {
  const uint16_t* base;Packed* npu;
  int64_t row_stride=64,margin=5,block_stride=0,strips=1,wp=4;
};
using Conv3x3wDwPlan=dw_stream::Plan;
struct Runtime {
  static constexpr int64_t kGroupOutRows=dw_stream::kGroupOutRows,kKStep=dw_stream::kKStep;
'''+body+r'''
};
int main(){
  Conv3x3wDwPlan plan;plan.groups=1;plan.wp=4;plan.strips=1;
  std::vector<uint16_t> data(1<<22);
  for(int64_t channels:{3,64,128,129,256,512}) {
    const int64_t stride=channels<=64?64:128;
    const int64_t span=(2048+dw_stream::direct_tail(4))*stride;
    const int64_t blocks=(channels+127)/128,origin=16;
    Packed buffer{data.data(),size_t(origin+blocks*span)*2};
    XdnaConvRows rows{data.data()+origin+5*stride,&buffer,stride,5,span,1,4};
    const auto described=Runtime::describe_row_input(plan,rows,channels);
    assert(described && described->stride==stride && described->block_stride==(channels>stride?span:0));
    --buffer.bytes;assert(!Runtime::describe_row_input(plan,rows,channels));++buffer.bytes;
    ++rows.wp;assert(!Runtime::describe_row_input(plan,rows,channels));--rows.wp;
    ++rows.strips;assert(!Runtime::describe_row_input(plan,rows,channels));--rows.strips;
    if(channels>stride){--rows.block_stride;assert(!Runtime::describe_row_input(plan,rows,channels));++rows.block_stride;}
    rows.margin=INT64_MAX;assert(!Runtime::describe_row_input(plan,rows,channels));rows.margin=5;
    rows.base=reinterpret_cast<const uint16_t*>(reinterpret_cast<uintptr_t>(buffer.ptr)-2);
    assert(!Runtime::describe_row_input(plan,rows,channels));
    rows.base=data.data();assert(!Runtime::describe_row_input(plan,rows,channels));
    rows.base=data.data()+origin+5*stride;
    auto bad=plan;bad.groups=INT64_MAX;assert(!Runtime::describe_row_input(bad,rows,channels));
    rows.row_stride=-1;assert(!Runtime::describe_row_input(plan,rows,channels));
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'rows.cpp',Path(directory)/'rows'
            cpp.write_text(source)
            result=subprocess.run([compiler,'-std=c++17','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer',
                '-I',str(root/'xdna_train/_native'),str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(binary)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
