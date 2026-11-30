"""Exercise the actual dense dbias root construction and pin lifetime on CPU."""
from importlib.util import find_spec
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_dense_bias_root_is_unique_and_padded_at_adoption(tmp_path):
    file = (ROOT / 'xdna_train/_native/dense_linear_execution.inc').read_text()
    helper = file[file.index('inline at::Tensor fresh_dense_bias_root('):file.index('struct BackwardExec final')]
    publish = file[file.index('    if(result.bias) {', file.index('struct BackwardExec final')):
                   file.index('    chain_exec::finish_node(', file.index('struct BackwardExec final'))]
    cpp = tmp_path / 'adoption.cpp'
    cpp.write_text(r'''
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include "dw_stream.h"
#include <cassert>
constexpr int64_t sentry=173;
at::Tensor xdna_empty_like_shape(c10::SymIntArrayRef shape, at::ScalarType dtype) {
  return at::empty_symint(shape,at::TensorOptions().dtype(dtype));
}
void prepare_npu_output(const at::Tensor&) {}
void mark_device_dirty(const at::Tensor&) {}
''' + helper + r'''
int main() {
  for (int64_t c : {1,3,127,128,129,257}) {
    at::Tensor bias_tensor;
    { c10::InferenceMode inference; bias_tensor=fresh_dense_bias_root(c); }
    assert(bias_tensor.is_inference());
    assert(bias_tensor.size(0)==c && bias_tensor.stride(0)==1 && bias_tensor.storage_offset()==0);
    auto* data=bias_tensor.data_ptr<at::BFloat16>();
    const auto bytes=dw_stream::BiasSum(c).output_bytes();
    assert(bias_tensor.storage().nbytes()==size_t(bytes));
    // Model borrow_allocation's deleter holding the source Tensor per pin.
    auto bias_destination=std::make_shared<at::Tensor>(bias_tensor);
    struct { std::shared_ptr<at::Tensor> bias; } result{bias_destination};
    data[bytes/2-1].x=sentry;  // DMA may write the last physical lane
    std::vector<at::Tensor> outputs(2);
''' + publish + r'''
    auto output=std::move(outputs[1]);
    assert(!bias_tensor.defined() && !bias_destination && !result.bias);
    assert(output.use_count()==1 && output.storage().use_count()==1);
    assert(!output.is_neg() && !output.is_conj());
    auto destination=xdna_empty_like_shape({c10::SymInt(c)},at::kBFloat16);
    auto* src=output.storage().unsafeGetStorageImpl();
    auto* dst=destination.storage().unsafeGetStorageImpl();
    assert(src->nbytes()>=dst->nbytes());
    // Actual DataPtr transfer used by adopt_result. A copy would change
    // the address and lose the physically padded tail.
    auto moved=src->set_data_ptr(at::DataPtr(nullptr,output.device()));
    auto old=dst->set_data_ptr(std::move(moved));
    dst->set_nbytes(bytes);
    assert(destination.data_ptr<at::BFloat16>()==data && data[bytes/2-1].x==sentry);
  }
}
''')
    torch = Path(find_spec('torch').origin).parent
    library = torch / 'lib'
    exe = tmp_path / 'adoption'
    subprocess.run(['c++', '-std=c++20', '-I' + str(torch / 'include'),
                    '-I' + str(ROOT / 'xdna_train/_native'), str(cpp), '-L' + str(library),
                    '-Wl,-rpath,' + str(library), '-ltorch_cpu', '-lc10', '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=15)
