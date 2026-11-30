"""Composite dW private publication describes the actual Materialize plane width."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CompositeDwRowsTest(unittest.TestCase):
    def test_actual_publication_and_row_layout_match_canonical_projection(self):
        native = (ROOT / 'xdna_train/_native/torch_xdna_device.cpp').read_text()
        begin = native.index('    auto rows=grid.row_value(projection.rows,', native.index('  for(const auto& operand:preparation->composites)'))
        publication = native[begin:native.index('\n', begin)]
        executor = (ROOT / 'xdna_train/_native/chain_executor.inc').read_text()
        begin = executor.index('  window_inputs::RowStorage row_storage(')
        methods = executor[begin:executor.index('  at::Tensor rows_tensor(', begin)]
        source = r'''
#include "row_input_projection.h"
#include <cassert>
#include <memory>
#define TORCH_CHECK(ok,...) do{if(!(ok))throw std::runtime_error("invalid rows");}while(false)
struct Packed {
 std::vector<uint16_t> memory; void* ptr; size_t bytes;
 explicit Packed(size_t size):memory(size/2),ptr(memory.data()),bytes(size){}
};
using Conv3x3wPacked=Packed;
struct XdnaConvRows {
 const uint16_t* base=nullptr; Packed* npu=nullptr;
 int64_t margin=0,block_stride=0,row_stride=0,wp=0,rows=0;
 bool zero_padding=false,zero_channels=false;
 std::shared_ptr<Packed> buffer;
};
struct Grid {
 int64_t wp=35,m_total=420;
 static int64_t bw(int64_t channels){return std::min<int64_t>(128,window_inputs::padded_channels(channels));}
 size_t dbytes(int64_t channels)const{return size_t(4096+wp+1)*bw(channels)*2;}
''' + methods + r'''
};
struct Projection {
 row_input_projection::Read read;std::shared_ptr<Packed> rows;
 int64_t width()const{return std::max<int64_t>(128,window_inputs::padded_channels(read.channels));}
};
int main(){
 Grid grid;
 for(int64_t channels:{1,64,128,192,256}){
  step_graph::Tensor parent;parent.sizes={2,channels,4,33};parent.dtype="BFloat16";
  Projection projection{{{},parent,0,channels},{}};
  const auto count=(projection.width()+127)/128;
  projection.rows=std::make_shared<Packed>(grid.dbytes(projection.width())*size_t(count));
''' + publication + r'''
  assert(rows->row_stride==128 && rows->zero_channels && rows->zero_padding);
  assert(rows->npu==projection.rows.get() && rows->buffer==projection.rows);
  assert(rows->block_stride==int64_t(grid.dbytes(projection.width())/2));
  assert(rows->base==projection.rows->memory.data()+(grid.wp+1)*128);
  const auto layout=grid.row_storage(projection.width(),projection.rows->bytes,128);
  for(int64_t block=0;block<count;++block){
   const auto offset=window_inputs::read_offset(layout,{grid.wp,grid.m_total,projection.width(),4096,block});
   assert(offset && *offset==size_t(block)*grid.dbytes(projection.width()));
  }
 }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / 'rows.cpp'
            binary = cpp.with_suffix('')
            cpp.write_text(source)
            built = subprocess.run(['c++', '-std=c++17', '-O1', '-fsanitize=address,undefined',
                                    '-fno-pie', '-no-pie', '-I'+str(ROOT/'xdna_train/_native'),
                                    str(cpp), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
