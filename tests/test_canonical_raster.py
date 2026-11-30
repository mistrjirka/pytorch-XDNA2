"""Host contract for the flat BF16 to private 1x1 raster handoff."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CanonicalRasterTest(unittest.TestCase):
    def test_narrow_view_copy_and_padding(self):
        code = r'''
#include "canonical_raster.h"
#include "allocation_version.h"
#include <cassert>
#include <vector>
int main() {
  step_graph::Tensor view; view.dtype="BFloat16"; view.sizes={8,100,1,1}; view.strides={100,1,1,1};
  const int64_t wp=3, rows=8*3*3, stride=128, block=8192*stride;
  auto layout=window_inputs::output_rows(wp,rows,stride,block,size_t(block)*2).value();
  auto plan=canonical_raster::plan(view,1600,layout);
  std::vector<uint16_t> source(800),target(size_t(block),0);
  for(size_t i=0;i<source.size();++i)source[i]=uint16_t(i+1);
  for(const auto& r:plan.copies)for(int64_t n=0;n<r.count;++n)
    for(int64_t j=0;j<r.width/2;++j)target[(r.target+n*r.target_step)/2+j]=source[(r.source+n*r.source_step)/2+j];
  for(int64_t b=0;b<8;++b)for(int64_t c=0;c<128;++c) {
    const auto at=layout.base+(b*3*wp)*stride+c;
    assert(target.at(at)==(c<100?source.at(b*100+c):0));
  }
  for(int64_t i=0;i<layout.base;++i)assert(target[size_t(i)]==0);
  bool rejected=false;try {canonical_raster::plan(view,1598,layout);}catch(const std::invalid_argument&){rejected=true;}
  assert(rejected);view.offset=1;rejected=false;
  try {canonical_raster::plan(view,1600,layout);}catch(const std::invalid_argument&){rejected=true;}
  assert(rejected);
  auto owner=std::make_shared<allocation_version::Identity>();
  auto other=std::make_shared<allocation_version::Identity>();
  std::optional<allocation_version::Stamp> stamp=allocation_version::Stamp(owner,7);
  assert(allocation_version::matches(stamp,owner,7));
  assert(!allocation_version::matches(stamp,owner,8));
  assert(!allocation_version::matches(stamp,other,7));
  owner.reset();assert(!allocation_version::matches(stamp,other,7));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'contract.cpp';binary=source.with_suffix('')
            source.write_text(code)
            built=subprocess.run(['c++','-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  '-I'+str(ROOT/'xdna_train/_native'),str(source),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=20)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_source_publication_and_version_guards(self):
        narrow=(ROOT/'xdna_train/_native/float_loss_execution.inc').read_text()
        backward=(ROOT/'xdna_train/_native/chain_executor.inc').read_text()
        self.assertIn('operation.mode==float_loss_plan::Mode::Narrow && operation.flat && fresh_output()',narrow)
        self.assertIn('values.canonical(*provenance,*read)',backward)
        self.assertIn('backward canonical source producer fell back',backward)
        self.assertIn('backward canonical source changed before dispatch',backward)
        self.assertIn('backward canonical source changed during dispatch',backward)
        self.assertIn('allocation->coherency==XdnaCoherency::DeviceDirty',backward)


if __name__=='__main__':
    unittest.main()
