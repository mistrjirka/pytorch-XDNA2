"""Map logical K4 consumers to the resident Adam engine's physical ports."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ResidentFourPacksTest(unittest.TestCase):
    def test_projection_selects_port_not_consumer_direction(self):
        cxx = shutil.which(os.environ.get('CXX', 'c++'))
        if cxx is None:
            self.skipTest('C++ compiler unavailable')
        native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        source = r'''
#include "dense_linear.h"
#include "optimizer_execution.h"
#include <cassert>
int main() {
  using namespace parameter_layout;
  using namespace parameter_matrix;
  using optimizer_execution::resident_four_packs;
  const auto ordinary = resident_four_packs(Demand{Forward{7, FourForward{true,true}}, Dx{10,1,FourReverse{}}});
  assert(ordinary && ordinary->directions()==3 && ordinary->forward_mode==7 && !ordinary->reverse_bias);
  assert(ordinary->port_to_pack[0]==0 && ordinary->port_to_pack[1]==1);
  const auto transposed = resident_four_packs(Demand{Forward{1, FourReverse{true}}, Dx{10,3,FourForward{true,false}}});
  assert(transposed && transposed->directions()==3 && transposed->forward_mode==3 && transposed->reverse_bias);
  assert(transposed->port_to_pack[0]==1 && transposed->port_to_pack[1]==0);
  const auto reverse_only = resident_four_packs(Demand{Forward{1, FourReverse{true}}, {}});
  assert(reverse_only && reverse_only->directions()==2 && !reverse_only->port_to_pack[0] && reverse_only->port_to_pack[1]==0);
  const auto stem = resident_four_packs(Demand{Forward{0, Stem{2,1}}, {}});
  assert(stem && stem->directions()==1 && stem->stem && stem->stem->stride==2 && stem->stem->padding==1);
  assert(!resident_four_packs(Demand{Forward{1,FourReverse{}},Dx{10,1,FourReverse{true}}}));
  assert(!resident_four_packs(Demand{Forward{1,FourReverse{}},Dx{9,3,FourForward{true,false}}}));
  assert(!resident_four_packs(Demand{Forward{0,Columns{}}, {}}));
  assert(!resident_four_packs(Demand{}));
  using optimizer_execution::resident_pointwise_packs;
  using optimizer_execution::resident_pointwise_shape;
  assert(resident_pointwise_shape({64,128,1}) && resident_pointwise_shape({512,100,1}));
  assert(!resident_pointwise_shape({96,128,1}) && !resident_pointwise_shape({64,128,3}));
  const auto pointwise = resident_pointwise_packs(Demand{Forward{3}, Dx{9,0}});
  assert(pointwise && pointwise->directions()==3 && pointwise->forward_mode==3 && pointwise->dx_slot==9);
  assert(pointwise->port_to_pack[0]==0 && pointwise->port_to_pack[1]==1);
  assert(!resident_pointwise_packs(Demand{Forward{1,Columns{}}, {}}));
  assert(!resident_pointwise_packs(Demand{{},Dx{10,1}}));
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'probe.cpp', Path(folder) / 'probe'
            cpp.write_text(source)
            build = subprocess.run([cxx, '-std=c++20', '-I', str(native), str(cpp), '-o', str(binary)],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            subprocess.run([str(binary)], check=True)
