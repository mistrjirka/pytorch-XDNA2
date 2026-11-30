"""Coefficient writes follow consumer slots and preserve saved-stat replicas."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class CoefficientLayoutTest(unittest.TestCase):
    def test_matrix_and_identity_placements_slots_replicas_and_extents(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        source = r'''
#include "coefficient_layout.h"
#include "instruction_binding.h"
#include "../_designs/bn_affine_packet.h"
#include <cassert>
int main(){
  using namespace coefficient_layout;
  for(int64_t blocks:{1,2,4})for(int64_t chunks:{1,2})for(int64_t outputs:{1,2,4})for(int64_t stride:{2,10}){
    auto plan=matrix(blocks,chunks,outputs,stride);
    assert(plan.object_stride==stride && plan.writes.size()==size_t(blocks*outputs));
    std::vector<std::vector<int>> buffers(size_t(outputs),std::vector<int>(size_t(blocks*chunks*stride+2),-1));
    std::vector<int> saved(size_t(blocks),0);
    size_t at=0;
    for(int64_t source=0;source<blocks;++source)for(int64_t output=0;output<outputs;++output){
      const auto& write=plan.writes.at(at++);
      assert(write.source_block==size_t(source) && write.buffer_block==size_t(output));
      assert(write.object_offset==uint64_t(source*chunks*stride) && write.save_statistics==(output==0));
      assert(write.byte_offset(9216)==uint64_t(source*chunks*stride*9216));
      for(int64_t c=0;c<chunks;++c)buffers[write.buffer_block].at(size_t(write.object_offset+c*stride))=int(source*10+c);
      if(write.save_statistics)++saved[write.source_block];
    }
    for(int64_t output=0;output<outputs;++output)for(size_t i=0;i<buffers[size_t(output)].size();++i){
      const int expected=i<size_t(blocks*chunks*stride) && i%size_t(stride)==0?int(i/size_t(chunks*stride)*10+i/size_t(stride)%size_t(chunks)):-1;
      assert(buffers[size_t(output)][i]==expected);
    }
    for(int count:saved)assert(count==1);
  }
  for(int64_t blocks:{1,2,4})for(int64_t chunks:{1,2})for(int64_t slot:{0,1}){
    auto plan=identity(blocks,slot);
    assert(plan.object_stride==2 && plan.writes.size()==size_t(blocks));
    std::vector<std::vector<int>> buffers(size_t(blocks),std::vector<int>(size_t(2*chunks+2),-1));
    std::vector<int> saved(size_t(blocks),0);
    for(size_t i=0;i<plan.writes.size();++i){
      const auto& write=plan.writes[i];
      assert(write.source_block==i && write.buffer_block==i && write.object_offset==uint64_t(slot) && write.save_statistics);
      for(int64_t c=0;c<chunks;++c)buffers[i].at(size_t(write.object_offset+2*c))=int(i*10+c);
      if(write.save_statistics)++saved[i];
    }
    for(size_t block=0;block<buffers.size();++block)for(size_t i=0;i<buffers[block].size();++i)
      assert(buffers[block][i]==(i<size_t(chunks*2) && i%2==size_t(slot)?int(block*10+i/2):-1));
    for(int count:saved)assert(count==1);
  }
  // Owned U-Net C128 coefficient sink: both writer starts in view 0.
  // The old identity stride sends the second writer to 0x4800.
  const auto owned=owned_sink(1);
  const auto old=identity(1,0);
  constexpr size_t object=9216, coefficient_payload=4096;
  auto sink_bytes=owned_sink_bytes(owned,2,object);
  assert(sink_bytes==object+coefficient_payload);
  assert(instruction_binding::checked_bo_offset(0,0,sink_bytes)==0);
  assert(instruction_binding::checked_bo_offset(0,owned.object_stride*object,sink_bytes)==object);
  assert(object+coefficient_payload<=sink_bytes);
  bool old_rejected=false;
  try {instruction_binding::checked_bo_offset(0,old.object_stride*object,object);}
  catch(const std::out_of_range&) {old_rejected=true;}
  assert(old_rejected && old.object_stride*object==0x4800);
  // Folded affine view 1 is not the coefficient sink. Its second half
  // stays at 4096; identity consumers still get two interleaved slots.
  assert(instruction_binding::checked_bo_offset(0,bn_affine_packet::half_bytes,object)==4096);
  assert(2*bn_affine_packet::half_bytes<=object);
  assert(identity(1,1).object_stride==2 && identity(1,1).writes[0].object_offset==1);
  for(auto values:std::vector<std::vector<int64_t>>{{0,1,1,2},{1,0,1,2},{1,1,0,2},{1,1,1,0},{-1,2,2,10}}){
    bool rejected=false;try{matrix(values[0],values[1],values[2],values[3]);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  for(auto values:std::vector<std::vector<int64_t>>{{0,0},{-1,0},{1,-1},{1,2}}){
    bool rejected=false;try{identity(values[0],values[1]);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  bool rejected=false;try{matrix(std::numeric_limits<int64_t>::max(),2,1,2);}catch(const std::length_error&){rejected=true;}assert(rejected);
  rejected=false;try{matrix(2,1,1,std::numeric_limits<int64_t>::max());}catch(const std::length_error&){rejected=true;}assert(rejected);
  Placement huge{0,0,std::numeric_limits<uint64_t>::max(),false};
  rejected=false;try{huge.byte_offset(2);}catch(const std::length_error&){rejected=true;}assert(rejected);
  rejected=false;try{Placement{0,0,0,false}.byte_offset(0);}catch(const std::length_error&){rejected=true;}assert(rejected);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "coefficient_layout.cpp", Path(folder) / "coefficient_layout"
            cpp.write_text(source)
            root = Path(__file__).resolve().parents[1]
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
