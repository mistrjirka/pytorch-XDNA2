"""Logical coefficient links follow declared consumer and affine capabilities."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class CoefficientRelationsTest(unittest.TestCase):
    def test_actual_relation_declaration_uses_capabilities_and_preserves_order(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        native = (root / "xdna_train/_native/chain_executor.inc").read_text()
        start = native.index("  bool declare_coefficient_relations(")
        method = native[start:native.index("\n  bool geometry()", start)]
        source = r'''
#include <cassert>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
struct Exec;
struct Handler {
  void (*coefficient_destination)()=nullptr;
  float (Exec::*coefficient_activation)(size_t)=nullptr;
};
void destination(){}
struct Stage {int src=-1;const Handler* handler;float slope=1.f;std::string scalar{};};
struct Target {int stage=-1,slot=0;float slope=1.f;};
struct Exec {
  size_t n_st=5;
  std::vector<Stage> S;
  std::vector<std::vector<int>> users{5};
  std::vector<bool> stats=std::vector<bool>(5,false);
  std::vector<std::vector<Target>> coef=std::vector<std::vector<Target>>(5);
  std::string reason;
  bool skip(const char* why){reason=why;return false;}
  float activation(size_t k){return S.at(k).slope;}
  float act_slope(size_t k){return S.at(k).slope;}
''' + method + r'''
};
int main(){
  Handler opaque,consumer{destination},affine{nullptr,&Exec::activation};
  for(int mode=0;mode<7;++mode){
    Exec e;e.S={{-1,&opaque},{0,&opaque},{1,&consumer},{1,&affine,0.2f},{3,&consumer}};
    if(mode==0)e.users[1]={2};
    if(mode==1){e.users[1]={3};e.users[3]={4};}
    if(mode==2){e.users[1]={3};e.users[3]={4};e.S[4].src=0;}
    if(mode==3)e.users[1]={0}; // No coefficient input capability.
    if(mode==4){e.users[1]={2,3};e.users[3]={4};} // Two consumers: one coefficient write each.
    if(mode==5)e.S[1].src=-1;
    if(mode==6)e.S[1].src=5;
    const bool ok=e.declare_coefficient_relations(1);
    assert(ok==(mode<5));
    if(mode>=5){for(bool stat:e.stats)assert(!stat);assert(e.reason=="coefficient source has no declared stage");continue;}
    assert(e.stats[0]);for(size_t i=1;i<e.stats.size();++i)assert(!e.stats[i]);
    const auto& targets=e.coef[1];
    if(mode==0)assert(targets.size()==1 && targets[0].stage==2 && targets[0].slot==0 && targets[0].slope==1.f);
    if(mode==1 || mode==2)assert(targets.size()==1 && targets[0].stage==4 && targets[0].slot==(mode==2?1:0) && targets[0].slope==0.2f);
    if(mode==3)assert(targets.empty());
    // The BatchNorm's own consumer first, then the activation's, each with its slope.
    if(mode==4)assert(targets.size()==2 && targets[0].stage==2 && targets[0].slope==1.f &&
                      targets[1].stage==4 && targets[1].slope==0.2f && e.reason.empty());
  }
  // Source/consumer position and activation slope are data, not role tags.
  for(float slope:{0.f,0.125f,1.f}){
    Exec e;e.S={{1,&affine,slope},{3,&opaque},{0,&consumer},{-1,&opaque},{-1,&opaque}};
    e.users[1]={0};e.users[0]={2};
    assert(e.declare_coefficient_relations(1));
    assert(e.stats[3] && e.coef[1].size()==1 && e.coef[1][0].stage==2 && e.coef[1][0].slot==0 && e.coef[1][0].slope==slope);
  }
  // An activation copy (scalar "act") applies its own activation, not the BatchNorm's.
  {
    Exec e;e.S={{-1,&opaque},{0,&opaque},{1,&consumer,0.3f,"act"},{-1,&opaque},{-1,&opaque}};
    e.users[1]={2};
    assert(e.declare_coefficient_relations(1));
    assert(e.coef[1].size()==1 && e.coef[1][0].stage==2 && e.coef[1][0].slope==0.3f);
  }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "coefficient_relations.cpp", Path(folder) / "coefficient_relations"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
