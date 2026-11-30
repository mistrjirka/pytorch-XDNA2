"""Absent phase shortcuts must not acquire a padded channel chunk."""
from pathlib import Path
import subprocess
import tempfile


def test_phase_zero_shortcut_matches_host_packet_and_bound_inputs():
    root = Path(__file__).resolve().parents[1]
    native = (root / 'xdna_train/_native/chain_executor.inc').read_text()
    host = native[native.index('    const auto* shortcut = phase->shortcut ? &planned_tensor'):]
    host = host[:host.index('    at::Tensor wt2;')]
    extra = next(line for line in native.splitlines() if 'const int64_t extra = ph == 0 ? ay2' in line)
    binding = next(line for line in native.splitlines() if 'if (ph == 0) x_views.insert' in line)
    helper = ''
    if 'auto phase_shortcut_geometry(' in native:
        start = native.index('  struct PhaseShortcutGeometry')
        helper = native[start:native.index('  void declare_parameter_packing(', start)]
    src = r'''
#include "window_inputs.h"
#include <cassert>
#include <optional>
#include <vector>
struct Tensor {int64_t channels; int64_t size(int) const { return channels; }};
struct Phase {struct Shortcut {Tensor weight,gradient;};std::optional<Shortcut> shortcut;};
struct Grid {static auto pad(int64_t n){return window_inputs::padded_channels(n);}};
struct Exec {
  const Tensor& planned_tensor(const Tensor& t){return t;}
''' + helper + r'''
  void check(const Phase* phase,int expected){
''' + host + r'''
    struct Source {std::vector<int> at;};
    struct Sources {Source dy2;};
    std::vector<Sources> pdx(1);
    const int k=0;
    if(phase->shortcut)pdx[k].dy2.at.push_back(2);
    for(int ph=0;ph<4;++ph){
''' + extra + r'''
      std::vector<int> x_views{1};
''' + binding + r'''
      assert(extra==(ph==0?expected:0));
      assert(x_views.size()==size_t(1+(ph==0 && expected>0)));
      if(extra)assert(shortcut && O2>0);
    }
  }
};
int main(){
  Exec e; Phase phase;
  e.check(&phase,0);
  phase.shortcut=Phase::Shortcut{{64},{32}};
  e.check(&phase,1);
  phase.shortcut->gradient.channels=0;
  bool invalid=false;
  try {e.phase_shortcut_geometry(phase);} catch(const std::invalid_argument&) {invalid=true;}
  assert(invalid);
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'phase.cc'
        exe = Path(tmp) / 'phase'
        path.write_text(src)
        subprocess.run(['g++', '-std=c++20', '-I', str(root / 'xdna_train/_native'), str(path), '-o', str(exe)], check=True)
        run = subprocess.run([str(exe)], cwd=tmp, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
