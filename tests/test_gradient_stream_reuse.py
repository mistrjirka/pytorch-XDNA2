"""Host-only key cardinality and normalized DMA equivalence for Adam gathers."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))
from parameter_pack import ParameterGradient


class GradientStreamReuseTest(unittest.TestCase):
    def test_rebased_field_windows_match_original_dma(self):
        for values in (1, 127, 128, 129, 4095, 4096, 4097, 65535, 65536):
            blocks = (values + 127) // 128
            for first in range(0, blocks, 32):
                count = min(32, blocks - first)
                old = ParameterGradient(values, first, count)
                local = ParameterGradient(min(count * 128, values - first * 128), 0, count)
                old_base = old.field.source_view.offset // 2
                new_base = local.field.source_view.offset // 2
                for i in range(count):
                    old_inputs = [(p.source - old_base, p.target, p.values)
                                  for p in old.field.inputs(first + i)]
                    new_inputs = [(p.source - new_base, p.target, p.values)
                                  for p in local.field.inputs(i)]
                    self.assertEqual(old_inputs, new_inputs)
                    self.assertEqual(old.destinations(first + i)[0],
                                     local.destinations(i)[0] + (first // 8) * 10240)

    def test_vgg_fields_and_representative_dma(self):
        source = r'''
#include "field_gradient_layout.h"
#include <cassert>
#include <iostream>
#include <map>
#include <set>
#include <tuple>
using Source=bf16_gradient::ReadSource<field_gradient_layout::Source>;
using Window=bf16_gradient::Window<Source>;
int main() {
  // Each signature is an independently checked description of the actual
  // DMA instructions, relative to the BO bound by the lowering.
  std::map<std::string,std::vector<size_t>> transfers;
  std::set<std::string> keys;
  size_t old_keys=0;
  for (int64_t values : {int64_t(4096)*25088, int64_t(4096)*4096,
                         int64_t(100)*4096, int64_t(512)*512*9,
                         int64_t(256)*512*9}) {
    Source input{{values,state_fields::Field::Parameter,state_fields::Flat{}}};
    const size_t tiles=(size_t(values)+255)/256;
    for(size_t first=0;first<tiles;first+=32) {
      Window window{input,state_fields::Flat{},first,std::min<size_t>(32,tiles-first)};
      for(const auto& phase:window.phases()) {
        ++old_keys;
        const auto stream=window.stream(phase);
        keys.insert(stream.first);
        std::vector<size_t> dma;
        if(std::holds_alternative<state_rows::Initialize>(phase)) dma={0};
        else if(auto* gather=std::get_if<state_rows::Gather>(&phase)) {
          dma.push_back(1);
          const auto& source=window.sources.at(gather->window);
          for(const auto& copy:source.copies) {
            dma.push_back(copy.source-source.view.offset/2);
            dma.push_back(copy.target); dma.push_back(copy.values);
          }
        } else dma={2,window.count,0};
        const auto [it,inserted]=transfers.emplace(stream.first,dma);
        assert(inserted || it->second==dma);
      }
    }
  }
  std::cout << "old=" << old_keys << " new=" << keys.size() << '\n';
  assert(old_keys>40000 && keys.size()<=30);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / 'count.cpp'
            exe = Path(directory) / 'count'
            cpp.write_text(source)
            subprocess.run(['c++', '-std=c++17', '-O2', '-pthread', '-I',
                            str(ROOT / 'xdna_train/_native'), str(cpp), '-o', str(exe)], check=True)
            result = subprocess.run([str(exe)], check=True, text=True, capture_output=True)
            print(result.stdout.strip())


if __name__ == '__main__':
    unittest.main()
