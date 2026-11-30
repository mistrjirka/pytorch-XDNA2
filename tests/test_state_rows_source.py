"""Field operand declarations and conversions share one move/reset lifetime."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class StateRowsSourceTest(unittest.TestCase):
    def test_actual_operand_moves_binds_and_retires_together(self):
        compiler=shutil.which('c++')
        if compiler is None:self.skipTest('C++ compiler unavailable')
        root=Path(__file__).resolve().parents[1]
        text=(root/'xdna_train/_native/chain_executor.inc').read_text()
        first=text.index('struct StateRowsSource {')
        actual=text[first:text.index('struct RawRowsRead {',first)]
        source=r'''
#include <cassert>
#include <memory>
#include <optional>
#include <vector>
namespace gradient_source {struct Read {int reader,operand;};}
using StreamList=std::vector<int>;
using Targets=std::shared_ptr<int>;
struct StateRowsRead {int field;};
struct StateRowsInput {
  std::shared_ptr<int> rows;
  size_t stream=0;
  explicit StateRowsInput(std::shared_ptr<int> value):rows(std::move(value)){}
  void lower(StreamList& output){stream=output.size();output.push_back(*rows);}
  void bind(std::vector<Targets>& targets)const{targets.at(stream)=rows;}
};
'''+actual+r'''
int main(){
  StreamList streams{5};std::vector<Targets> targets(2);
  std::optional<StateRowsSource> forward{StateRowsSource{{0,1},{2},std::nullopt}};
  forward->lower(streams);forward->bind(targets);assert(streams.size()==1 && !targets[0] && !targets[1]);
  auto owner=std::make_shared<int>(37);std::weak_ptr<int> weak=owner;
  forward->prepared.emplace(owner);owner.reset();
  std::vector<StateRowsSource> backward;backward.push_back(std::move(*forward));forward.reset();
  assert(backward[0].argument.reader==0 && backward[0].argument.operand==1 && backward[0].declaration.field==2 && !weak.expired());
  backward[0].lower(streams);backward[0].bind(targets);
  assert((streams==StreamList{5,37}) && targets[1]==backward[0].prepared->rows);
  targets.clear();backward.clear();assert(weak.expired());
  forward.emplace(StateRowsSource{{4,0},{1},std::nullopt});
  forward->lower(streams);assert(streams.size()==2);
  auto replacement=std::make_shared<int>(19);weak=replacement;
  forward->prepared.emplace(replacement);replacement.reset();forward.reset();assert(weak.expired());
}
'''
        with tempfile.TemporaryDirectory() as directory:
            cpp,binary=Path(directory)/'source.cpp',Path(directory)/'source'
            cpp.write_text(source)
            built=subprocess.run([compiler,'-std=c++17','-O1','-fsanitize=address,undefined','-fno-pie','-no-pie',
                                  str(cpp),'-o',str(binary)],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(binary)],capture_output=True,text=True,timeout=10)
            self.assertEqual(ran.returncode,0,ran.stderr)


if __name__=='__main__':unittest.main()
