"""Job-free dW recipes preserve compiler keys, pass order and output layouts."""
import ast
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
from xdna_train._designs.program_catalogue import catalogue


class DwStreamTest(unittest.TestCase):
    def test_actual_adapter_and_compiler_keys_without_jobs_or_state(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "xdna_train/_designs/conv3x3w_dw.py").read_text())
        key_function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "stream_key")
        namespace = {}
        exec(compile(ast.Module(body=[key_function], type_ignores=[]), "dw_compiler_key", "exec"), namespace)
        native = (root / "xdna_train/_native/torch_xdna_device.cpp").read_text()
        start = native.index("  static void describe_passes(Conv3x3wDwPlan& p)")
        adapter = native[start:native.index("  std::optional<Conv3x3wDwPlan> plan(", start)]
        source = r'''
#include "dw_stream.h"
#include <cassert>
#include <iostream>
#include <type_traits>
struct Conv3x3wDwPlan {
  int64_t groups,wp,chunks,cochunks,x_rs,d_rs;
  bool stride2;
  std::vector<dw_stream::Pass> passes;
};
struct Runtime {
ADAPTER
};
int main(){
  program_stream::Catalogue c;
SETUP
  c.validate();
  static_assert(!std::is_default_constructible_v<dw_stream::Recipe>);
  static_assert(!std::is_default_constructible_v<dw_stream::DirectRows>);
  static_assert(!std::is_default_constructible_v<dw_stream::Inputs>);
  static_assert(!std::is_convertible_v<dw_stream::StatePass,dw_stream::Pass>);
  for(int64_t stride:{-1,0}){
    bool rejected=false;try{dw_stream::DirectRows rows{stride};}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  for(auto values:std::vector<std::array<int64_t,5>>{{0,18,2,2,0},{1,0,2,2,0},{1,18,0,2,0},{1,18,2,0,0},{1,18,5,2,1},{1025,18,2,2,0},{1,18,33,2,0},{1,18,2,33,0}}){
    bool rejected=false;try{dw_stream::Recipe recipe{values[0],values[1],values[2],values[3],bool(values[4])};}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected);
  }
  Conv3x3wDwPlan p;
  while(std::cin>>p.groups>>p.wp>>p.chunks>>p.cochunks>>p.stride2>>p.x_rs>>p.d_rs){
    // Requirements need neither input layout, tensor, runtime, job nor state.
    auto declared=dw_stream::require_program({p.groups,p.wp,p.chunks,p.cochunks,p.stride2},c);
    assert(declared.needs.capabilities==std::set<std::string>{c.engine_of.at("conv3x3w_dw")});
    assert(declared.needs.profile==c.target+"/"+c.profile);
    Runtime::describe_passes(p);
    std::cout<<p.passes.size()<<'\n';
    for(const auto& pass:p.passes){
      const auto state=dw_stream::state_pass(pass);
      std::cout<<pass.first<<'\t'<<pass.second<<'\t'<<state.key<<'\t'<<state.args<<'\n';
    }
  }
}
'''.replace("ADAPTER", adapter).replace("SETUP", catalogue_setup(catalogue()))
        cases = [(groups, wp, chunks, outputs, stride2, x, d)
                 for groups, wp, chunks, outputs, stride2 in
                 [(1, 18, 1, 1, 0), (3, 66, 5, 3, 0), (1024, 18, 32, 32, 0),
                  (1, 18, 4, 2, 1), (3, 66, 8, 5, 1), (1, 18, 32, 32, 1)]
                 for x, d in [(0, 0), (64, 0), (0, 128), (256, 128)]]
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "dw.cpp", Path(folder) / "dw"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            result = subprocess.run([str(binary)], input="".join(" ".join(map(str, case)) + "\n" for case in cases),
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        lines = iter(result.stdout.splitlines())
        for groups, wp, chunks, outputs, stride2, x, d in cases:
            ci_count = chunks // 4 if stride2 else (chunks + 1) // 2
            co_count = (outputs + 1) // 2
            self.assertEqual(int(next(lines)), ci_count * co_count)
            for ci in range(ci_count):
                for co in range(co_count):
                    key, args, state_key, state_args = next(lines).split("\t")
                    expected = dict(groups=groups, wp=wp, chunks=chunks, cochunks=outputs, ci_pass=ci, co_pass=co)
                    expected.update({name: value for name, value in (("x_rs", x), ("d_rs", d), ("s2", stride2)) if value})
                    tokens = shlex.split(args)
                    actual = {name.removeprefix("--").replace("-", "_"): int(value)
                              for name, value in zip(tokens[::2], tokens[1::2], strict=True)}
                    self.assertEqual(actual, expected)
                    self.assertEqual(key, namespace["stream_key"](**actual))
                    self.assertEqual(state_key, namespace["stream_key"](**actual, g_state=1))
                    self.assertEqual(state_args, args + " --g-state 1")
        self.assertEqual(list(lines), [])


if __name__ == "__main__":
    unittest.main()
