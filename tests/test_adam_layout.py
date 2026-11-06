"""State storage recipes match the compiler before any state allocation."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


def compiler_geometry(root):
    tree = ast.parse((root / "xdna_train/_designs/adam.py").read_text())
    constants = {"COLS", "ROWS", "CORES", "CHUNK", "IN_OBJ", "OUT_OBJ", "OBJ", "HALF", "SLOT", "S2_TAPS", "S2_KERNEL"}
    functions = {"cdiv", "pack_steps", "pack_rows", "state_chunks", "s2_fwd_slots", "s2_dx_slots", "stream_key"}
    nodes = [node for node in tree.body if
             (isinstance(node, ast.Assign) and any(isinstance(part, ast.Name) and part.id in constants
              for target in node.targets for part in ast.walk(target))) or
             (isinstance(node, ast.FunctionDef) and node.name in functions)]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "adam_geometry", "exec"), namespace)
    return namespace


class AdamLayoutTest(unittest.TestCase):
    def test_storage_and_streams_match_compiler_without_state(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("C++ compiler unavailable")
        root = Path(__file__).resolve().parents[1]
        geometry = compiler_geometry(root)
        taps = ",".join(str(len(phase)) for phase in geometry["S2_TAPS"])
        source = r'''
#include "adam_layout.h"
#include <cassert>
#include <iostream>
using namespace adam_layout;
int main() {
  const std::array<int64_t, 4> taps{TAP_COUNTS};
  const auto initial = initial_state_layout(128, 256, taps);
  const auto direct = state_layout(128, 256, 0, kSlot, 0, taps);
  assert(initial.key == direct.key && initial.args == direct.args && initial.state_bytes == direct.state_bytes);
  int64_t cin, cout, f_s2, slot, d_s2;
  while (std::cin >> cin >> cout >> f_s2 >> slot >> d_s2) {
    const auto p = state_layout(cin, cout, f_s2, slot, d_s2, taps);
    assert(p.f_s2 == f_s2 && p.d_slot == slot && p.d_s2 == d_s2);
    std::cout << p.chunks << ' ' << p.f_obs << ' ' << p.d_obs << ' ' << p.state_bytes << ' '
              << p.parameter_bytes << ' ' << p.forward_bytes << ' ' << p.dx_bytes << '|' << p.key << '|' << p.args << '\n';
  }
  for (const auto bad : {std::array<int64_t, 5>{64,128,0,10,0}, {128,0,0,10,0}, {128,128,2,10,0},
                         {128,128,0,8,0}, {128,128,0,10,-1}}) {
    bool rejected = false;
    try { state_layout(bad[0],bad[1],bad[2],bad[3],bad[4],taps); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  bool rejected = false;
  try { state_layout(std::numeric_limits<int64_t>::max() - 127, 512, 0, 10, 0, taps); }
  catch (const std::overflow_error&) { rejected = true; }
  assert(rejected);
  rejected = false;
  try { state_layout(128,128,0,10,0,{1,2,2,3}); }
  catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
  // A flat arena larger than one stream's 255 rounds (vgg11_128's dense
  // weights): windows cover it in order, each a whole number of rounds.
  for (const int64_t chunks : {int64_t(32), kFlatMaxChunks, kFlatMaxChunks + 32, int64_t(117248)}) {
    int64_t next = 0;
    for (const auto& w : flat_windows(chunks)) {
      assert(w.first == next && w.chunks > 0 && w.chunks % kCores == 0 && w.chunks / kCores <= 255);
      next += w.chunks;
    }
    assert(next == chunks);
  }
  assert(flat_windows(117248).size() == 15);
}
'''.replace("TAP_COUNTS", taps)
        cases = [(cin, cout, f_s2, slot, d_s2)
                 for cin, cout in ((128, 128), (128, 512), (512, 128), (256, 512), (512, 512), (1024, 128))
                 for f_s2 in (0, 1, 3, 5, 7) for slot in (9, 10) for d_s2 in (0, 1, 3, 45)]
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / "layout.cpp", Path(folder) / "layout"
            cpp.write_text(source)
            built = subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(root / "xdna_train/_native"),
                                    str(cpp), "-o", str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            run = subprocess.run([str(binary)], input="".join(" ".join(map(str, case)) + "\n" for case in cases),
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.splitlines()
        self.assertEqual(len(lines), len(cases))
        for case, line in zip(cases, lines):
            with self.subTest(case=case):
                cin, cout, f_s2, slot, d_s2 = case
                numbers, key, args = line.split("|")
                chunks = geometry["state_chunks"](cin, cout)
                f_obs = (geometry["s2_fwd_slots"](cin // 64, f_s2)[1] if f_s2 else 10 * cin // 64) + 2
                d_obs = (geometry["s2_dx_slots"](cout // 64, d_s2 - 1)[1] if d_s2 else slot * cout // 64) + 13
                pack = geometry["pack_rows"](cin, cout, f_obs, d_obs, slot, f_s2, d_s2)
                steps = max(sum(2 * group["nt"] for group in pack[kind][col::8])
                            for kind in ("fwd", "dx") for col in range(8))
                parameter_bytes = 2 * (4 * geometry["IN_OBJ"] + 8 * steps * 4 * geometry["OUT_OBJ"])
                self.assertEqual(list(map(int, numbers.split())), [chunks, f_obs, d_obs,
                                 2 * chunks * geometry["IN_OBJ"], parameter_bytes, pack["F"], pack["D"]])
                self.assertEqual(key, geometry["stream_key"](chunks, cin, cout, f_obs, d_obs, slot, f_s2, d_s2))
                self.assertEqual(args, f"--chunks {chunks} --cin {cin} --cout {cout} --f-obs {f_obs} "
                                      f"--d-obs {d_obs} --d-slot {slot} --f-s2 {f_s2} --d-s2 {d_s2}")


if __name__ == "__main__":
    unittest.main()
