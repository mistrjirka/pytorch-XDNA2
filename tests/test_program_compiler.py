"""Native build coordination, queue ownership and child failures need no NPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
from xdna_train._designs.program_catalogue import catalogue


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "0123456789abcdef"


class ProgramCompilerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise unittest.SkipTest("C++ compiler unavailable")
        cls.directory = tempfile.TemporaryDirectory()
        folder = Path(cls.directory.name)
        cls.binary = folder / "compiler"
        source = r'''
#include "program_compiler.h"
#include <atomic>
#include <cassert>
#include <fstream>
using namespace program_build;
int main(int argc, char** argv) {
  assert(argc == 5);
  program_stream::Catalogue catalogue;
SETUP
  const std::string root = argv[1], mode = argv[4];
  Compiler compiler{root, "0123456789abcdef", {argv[2], argv[3], mode}};
  program_stream::StreamList streams{
    {"conv3x3w", "window_a", "--key window_a", program_stream::WindowSelectors{}},
    {"conv3x3w_dw", "dw:gradient", "--key gradient", {}},
    {"adam", "adam:state", "--key state", {}},
    {"conv3x3w", "window_b", "--key window_b", program_stream::WindowSelectors{}}};
  if (mode == "spawn") {
    const auto file = root + "/literal.log";
    const int log = open(file.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(log > 2);
    assert(spawn_compiler({"/usr/bin/printf", "%s", "'\" $(exit 9); spaces\n"}, log).success());
    close(log);
    std::ifstream input(file);
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    assert(text == "'\" $(exit 9); spaces\n");
    bool invalid = false;
    try { spawn_compiler({"/usr/bin/printf", std::string("bad\0arg", 7)}, log); }
    catch (const std::invalid_argument&) { invalid = true; }
    assert(invalid);
    return 0;
  }
  std::atomic<int> calls{0}, queued{0}, completed_jobs{0}, conflicts{0}, failures{0};
  Service service(compiler, 2, [&](const Job& job) { ++calls; return compile(job); },
      Observer{[&] { ++queued; }, [&](Completion result) {
        ++completed_jobs;
        conflicts += result == Completion::Conflict;
        failures += result == Completion::Failed;
      }});
  if (mode == "fail" || mode == "noresult" || mode == "foreign" || mode == "badexit" || mode == "signal") {
    const int failed_jobs = mode == "badexit" ? 2 : 1;
    for (int repeat = 0; repeat < (mode == "badexit" ? 3 : 2); ++repeat) {
      bool failed = false;
      try { service.prepare({streams[0]}, catalogue); }
      catch (const std::runtime_error&) { failed = true; }
      // Each abnormal image/stream exit fails its own caller. A later call
      // may consume the independently validated artifact, never a fake cut.
      assert(failed == (mode != "badexit" || repeat < 2));
    }
    assert(calls == failed_jobs && queued == failed_jobs && completed_jobs == failed_jobs && conflicts == 0 && failures == failed_jobs);
    return 0;
  }
  if (mode == "missing") {
    compiler.command = {"/nonexistent/compiler"};
    Service missing(compiler, 1);
    bool failed = false;
    try { missing.prepare({streams[0]}, catalogue); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed);
    return 0;
  }
  if(mode=="images"){
    std::vector<program_partition::Requirement> requirements;
    for(const auto& stream:streams)requirements.push_back(catalogue.select(stream).needs);
    auto first=std::async(std::launch::async,[&]{return service.prepare_images(requirements,catalogue);});
    auto second=std::async(std::launch::async,[&]{return service.prepare_images(requirements,catalogue);});
    for(auto* future:{&first,&second}){
      const auto plan=future->get();const auto& ready=std::get<program_partition::Ready>(plan.choice.result);
      assert(ready.programs.size()==streams.size() && ready.switches.size()==2);
      for(const auto& [request,cached]:plan.cached)
        for(const auto& file:std::filesystem::directory_iterator(cached.directory))assert(file.path().extension()!=".bin");
    }
    const auto count=calls.load();assert(count>0 && conflicts>0 && failures==0 && queued==count && completed_jobs==count);
    auto warm=service.prepare_images(requirements,catalogue);assert(calls==count && std::holds_alternative<program_partition::Ready>(warm.choice.result));
    auto ready=service.prepare(streams,catalogue);assert(calls>count);
    const auto& selected=std::get<program_partition::Ready>(ready.choice.result);
    for(size_t i=0;i<streams.size();++i){
      const auto request=ready.choice.candidates.at(selected.programs[i]).identity;
      assert(std::filesystem::is_regular_file(ready.cached.at(request).directory/(catalogue.compiler_key(streams[i])+".bin")));
    }
    const auto before=calls.load();service.prepare_images(requirements,catalogue);assert(calls==before);
    bool invalid=false;
    try{compile(Job{compiler,catalogue,"{}",Image{requirements[0]}});}catch(const std::invalid_argument&){invalid=true;}assert(invalid && calls==before);
    return 0;
  }
  auto first = std::async(std::launch::async, [&] { return service.prepare(streams, catalogue); });
  auto second = std::async(std::launch::async, [&] { return service.prepare(streams, catalogue); });
  for (auto* future : {&first, &second}) {
    const auto plan = future->get();
    const auto& ready = std::get<program_partition::Ready>(plan.choice.result);
    assert(ready.programs.size() == streams.size() && ready.switches.size() == 2);
    for (size_t i = 0; i < streams.size(); ++i) {
      const auto request = plan.choice.candidates.at(ready.programs[i]).identity;
      const auto path = plan.cached.at(request).directory / (catalogue.compiler_key(streams[i]) + ".bin");
      assert(std::filesystem::is_regular_file(path));
    }
  }
  const auto count = calls.load();
  assert(count > 0 && queued == count && completed_jobs == count && conflicts > 0 && failures == 0);
  auto warm = service.prepare(streams, catalogue);
  assert(std::holds_alternative<program_partition::Ready>(warm.choice.result));
  assert(calls == count && queued == count && completed_jobs == count);
  // A second service can use completed work even with no compiler command.
  compiler.command.clear();
  Service offline(compiler, 1);
  assert(std::holds_alternative<program_partition::Ready>(offline.prepare(streams, catalogue).choice.result));
  // Cached futures must not spin forever if a stream was removed externally.
  const auto& ready = std::get<program_partition::Ready>(warm.choice.result);
  const auto id = warm.choice.candidates.at(ready.programs[0]).identity;
  std::filesystem::remove(warm.cached.at(id).directory / (catalogue.compiler_key(streams[0]) + ".bin"));
  bool failed = false;
  try { service.prepare(streams, catalogue); } catch (const std::runtime_error&) { failed = true; }
  assert(failed);
}
'''.replace("SETUP", catalogue_setup(catalogue(), "catalogue"))
        cpp = folder / "compiler.cpp"
        cpp.write_text(source)
        built = subprocess.run([compiler, "-std=c++17", "-O2", "-pthread", "-I", str(ROOT / "xdna_train/_native"),
                                str(cpp), "-o", str(cls.binary)], capture_output=True, text=True)
        if built.returncode:
            cls.directory.cleanup()
            raise AssertionError(built.stderr)
        cls.script = folder / "compiler.py"
        cls.script.write_text('''import fcntl, json, os, signal, sys, tempfile
from pathlib import Path
sys.path.insert(0, ''' + repr(str(ROOT / 'xdna_train/_designs')) + ''')
from program_catalogue import IMAGE_ENGINES, ProgramRequest
from program_outcome import export_program_outcome
mode = sys.argv[1]
args = sys.argv[2:]
root = Path(args[args.index('--out') + 1])
request = ProgramRequest.from_dict(json.loads(args[args.index('--request') + 1]))
family = args[args.index('--request') + 2]
key = '' if family == 'image' else args[args.index('--key') + 1]
source = 'fedcba9876543210' if mode == 'foreign' else '0123456789abcdef'
with (root / 'calls').open('a') as log:
    fcntl.flock(log, fcntl.LOCK_EX)
    log.write(json.dumps([request.identity, family, key]) + '\\n')
if mode == 'fail': sys.exit(7)
if mode == 'noresult': sys.exit(0)
if mode == 'signal': os.kill(os.getpid(), signal.SIGTERM)
directory = root / source / request.identity
directory.mkdir(parents=True, exist_ok=True)
def publish(name, data):
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
        out.write(data)
        temp = Path(out.name)
    temp.replace(directory / name)
engines = {e.name for e in request.engines}
if 'window' in engines and 'state' in engines:
    data = {'schema': 1, 'source_identity': source, 'stream_contract': request.stream_contract,
            'request': [[e.name, e.name] for e in request.engines], 'proposal_identity': 'fedcba9876543210',
            'message': 'fixture, never executed', 'conflict': {'resource': 'core_data', 'required': 65984,
            'capacity': 65536, 'evidence': {'linked': 'fixture, never executed'}}}
    publish('program.conflict.json', json.dumps(data).encode())
    export_program_outcome(root, source, request.to_dict())
    sys.exit(1)
data = {'schema': 2, 'program': 'shared_program', 'source_identity': source,
        'stream_contract': request.stream_contract, 'target': 'npu2', 'code_limit': 16384,
        'code_verified': True, 'stack_verified': True, 'data_placement_verified': True,
        'static_identity': 'fedcba9876543210', 'stack_budget': 128,
        'cores': [{'column': c, 'row': r, 'code_end': 32, 'data': {'end': 512},
                   'stack': {'worst_case': 64, 'reserved': 128}} for c in range(8) for r in range(2, 6)]}
publish('program.resources.json', json.dumps(data).encode())
publish('program.xclbin', b'fixture, never executed')
if family != 'image':
    prefix = next(e.prefix for e in IMAGE_ENGINES.values() if e.family == family)
    publish(prefix + key + '.bin', b'fixture, never executed')
export_program_outcome(root, source, request.to_dict())
sys.exit(7 if mode == 'badexit' else 0)
''')

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_mode(self, mode):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([str(self.binary), folder, sys.executable, str(self.script), mode],
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = Path(folder) / "calls"
            if calls.exists():
                rows = [tuple(json.loads(line)) for line in calls.read_text().splitlines()]
                self.assertEqual(len(rows), len(set(rows)), rows)

    def test_queue_consumes_conflicts_replans_and_builds_all_selected_streams(self):
        self.run_mode("prepare")

    def test_requirement_only_jobs_deduplicate_replan_and_never_complete_a_stream(self):
        self.run_mode("images")

    def test_child_arguments_are_literal_not_shell_commands(self):
        self.run_mode("spawn")

    def test_ordinary_and_foreign_failures_never_become_resource_boundaries(self):
        for mode in ("fail", "noresult", "foreign", "badexit", "signal", "missing"):
            with self.subTest(mode=mode):
                self.run_mode(mode)


if __name__ == "__main__":
    unittest.main()
