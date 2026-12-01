"""Exercise the native program service across fresh host processes (no XRT)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from cpp_program_catalogue import catalogue_setup
from test_program_outcome import SOURCE, conflict, report
from engine_catalogue import ProgramSelection
from program_catalogue import DwRequest, OptimizerRequest, ProgramRequest, WindowRequest, catalogue
from program_outcome import export_program_outcome


def publish(root, request, source, rejected=False):
    directory = root / source / request.identity
    directory.mkdir(parents=True, exist_ok=True)
    data = conflict() if rejected else report()
    data.update(source_identity=source, stream_contract=request.stream_contract)
    if rejected:
        data['request'] = [[engine['engine']] * 2 for engine in request.to_dict()['engines']]
    else:
        (directory / 'program.xclbin').write_bytes(b'host fixture; never executed')
    (directory / ('program.conflict.json' if rejected else 'program.resources.json')).write_text(json.dumps(data))
    assert export_program_outcome(root, source, request.to_dict())
    return directory


def compiler_fixture():
    source, _, out, _, canonical, family, *args = sys.argv[2:]
    request = ProgramRequest.from_dict(json.loads(canonical))
    root = Path(out)
    rejected = {entry['engine'] for entry in request.to_dict()['engines']} >= {'window', 'state'}
    directory = publish(root, request, source, rejected)
    if family != 'image':
        flag, value = args
        assert flag in ('--groups', '--chunks')
        key = ('row' if family == 'conv3x3w' else 'adam_n') + value
        (directory / (key + '.bin')).write_bytes(b'fixture stream')
    return 3 if rejected else 0


class ProgramCacheIdentityTest(unittest.TestCase):
    def test_schedule_keys_and_verified_rejections_survive_process_restart(self):
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if not compiler:
            self.skipTest('C++ compiler unavailable')
        repo = Path(__file__).resolve().parents[1]
        window = WindowRequest(ProgramSelection(('conv',), ()))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, binary = root / 'service.cpp', root / 'service'
            source.write_text(r'''
#include "program_compiler.h"
#include <cassert>
#include <iostream>
int main(int argc, char** argv) {
  assert(argc == 7);
  program_stream::Catalogue c;
SETUP
  program_build::Service service({argv[1], argv[2], {argv[3], argv[4], "compiler", argv[2]}}, 2);
  const std::string geometry = argv[5];
  const program_stream::StreamList streams{
    {"conv3x3w", c.submission_key("conv3x3w", "row" + geometry), "--groups " + geometry, program_stream::WindowSelectors{}},
    {"adam", c.submission_key("adam", "n160"), "--chunks 160", {}}
  };
  if (std::string(argv[6]) == "raw") {
    const auto plan = program_coordination::coordinate(streams, c, argv[1], argv[2]);
    const auto& ready = std::get<program_partition::Ready>(plan.choice.result);
    const auto& canonical = plan.choice.candidates.at(ready.programs.front()).identity;
    std::cout << plan.cached.at(canonical).outcome.request_identity << '\n';
    return 0;
  }
  for (int repeat = 0; repeat < 2; ++repeat) {
    const auto plan = service.prepare(streams, c);
    const auto& ready = std::get<program_partition::Ready>(plan.choice.result);
    assert((ready.switches == std::vector<size_t>{0,1}));
    assert(ready.conflicts.size() == 2 && ready.conflicts[0].required == 65984);
    for (size_t i = 0; i < streams.size(); ++i) {
      const auto& canonical = plan.choice.candidates.at(ready.programs.at(i)).identity;
      const auto& entry = plan.cached.at(canonical);
      std::cout << entry.outcome.request_identity << '/' << c.compiler_key(streams[i]) << ' ';
    }
    std::cout << '\n';
  }
}
'''.replace('SETUP', catalogue_setup(catalogue())))
            subprocess.run([compiler, '-std=c++17', '-O2', '-pthread', '-I', str(repo / 'xdna_train/_native'),
                            str(source), '-o', str(binary)], check=True)
            cache = root / 'programs'

            def run(design=SOURCE, geometry='1', mode='service'):
                return subprocess.check_output([str(binary), str(cache), design, sys.executable,
                                                str(Path(__file__).resolve()), geometry, mode], text=True).splitlines()

            def jobs(design=SOURCE):
                return set((cache / design).glob('build-*.log'))

            cold = run()
            self.assertEqual(cold[0], cold[1])
            self.assertEqual(len(jobs()), 5)  # two images, two streams, one verified conflict
            rejected = ProgramRequest((window, OptimizerRequest()))
            self.assertTrue((cache / SOURCE / rejected.identity / 'program.outcome').is_file())
            before = jobs()
            extra = ProgramRequest((window, DwRequest()))
            publish(cache, extra, SOURCE)
            # Later-built images can change the uncached coordinator's choice.
            self.assertEqual(run(mode='raw'), [extra.identity])
            self.assertEqual(run(), cold)
            self.assertEqual(jobs(), before)

            changed = run(geometry='2')
            self.assertNotEqual(changed, cold)
            self.assertEqual(changed[0].split()[0], f'{ProgramRequest((window,)).identity}/row2')
            self.assertEqual(len(jobs() - before), 1)
            new_design = 'fedcba9876543210'
            run(design=new_design)
            self.assertEqual(len(jobs(new_design)), 5)


if __name__ == '__main__':
    if sys.argv[1:2] == ['compiler']:
        sys.exit(compiler_fixture())
    unittest.main()
