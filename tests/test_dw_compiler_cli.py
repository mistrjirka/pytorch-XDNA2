"""Run the compiler CLI up to the image/stream build boundary."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
import program_streams
from program_catalogue import DwRequest, ProgramRequest, catalogue
from cpp_program_catalogue import catalogue_setup

# Native argv as emitted by describe(Map1x1), state_pass, and the projection
# submission. In particular the map command does not use the legacy fields.
MAP = '--map-rows 4 --map-cin 25088 --map-cout 4096 --map-bias 1'
LEGACY = '--groups 1 --wp 3 --chunks 2 --cochunks 2 --ci-pass 0 --co-pass 0'
PROJECT = '--dw-project-dense 25088x4096x512x49'


class DwCompilerCliTest(unittest.TestCase):
    def cli(self, flags):
        request = ProgramRequest((DwRequest(),))
        argv = ['program_streams.py', '--out', '/unused', '--request', json.dumps(request.to_dict()),
                'conv3x3w_dw', *flags.split()]
        return patch.object(sys, 'argv', argv)

    def stream(self, flags):
        stdout = io.StringIO()
        with self.cli(flags), redirect_stdout(stdout), patch.object(program_streams, '_build_catalogue_program',
                return_value=(Path('/unused'), SimpleNamespace(identity='fixture'))) as sink:
            program_streams.main()
        sink.assert_called_once()
        stream = sink.call_args.args[2]
        self.assertEqual(json.loads(stdout.getvalue())['key'], stream.key)
        self.assertEqual(len(stream.argument_types), 5)
        marker = stream.argument_types[4]
        completion = program_streams.STREAM_ABI['completion']
        self.assertEqual(marker.__args__[0][0], completion['region_bytes']+completion['bytes'])
        return stream.key

    def test_native_map_and_projection_reach_stream_sink(self):
        self.assertEqual(self.stream(MAP), 'dw_map1x1_r4_c25088_d4096_B')
        self.assertEqual(self.stream(MAP + ' --map-state 1'), 'dw_map1x1_r4_c25088_d4096_G_B')
        self.assertEqual(self.stream(PROJECT), 'dw_project_dense_25088x4096x512x49')

    def test_cli_artifact_key_matches_native_consumer(self):
        # Compile only a standalone host header probe; no backend extension.
        source = r'''
#include "dw_stream.h"
#include <iostream>
int main() {
  program_stream::Catalogue c;
  SETUP
  const std::string family = "conv3x3w_dw";
  auto emit = [&](const dw_stream::Pass& pass) {
    program_stream::Stream stream{family, c.submission_key(family, pass.first), pass.second, {}};
    std::cout << c.compiler_key(stream) << '\t' << stream.compiler_arguments() << '\n';
  };
  const dw_stream::Map1x1 map{2, 25088, 192};
  for (bool state : {false, true}) for (bool bias : {false, true})
    emit(dw_stream::describe(map, state, bias));
  const auto legacy = dw_stream::describe({1, 3, 2, 2, false},
      {dw_stream::PackedRows{}, dw_stream::PackedRows{}}).front();
  emit(legacy);
  auto snapshot = dw_stream::state_pass(legacy, true);
  emit({snapshot.key, snapshot.args});
  auto flat = dw_stream::FlatGradient{128, 128, dw_stream::NativeFlat{}}.pass(legacy);
  emit({flat.key, flat.args});
  emit(dw_stream::BiasSum{128}.attach(legacy));
  emit({"project_dense_25088x4096x512x49", "--dw-project-dense 25088x4096x512x49"});
}
'''.replace('SETUP', catalogue_setup(catalogue(), 'c'))
        native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / 'dw-key'
            subprocess.run(['/usr/bin/c++', '-std=c++17', '-I', str(native), '-x', 'c++', '-', '-o', str(probe)],
                           input=source, text=True, check=True)
            cases = subprocess.check_output([probe], text=True).splitlines()
        for case in cases:
            expected, argv = case.split('\t', 1)
            with self.subTest(argv=argv):
                self.assertEqual(self.stream(argv) + '.bin', expected + '.bin')

    def test_legacy_and_snapshot_reach_stream_sink(self):
        self.assertTrue(self.stream(LEGACY).startswith('dw_'))
        self.assertTrue(self.stream(LEGACY + ' --g-state 1 --snapshot 1').endswith('_R'))
        self.assertNotEqual(self.stream(LEGACY + ' --flat-cin 128 --flat-cout 128'), self.stream(LEGACY))

    @unittest.skipUnless(os.environ.get('XDNA_TEST_DW_BIAS_ABI'), 'requires pinned AIE compiler')
    def test_compile_zoo_bias_and_completion_share_port_four(self):
        root = Path(__file__).resolve().parents[1]
        request = ProgramRequest.from_dict({'engines':[{'engine':'dw'}, {'engine':'parameter_pack'}],
            'profile':'broadcast_split_one_hot_v1', 'schema':1, 'target':'npu2'})
        pointwise = '--groups 38 --wp 98 --chunks 1 --cochunks 1 --x-rs 64 --d-rs 128 --flat-cin 32 --flat-cout 1 --flat-kernel 1'
        cases = ((pointwise, 'dw_g38_w98_c1_d1_p0_q0_xr64_dr128_F32x1_K1', 1),
                 ('--groups 3 --wp 18 --chunks 4 --cochunks 2 --x-rs 256 --d-rs 128 --flat-cin 64 --flat-cout 128 --flat-kernel 4 --flat-phase-stride 64',
                  'dw_g3_w18_c4_d2_p0_q0_xr256_dr128_F64x128_K4R64', 128),
                 (pointwise, 'dw_g38_w98_c1_d1_p0_q0_xr64_dr128_F32x1_K1', 0))
        with tempfile.TemporaryDirectory() as directory:
            for flags, key, bias in cases:
                if bias:
                    flags += f' --bias-channels {bias}'
                    key += f'_B{bias}'
                run = subprocess.run([sys.executable, str(root/'xdna_train/_designs/program_streams.py'),
                    '--out', directory, '--request', json.dumps(request.to_dict()), 'conv3x3w_dw',
                    '--ci-pass', '0', '--co-pass', '0', *flags.split()], cwd=root,
                    env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True, text=True, timeout=45)
                self.assertEqual(run.returncode, 0, run.stderr)
                result = json.loads(run.stdout)
                self.assertEqual(result['key'], key)
                data = (Path(result['directory'])/(key+'.bin')).read_bytes()
                words = struct.unpack(f'<{len(data)//4}I', data)
                ports, offsets = set(), []
                i = 4
                while i+11 < len(words):
                    # Same address-patch opcode and fields as instruction_binding::visit_patches.
                    if words[i]&255 != 0x81 or words[i+1] != 48:
                        i += 1
                        continue
                    port = words[i+8]
                    ports.add(port)
                    if port == 4:
                        offsets.append(words[i+10] | words[i+11]<<32)
                    i += 12
                self.assertEqual(ports, set(range(5)))
                completion = program_streams.STREAM_ABI['completion']
                step = completion['bytes']//8  # one completion drain per column
                expected = list(range(completion['region_bytes'], completion['region_bytes']+completion['bytes'], step))
                self.assertEqual(sorted(offsets), ([0] if bias else []) + expected)

    def test_incomplete_and_mixed_modes_are_parser_errors(self):
        for argv, diagnostic in (
            ('--groups 1', 'legacy dW requires: --wp, --chunks, --cochunks, --ci-pass, --co-pass'),
            ('--map-bias 1', '1x1 dW requires: --map-rows, --map-cin, --map-cout'),
            (MAP + ' --groups 1', '1x1 dW cannot contain a legacy pass description'),
            (MAP + ' --snapshot 0', '1x1 dW cannot contain a legacy pass description'),
            (MAP + ' --flat-cin 128', '1x1 dW cannot contain a legacy pass description'),
            (PROJECT + ' ' + MAP, 'logical projection cannot contain dW contraction arguments'),
        ):
            stderr = io.StringIO()
            with self.subTest(argv=argv), self.cli(argv), redirect_stderr(stderr), patch.object(
                    program_streams, '_build_catalogue_program') as sink:
                with self.assertRaises(SystemExit) as raised:
                    program_streams.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(diagnostic, stderr.getvalue())
                sink.assert_not_called()

    def test_invalid_snapshot_and_flat_output_keep_stream_errors(self):
        for flags, diagnostic in (
            ('--snapshot 1', 'snapshot requires its state drain'),
            ('--flat-kernel 1', 'flat dW kernel requires a flat output shape'),
            ('--flat-cin 128 --flat-cout 128 --g-state 1', 'cannot also target native optimizer state'),
        ):
            with self.subTest(flags=flags), self.cli(LEGACY + ' ' + flags), patch.object(
                    program_streams, '_build_catalogue_program') as sink:
                with self.assertRaisesRegex(ValueError, diagnostic):
                    program_streams.main()
                sink.assert_not_called()


if __name__ == '__main__':
    unittest.main()
