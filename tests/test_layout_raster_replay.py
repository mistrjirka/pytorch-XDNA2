"""Strict reshape's 32 row blocks must produce a loadable stream filename."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from halfword_copy import HalfwordRasterReplay


class LayoutRasterReplayTest(unittest.TestCase):
    def test_strict_reshape_zero_and_copy(self):
        native = Path(__file__).resolve().parents[1] / 'xdna_train/_native'
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / 'replay'
            subprocess.run(['c++', '-std=c++20', '-I', str(native), '-x', 'c++', '-',
                            '-o', str(executable)], check=True, input=r'''
#include "layout_raster_replay.h"
#include <iostream>
using namespace layout_raster_replay;
int main() {
  for (const bool copy : {false, true}) {
    Fields fields{128,72,3,9,0,0,copy ? 128 : 0,0,0,copy ? 128 : 0,0,0,0,0,128};
    const std::string offsets = copy ? "0,0,-1,-1" : "0,-1,-1,-1";
    std::vector<Entry> entries(32, {offsets,fields});
    auto result = encode(fields, entries);
    std::cout << result.key_suffix << '\n' << result.argument << '\n';
    entries.back().fields[9] = copy ? 64 : 0;
    if (copy) std::cout << encode(fields, entries).key_suffix << '\n';
  }
}
''', text=True)
            zero_key, zero_args, copy_key, copy_args, mixed = subprocess.check_output(
                [str(executable)], text=True).splitlines()
            for key, args, offsets, stride in ((zero_key, zero_args, '0,-1,-1,-1', 0),
                                                (copy_key, copy_args, '0,0,-1,-1', 128)):
                geometry = f'r,128,72,3,9,0,0,{stride},0,0,{stride},0,0,0,0,128,0'
                emitted = HalfwordRasterReplay(geometry, args)
                expected = 'halfword_copy_' + geometry.replace(',', '_') + key
                self.assertEqual(emitted.key, expected)
                (Path(tmp) / (expected + '.bin')).touch()
                self.assertEqual(key, '_R32')
                self.assertIsNone(emitted.bands)
                self.assertEqual(args, '32:' + ';'.join([offsets] * 32))
            self.assertTrue(mixed.startswith('_R32_M'))
            self.assertTrue(mixed.endswith('128_0_0_64_0_0_0_0'))


if __name__ == '__main__':
    unittest.main()
