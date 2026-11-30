"""Pure host checks of caller-side DMA span coalescing (no backend import)."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train' / '_designs'))
from copy_engine import paired_taps
from parameter_pack import affine_copy_spans


class TestAffineSpans(unittest.TestCase):
    def test_affine_4096_byte_rows_use_one_bd_pair_at_both_sizes(self):
        src, dst = object(), object()
        for rows in (4, 16):
            spans = [(src, dst, 4096, i*8192, i*12288) for i in range(rows)]
            [(_, _, n, a, b, count, ss, ts)] = affine_copy_spans(spans)
            [(read, write, iterations)] = paired_taps(a, b, ((n//4,4,4),(count,ss,ts)), 128*1024)
            self.assertEqual(iterations, 1)
            self.assertEqual(read[1], n*rows)
            self.assertEqual(write[1], n*rows)
            self.assertEqual(read[2][0], (rows,8192))
            self.assertEqual(write[2][0], (rows,12288))

    def test_repeated_source_and_overlay_keep_exact_order(self):
        src, dst, header = object(), object(), object()
        spans = [(src,dst,64,0,0), (header,dst,16,0,0), (src,dst,64,0,64),
                 (src,dst,64,0,128), (header,dst,16,16,64), (header,dst,16,32,128)]
        expanded = [(s,t,n,a+i*ss,b+i*ts) for s,t,n,a,b,count,ss,ts in affine_copy_spans(iter(spans))
                    for i in range(count)]
        self.assertEqual(expanded, spans)


if __name__ == '__main__':
    unittest.main()
