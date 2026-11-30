"""Host-only stat-plane transport addressing and resource-limit witness."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train' / '_designs'))
from loss_reduce_stream import StatsMean


class TestStatPlaneMean(unittest.TestCase):
    def test_transport_in_old_fold_order(self):
        for channels, width in ((2,64),(64,64),(127,128),(129,128),(385,128),(1985,128),(12901,128)):
            s = StatsMean(channels,width,540672,17,1)
            frames = []
            first = 0
            full,_ = s.parts
            full -= full%2
            while first < full:
                n = s.feed_count(first,full-first)
                self.assertGreater(n,0)
                fs = s.taps(None,first,n,512)
                self.assertLessEqual(len(fs),15)
                for f in fs:
                    periods, rows, inner = f.dimensions
                    self.assertEqual((rows,inner),((8,256),(64,1)))
                    frames.extend(f.offset+i*periods[1] for i in range(periods[0]))
                first += n
            frames.extend(s.taps(None,i,1,512)[0].offset for i in range(first,32*s.planes))
            self.assertEqual(len(frames),32*s.planes)
            expected = []
            actual = []
            for core,ch in product(range(32),range(channels)):
                plane,c = divmod(ch,width)
                expected.append(plane*s.plane_bytes+core*16384+((2*c%64)//8*128+(2*c//64)*8+2*c%8)*2)
                packed_word=((c%32)//4)*16+(c//32)*4+c%4
                actual.append(frames[core*s.planes+plane]+(packed_word//16)*256+(packed_word%16)*4)
            self.assertEqual(actual,expected)


if __name__ == '__main__':
    unittest.main()
