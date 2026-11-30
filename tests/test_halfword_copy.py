"""Host checks of the halfword mover's word ownership, not device execution."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from halfword_copy import FRAME, ITER, HalfwordCopy, HalfwordRaster, PairAssembly


class TestHalfwordCopy(unittest.TestCase):
    def test_each_destination_word_owned_once(self):
        for a,b,n in product((0,1,5),(0,1,5),(1,2,3,4095,4096,4097,8192)):
            src = [(i*73+0x7fc1)&0xffff for i in range(a+n+8)]
            before = [0xcafe] * (b+n+8)
            out = before[:]
            spec = HalfwordCopy(f'{a},{b},{n},{len(src)//2*4},{len(out)//2*4}')
            seen = set()
            for x,y,length,frames,preserve in spec.waves():
                for i in range(frames):
                    s,t = x+i*(FRAME//2),y+i*(FRAME//2)
                    begin,end = t&~1,(t+length+1)&~1
                    words = set(range(begin,end,2))
                    self.assertFalse(seen & words)
                    seen.update(words)
                    self.assertEqual(preserve,t%2!=0 or (t+length)%2!=0)
                    self.assertTrue(not preserve or (len(words)==1 and length==1))
                    for j in range(begin,end):
                        out[j] = src[s+j-t] if t<=j<t+length else before[j]
            self.assertEqual(out,before[:b]+src[a:a+n]+before[b+n:])

    def test_strided_odd_narrow_preserves_predecessor_words(self):
        for rows in (8,32,65):
            for a,b,n in ((0,1,3),(1,0,1),(3,3,4),(1,0,7)):
                ss,ts=64,128
                spec=HalfwordCopy(f'{a},{b},{n},{rows*ss*2},{rows*ts*2},{rows},{ss},{ts}')
                seen={}
                for x,y,nlive,frames,preserve,sstep,tstep in spec.transport():
                    self.assertEqual((sstep,tstep),(ss*2,ts*2))
                    for i in range(frames):
                        s,t=x+i*ss,y+i*ts
                        begin,end=t&~1,(t+nlive+1)&~1
                        for j in range(begin,end):
                            self.assertNotIn(j,seen)
                            seen[j]=s+j-t if t<=j<t+nlive else None
                        self.assertEqual(preserve,begin!=t or end!=t+nlive)
                expected={}
                for r in range(rows):
                    for j in range(b&~1,(b+n+1)&~1):
                        expected[r*ts+j]=r*ss+a+j-b if b<=j<b+n else None
                self.assertEqual(seen,expected)

    def test_raster_word_ownership_halos_and_plane_crossing(self):
        for preserve in (False,True):
            old,live=(128,7) if preserve else (0,0)
            spec=HalfwordRaster(f'r,520,512,8,32,{old},{live},128,126,1,2,128,0,3,2,7')
            planes=[[((i*73)^0x7fc1)&0xffff for i in range(512*128)] for _ in range(3)]
            planes[1]=[(v+1)&0xffff for v in planes[1]]
            output=[None]*520
            for first,rows,count in spec.waves():
                self.assertLessEqual(count,7 if preserve and first<512 else 256)
                self.assertTrue(first>=512 or first+rows*count<=512)
                for r in range(first,first+rows*count):
                    self.assertIsNone(output[r])
                    if r>=512 or not 1<=r%8<7 or not 1<=(r%32)//8<3:
                        output[r]=[0]*128
                        continue
                    base=r*128
                    lanes=planes[2][base:base+7]+[0]*121 if preserve else [0]*128
                    lanes[1:3]=planes[0][base+126:base+128]
                    lanes[3:5]=planes[1][base:base+2]
                    output[r]=lanes
            self.assertNotIn(None,output)
            self.assertEqual(output[9][1:5],planes[0][9*128+126:10*128]+planes[1][9*128:9*128+2])
            self.assertEqual(output[9][0],planes[2][9*128] if preserve else 0)
            self.assertEqual(output[9][7:],[0]*121)
            self.assertEqual(output[512:],[[0]*128]*8)

    def test_relocation_windows_preserve_raster_phase(self):
        sample, pitch, limit = 45, 9, (1<<28)//256
        total = (limit//sample+1)*sample
        for start,n in ((0,limit),(limit,total-limit)):
            phase=start%sample
            d=HalfwordRaster(f'r,{n},{n},{pitch},{sample},0,0,64,0,0,3,0,0,0,0,3,{phase}')
            self.assertEqual(d.sizes[2],n*256)
            self.assertLessEqual(max(d.sizes),1<<28)
            self.assertEqual(sum(rows*count for _,rows,count in d.waves()),n)
            for local in (0,1,n-1):
                self.assertEqual(((phase+local)%sample//pitch,(phase+local)%pitch),
                                 ((start+local)%sample//pitch,(start+local)%pitch))

    def test_separated_pairs_follow_each_source_lane_not_its_word_neighbour(self):
        rows, width, a, b = 131, 2050, 1, 2
        source = [((i*17)^0x7fc1)&0xffff for i in range(rows*width+2)]
        out = [None]*len(source)
        sizes = len(source)*2
        spec=PairAssembly(f'p,{a},{b},{rows},{width//2},{rows},1,2,{width},{sizes},{sizes}')
        for x,y,z,n,count,word_step,row_step,dst_step in spec.waves():
            self.assertLessEqual(count,64)
            self.assertLessEqual(n,1023)
            for r in range(count):
                for i in range(n):
                    left=(x//2*4+r*row_step[0]+i*word_step[0])//2+x%2
                    right=(y//2*4+r*row_step[1]+i*word_step[1])//2+y%2
                    at=z+r*dst_step//2+2*i
                    self.assertIsNone(out[at])
                    self.assertIsNone(out[at+1])
                    out[at:at+2]=source[left],source[right]
        self.assertEqual(out[b:], [source[a+c*rows+r] for r in range(rows) for c in range(width)])

    def test_iteration_limit_and_flat_wave_count(self):
        for n in (8192,32768):
            self.assertEqual(len(list(HalfwordCopy(f'0,1,{n},{n*2},{n*2+4}').waves())),4)
        n=(ITER+1)*FRAME//2
        a=HalfwordCopy(f'0,0,{n},{n*2},{n*2}')
        self.assertEqual([w[3] for w in a.waves()],[ITER,1])


if __name__=='__main__':
    unittest.main()
