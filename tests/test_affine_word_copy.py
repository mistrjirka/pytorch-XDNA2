"""Host-only descriptor oracle: no runtime package or compiler import."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'xdna_train/_designs'))
from affine_word_copy import AffineWords, CrossRasterWords, NchwRaster, StemRasterWords
from halfword_copy import HalfwordRaster


def walk(spec):
    for lanes, bases, shape in spec.boxes():
        for point in product(*(range(n) for n,*_ in shape)):
            a,b,c=(base+sum(x*axis[i+1] for x,axis in zip(point,shape)) for i,base in enumerate(bases))
            yield c,(-1 if lanes[0]<0 else 2*a+lanes[0], -1 if lanes[1]<0 else 2*b+lanes[1])


class TestAffineWordCopy(unittest.TestCase):
    def test_raster_identifies_each_word_once(self):
        for b,c,h,w,first in ((2,13,5,8,0),(3,131,3,5,128),(2,128,3,7,0),(1,1,1,1,0)):
            wp=w+2
            sample=(h+2)*wp
            rows=b*sample+23
            spec=NchwRaster(f'n,{b},{c},{h},{w},{first},{rows}')
            entries=list(walk(spec))
            self.assertEqual(len(entries),rows*64)
            self.assertEqual(len(dict(entries)),rows*64)
            for word,lanes in entries:
                row,pair=divmod(word,64)
                n,pixel=divmod(row,sample)
                y,x=divmod(pixel,wp)
                expected=[]
                for ch in (first+2*pair,first+2*pair+1):
                    expected.append(((n*c+ch)*h+y-1)*w+x-1 if n<b and 0<x<w+1 and 0<y<h+1 and ch<c else -1)
                self.assertEqual(lanes,tuple(expected))

    def test_stem_rectangles_match_shifted_padded_source(self):
        for s,d,g,up in ((2,-2,2,1),(2,-2,2,2),(1,-3,3,2)):
            with self.subTest(stride=s,upsample=up):self.check_stem_rectangles(s,d,g,up)

    def check_stem_rectangles(self,s,d,g,up):
        # Odd physical height/width and a nonzero offset exercise parity,
        # the clipped halo, and partners in different phase/channel groups.
        b,c,h,w=2,3,7*up,9*up
        oh,ow=(h+s-1)//s,(w+s-1)//s
        base,bs,cs,ys,xs=1,512,150,20,2
        src,dst=512,b*(oh+2)*(ow+2)*32
        suffix=(up,) if up!=1 else ()
        spec=StemRasterWords('t,'+','.join(map(str,(b,c,h,w,oh,ow,s,d,g,src,dst,base,bs,cs,ys,xs,*suffix))))
        actual={}
        for _,sweep in spec.sweeps():
            for word,lanes in walk(sweep):
                self.assertNotIn(word,actual)
                actual[word]=lanes
        expected={}
        for n,y,x,p in product(range(b),range(oh+2),range(ow+2),range(32)):
            lanes=[]
            for lane in (2*p,2*p+1):
                if lane>=c*s*s*g*g:
                    lanes.append(-1)
                    continue
                ch,cc=divmod(lane,c)
                gy,gx=divmod(ch//(s*s),g)
                a,bb=divmod(ch%(s*s),s)
                iy,ix=s*(y+d+3*gy)+a,s*(x+d+3*gx)+bb
                lanes.append(base+n*bs+cc*cs+(iy//up)*ys+(ix//up)*xs if 0<=iy<h and 0<=ix<w else -1)
            if lanes!=[-1,-1]:expected[((n*(oh+2)+y)*(ow+2)+x)*32+p]=tuple(lanes)
        self.assertEqual(actual,expected)

    def test_nchw_plane_run_owns_only_each_plane_window(self):
        spec=NchwRaster('n,2,261,1,1,0,24,3,31')
        self.assertEqual(spec.sizes, (261,86*64))
        actual={}
        for member,base in spec.members():
            for word,lanes in walk(member):
                self.assertNotIn(base+word,actual)
                actual[base+word]=lanes
        expected={}
        for plane,row,pair in product(range(3),range(24),range(64)):
            c=plane*128+2*pair
            expected[(plane*31+row)*64+pair]=tuple(
                (row//9)*261+ch if row in (4,13) and ch<261 else -1 for ch in (c,c+1))
        self.assertEqual(actual,expected)
        for invalid in ('n,2,261,1,1,0,24,3,23','n,2,261,1,1,0,24,4,31'):
            with self.assertRaises(ValueError): NchwRaster(invalid)

    def test_nchw_tiles_and_zero_boxes_partition_raster(self):
        for b,c,h,w,first in ((3,3,16,24,0),(1,129,5,8,128),(1,3,128,128,0)):
            wp=w+2
            sample=(h+2)*wp
            rows=b*sample+23
            spec=NchwRaster(f'n,{b},{c},{h},{w},{first},{rows}')
            tiles=list(spec.tiles())
            self.assertTrue(tiles)
            pixels=set()
            for nb,nh,nx,t,live,src,dst in tiles:
                sample0,p=divmod(dst//64,sample)
                y0,x0=divmod(p,wp)
                self.assertEqual(2*src,(sample0*c+first)*h*w+(y0-1)*w)
                self.assertEqual((x0,nx*t,live),(1,w,min(c-first,128)))
                for n,y,x in product(range(nb),range(nh),range(nx*t)):
                    self.assertNotIn((sample0+n,y0+y,x+1),pixels)
                    pixels.add((sample0+n,y0+y,x+1))
            self.assertEqual(len(pixels),b*h*w)
            halo_words=0
            for lanes,base,shape in spec.boxes(halo_only=True):
                self.assertEqual(lanes,(-1,-1))
                for idx in product(*(range(n) for n,*_ in shape)):
                    word=base[2]+sum(i*axis[3] for i,axis in zip(idx,shape))
                    n,p=divmod(word//64,sample)
                    self.assertNotIn((n,*divmod(p,wp)),pixels)
                    self.assertLess(word,rows*64)
                    halo_words+=1
            self.assertEqual(halo_words,(rows-b*h*w)*64)

    def test_cross_raster_assembles_each_word_once_from_exact_lane_owners(self):
        for origin,logical in ((0,32),(0,128),(1,3),(5,91),(31,29)):
            rows=logical+32
            spec=HalfwordRaster(f'r,{rows},{logical},8,32,128,7,128,126,1,2,128,0,3,2,7,{origin}')
            actual=[]
            for owners,sweep in CrossRasterWords(spec).sweeps():
                actual.extend((word,tuple((owner,at) if at>=0 else (-1,-1)
                                          for owner,at in zip(owners,lanes))) for word,lanes in walk(sweep))
            self.assertEqual(len(actual),rows*64)
            self.assertEqual(len(dict(actual)),rows*64)
            for word,pair in actual:
                row,ch=divmod(word,64)
                y,x=divmod((origin+row)%32,8)
                expected=[]
                for c in (2*ch,2*ch+1):
                    expected.append((-1,-1) if row>=logical or not (0<y<3 and 0<x<7) or c>=7 else
                                    (1,row*128+c) if c<1 or c>=5 else
                                    (0,row*128+125+c) if c<3 else (3,row*128+c-3))
                self.assertEqual(pair,tuple(expected))

    def test_five_axes_use_bounded_inner_boxes_not_one_bd_per_word(self):
        for batches in (2,8,32,64,65):
            spec=AffineWords(f'a,{batches*108},{batches*108},{batches*96},0,4,0,'
                             f'{batches},216,216,96,2,100,100,48,3,32,32,16,4,1,1,4,4,8,8,1')
            boxes=list(spec.boxes())
            self.assertEqual(len(boxes),4*((batches+63)//64))
            self.assertTrue(all(len(shape)==4 and shape[0][0]<=64 for _,_,shape in boxes))
            expected={}
            for n,g,c,h,x in product(range(batches),range(2),range(3),range(4),range(4)):
                source=n*216+g*100+c*32+h+x*8
                expected[n*96+g*48+c*16+h*4+x]=(source,source+4)
            actual=list(walk(spec))
            self.assertEqual(len(actual),len(expected))
            self.assertEqual(dict(actual),expected)

    def test_spatial_virtual_cat_reads_consecutive_pixels_of_same_channel(self):
        for b in (2,8):
            # [B,3,2,8] virtual raster, 64 lanes/pixel, concatenated after 2 channels.
            src=(b-1)*2560 + 642 + 7*64 + 1
            spec=AffineWords(f'a,{(src+1)//2},{(src+1)//2},{b*40},0,64,16,'
                             f'{b},2560,2560,40,3,1,1,8,2,640,640,4,4,128,128,1')
            expected={n*40+16+c*8+y*4+x: (n*2560+c+y*640+x*128,n*2560+c+y*640+x*128+64)
                      for n,c,y,x in product(range(b),range(3),range(2),range(4))}
            self.assertEqual(dict(walk(spec)),expected)

    def test_single_final_halfword_reads_no_phantom_cat_source(self):
        self.assertEqual(list(walk(AffineWords('a,8,1,8,14,-1,7,1,0,0,0'))), [(7,(14,-1))])

    def test_odd_pitch_virtual_source_seam(self):
        # 4 rows of [3,2] have pitch 5. The last lane of every even output
        # row pairs with lane zero from the next row, across source owners.
        spec=AffineWords('a,1024,1024,10,20,144,2,2,10,288,5,1,2,2,1')
        self.assertEqual(list(walk(spec)),[(2,(20,144)),(7,(30,432))])


if __name__=='__main__': unittest.main()
