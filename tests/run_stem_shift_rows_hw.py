"""Compare prepared shifted stem rows to the scalar layout oracle, bit for bit."""
import json
from pathlib import Path
import sys

import numpy as np
import pyxrt

from generic_streams import Program,Stream
from affine_word_copy import StemRasterWords


def run(root):
    dev=pyxrt.device(0)
    for line in (root/'build.log').read_text().splitlines():
        r=json.loads(line)
        spec=StemRasterWords(r['spec'])
        b,c,h,w,oh,ow,s,d,g,src,dst,base,bs,cs,ys,xs=spec.fields
        up=spec.upsample
        source=np.random.default_rng(193).integers(0,65536,2*src,dtype=np.uint16)
        expected=np.zeros(2*dst+8,np.uint16)
        expected[-8:]=0xbadc
        rows=expected[:b*(oh+2)*(ow+2)*64].reshape(b,oh+2,ow+2,64)
        for gy in range(g):
            for gx in range(g):
                for a in range(s):
                    for bb in range(s):
                        y=s*(np.arange(oh+2)+d+3*gy)+a
                        x=s*(np.arange(ow+2)+d+3*gx)+bb
                        yv,xv=np.flatnonzero((y>=0)&(y<h)),np.flatnonzero((x>=0)&(x<w))
                        for ch in range(c):
                            lane=(((gy*g+gx)*s+a)*s+bb)*c+ch
                            rows[:,yv[:,None],xv,lane]=source[base+ch*cs+np.arange(b)[:,None,None]*bs+
                                                              (y[yv][:,None]//up)*ys+(x[xv]//up)*xs]
        directory=Path(r['directory'])
        p=Program(pyxrt,dev,directory)
        a,z=p.bo(source.nbytes),p.bo(expected.nbytes)
        p.put(a,source);p.put(z,np.full_like(expected,0xbadc))
        stream=Stream(directory,r['key'])
        words=p.words(stream,{0:[(a,0)],2:[(z,0)]},a)
        p.dispatch(words,a)
        actual=p.get(z,expected.size)
        np.savez_compressed(root/(stream.key+'.npz'),source=source,expected=expected,actual=actual,words=len(words))
        np.testing.assert_array_equal(actual,expected)
        print(r['key'],len(words),'words; exact with halo, padding and guards',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
