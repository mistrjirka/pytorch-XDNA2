"""Check indexed NLL capture/merge/scatter replay with exact dyadic operands."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyxrt

from generic_streams import Program, Stream
from float_ce_nll import IndexedNll


def run(root):
    dev=pyxrt.device(0)
    for line in (root/'build-fixed.log').read_text().splitlines():
        record=json.loads(line)
        spec=IndexedNll(record['spec'])
        rows,classes,flags,ignore=spec.fields
        backward=bool(flags&16)
        i=np.arange(rows)
        labels=((i*263+417)%classes).astype(np.int64)
        labels[i%23==0]=ignore
        live=labels!=ignore
        weights=(1+(np.arange(classes)%11)).astype(np.float32)/8
        terms=((i%31)-14).astype(np.float32)/16
        coeff=weights[labels[live]]
        total=np.float32(coeff.sum(dtype=np.float64))
        gradient=np.array([0.75],np.float32)
        if backward:
            source=gradient
            expected=np.zeros((rows,classes),dtype=np.float32)
            expected[i[live],labels[live]]=(-gradient[0]/total)*coeff
            expected=np.append(expected.ravel(),np.full(8,9.25,np.float32))
        else:
            source=np.zeros((rows,classes),dtype=np.float32)
            source[i[live],labels[live]]=terms[live]
            expected=np.array([-np.float32((terms[live]*coeff).sum(dtype=np.float64))/total,9.25],np.float32)
        directory=Path(record['directory'])
        p=Program(pyxrt,dev,directory)
        x,a,w,dst,t,valid,scratch=(p.bo(n) for n in (source.nbytes,labels.nbytes,weights.nbytes,expected.nbytes,
                                                   8,8,spec.args[-1]))
        guard=np.array([9.25,9.25],np.float32)
        for b,v in ((x,source),(a,labels),(w,weights),(dst,np.full_like(expected,9.25)),(valid,guard),
                    (t,np.array([total if backward else 9.25,9.25],np.float32))):
            p.put(b,v)
        stream=Stream(directory,record['key'])
        words=p.words(stream,{0:[(x,0)],1:[(a,0),(w,0),(t,0)],2:[(dst,0),(t,0),(valid,0)],3:[(scratch,0)]},x)
        start=time.perf_counter_ns()
        p.dispatch(words,x)
        ns=time.perf_counter_ns()-start
        actual=p.get(dst,expected.size,np.float32)
        observed_total=p.get(t,2,np.float32)
        status=p.get(valid,2,np.uint32)
        np.savez_compressed(root/(stream.key+'.npz'),source=source,labels=labels,weights=weights,actual=actual,
                            expected=expected,total=observed_total,status=status,instruction_words=len(words),dispatch_ns=ns)
        np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32))
        np.testing.assert_array_equal(observed_total,[total,9.25])
        assert status.tolist()==[0,int(np.float32(9.25).view(np.uint32))]
        print(stream.key,len(words),'words; exact and guarded',flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
