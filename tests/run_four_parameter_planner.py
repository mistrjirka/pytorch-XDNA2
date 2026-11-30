#!/usr/bin/env python3
"""Lone phase/transposed dX must publish device rows and leave requested dW live."""
import json
import os
os.environ['XDNA_NPU_MODE']='0'
import xdna_train
from xdna_train.device import _C


def tensor(storage,shape):
    strides=[]
    stride=1
    for extent in reversed(shape):
        strides.insert(0,stride)
        stride*=extent
    return dict(s=storage,sh=shape,st=strides,o=0,dt='BFloat16',x=1)


def backward(cin,kernel,transposed,weight_gradient):
    cout=17
    height=16 if transposed else 4
    weight=tensor(3,[cin,cout,kernel,kernel] if transposed else [cout,cin,kernel,kernel])
    return dict(seq=91,op='aten::convolution_backward_overrideable.',
        args=[tensor(1,[8,cout,height,height]),tensor(2,[8,cin,8,8]),weight,
              [2,2],[1,1],[1,1],transposed,[0,0],1,[True,weight_gradient,False]],
        w=[],out=[tensor(4,[8,cin,8,8]),{**weight,'s':5} if weight_gradient else None,None])


for cin in (3,65):
    for kernel,transposed in ((3,False),(4,False),(4,True)):
        for weight_gradient in (False,True):
            node=backward(cin,kernel,transposed,weight_gradient)
            plan=_C.plan_step_graph([node])
            stages=[stage for stage in plan['stages'] if stage['node']==91 and 'result' in stage]
            assert len(stages)==1,(cin,kernel,transposed,weight_gradient,plan)
            result=stages[0]['result']
            assert result==dict(publish='dx',deferred=[dict(node=91,kind='dw_only')]),(
                cin,kernel,transposed,weight_gradient,result)
            if weight_gradient:
                # Unsupported physical dW geometry does not erase logical work.
                assert dict(node=91,engine='dw') in plan['deferred_producers'],(node,plan)
print('LONE PHASE/TRANSPOSED DX PUBLICATION PASS',flush=True)
