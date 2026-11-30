"""No-dispatch planner proof: preserve one prologue; materialize nested rounds."""
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import xdna_train
xdna_train.register_xdna_device()
from xdna_train.device import _C


def image(sid):
    return dict(s=sid,sh=[2,64,8,8],st=[4096,64,8,1],o=0,dt='BFloat16',x=1)


def conv(seq,source,target):
    weight=dict(s=1000+seq,sh=[64,64,3,3],st=[576,9,3,1],o=0,dt='BFloat16',x=1)
    return dict(seq=seq,op='aten::convolution_overrideable.',
                args=[image(source),weight,None,[1,1],[1,1],[1,1],False,[0,0],1],w=[],out=[image(target)])


def fixture(depth,inplace=False,clone=False):
    graph=[conv(0,10,11)]
    source=11
    for index in range(depth):
        seq=len(graph)
        target=source if inplace else 12+index
        graph.append(dict(seq=seq,op='aten::leaky_relu_.' if inplace else 'aten::leaky_relu.',
                          args=[image(source),.2],w=[0] if inplace else [],
                          out=[dict(alias=0)] if inplace else [image(target)]))
        source=target
        if clone and index+1<depth:
            seq=len(graph);target=30+index
            graph.append(dict(seq=seq,op='aten::clone.',args=[image(source),None],w=[],out=[image(target)]))
            source=target
    graph.append(conv(len(graph),source,100))
    return graph


for inplace in (False,True):
    baseline=_C.plan_step_graph(fixture(1,inplace))
    assert [s['kind'] for s in baseline['stages']]==['conv','act','conv'],baseline
    assert not any(s['kind']=='add' for s in baseline['stages']),'single prologue acquired a copy'
    for depth in (2,3,5):
        for clone in (False,True):
            plan=_C.plan_step_graph(fixture(depth,inplace,clone))
            kinds=[s['kind'] for s in plan['stages']]
            assert kinds.count('add')==depth-1,(inplace,clone,depth,plan)
            assert kinds.count('act')==1 and kinds.count('conv')==2,(inplace,clone,depth,plan)
            assert not any(where.startswith('host:') for _,op,where in plan['placement']
                           if op!='aten::clone.'),(inplace,clone,depth,plan)
# Conditional completion uses the very same scalar-combine operand selection
# as admission, then re-plans the exact writer before accepting placements.
for operation,args in (('aten::mul.Tensor',[image(12),.5]),
                       ('aten::neg.',[image(12)]),
                       ('aten::pow.Tensor_Scalar',[image(12),2.])):
    graph=fixture(1)[:-1]
    graph.append(dict(seq=2,op=operation,args=args,w=[],out=[image(20)]))
    graph.append(conv(3,20,100))
    plan=_C.plan_step_graph(graph)
    kinds=[s['kind'] for s in plan['stages']]
    assert kinds==['conv','add','add','conv'],(operation,plan)
# Output1 is registered raw dW, not the sibling dX stage's early rows. A
# single activation needs its raw-format prefix at its own original event.
weight=dict(s=70,sh=[64,64,3,3],st=[576,9,3,1],o=0,dt='BFloat16',x=1)
raw=dict(seq=0,op='aten::convolution_backward_overrideable.',
         args=[image(50),image(51),weight,[1,1],[1,1],[1,1],False,[0,0],1,[False,True,False]],
         w=[],out=[None,dict(weight,s=71),None])
activation=dict(seq=1,op='aten::leaky_relu.',args=[dict(weight,s=71),.25],w=[],out=[dict(weight,s=72)])
consumer=dict(seq=2,op='test::observer.',args=[dict(weight,s=72)],w=[],out=[])
raw_plan=_C.plan_step_graph([raw,activation,consumer])
assert any(s['node']==1 and s['kind']=='add' for s in raw_plan['stages']),raw_plan
assert all(sub['start']>0 for sub in raw_plan['submissions'] if any(s.startswith('add#1') for s in sub['stages'])),raw_plan
print('EXPRESSION PLANNER SINGLE/NESTED/VERSIONED/SCALAR/RAW PASS')
