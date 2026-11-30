"""Large native-shaped parameters retain a complete windowed NPU optimizer plan."""
from xdna_train.device import _C

_C.set_npu_mode(0)
for cin,cout,native in ((1024,1024,True),(2048,1024,False),(2048,2048,False)):
    def tensor(sid):
        return {'s':sid,'sh':[cout,cin,3,3],'st':[cin*9,9,3,1],'dt':'BFloat16'}
    node={'seq':71,'op':'aten::_fused_adam_.',
          'args':[[tensor(100+role)] for role in range(4)]+[[],[None],.001,.9,.999,0.,1e-8,False,False,None,None],
          'w':[0,2,3],'out':[]}
    step,=_C.plan_step_graph([node])['optimizer_steps']
    assert step['parameters']==([0] if native else []),step
    assert step['flat']==([] if native else [0]),step
    assert len(step['initial_states'])==int(native),step
    assert step['gradients']==[{'parameter':0,'argument':1,'elements':[0],'kind':'external'}],step
    assert step['writes']==[{'argument':argument,'elements':[0]} for argument in (0,2,3)],step
    print('OPTIMIZER METADATA',cin,cout,'native' if native else 'windowed flat',flush=True)
print('LARGE OPTIMIZER METADATA COMPLETE',flush=True)
