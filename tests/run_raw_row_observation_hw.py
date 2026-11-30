"""Host observations keep ready rows, while CPU writes invalidate them."""
import argparse
import os
os.environ['XDNA_LAZY_GRAPH']='1'
os.environ['XDNA_CONV3X3W_SYNC_BUILD']='1'
os.environ['XDNA_PROFILE_MAPPED_CPU']='1'
import torch
import torch.nn.functional as F
import xdna_train

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case',choices=('read','view','saved','mutation','saved_mutation'),action='append')
args=parser.parse_args()
torch.set_num_threads(4)
xdna_train.set_npu_mode(0)
w=torch.eye(64,dtype=torch.bfloat16).reshape(64,64,1,1).to('xdna')
x=torch.ones(2,64,8,8,dtype=torch.bfloat16).to('xdna')
expected=torch.ones(2,64,8,8,dtype=torch.bfloat16)
with torch.no_grad():
    warm=F.conv2d(x,w);xdna_train.synchronize();warm.cpu()
del warm
xdna_train.set_npu_mode(2)
def packs():
    return xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)
with torch.no_grad():
    for case in args.case or ('read','view','saved','mutation','saved_mutation'):
        before=packs();stats=xdna_train.allocator_stats()
        source=F.conv2d(x,w);xdna_train.synchronize()
        saved=F.relu(source) if case in ('saved','mutation','saved_mutation') else None
        observed=source[:,3:6] if case=='view' else source
        materialized=xdna_train.allocator_stats()['lazy_materialized']
        for _ in range(2):
            reference=expected[:,3:6] if case=='view' else expected
            torch.testing.assert_close(observed.cpu(),reference,rtol=0,atol=0)
        assert xdna_train.allocator_stats()['lazy_materialized']==materialized+1
        if case in ('mutation','saved_mutation'):
            source.copy_(torch.full_like(expected,7))
            xdna_train.synchronize()
            if case=='saved_mutation':
                assert xdna_train.allocator_stats()['lazy_materialized']==materialized+1, 'saved reader moved to CPU before mutation'
            input=saved if case=='saved_mutation' else source
        else:
            input=saved if saved is not None else source
        output=F.conv2d(input,w);xdna_train.synchronize()
        after=xdna_train.allocator_stats()
        assert after['lazy_graph_chains']-stats['lazy_graph_chains']==2,(case,stats,after)
        torch.testing.assert_close(output.cpu(),expected*(7 if case=='mutation' else 1),rtol=0,atol=0)
        if saved is not None:
            torch.testing.assert_close(saved.cpu(),expected,rtol=0,atol=0)
        count=packs()-before
        assert count==(2 if case=='mutation' else 1),(case,count)
        print(case,'exact outputs and saved values,',count,'input packs',flush=True)
print('RAW ROW HOST OBSERVATION OK',flush=True)
