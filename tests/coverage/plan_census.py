#!/usr/bin/env python3
"""Run the actual C++ step planner on CPU/meta TorchDispatch metadata, never on XDNA tensors.

These are predicted placements, not measured fallback counts. CPU/meta
execution can decompose ops differently from PrivateUse1; unknown lowering
or missing row provenance is retained as such, never assumed to dispatch.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from network_matrix import cases


DTYPE = dict(bfloat16='BFloat16', float32='Float', float64='Double', float16='Half',
             int32='Int', int64='Long', int16='Short', int8='Char', uint8='Byte',
             bool='Bool', complex64='ComplexFloat', complex128='ComplexDouble')


class Record(TorchDispatchMode):
    def __init__(self):
        self.nodes = []
        self.dispatch_errors = []
        self.storages = {}
        self.phase = 'forward'

    def argument(self, value):
        if isinstance(value, torch.Tensor):
            if value.layout == torch.strided:
                storage = value.untyped_storage()
                entry = self.storages.setdefault(storage._cdata, (len(self.storages)+1, storage))
                ident = entry[0]
                stride, offset = list(value.stride()), value.storage_offset()
            else:
                # No invented strided storage for sparse/blocked outputs.
                ident, stride, offset = -1, [], 0
            dtype = str(value.dtype).removeprefix('torch.')
            return {'s': ident, 'sh': list(value.shape), 'st': stride, 'o': offset,
                    'dt': DTYPE.get(dtype,dtype), 'x': int(value.layout == torch.strided)}
        if isinstance(value, (tuple,list,torch.Size)):
            return [self.argument(v) for v in value]
        if isinstance(value, (bool, int, float, str)) or value is None:
            return value
        return None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        schema = func._schema
        op = schema.name + '.' + schema.overload_name
        actual = [args[i] if i < len(args) else kwargs.get(a.name,a.default_value)
                  for i,a in enumerate(schema.arguments)]
        encoded = [self.argument(v) for v in actual]
        writes = [i for i,a in enumerate(schema.arguments) if a.alias_info and a.alias_info.is_write]
        try:
            output = func(*args, **kwargs)
        except Exception as error:
            self.dispatch_errors.append(dict(phase=self.phase,op=op,args=encoded,error=type(error).__name__,reason=str(error).splitlines()[0]))
            raise
        if op == 'aten::convolution.':
            op = 'aten::convolution_overrideable.'
        elif op == 'aten::convolution_backward.':
            op = 'aten::convolution_backward_overrideable.'
            del encoded[3]  # CPU convolution_backward alone has bias_sizes.
        outputs = []
        for value in (output if isinstance(output,tuple) else (output,)):
            desc = self.argument(value)
            if not isinstance(desc,dict):
                outputs.append(None)
                continue
            alias = next((i for i in writes if isinstance(encoded[i],dict) and desc['s']>0 and
                          encoded[i]['s']==desc['s']),None)
            outputs.append({'alias':alias} if alias is not None else desc)
        self.nodes.append(dict(seq=len(self.nodes), op=op, args=encoded, w=writes, out=outputs, phase=self.phase))
        return output


def torchvision_tasks():
    from torchvision import models
    classifiers = ('resnet18','resnet50','vgg11','mobilenet_v2','mobilenet_v3_large',
                   'efficientnet_b0','convnext_tiny','shufflenet_v2_x1_0','regnet_y_400mf')
    for name in classifiers:
        yield name, getattr(models,name), (2,3,224,224), {}
    for name in ('lraspp_mobilenet_v3_large','deeplabv3_resnet50','fcn_resnet50'):
        yield name, getattr(models.segmentation,name), (2,3,512,512), {'weights_backbone':None}
    yield 'r3d_18', models.video.r3d_18, (2,3,8,112,112), {}


def run_graph(model, inputs, plan):
    rec = Record()
    error = None
    try:
        with rec:
            value = model(*inputs)
            if isinstance(value, dict):
                value = value['out']
            if isinstance(value, tuple):
                value = value[0]
            rec.phase = 'backward'
            value.backward(torch.ones_like(value))
    except Exception as exc:
        error = dict(phase=rec.phase,type=type(exc).__name__,message=str(exc).splitlines()[0])
    planner_error = None
    try:
        placement = plan(rec.nodes)['placement']
        assert len(placement) == len(rec.nodes)
    except Exception as exc:
        placement = []
        planner_error = dict(type=type(exc).__name__,message=str(exc).splitlines()[0])
    return dict(graph=rec.nodes, placements=placement, capture_error=error,
                dispatch_errors=rec.dispatch_errors, planner_error=planner_error)


def shape_sig(args):
    if isinstance(args,dict):
        return {key:args[key] for key in ('sh','st','o','dt')}
    if isinstance(args,list):
        return [shape_sig(a) for a in args]
    return args


@lru_cache(maxsize=None)
def registered_route(op):
    name=op.removesuffix('.')
    try:
        return next((key for key in ('PrivateUse1','CompositeImplicitAutograd','CompositeExplicitAutograd',
                                     'CompositeExplicitAutogradNonFunctional')
                     if torch._C._dispatch_has_kernel_for_dispatch_key(name,key)),None)
    except RuntimeError:
        return None


def named_conv_gap(node, check):
    try:
        args=node['args']
        backward=node['op']=='aten::convolution_backward_overrideable.'
        if not backward and node['op']!='aten::convolution_overrideable.':
            return None
        x=args[int(backward)]['sh']; weight=args[2 if backward else 1]['sh']
        stride,pad,dilation,transposed,_,group=args[3:9]
        if (len(x)!=4 or len(weight)!=4 or weight[2]!=weight[3] or transposed or group!=1 or
                any(len(a)!=2 or a[0]!=a[1] for a in (stride,pad,dilation))):
            return None
        if backward and not any(args[9][:2]):
            return None
        return check(x[2],x[3],weight[2],stride[0],pad[0],dilation[0])
    except (IndexError,KeyError,TypeError):
        return None


def ranked(records, known, conv_gap):
    groups = Counter()
    cases_by_group = defaultdict(set)
    for case, record in records.items():
        for seq, op, reason in record['placements']:
            if not reason.startswith('host:'):
                continue
            node = record['graph'][seq]
            if gap := named_conv_gap(node,conv_gap):
                status='named failure at mapped convolution boundary'
                reason=f'{reason}; XDNA missing coverage: convolution {gap}'
            elif op in known:
                status='host placement'
            elif route := registered_route(op):
                status=f'no lazy placement ({route} route unverified)'
            else:
                status='no lazy placement or registered override'
            shapes = json.dumps(shape_sig(node['args']), separators=(',',':'))
            key = status, node['phase'], op, shapes, reason
            groups[key] += 1
            cases_by_group[key].add(case)
        for node in record['dispatch_errors']:
            key = ('CPU/meta capture error', node['phase'], node['op'],
                   json.dumps(shape_sig(node['args']),separators=(',',':')), node['reason'])
            groups[key] += 1
            cases_by_group[key].add(case)
    return [dict(count=n,status=k[0],phase=k[1],op=k[2],args=json.loads(k[3]),reason=k[4],models=sorted(cases_by_group[k]))
            for k,n in groups.most_common()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--network-only',action='store_true')
    opts=parser.parse_args()
    from xdna_train.device import _C
    from xdna_train.planner_catalogue import catalogue
    metadata=catalogue()
    _C.set_planner_catalogue(metadata)
    known={op for lower in metadata['lowerings'] for op in lower['ops']}
    opts.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    records={}
    def save(name,record):
        (opts.out/f'{name}.json').write_text(json.dumps(record)+'\n')
        records[name]=record
        print(name,len(record['graph']),record['capture_error'],record['planner_error'],flush=True)

    import copy
    dtypes={'bf16':torch.bfloat16,'fp32':torch.float32,'complex64':torch.complex64}
    for name,case in cases().items():
        for dtype in case['dtypes']:
            dt=dtypes[dtype]
            model=copy.deepcopy(case['model']).to(dtype=dt)
            xs=[(x.detach().to(dt).requires_grad_() if x.is_floating_point() or x.is_complex() else x)
                for x in case['inputs']]
            save(f'matrix-{name}-{dtype}',run_graph(model,xs,_C.plan_step_graph))
    if not opts.network_only:
        for name,make,shape,kwargs in torchvision_tasks():
            ready=make(weights=None,**kwargs).to('meta',dtype=torch.bfloat16) if name.startswith('regnet') else None
            with torch.device('meta'):
                model=ready if ready is not None else make(weights=None,**kwargs).to(dtype=torch.bfloat16)
                inputs=[torch.ones(shape,dtype=torch.bfloat16,requires_grad=True)]
                record=run_graph(model,inputs,_C.plan_step_graph)
            save(f'torchvision-{name}',record)
    ranking=ranked(records,known,_C.conv_stride_family_gap)
    (opts.out/'ranked.json').write_text(json.dumps(ranking,indent=2)+'\n')
    with (opts.out/'ranked.tsv').open('w') as stream:
        print('count\tstatus\tphase\top\targs\treason\tmodels',file=stream)
        for r in ranking:
            print(r['count'],r['status'],r['phase'],r['op'],json.dumps(r['args'],separators=(',',':')),
                  r['reason'].replace('\t',' '),','.join(r['models']),sep='\t',file=stream)


if __name__=='__main__':
    main()
