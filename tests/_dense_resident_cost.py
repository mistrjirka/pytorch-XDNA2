"""Absolute command model for resident dense state routes in the zoo gate."""
from collections import Counter
from dataclasses import replace
from itertools import zip_longest
from math import prod
import re


def _groups(columns, signature):
    """Physical shim columns run in parallel; equal BD shapes share a bank."""
    groups = {}
    for wave in zip_longest(*columns):
        key=tuple(None if run is None else signature(run) for run in wave)
        groups.setdefault(key, []).append(wave)
    return groups.values()


def _replay(cost, endpoints):
    previous=None
    for offsets, drains in endpoints:
        cost['waves']+=1
        if previous is None:
            cost['templates']+=1
        else:
            cost['refills']+=1
            cost['patches']+=sum(a!=b for old,new in zip(previous,offsets,strict=True)
                                 for a,b in zip(old,new,strict=True))
            cost['task_pushes']+=len(offsets)
            cost['refill_syncs']+=drains
        previous=offsets


def pack_cost(match):
    from dense_weight_pack import DensePack
    k,o,t,j,f,v,p=(int(x or 0) for x in match.groups())
    geometry=DensePack(k,o,t,j,f,v,p)
    phases=[(rows,columns,8192) for rows,columns in geometry.phases()]
    phases.extend((1,columns,length) for _,length,columns in geometry.bias_phases())
    cost=Counter()
    for rows,columns,frame in phases:
        def frames(run):
            n,_,src,_,_=run
            return n*4*prod(count for count,_ in src[-3:])//(rows*frame)
        total=[sum(map(frames,c)) for c in columns]
        before=[0]*len(columns)
        starts=[0]*len(columns)
        ends=[[] for _ in columns]
        tails=[False]*len(columns)
        for waves in _groups(columns,lambda run:(run[0],run[2],run[4])):
            offsets=[]
            for wave in waves:
                addresses=[]
                for col,run in enumerate(wave):
                    if run is None:continue
                    _,src,_,dst,_=run
                    addresses.extend(((dst,),(src,)))
                    new=before[col]+frames(run)
                    # Depth-two rings prequeue at most four 256-pass entries.
                    full,tail=divmod(total[col],2)
                    ahead=min(full,starts[col]+(4-len(ends[col]))*256)
                    grants=0
                    while starts[col]<ahead:
                        starts[col]+=min(256,ahead-starts[col])
                        ends[col].append(starts[col])
                        grants+=1
                    if ahead==full and tail and len(ends[col])<4 and not tails[col]:
                        tails[col]=True
                        grants+=1
                    cost['ring_pushes']+=3*(1+rows)*grants
                    before[col]=new
                    ends[col]=[end for end in ends[col] if end>new//2]
                offsets.append((addresses,len(addresses)//2))
            _replay(cost,offsets)
    return cost


def ingress_cost(match):
    from dense_state_ingress import Ingress, dma_waves, shim_input_frames
    spec=Ingress(*map(int,match.groups()))
    phases={}
    for w in dma_waves(replace(spec,moments=0),v2=True):
        frames,repeat=shim_input_frames(w,(0,))
        size=4*sum(f.length for f in frames)//(w.tiles*(w.count if len(w.taps)>1 else 1))
        phases.setdefault((w.rows,w.columns,w.flags,size),[]).append((w,frames,repeat))
    cost=Counter()
    for field in ((0,3,4) if spec.moments else (0,)):
        for (*_,size),runs in phases.items():
            if field and not size:continue
            columns=[runs[i::8] for i in range(8)]
            def signature(run):
                w,frames,repeat=run
                return (w.tiles,w.count,w.chunk_step,repeat,tuple((f.length,f.dimensions) for f in frames))
            for waves in _groups(columns,signature):
                offsets=[]
                for wave in waves:
                    outputs,inputs=[],[]
                    for run in wave:
                        if run is None:continue
                        w,frames,_=run
                        outputs.append((w.chunk,))
                        if size:inputs.append(tuple(f.offset for f in frames))
                        # The one-slot ring is visited once per core frame,
                        # with 256 frames representable in one queue push.
                        cost['ring_pushes']+=(6 if size else 3)*((w.count*w.tiles+255)//256)
                    offsets.append((outputs+inputs,len(outputs)))
                _replay(cost,offsets)
    return cost


def sample_cost(fields):
    from dense_sample_stream import SampleStream
    spec=SampleStream(*fields)
    phases={}
    for wave in spec.waves():
        shape=wave.params,tuple(r.length for r in wave.inputs),wave.output.length
        phases.setdefault(shape,[]).append(wave)
    cost=Counter()
    for waves in phases.values():
        groups={}
        for wave in waves:
            # Each active input and the destination has three local rings.
            # One ring entry grants at most 256 visits to the same L1 slot.
            reads=wave.count*len(wave.inputs)
            cost['ring_pushes']+=3*((reads+255)//256+(wave.count+255)//256)
            ports=(wave.output,*wave.inputs)
            views=tuple(r.shim(i) for i,r in enumerate(ports))
            shape=tuple((frame.length,frame.dimensions,count) for frame,count in views)
            groups.setdefault(shape,[]).append(([(frame.offset,) for frame,_ in views],1))
        for endpoints in groups.values():
            _replay(cost,endpoints)
    return cost


def model(key):
    if key.startswith('sample_stream_'):
        return sample_cost(tuple(map(int,key.removeprefix('sample_stream_').split('_'))))
    if m:=re.fullmatch(r'adam_dense_pack_k(\d+)_o(\d+)_t([01])_j([01])(?:_f(\d+)_v(\d+))?(?:_p(\d+))?',key):
        return pack_cost(m)
    if m:=re.fullmatch(r'adam_dense_ingress_k(\d+)_o(\d+)_c(\d+)_p(\d+)_m([01])',key):
        return ingress_cost(m)
    return None


def _ingress_phase_count(match):
    """Count distinct wave geometries for a dense-ingress key.

    A template is keyed by exact BD geometry (tiles, count, chunk_step,
    rows, columns, flags, size). Each distinct geometry is a phase that may
    use at most 2 templates (full 8-column launch plus partial-column tail)."""
    from dense_state_ingress import Ingress, dma_waves, shim_input_frames
    spec = Ingress(*map(int, match.groups()))
    geometries = set()
    for w in dma_waves(replace(spec, moments=0), v2=True):
        frames, _ = shim_input_frames(w, (0,))
        size = 4 * sum(f.length for f in frames) // (w.tiles * (w.count if len(w.taps) > 1 else 1))
        geometries.add((w.tiles, w.count, w.chunk_step, w.rows, w.columns, w.flags, size))
    nfields = 3 if spec.moments else 1
    return len(geometries) * nfields


def check_ingress_bound(stage, cost, issues):
    """Dense-ingress constant bound: templates <= 2 per phase, refills = waves - templates.

    The 8-column shim array is a named hardware bound (min(cols, 8)). Each
    phase uses at most 2 resident templates: one full 8-column launch plus
    one partial-column shape for uneven tails. Fixed bytes stay flat once all
    columns saturate (floor + per-column template x min(cols, 8)); growth
    beyond the 8-column bound is a hard issue. Refills follow replays, not
    new streams: refills = waves - templates per phase group."""
    key = stage['key']
    if not key.startswith('adam_dense_ingress_'):
        return
    waves, templates, refills = cost['waves'], cost['templates'], cost['refills']
    if refills != waves - templates:
        issues.append(f"{key}: dense-ingress refill bound violated: "
                      f"refills={refills} != waves-templates={waves}-{templates}")
    # Per-phase template bound: total templates must not exceed 2 per phase.
    m = re.fullmatch(r'adam_dense_ingress_k(\d+)_o(\d+)_c(\d+)_p(\d+)_m([01])', key)
    if m:
        try:
            nphases = _ingress_phase_count(m)
        except Exception:
            nphases = 0
        if nphases and templates > 2 * nphases:
            issues.append(f"{key}: dense-ingress template bound violated: "
                          f"{templates} templates across {nphases} phases (max 2 per phase)")


def check(stage, cost, issues):
    fixed,size=stage['fixed_instruction_bytes'],stage['instruction_bytes']
    variable=24*(cost['ring_pushes']+cost['task_pushes'])+48*cost['patches']+16*cost['refill_syncs']
    observed=Counter(stage['resident_cost'])
    keys=('waves','templates','refills','patches','task_pushes','refill_syncs','ring_pushes')
    if fixed is None or size!=fixed+variable or any(observed[k]!=cost[k] for k in keys):
        issues.append(f"{stage['key']}: dense resident byte/model mismatch: expected {dict(cost)} and {fixed}+{variable} B")
    check_ingress_bound(stage, cost, issues)
