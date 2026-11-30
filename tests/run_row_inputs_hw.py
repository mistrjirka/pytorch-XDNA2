"""Constant write order and exact channel-view inputs, including a host reader."""
import argparse
import json
import os
from pathlib import Path

os.environ['XDNA_LAZY_GRAPH'] = '1'
os.environ['XDNA_PROFILE_MAPPED_CPU'] = '1'
os.environ['XDNA_PROFILE_FALLBACK'] = '1'

import torch
import torch.nn as nn
import xdna_train
from xdna_train.device import _C

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capture-only', type=Path)
parser.add_argument('--case', action='append', choices=('constant3', 'constant65', 'constant129', 'internal_view', 'published_view', 'written_view', 'uniform3', 'uniform65', 'uniform512', 'internal_wide', 'published_wide', 'written_wide', 'external_view', 'external_cross', 'external_tiled', 'secondary_whole', 'secondary_view', 'later_copy', 'later_copy_observed', 'later_copy_wide129', 'later_copy_wide512', 'ordered_copy4', 'ordered_copy512', 'later_copy_source129', 'later_copy_source195', 'later_copy_source512', 'ordered_copy_source195', 'copy_version_local', 'copy_version_published', 'copy_version_written', 'copy_version_external', 'slice_copy_local', 'slice_copy_prefix', 'slice_copy_published', 'slice_copy_written', 'slice_copy_external', 'replace_nonzero4', 'replace_nonzero512', 'replace_nonzero_ordered', 'replace_fresh4', 'replace_fresh_pair', 'replace_fresh_cross', 'whole_copy4', 'whole_copy512', 'uniform_return3', 'uniform_return129'))
parser.add_argument('--streams',type=Path)
args = parser.parse_args()
if args.streams:
    args.streams.mkdir()
xdna_train.register_xdna_device()
torch.manual_seed(23)
x = torch.randn(2, 64, 8, 8).bfloat16().to('xdna')
head = nn.Conv2d(64, 4, 1, bias=False).to('xdna', torch.bfloat16)
wide_head = nn.Conv2d(64, 512, 1, bias=False).to('xdna', torch.bfloat16)
copy_head = nn.Conv2d(64, 3, 1, bias=False).to('xdna', torch.bfloat16)
band_head = nn.Conv2d(64, 65, 1, bias=False).to('xdna', torch.bfloat16)
large_heads = {channels: nn.Conv2d(64, channels, 1, bias=False).to('xdna', torch.bfloat16)
               for channels in (129,195)}
large_heads[512] = wide_head


def bit_equal(actual, expected, label):
    assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)), label


def constants(channels, value):
    target = torch.empty(2, channels, 8, 8, dtype=torch.bfloat16, device='xdna')
    target.fill_(3)
    before = target.clone()
    returned = target.fill_(value)
    filled = target.clone()
    torch.sub(target, 1, out=target)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata == target.untyped_storage()._cdata
    return before, filled, target


def projected(host_reader, written=False, wide=False):
    channels, first = (129, 128) if wide and written else ((512, 300) if wide else (4, 3))
    parent = (torch.empty(2, channels, 8, 8, dtype=torch.bfloat16, device='xdna').fill_(0.5)
              if written else (wide_head if wide else head)(x))
    part = parent[:, first:first + 1]
    if host_reader:
        # This deliberate host operation drops the live row sidecar. Its result
        # makes the later multiply wait, so only a bounded publication can keep
        # the original parent rows available without another host pack.
        label = parent.sin().mean(dim=1, keepdim=True)
        target = torch.empty(2, 1, 8, 8, dtype=torch.bfloat16, device='xdna').fill_(1)
        torch.sub(target, label, out=target)
        torch.mul(target, part, out=target)
    else:
        label = None
        target = part.square()
    xdna_train.synchronize()
    return parent, label, target


def secondary_whole(project=False):
    _,buffer=torch.ops.aten.log_sigmoid_forward.default(head(x))
    if project:
        target=buffer[:,3:4].square()
        xdna_train.synchronize()
        return buffer,None,target
    label=buffer.sin()
    target=torch.empty_like(buffer).fill_(1)
    torch.sub(target,label,out=target)
    torch.mul(target,buffer,out=target)
    xdna_train.synchronize()
    return buffer,label,target


def later_copy(observed=False, channels=4, first=0, wide_source=False, source_channels=0):
    target=torch.empty(2,channels,8,8,device='xdna',dtype=torch.bfloat16).zero_()
    label=target[:,:3].sin() if observed else None
    producer=large_heads[source_channels] if source_channels else band_head if wide_source else copy_head
    source=producer(x)
    if label is not None:
        source=source+label
    returned=torch.ops.aten._copy_from(source,target[:,first:first+source.shape[1]],False)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata==target.untyped_storage()._cdata
    return source,label,target


def ordered_copy(wide=False, large_source=False):
    channels, first, second = (512,300,63) if large_source else (512,126,127) if wide else (4,0,1)
    target=torch.empty(2,channels,8,8,device='xdna',dtype=torch.bfloat16).zero_()
    old_zero=target.clone()
    source=(torch.empty(2,65,8,8,device='xdna',dtype=torch.bfloat16).fill_(-0.0)
            if wide else copy_head(x))
    torch.ops.aten._copy_from(source,target[:,first:first+source.shape[1]],False)
    old_copy=target.clone()
    label=target[:,first:first+3].sin() if wide and not large_source else None
    replacement=(large_heads[195] if large_source else copy_head)(x)
    if label is not None:
        replacement=replacement+label
    returned=torch.ops.aten._copy_from(replacement,target[:,second:second+replacement.shape[1]],False)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata==target.untyped_storage()._cdata
    return source,(replacement,old_zero,old_copy),target


def copy_then_mutate(kind):
    target=torch.empty(2,4,8,8,device='xdna',dtype=torch.bfloat16).zero_()
    if kind=='local':
        label=target[:,:3].sin()
        source=copy_head(x)+label
    else:
        source=(external_parent if kind=='external' else
                torch.empty(2,3,8,8,device='xdna',dtype=torch.bfloat16).fill_(-0.0)
                if kind=='written' else copy_head(x))
        label=source[:,:1].sin()
        torch.ops.aten._copy_from(label,target[:,3:4],False)
    original=source.clone()
    returned=torch.ops.aten._copy_from(source,target[:,:3],False)
    source.fill_(7)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata==target.untyped_storage()._cdata
    return source,(original,label),target


def slice_then_mutate(kind):
    wide=kind=='external'
    channels,first,count,destination=(256,127,129,63) if wide else (4,127 if kind=='written' else 0 if kind=='prefix' else 1,3,1)
    parent=(external_parent if wide else
            torch.empty(2,195,8,8,device='xdna',dtype=torch.bfloat16).fill_(-0.0)
            if kind=='written' else head(x[:1] if kind=='prefix' else x))
    source=parent[:,first:first+count]
    target=torch.empty(parent.shape[0],channels,8,8,device='xdna',dtype=torch.bfloat16).zero_()
    label=None if kind in ('local','prefix') else parent[:,:1].sin()
    if label is not None:
        torch.ops.aten._copy_from(label,target[:,:1],False)
    original=source.clone()
    returned=torch.ops.aten._copy_from(source,target[:,destination:destination+count],False)
    parent.fill_(7)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata==target.untyped_storage()._cdata
    return parent,(original,label),target


def replace_nonzero(wide=False,ordered=False):
    target=torch.empty(2,512 if wide else 4,8,8,device='xdna',dtype=torch.bfloat16).fill_(-0.0 if wide else 0.5)
    original=target.clone()
    source=(large_heads[195] if wide else copy_head)(x)
    first=63 if wide else 1
    returned=torch.ops.aten._copy_from(source,target[:,first:first+source.shape[1]],False)
    copied=target.clone()
    replacement=None
    if ordered:
        replacement=band_head(x)
        returned=torch.ops.aten._copy_from(replacement,target[:,127:192],False)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata==target.untyped_storage()._cdata
    return source,(original,copied,replacement),target


def replace_fresh(pair=False,cross=False):
    parent=head(x)
    if pair:
        parent,buffer=torch.ops.aten.log_sigmoid_forward.default(parent)
    else:
        buffer=None
    original=parent.clone()
    original_buffer=buffer.clone() if buffer is not None else None
    source=copy_head(x)
    source_before=source.clone()
    first_source=buffer[:,:3] if cross else source
    returned=torch.ops.aten._copy_from(first_source,parent[:,1:4],False)
    if buffer is not None:
        torch.ops.aten._copy_from(source,buffer[:,:3],False)
    source.fill_(7)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata==parent.untyped_storage()._cdata
    return source,(original,original_buffer,source_before,buffer),parent


def whole_copy(wide=False):
    target=external_parent
    old=target.clone()
    source=(wide_head if wide else head)(x)
    original=source.clone()
    returned=torch.ops.aten._copy_from(source,target,False)
    source.fill_(7)
    xdna_train.synchronize()
    assert returned.untyped_storage()._cdata==target.untyped_storage()._cdata
    return old,(original,source),target


external_parent = None

def external_projected(wide=False,channels=None):
    first,count=(127,2) if wide else (3,1)
    channels=count if channels is None else channels
    result=external_parent[:,first:first+channels].square()
    xdna_train.synchronize()
    return external_parent,None,result


def returned_uniform(channels,replace=False):
    scalar=torch.tensor(-0.0 if replace else 1.5,dtype=torch.bfloat16,device='xdna')
    denominator=torch.tensor(3 if replace else 1.003,dtype=torch.int64 if replace else torch.float32)
    result=torch.div(scalar.expand(2,channels,8,8),denominator)
    original=result.clone()
    source_before=parent=None
    if replace:
        parent=head(x)
        source=parent[:,:2]
        source_before=source.clone()
        torch.ops.aten._copy_from(source,result[:,127:129],False)
        parent.fill_(7)
    xdna_train.synchronize()
    return scalar,(denominator,original,source_before,parent),result


def uniform_division(channels, value, divisor, dtype):
    scalar = torch.tensor(value, dtype=torch.bfloat16, device='xdna')
    denominator = torch.tensor(divisor, dtype=dtype)
    expanded = scalar.expand(2, channels, 8, 8)
    result = torch.empty(2, channels, 8, 8, dtype=torch.bfloat16, device='xdna')
    torch.div(expanded, denominator, out=result)
    xdna_train.synchronize()
    return scalar, denominator, result


cases = [('constant3', lambda: constants(3, -0.0)),
         ('constant65', lambda: constants(65, 0.25)),
         ('constant129', lambda: constants(129, -0.0)),
         ('internal_view', lambda: projected(False)),
         ('published_view', lambda: projected(True)),
         ('written_view', lambda: projected(True, written=True)),
         ('internal_wide', lambda: projected(False, wide=True)),
         ('published_wide', lambda: projected(True, wide=True)),
         ('written_wide', lambda: projected(True, written=True, wide=True)),
         ('external_view', lambda: external_projected()),
         ('external_cross', lambda: external_projected(True)),
         ('external_tiled', lambda: external_projected(True,129)),
         ('secondary_whole', secondary_whole),
         ('secondary_view', lambda: secondary_whole(True)),
         ('later_copy',later_copy),
         ('later_copy_observed',lambda: later_copy(True)),
         ('later_copy_wide129',lambda: later_copy(channels=129,first=126)),
         ('later_copy_wide512',lambda: later_copy(channels=512,first=300,wide_source=True)),
         ('ordered_copy4',ordered_copy),
         ('ordered_copy512',lambda: ordered_copy(True)),
         ('ordered_copy_source195',lambda: ordered_copy(True,True)),
         ('later_copy_source129',lambda: later_copy(channels=512,first=63,source_channels=129)),
         ('later_copy_source195',lambda: later_copy(channels=512,first=63,source_channels=195)),
         ('later_copy_source512',lambda: later_copy(channels=640,first=63,source_channels=512)),
         ('copy_version_local',lambda: copy_then_mutate('local')),
         ('copy_version_published',lambda: copy_then_mutate('published')),
         ('copy_version_written',lambda: copy_then_mutate('written')),
         ('copy_version_external',lambda: copy_then_mutate('external')),
         ('slice_copy_local',lambda: slice_then_mutate('local')),
         ('slice_copy_prefix',lambda: slice_then_mutate('prefix')),
         ('slice_copy_published',lambda: slice_then_mutate('published')),
         ('slice_copy_written',lambda: slice_then_mutate('written')),
         ('slice_copy_external',lambda: slice_then_mutate('external')),
         ('replace_nonzero4',replace_nonzero),
         ('replace_nonzero512',lambda: replace_nonzero(True)),
         ('replace_nonzero_ordered',lambda: replace_nonzero(True,True)),
         ('replace_fresh4',replace_fresh),
         ('replace_fresh_pair',lambda: replace_fresh(True)),
         ('replace_fresh_cross',lambda: replace_fresh(True,True)),
         ('whole_copy4',whole_copy),
         ('whole_copy512',lambda: whole_copy(True)),
         ('uniform3', lambda: uniform_division(3, 1.5, 1.003, torch.float32)),
         ('uniform65', lambda: uniform_division(65, -0.0, 3, torch.int64)),
         ('uniform512', lambda: uniform_division(512, 1.5, 3, torch.int64)),
         ('uniform_return3',lambda: returned_uniform(3)),
         ('uniform_return129',lambda: returned_uniform(129,True))]
if args.case:
    cases = [(name, run) for name, run in cases if name in args.case]
xdna_train.set_npu_mode(0)
if args.capture_only:
    args.capture_only.mkdir()
expected_image_packs={}
with torch.no_grad():
    for name, run in cases:
        if name.startswith('whole_copy'):
            external_parent=torch.full((2,512 if name=='whole_copy512' else 4,8,8),0.5,dtype=torch.bfloat16).to('xdna')
            xdna_train.synchronize()
        elif name in ('copy_version_external','slice_copy_external'):
            external_parent=torch.randn(2,512 if name=='slice_copy_external' else 3,8,8).bfloat16().to('xdna')
        elif name.startswith('external_'):
            external_parent=torch.randn(2,512 if name in ('external_cross','external_tiled') else 4,8,8).bfloat16().to('xdna')
        run()  # Warm only these still-learned alias/host schemas on the CPU.
        with xdna_train.lazy_graph_capture() as graph:
            run()
        plan = _C.plan_step_graph(graph)
        if name.startswith('constant'):
            fills = [stage for stage in plan['stages'] if stage['kind'] == 'layout']
            writes = [stage for stage in plan['stages'] if stage['kind'] == 'add']
            assert len(fills) == 2 and len(writes) == 1, plan['placement']
            assert writes[0]['sub'] != fills[-1]['sub'], 'later alias ran before staged fill'
        elif name.startswith('uniform_return'):
            assert sum(stage['kind']=='layout' for stage in plan['stages'])==(3 if name=='uniform_return129' else 1),plan['placement']
        elif name.startswith('uniform'):
            assert len(plan['stages']) == 1 and plan['stages'][0]['kind'] == 'layout', plan['placement']
        elif name.startswith('whole_copy'):
            assert sum(stage['kind']=='layout' for stage in plan['stages'])==2,plan['placement']
            expected_image_packs[name]=len({stage['sub'] for stage in plan['stages'] if stage['kind']=='conv'})
        elif name.startswith('replace_fresh'):
            layouts=[stage for stage in plan['stages'] if stage['kind']=='layout']
            assert len(layouts)==(2 if name=='replace_fresh4' else 3),plan['placement']
            if name=='replace_fresh_cross':
                assert sum(len(stage.get('input_projections',[])) for stage in layouts)==1,plan['placement']
            parents=[stage for stage in plan['stages'] if stage['kind']=='unary' or stage['kind']=='conv']
            assert layouts[0]['sub']!=parents[0]['sub'],'fresh predecessor has not reached its original event'
            expected_image_packs[name]=len({stage['sub'] for stage in plan['stages'] if stage['kind']=='conv'})
        elif name.startswith('replace_nonzero'):
            layouts=[stage for stage in plan['stages'] if stage['kind']=='layout']
            assert len(layouts)==(3 if name=='replace_nonzero_ordered' else 2),plan['placement']
            assert layouts[0]['sub']!=layouts[1]['sub'],'nonzero predecessor preflight ran before publication'
        elif name.startswith('slice_copy_'):
            projections=[read for stage in plan['stages'] for read in stage.get('input_projections',[])]
            assert len(projections)==1,plan['placement']
            if name=='slice_copy_external':assert projections[0].get('boundary'),projections
            else:
                assert projections[0]['first']==(127 if name=='slice_copy_written' else 0 if name=='slice_copy_prefix' else 1),projections
            layouts=[stage for stage in plan['stages'] if stage['kind']=='layout']
            assert len(layouts)==(3 if name in ('slice_copy_local','slice_copy_prefix') else 5 if name=='slice_copy_written' else 4),plan['placement']
        elif name.startswith('copy_version_'):
            layouts=[stage for stage in plan['stages'] if stage['kind']=='layout']
            assert len(layouts)=={'local':3,'published':4,'written':5,'external':4}[name.removeprefix('copy_version_')],plan['placement']
            if name=='copy_version_local':
                producer=next(stage for stage in plan['stages'] if stage['kind']=='add')
                assert layouts[-2]['sub']==producer['sub'],'local snapshot lost its producer'
                assert layouts[-1]['sub']!=producer['sub'],'fill preflight ran before fresh storage publication'
        elif name.startswith('ordered_copy'):
            assert sum(stage['kind']=='layout' for stage in plan['stages'])==(3 if name=='ordered_copy4' else 4),plan['placement']
        elif name.startswith('later_copy'):
            assert sum(stage['kind']=='layout' for stage in plan['stages'])==2,plan['placement']
        elif name=='secondary_whole':
            assert any(op.startswith('aten::log_sigmoid_forward.') and where.endswith(' unary') for _,op,where in plan['placement']),plan['placement']
        else:
            projections = [(stage, read) for stage in plan['stages'] for read in stage.get('input_projections', [])]
            assert len(projections) == 1, plan['placement']
            if name.startswith('external_'):
                assert projections[0][1].get('boundary'), projections
            else:
                first_channel = 128 if name == 'written_wide' else (300 if name.endswith('_wide') else 3)
                assert projections[0][1]['first'] == first_channel and projections[0][1]['channels'] == 1, projections
        if args.capture_only:
            (args.capture_only / (name + '.json')).write_text(json.dumps(graph))
    if args.capture_only:
        print('ROW INPUT METADATA COMPLETE', flush=True)
    else:
        xdna_train.set_npu_mode(2)
        for name, run in cases:
            if name.startswith('whole_copy'):
                external_parent=torch.full((2,512 if name=='whole_copy512' else 4,8,8),0.5,dtype=torch.bfloat16).to('xdna')
                xdna_train.synchronize()
            elif name in ('copy_version_external','slice_copy_external'):
                external_parent=(wide_head if name=='slice_copy_external' else copy_head)(x)
                xdna_train.synchronize()
            elif name.startswith('external_'):
                external_parent=(wide_head if name in ('external_cross','external_tiled') else head)(x)
                xdna_train.synchronize()
            before = _C.allocator_stats()
            packs_before = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0)
            fills_before = xdna_train.fallback_stats().get('aten::fill_', {}).get('calls', 0)
            zeros_before=xdna_train.fallback_stats().get('aten::zero_',{}).get('calls',0)
            _C.record_program_streams(True)
            try:
                first, saved, result = run()
            finally:
                records = _C.record_program_streams(False)
            if args.streams:
                (args.streams/(name+'.json')).write_text(json.dumps(records,indent=1))
            streams = [stream for record in records for stream in record['streams']]
            copies = [stream for stream in streams if stream.get('selectors', {}).get('mat') and
                      stream.get('selectors', {}).get('channel_layout') and '--exports 1' in stream['arguments']]
            assert copies, ('no actual bitwise row stage', name, records)
            if name.startswith('constant'):
                channels = int(name.removeprefix('constant'))
                value = 0.25 if channels == 65 else -0.0
                old = torch.full((2, channels, 8, 8), 3, dtype=torch.bfloat16)
                filled = torch.full_like(old, value)
                bit_equal(first.cpu(), old, 'reader before fill')
                bit_equal(saved.cpu(), filled, 'saved fill bits')
                bit_equal(result.cpu(), filled - 1, 'later in-place write')
                assert len(copies) == 2 * ((channels + 127) // 128), records
                assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0) == packs_before, 'constant rows were host packed'
                assert xdna_train.fallback_stats().get('aten::fill_', {}).get('calls', 0) == fills_before, 'host fill'
            elif name.startswith('uniform_return'):
                denominator,original,source_before,parent=saved
                expected=first.cpu().expand(*result.shape)/denominator
                bit_equal(original.cpu(),expected,'returned uniform bits before mutation')
                if source_before is not None:
                    expected[:,127:129]=source_before.cpu()
                    bit_equal(parent.cpu(),torch.full_like(parent.cpu(),7),'later projected source version')
                bit_equal(result.cpu(),expected,'returned uniform output and original-event replacement')
                assert len(copies)==(6 if source_before is not None else 1),records
                assert sum('--saved ' in stream['arguments'] for stream in copies)==(2 if source_before is not None else 0),records
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                assert packs==(1 if source_before is not None else 0),('returned uniform rows were host packed',name,packs)
            elif name.startswith('uniform'):
                channels = int(name.removeprefix('uniform'))
                expected = first.cpu().expand(2, channels, 8, 8) / saved
                bit_equal(result.cpu(), expected, 'uniform division and scalar promotion')
                assert len(copies) == (channels + 127) // 128, records
                assert xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0) == packs_before, 'uniform rows were host packed'
            elif name.startswith('whole_copy'):
                original,source=saved
                bit_equal(first.cpu(),torch.full_like(result.cpu(),0.5),'reader before whole overwrite')
                bit_equal(result.cpu(),original.cpu(),'whole overwrite preserved source bits')
                bit_equal(source.cpu(),torch.full_like(original.cpu(),7),'later whole-copy source version')
                layouts=[stream for stream in streams if stream.get('selectors',{}).get('channel_layout')]
                assert len(layouts)==(8 if name=='whole_copy512' else 2),records
                assert not any('--saved ' in stream['arguments'] for stream in layouts),records
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                assert packs==expected_image_packs[name],('whole destination was packed',name,packs,expected_image_packs[name])
                assert xdna_train.fallback_stats().get('aten::fill_',{}).get('calls',0)==fills_before,'later source fill ran on host'
            elif name.startswith('replace_fresh'):
                original,original_buffer,source_before,buffer=saved
                expected=original.cpu().clone()
                expected[:,1:4]=original_buffer.cpu()[:,:3] if name=='replace_fresh_cross' else source_before.cpu()
                bit_equal(result.cpu(),expected,'fresh primary predecessor and replacement')
                if buffer is not None:
                    expected_buffer=original_buffer.cpu().clone();expected_buffer[:,:3]=source_before.cpu()
                    bit_equal(buffer.cpu(),expected_buffer,'fresh secondary predecessor and replacement')
                bit_equal(first.cpu(),torch.full_like(source_before.cpu(),7),'later source version')
                layouts=[stream for stream in streams if stream.get('selectors',{}).get('channel_layout')]
                assert len(layouts)==(4 if name=='replace_fresh_cross' else 3 if buffer is not None else 2),records
                assert sum('--saved ' in stream['arguments'] for stream in layouts)==(2 if buffer is not None else 1),records
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                assert packs==expected_image_packs[name],('fresh parent was host packed',name,packs,expected_image_packs[name])
                assert xdna_train.fallback_stats().get('aten::fill_',{}).get('calls',0)==fills_before,'later source fill ran on host'
                assert _C.allocator_stats()['lazy_graph_published_row_bindings']>before['lazy_graph_published_row_bindings'],'no fresh predecessor output binding'
            elif name.startswith('replace_nonzero'):
                original,copied,replacement=saved
                wide=name!='replace_nonzero4'
                expected=torch.full_like(result.cpu(),-0.0 if wide else 0.5)
                bit_equal(original.cpu(),expected,'reader before nonzero replacement')
                offset=63 if wide else 1
                expected[:,offset:offset+first.shape[1]]=first.cpu()
                bit_equal(copied.cpu(),expected,'reader after first nonzero replacement')
                if replacement is not None:expected[:,127:192]=replacement.cpu()
                bit_equal(result.cpu(),expected,'replacement preserved nonzero predecessor bits')
                layouts=[stream for stream in streams if stream.get('selectors',{}).get('channel_layout')]
                assert len(layouts)==(13 if replacement is not None else 9 if wide else 2),records
                assert sum('--saved 128' in stream['arguments'] for stream in layouts)==(9 if replacement is not None else 5 if wide else 1),records
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                # The ordered fixture has two convolution executors, each
                # with its own boundary-input cache. Neither packs the parent.
                image_submissions=sum(any(stream.get('selectors',{}).get('prologue')==2 and
                    not stream.get('selectors',{}).get('mat') for stream in record['streams']) for record in records)
                expected_packs=2 if replacement is not None else 1
                assert packs==image_submissions==expected_packs,('nonzero predecessor was host packed',name,packs,image_submissions)
                assert xdna_train.fallback_stats().get('aten::fill_',{}).get('calls',0)==fills_before,'nonzero basis fill ran on host'
                assert _C.allocator_stats()['lazy_graph_published_row_bindings']>before['lazy_graph_published_row_bindings'],'no completed predecessor row binding'
            elif name.startswith('slice_copy_'):
                original,label=saved
                expected=torch.zeros_like(result.cpu())
                if label is not None:expected[:,:1]=label.cpu()
                destination=63 if name=='slice_copy_external' else 1
                expected[:,destination:destination+original.shape[1]]=original.cpu()
                bit_equal(result.cpu(),expected,'copy retained exact source-slice bits')
                bit_equal(first.cpu(),torch.full_like(first.cpu(),7),'later whole-parent mutation')
                layouts=[stream for stream in streams if stream.get('selectors',{}).get('channel_layout')]
                assert len(layouts)=={'slice_copy_local':4,'slice_copy_prefix':4,'slice_copy_published':5,'slice_copy_written':8,'slice_copy_external':13}[name],records
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                assert packs==(2 if name=='slice_copy_published' else 1),('source slice was repacked',name,packs)
                assert xdna_train.fallback_stats().get('aten::fill_',{}).get('calls',0)==fills_before,'slice parent fill ran on host'
                assert xdna_train.fallback_stats().get('aten::zero_',{}).get('calls',0)==zeros_before,'slice target zero ran on host'
                if name not in ('slice_copy_local','slice_copy_prefix'):
                    assert _C.allocator_stats()['lazy_graph_published_row_bindings']>before['lazy_graph_published_row_bindings'],'no exact slice-parent binding'
            elif name.startswith('copy_version_'):
                original,label=saved
                expected=torch.zeros_like(result.cpu())
                expected[:,:3]=original.cpu()
                if name!='copy_version_local':expected[:,3:4]=label.cpu()
                bit_equal(result.cpu(),expected,'copy retained the old source version')
                bit_equal(first.cpu(),torch.full_like(original.cpu(),7),'later source mutation')
                layouts=[stream for stream in streams if stream.get('selectors',{}).get('channel_layout')]
                assert len(layouts)=={'local':3,'published':4,'written':5,'external':4}[name.removeprefix('copy_version_')],records
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                assert packs==(1 if name in ('copy_version_written','copy_version_external') else 2),('old source was repacked',name,packs)
                assert xdna_train.fallback_stats().get('aten::fill_',{}).get('calls',0)==fills_before,'source fill ran on host'
                assert xdna_train.fallback_stats().get('aten::zero_',{}).get('calls',0)==zeros_before,'target zero ran on host'
                if name!='copy_version_local':
                    assert _C.allocator_stats()['lazy_graph_published_row_bindings']>before['lazy_graph_published_row_bindings'],'no old source/predecessor publication binding'
            elif name.startswith('ordered_copy'):
                replacement,old_zero,old_copy=saved
                first_channel,second_channel=((300,63) if name=='ordered_copy_source195' else
                                              (126,127) if name=='ordered_copy512' else (0,1))
                expected=torch.zeros_like(result.cpu())
                bit_equal(old_zero.cpu(),expected,'reader before first copy')
                expected[:,first_channel:first_channel+first.shape[1]]=first.cpu()
                bit_equal(old_copy.cpu(),expected,'reader between copies')
                expected[:,second_channel:second_channel+replacement.shape[1]]=replacement.cpu()
                bit_equal(result.cpu(),expected,'ordered copy replacement')
                layouts=[stream for stream in streams if stream.get('selectors',{}).get('channel_layout')]
                blocks=(result.shape[1]+127)//128
                temporary=0
                for block in range(blocks):
                    low=max(second_channel,block*128)
                    high=min(second_channel+replacement.shape[1],(block+1)*128)
                    if low<high:
                        temporary+=int((low-second_channel)//128!=(high-second_channel-1)//128)
                assert len(layouts)==3*blocks+int(name!='ordered_copy4')+temporary,records
                assert sum('--saved ' in stream['arguments'] for stream in layouts)==blocks+temporary,records
                if name=='ordered_copy_source195':
                    packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                    assert packs==1,('wide copy source was host packed',packs)
                assert xdna_train.fallback_stats().get('aten::zero_',{}).get('calls',0)==zeros_before,'ordered zero ran on host'
                assert _C.allocator_stats()['lazy_graph_published_row_bindings']>before['lazy_graph_published_row_bindings'],'no predecessor row binding'
            elif name.startswith('later_copy'):
                expected=torch.zeros_like(result.cpu())
                first_channel=(63 if name.startswith('later_copy_source') else
                               126 if name=='later_copy_wide129' else 300 if name=='later_copy_wide512' else 0)
                expected[:,first_channel:first_channel+first.shape[1]]=first.cpu()
                bit_equal(result.cpu(),expected,'source produced after zero')
                layouts=[stream for stream in streams if stream.get('selectors',{}).get('channel_layout')]
                blocks=(result.shape[1]+127)//128
                temporary=0
                for block in range(blocks):
                    low=max(first_channel,block*128)
                    high=min(first_channel+first.shape[1],(block+1)*128)
                    if low<high:
                        temporary+=int((low-first_channel)//128!=(high-first_channel-1)//128)
                assert len(layouts)==2*blocks+temporary,records
                assert sum('--saved ' in stream['arguments'] for stream in layouts)==temporary,records
                assert all(('--exports 1' if stream['selectors'].get('mat') else '--exports 2')
                           in stream['arguments'] for stream in layouts),layouts
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                assert packs==(2 if name=='later_copy_observed' else 1),('late copy source was repacked',packs)
                assert xdna_train.fallback_stats().get('aten::zero_',{}).get('calls',0)==zeros_before,'late copy zero ran on host'
            elif name=='secondary_whole':
                expected=(torch.ones_like(saved.cpu())-saved.cpu())*first.cpu()
                bit_equal(result.cpu(),expected,'secondary output after host reader')
                assert len(copies)==1,records
                assert any(stream.get('selectors',{}).get('log_sigmoid') for stream in streams),records
                packs=xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows',{}).get('calls',0)-packs_before
                assert packs==2,('secondary buffer was repacked',packs)
                assert _C.allocator_stats()['lazy_graph_published_row_bindings']>before['lazy_graph_published_row_bindings'],'no secondary saved binding'
            else:
                expected_copies = (2 if name=='external_tiled' else 1 if name.startswith('external_') else 4 if name == 'written_wide' else
                                   1 if name=='secondary_view' else
                                   {'internal': 1, 'published': 2, 'written': 3}[name.split('_')[0]])
                assert len(copies) == expected_copies, records
                assert any(stream.get('selectors', {}).get('combine') == 256 for stream in streams), 'projected product did not run'
                first_channel = 127 if name in ('external_cross','external_tiled') else 128 if name == 'written_wide' else (300 if name.endswith('_wide') else 3)
                count = 129 if name=='external_tiled' else 2 if name=='external_cross' else 1
                parent = first.cpu()[:, first_channel:first_channel + count]
                expected = parent.square() if saved is None else (torch.ones_like(saved.cpu()) - saved.cpu()) * parent
                bit_equal(result.cpu(), expected, 'projected channel result')
                packs = xdna_train.mapped_cpu_stats().get('npu_conv3x3w.src_rows', {}).get('calls', 0) - packs_before
                expected_packs = 0 if name.startswith('external_') else 2 if name.startswith('published_') else 1
                assert packs == expected_packs, ('parent was repacked', name, packs)
                if name.startswith(('published_', 'written_', 'external_')):
                    assert _C.allocator_stats()['lazy_graph_published_row_bindings'] > before['lazy_graph_published_row_bindings'], 'no bounded parent binding'
            print('ROW INPUT EXACT', name, flush=True)
        print('ROW INPUT HARDWARE COMPLETE', flush=True)
