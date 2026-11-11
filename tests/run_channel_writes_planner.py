"""Metadata-only native channel-write declarations. No device allocations."""
from pathlib import Path
import argparse
import copy
import json
import sys

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from xdna_train import planner_catalogue
from xdna_train.device import _C


def tensor(storage, channels, offset=0, parent=None):
    return dict(s=storage, sh=[2, channels, 2, 3], st=[(parent or channels)*6, 6, 3, 1],
                o=offset, dt='BFloat16', x=1)


def fixture():
    return [
        dict(op='test::source', seq=0, args=[], w=[], out=[tensor(10, 3)]),
        dict(op='aten::zero_.', seq=1, args=[tensor(20, 4)], w=[0], out=[dict(alias=0)]),
        dict(op='aten::_copy_from.', seq=2, args=[tensor(10, 3), tensor(20, 3, parent=4), False], w=[], out=[dict(alias=1)]),
        dict(op='test::observer', seq=3, args=[tensor(20, 4)], w=[], out=[]),
        dict(op='aten::_copy_from.', seq=4, args=[tensor(11, 1), tensor(20, 1, 18, 4), False], w=[], out=[dict(alias=1)]),
        dict(op='test::consumer', seq=5, args=[tensor(20, 4)], w=[], out=[]),
    ]


def validate_sources(graph, plan):
    by_sequence = {node['seq']: node for node in graph}
    assert len(by_sequence) == len(graph)
    for value in plan['channel_reads']:
        node = by_sequence[value['reader']]
        view = node['args'][value['argument']]
        for element in value['elements']:
            view = view[element]
        assert value['storage'] == view['s']
        assert value['shape'] == view['sh'] and value['stride'] == view['st'] and value['offset'] == view.get('o', 0)
        if 'unsupported' in value:
            assert isinstance(value['unsupported'], str) and value['unsupported']
            continue
        zero = by_sequence[value['zero']]
        assert zero['op'] == 'aten::zero_.'
        base = zero['args'][0]
        assert (base['s'], base['sh'], base['st'], base.get('o', 0)) == (
            value['storage'], value['shape'], value['stride'], value['offset'])
        previous = value['zero']
        for assignment in value['assignments']:
            write = by_sequence[assignment['reader']]
            assert write['op'] == 'aten::_copy_from.' and previous < write['seq'] < value['reader']
            source = write['args'][assignment['argument']]
            for element in assignment['elements']:
                source = source[element]
            target = write['args'][1]
            assert assignment['storage'] == source['s'] and assignment['shape'] == source['sh']
            assert assignment['stride'] == source['st'] and assignment['offset'] == source.get('o', 0)
            assert assignment['target_shape'] == target['sh'] and assignment['target_stride'] == target['st']
            assert assignment['target_offset'] == target.get('o', 0)
            assert assignment['channels'] == source['sh'][1] == target['sh'][1]
            assert target['s'] == base['s'] and target['st'] == base['st']
            assert target.get('o', 0) - base.get('o', 0) == assignment['first'] * base['sh'][2] * base['sh'][3]
            previous = write['seq']
        for observer in value['observers']:
            assert value['zero'] < observer['reader'] <= value['reader']
            assert observer['storage'] == value['storage']


def run():
    graph = fixture()
    catalogue = planner_catalogue.catalogue()
    baseline = _C.plan_step_graph(graph)
    supported = [v for v in baseline['channel_reads'] if 'assignments' in v]
    assert [v['reader'] for v in supported] == [3, 5]
    final = supported[-1]
    assert final['zero'] == 1 and [v['first'] for v in final['assignments']] == [0, 3]
    assert final['assignments'][0]['producer'] == 0 and final['assignments'][1]['producer'] == -1
    assert [v['reader'] for v in final['observers']] == [3]
    validate_sources(graph, baseline)
    layouts = [stage for stage in baseline['stages'] if stage['kind'] == 'layout']
    assert [stage['node'] for stage in layouts] == [2]
    # The explicit zero supplies the parent even without a later full reader.
    short = graph[:3]
    assert [stage['node'] for stage in _C.plan_step_graph(short)['stages'] if stage['kind'] == 'layout'] == [2]
    late = copy.deepcopy(short)
    late[0], late[1] = late[1], late[0]
    for sequence, node in enumerate(late): node['seq'] = sequence
    changed_source = copy.deepcopy(short)
    changed_source.append(dict(op='test::source_write', seq=3, args=[tensor(10,3)], w=[0], out=[]))
    bad_return = copy.deepcopy(short)
    bad_return[2]['out'] = [dict(alias=0)]
    missing_basis = copy.deepcopy(short)
    missing_basis[1]['op'] = 'test::unknown_write'
    singleton = copy.deepcopy(short)
    for node in singleton:
        for value in node['args'] + node['out']:
            if isinstance(value, dict) and 'sh' in value: value['sh'][0] = 1
    assert any(stage['kind'] == 'layout' for stage in _C.plan_step_graph(singleton)['stages'])
    singleton[1]['args'][0]['st'][0] = singleton[2]['args'][1]['st'][0] = 60
    for rejected in (late, changed_source, bad_return, missing_basis, singleton):
        plan = _C.plan_step_graph(rejected)
        assert not any(stage['kind'] == 'layout' for stage in plan['stages'])
        assert 'channel initialization:' in plan['placement'][2][2]
    for inplace in (False, True):
        assembled = copy.deepcopy(short)
        assembled += [
            dict(op='aten::zero_.', seq=3, args=[tensor(21,4)], w=[0], out=[dict(alias=0)]),
            dict(op='aten::_copy_from.', seq=4, args=[tensor(11,1),tensor(21,1,18,4),False], w=[], out=[dict(alias=1)]),
            dict(op='aten::add_.Tensor' if inplace else 'aten::add.Tensor', seq=5,
                 args=[tensor(20,4),tensor(21,4),1], w=[0] if inplace else [],
                 out=[dict(alias=0)] if inplace else [tensor(22,4)]),
        ]
        weight=dict(s=40,sh=[4,64,1,1],st=[64,1,1,1],o=0,dt='BFloat16',x=1)
        assembled.append(dict(op='aten::convolution_backward_overrideable.',seq=6,
            args=[tensor(20 if inplace else 22,4),tensor(30,64),weight,
                  [1,1],[0,0],[1,1],False,[0,0],1,[True,True,False]],w=[],
            out=[tensor(31,64),{**weight,'s':41},None]))
        planned=_C.plan_step_graph(assembled)
        assert any(stage['node']==5 and stage['kind']=='add' for stage in planned['stages']),planned['placement']
        assert not any(stage['node']==5 and stage['kind']=='epi' for stage in planned['stages'])
    try:
        for rule in (dict(kind='zero', target=True), dict(kind='zero', target=-1), dict(kind='zero', target=2**31),
                     dict(kind='copy', source=0, target=0), dict(kind='copy', source=0),
                     dict(kind='zero', target=0, extra=1), dict(kind='missing', target=0),
                     dict(kind=1, target=0)):
            changed = copy.deepcopy(catalogue)
            changed['value_writes'] = {'test::write': rule}
            try:
                _C.set_planner_catalogue(changed)
            except (RuntimeError, TypeError, ValueError):
                pass
            else:
                raise AssertionError('invalid native write semantics accepted: ' + repr(rule))
            assert _C.plan_step_graph(graph) == baseline, 'failed publication changed the live catalogue'
        changed = copy.deepcopy(catalogue)
        del changed['value_writes']['aten::zero_.']
        _C.set_planner_catalogue(changed)
        unsupported = _C.plan_step_graph(graph)
        assert not any('assignments' in v for v in unsupported['channel_reads'])
        assert not any(stage['kind'] == 'layout' for stage in unsupported['stages'])
        assert 'channel initialization:' in unsupported['placement'][2][2]
        changed = copy.deepcopy(catalogue)
        changed['value_writes']['test::copy_alias'] = changed['value_writes'].pop('aten::_copy_from.')
        renamed = copy.deepcopy(graph)
        for node in renamed:
            if node['op'] == 'aten::_copy_from.':
                node['op'] = 'test::copy_alias'
        for lowering in changed['lowerings']:
            if lowering['check'] == 'channel_init': lowering['ops'] = ['test::copy_alias']
        _C.set_planner_catalogue(changed)
        renamed_plan = _C.plan_step_graph(renamed)
        assert renamed_plan['channel_reads'] == baseline['channel_reads']
        assert renamed_plan['stages'] == baseline['stages']
    finally:
        _C.set_planner_catalogue(catalogue)
    print('Native channel-write semantics, exact reads and atomic rejection pass', flush=True)

    if args.output is not None:
        args.output.mkdir()
    if args.graphs is not None:
        assert args.baseline is not None and args.output is not None
        for name in ('resnet18', 'vgg11_128', 'unet', 'conv_autoencoder', 'style_net'):
            graph = json.loads((args.graphs / (name + '.json')).read_text())
            plan = json.loads(json.dumps(_C.plan_step_graph(graph)))
            validate_sources(graph, plan)
            (args.output / (name + '.json')).write_text(json.dumps(plan, indent=1))
            del plan['channel_reads']
            accepted = json.loads((args.baseline / (name + '.json')).read_text())
            assert plan == accepted, name + ' changed existing plan fields'
            print(name, 'all previous plan fields exact', flush=True)
    if args.retained is not None:
        graph = json.loads(args.retained.read_text())
        plan = json.loads(json.dumps(_C.plan_step_graph(graph)))
        validate_sources(graph, plan)
        supported = [v for v in plan['channel_reads'] if 'assignments' in v and v['assignments']]
        assert len(supported) == 2
        assert sorted((v['assignments'][0]['first'], v['assignments'][0]['channels']) for v in supported) == [(0, 3), (3, 1)]
        assert all(v['shape'] == [64, 4, 64, 64] and not v['observers'] for v in supported)
        if args.output is not None:
            (args.output / 'retained.json').write_text(json.dumps(plan, indent=1))
        layouts = [stage for stage in plan['stages'] if stage['kind'] == 'layout']
        assert len(layouts) == 2
        print('Retained assembly: two exact RGB/mask initialization stages declared', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graphs', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--retained', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run()
