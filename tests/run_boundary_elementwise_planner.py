"""Boundary elementwise placement and original-event alias writes. No hardware."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xdna_train.device import _C


def tensor(storage, channels, *, parent=None, offset=0, dtype='BFloat16'):
    return dict(s=storage, sh=[2, channels, 8, 8],
                st=[(parent or channels) * 64, 64, 8, 1], o=offset, dt=dtype, x=1)


def constant(storage, channels):
    return dict(s=storage, sh=[1, channels, 1, 1], st=[channels, 1, 1, 1], o=0, dt='BFloat16', x=1)


for channels in (3, 65):
    x, y, z = tensor(10, channels), tensor(11, channels), tensor(12, channels)
    # No NPU producer. The first supported op must survive even on its own.
    first = dict(op='aten::mul.Tensor', seq=0, args=[x, constant(20, channels)], w=[], out=[y])
    plan = _C.plan_step_graph([first])
    assert [(stage['node'], stage['kind']) for stage in plan['stages']] == [(0, 'add')], plan['placement']
    graph = [first,
             dict(op='test::old_reader', seq=1, args=[z], w=[], out=[]),
             dict(op='aten::sub.out', seq=2, args=[y, constant(21, channels), 1, z], w=[3], out=[dict(alias=3)]),
             dict(op='aten::div.out', seq=3, args=[z, constant(22, channels), z], w=[2], out=[dict(alias=2)]),
             dict(op='aten::add_.Tensor', seq=4, args=[z, z, 1], w=[0], out=[dict(alias=0)])]
    plan = _C.plan_step_graph(graph)
    stages = {stage['node']: stage for stage in plan['stages']}
    assert set(stages) == {0, 2, 3, 4}, plan['placement']
    assert all(stage['kind'] == 'add' for stage in stages.values()), plan['placement']
    assert stages[0]['sub'] == stages[2]['sub'], 'fixture no longer crosses the old reader'
    # A host producer of the target must finish before its NPU mutation.
    with_writer = [first, dict(op='test::target_writer', seq=1, args=[z], w=[0], out=[]), *graph[2:]]
    written = _C.plan_step_graph(with_writer)
    written_stages = {stage['node']: stage for stage in written['stages']}
    assert written_stages[0]['sub'] != written_stages[2]['sub'], written['placement']
    # Tensor/tensor boundary operands do not need an existing stage either.
    pair = dict(op='aten::sub.Tensor', seq=0, args=[x, z, 1], w=[], out=[y])
    assert any(stage['kind'] == 'add' for stage in _C.plan_step_graph([pair])['stages'])
    partial = tensor(30, channels, parent=channels + 1, offset=64)
    rejected = dict(op='aten::sub.out', seq=0, args=[x, constant(21, channels), 1, partial], w=[3], out=[dict(alias=3)])
    assert not _C.plan_step_graph([rejected])['stages'], 'partial alias destination admitted'
    non_bf16 = dict(first, args=[tensor(10, channels, dtype='Float'), constant(20, channels)])
    assert not _C.plan_step_graph([non_bf16])['stages'], 'unsupported input dtype admitted'

print('BOUNDARY ELEMENTWISE READINESS AND OUTPUT CONTRACTS PASS', flush=True)
