import json

from zoo_observations import module_reference


def test_hashable_observations_survive_pruned_module_reference(tmp_path):
    folder = tmp_path / 'cpu_bf16' / 'step-1'
    folder.mkdir(parents=True)
    (folder / '00007.pt').touch()
    (folder / 'index.json').write_text(json.dumps([
        {'kind': 'module', 'name': 'bn', 'role': 'input', 'slots': [[0, 7]]},
        {'kind': 'module', 'name': 'bn', 'role': 'dY:0', 'slots': [[0, 8]]},
    ]))
    assert module_reference(tmp_path, 1, 'cpu_bf16') == {('bn', 'input'): folder / '00007.pt'}
