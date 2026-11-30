"""Relink rejected image unions at engine boundaries using the native selector.

The input is a relink inventory, not a model trace. Its request member order
supplies a witness schedule at engine boundaries. If an aggregate window
request cannot fit alone, use the actual window worker boundaries and keep
compatible attachments with each worker. This checks resource recovery,
not the schedule of a specific model.
"""
import argparse
import json
from pathlib import Path
import sys

import xdna_train
from xdna_train import device, planner_catalogue
from xdna_train._designs.engine_catalogue import ENGINES
from xdna_train._designs.program_catalogue import ProgramRequest
from xdna_tools.design_sources import program_source_identity


def window_stages(engines):
    for engine in engines:
        if engine['engine'] != 'window':
            yield engine
            continue
        for worker in engine['engines']:
            yield dict(engine='window', engines=[worker], fragments=[
                f for f in engine.get('fragments', ()) if f in ENGINES[worker].fragments])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('compiler_python', type=Path)
    parser.add_argument('--only', action='append', default=[], metavar='IMAGE')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    designs = repo / 'xdna_train/_designs'
    source = program_source_identity(designs)
    xdna_train.register_xdna_device()
    device._C.configure_program_compiler(str(args.cache), source, [
        sys.executable, str(repo / 'xdna_tools/_run_iron.py'), '--python', str(args.compiler_python),
        str(designs / 'program_streams.py'),
    ])
    rows = [json.loads(line) for line in args.inventory.read_text().splitlines()]
    rejected = {row['identity']: row for row in rows if 'conflict' in row}
    if unknown := set(args.only) - rejected.keys():
        parser.error(f'not a rejected image in the inventory: {sorted(unknown)}')
    for key in args.only or rejected:
        row = rejected[key]
        request = row['request']
        original = ProgramRequest.from_dict(request)
        assert original.identity == row['identity']
        assert (args.cache / source / original.identity / 'program.conflict.json').is_file(), original.identity
        def partition(members):
            stages = [planner_catalogue.program_requirement({**request, 'engines': [engine]})
                      for engine in members]
            return stages, device._C.compile_program_images(stages)

        members = request['engines']
        stages, plan = partition(members)
        if plan['status'] == 'infeasible':
            refined = list(window_stages(members))
            if len(refined) > len(members):
                members = refined
                stages, plan = partition(members)
        assert plan['status'] == 'ready', (original.identity, plan)
        assert len(plan['programs']) == len(stages) and len(set(plan['programs'])) > 1, plan
        assert plan['boundaries'], plan
        images = {}
        for stage, canonical in zip(stages, plan['programs'], strict=True):
            selected = json.loads(canonical)
            assert set(stage['capabilities']) <= set(planner_catalogue.program_requirement(selected)['capabilities'])
            identity = ProgramRequest.from_dict(selected).identity
            if identity not in images:
                report = json.loads((args.cache / source / identity / 'program.resources.json').read_text())
                images[identity] = dict(engines=selected['engines'],
                                        code=max(core['code_end'] for core in report['cores']),
                                        data=max(core['data']['end'] for core in report['cores']))
        print(json.dumps(dict(identity=original.identity, conflict=row['conflict'],
                              stages=members, assignment=[ProgramRequest.from_dict(json.loads(p)).identity
                                                                     for p in plan['programs']],
                              images=images, boundaries=plan['boundaries'])), flush=True)


if __name__ == '__main__':
    main()
