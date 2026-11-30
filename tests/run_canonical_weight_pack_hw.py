#!/usr/bin/env python3
"""Compare complete canonical and Flat-P F/D object bytes on the NPU."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from generic_streams import REPO, Session, Stream, default_root, program_source_identity, managed_python
from flat_weight_pack import CHUNK, STATE_WORDS
from parameter_pack import ParameterPack
from program_catalogue import ParameterPackRequest, ProgramRequest


def cases():
    for label, cin, cout, kernel, projections in (
        ('ae-first', 3, 32, 4, ('four',)), ('ae-middle', 32, 64, 4, ('four',)),
        ('ae-wide', 64, 128, 4, ('four',)), ('resnet-stem', 3, 64, 7, ('stem',)),
        ('resnet-head', 512, 100, 1, ('',)), ('unet-head', 32, 1, 1, ('',)),
        ('style-group', 195, 64, 3, ('', 'channels')), ('vgg-first', 3, 64, 3, ('',)),
        ('vgg-wide', 512, 512, 3, ('',)),
    ):
        for projection, transpose in itertools.product(projections, (0, 1)):
            opts = dict(cin=cin, cout=cout, kernel=kernel, objects=1, transpose=transpose, projection=projection)
            if projection == 'four':
                opts['stride2'] = 1 if transpose else 7
            elif projection == 'stem':
                opts.update(stride=2, padding=3)
            elif projection == 'channels':
                opts['part_channels'] = '128x64x3'
            yield f'{label}-{projection or "original"}-{"D" if transpose else "F"}', opts


def plan(out):
    root = default_root()
    source = program_source_identity(REPO / 'xdna_train/_designs')
    request = ProgramRequest((ParameterPackRequest(),))
    image = root / source / request.identity
    fixtures, unique = [], {}
    for label, opts in cases():
        count = ParameterPack(**opts, count=1).tile_count
        streams = []
        for start in range(0, count, 32):
            args = dict(opts, first=start, count=min(32, count-start))
            spec = ParameterPack(**args)
            streams.append(spec)
            for canonical in (False, True):
                key = spec.key + ('_canonical' if canonical else '')
                if not Stream(image,key).path.is_file():
                    unique[key] = (args, canonical)
        fixtures.append((label, streams))
    compiler = managed_python()
    if compiler is None:
        raise RuntimeError('managed IRON toolchain not installed')
    logs = out / 'compiler'
    logs.mkdir(exist_ok=True)
    command = [sys.executable, str(REPO / 'xdna_tools/_run_iron.py'), '--python', str(compiler),
        str(REPO / 'xdna_train/_designs/program_streams.py'), '--out', str(root),
        '--request', json.dumps(request.to_dict()), 'parameter_pack']

    def build(task):
        key, (args, canonical) = task
        cmd = [*command, *(s for name, value in args.items() if value != ''
                          for s in ('--'+name.replace('_','-'), str(value)))]
        if canonical:
            cmd.extend(('--canonical-input','1'))
        with (logs / (key + '.log')).open('w') as log:
            done = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
        done.check_returncode()
        assert Stream(image,key).path.is_file(), key

    print(f'Building {len(unique)} uncached stream keys for {image}', flush=True)
    with ThreadPoolExecutor(2) as pool:
        for i, _ in enumerate(pool.map(build, unique.items()), 1):
            if i % 16 == 0:
                print(f'Compiled {i}/{len(unique)}', flush=True)
    return image, fixtures


def run(out, image, fixtures):
    streams = {key: Stream(image,key) for _, specs in fixtures for s in specs
               for key in (s.key,s.key+'_canonical')}
    session = Session(streams)
    rng = np.random.default_rng(89)
    for label, specs in fixtures:
        spec = specs[0]
        values = spec.cin*spec.cout*spec.kernel**2
        padded = np.zeros((values+CHUNK-1)//CHUNK*CHUNK, np.uint16)
        padded[:values] = ((rng.standard_normal(values).astype(np.float32)*.125).view(np.uint32)>>16).astype(np.uint16)
        padded[:values:53] = 0x8000
        padded[:values:59] = 1
        canonical = padded[:(values+1)&~1]
        state = np.full((len(padded)//CHUNK, STATE_WORDS), 0x7fdc, np.uint16)
        state[:, 2*CHUNK:3*CHUNK] = padded.reshape(-1, CHUNK)
        program = session.program(spec.key)
        sbos = [session.bo(program,state), session.bo(program,canonical)]
        marker = session.bo(program,np.zeros(128,np.uint8))
        scratch = session.bo(program,np.zeros(spec.scratch_bytes,np.uint8))
        original = np.zeros(spec.result_bytes+128,np.uint8)
        original[-128:] = 0xa5
        output = session.bo(program,original)
        timing = {}
        results = []
        for kind, sbo in enumerate(sbos):
            controls = [session.bo(program,np.frombuffer(s.headers(),np.uint8)) for s in specs]
            keys = [s.key + ('_canonical' if kind else '') for s in specs]
            words = [session.words(key,{0:[(sbo,0 if kind else s.source_view.offset)],1:[(hbo,0)],
                2:[(output,0)],3:[(scratch,0)],4:[(marker,0)]}) for s,hbo,key in zip(specs,controls,keys,strict=True)]
            times = []
            for _ in range(3):
                program.put(output,original)
                start = time.perf_counter_ns()
                for code in words:
                    program.dispatch(code,sbo)
                times.append(time.perf_counter_ns()-start)
                got = session.get(output,len(original),np.uint8)
                assert np.array_equal(got[-128:],original[-128:]), (label,kind,'guard')
                objects = got[spec.packed_offset:spec.result_bytes]
                if kind and not np.array_equal(objects, results[_]):
                    np.savez(out/f'{label}-mismatch-{_}.npz',canonical=objects,flat=results[_])
                    raise AssertionError((label, 'F/D bytes differ'))
                if not kind:
                    results.append(objects.copy())
            timing['canonical' if kind else 'flat'] = dict(ns=times, warm_ns_per_element=sum(times[1:])/2/values,
                instruction_words=[len(code) for code in words], sha256=hashlib.sha256(objects).hexdigest())
        row = dict(timing=timing, useful_workers=[s.count for s in specs], dispatched_workers=32,
                   shape=[spec.cout,spec.cin,spec.kernel,spec.kernel])
        (out/f'{label}.json').write_text(json.dumps(row,indent=2)+'\n')
        print(f'{label}: byte-identical; canonical {timing["canonical"]["warm_ns_per_element"]:.3f} ns/element',flush=True)


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    image, fixtures = plan(out)
    for name in ('program.resources.json', 'program.outcome.json'):
        if (image/name).is_file():
            (out/name).write_bytes((image/name).read_bytes())
    run(out, image, fixtures)
