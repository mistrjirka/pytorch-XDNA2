#!/usr/bin/env python3
"""Flat Adam with resident F/D publication versus the legacy chain."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'xdna_train/_designs')]
from conv4_adam_fused import CHUNK, ENGINE, STATE_WORDS, Conv4AdamFused, emit, engine
from generic_streams import Program, Stream
from program_catalogue import OptimizerRequest, ParameterPackRequest, ProgramRequest, STREAM_ABI
from xdna_tools.design_sources import program_source_identity


def recipes(spec):
    for recipe in spec.recipes:
        total = recipe.tile_count
        yield tuple(replace(recipe, first=i, count=min(32, total-i)) for i in range(0, total, 32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--columns', type=int, choices=(1, 4, 8), default=1)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument('--tiny', action='store_true', help='measure the 3→32 K4 geometry')
    geometry.add_argument('--pointwise', nargs=2, type=int, metavar=('CIN', 'COUT'))
    geometry.add_argument('--four', nargs=2, type=int, metavar=('CIN', 'COUT'))
    parser.add_argument('--pointwise-forward-only', action='store_true',
                        help='test the consumer recipe used by the K1 word-growth pair')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.pointwise_forward_only and not args.pointwise:
        parser.error('--pointwise-forward-only requires --pointwise')
    if args.pointwise:
        forward_only = args.pointwise_forward_only
        spec = Conv4AdamFused(*args.pointwise, int(forward_only), directions=1 if forward_only else 3, kernel=1)
    elif args.four:
        spec = Conv4AdamFused(*args.four, 3, reverse_bias=1)
    else:
        spec = Conv4AdamFused(3, 32, 7, reverse_bias=1) if args.tiny else Conv4AdamFused(64, 128, 3)
    root = args.output / program_source_identity(ROOT / 'xdna_train/_designs')
    path = root / ENGINE
    key = f'{ENGINE}_i{spec.cin}_o{spec.cout}_c{args.columns}'
    if args.pointwise:
        key += '_k1_forward' if args.pointwise_forward_only else '_k1'
    adam = ProgramRequest((OptimizerRequest(),))
    pack = ProgramRequest((ParameterPackRequest(),))
    baseline = path / (key + '.baseline.json')
    marker = STREAM_ABI['completion']
    maps = spec.controls(args.columns)
    all_recipes = tuple(direction if spec.directions & (1 << i) else ()
                        for i, direction in enumerate(recipes(spec)))
    if args.prepare_only:
        from adam import CORES
        from program_streams import build_catalogue_stream, create_program_stream
        from shared_program import build_program_stream

        def dispatch(program, dma, s, control, o, f, d):
            def complete(upstream):
                program.complete_stage(ENGINE, dma, d, marker['region_bytes']//2, element_bytes=2, upstream=upstream)
            emit(program, dma, s, control, o, f, d, spec, complete, columns=args.columns)

        extents = (spec.chunks*STATE_WORDS, 16+maps.size, spec.chunks*STATE_WORDS,
                   spec.recipes[0].object_layout().bytes//2, (marker['region_bytes']+marker['bytes'])//2)
        types = tuple(np.ndarray[(n,), np.dtype[np.uint16]] for n in extents)
        build_program_stream(path, [engine()], types, dispatch, key)
        print('resident stream prepared', path / (key + '.bin'), flush=True)
        chunks = (spec.chunks + CORES - 1) // CORES * CORES
        opts = dict(chunks=chunks, cin=0, cout=0, f_obs=0, d_obs=0)
        _, legacy_key, _ = build_catalogue_stream(args.output, adam, 'adam', opts)
        legacy = create_program_stream(adam, 'adam', opts)
        controls_words, = legacy.argument_types[1].__args__[0]
        baseline.write_text(json.dumps(dict(chunks=chunks, legacy_key=legacy_key, controls_words=controls_words)))
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda r: build_catalogue_stream(args.output, pack, 'parameter_pack', asdict(r)),
                          [r for direction in all_recipes for r in direction]))
        return

    import pyxrt
    meta = json.loads(baseline.read_text())
    chunks, legacy_key, control_words = (meta[k] for k in ('chunks', 'legacy_key', 'controls_words'))
    device = pyxrt.device(0)
    rng = np.random.default_rng(404)
    prm = np.array([-.01, 1/np.sqrt(.001), 1e-8, .1, .999, .001, .01, 1], np.float32)
    data = np.empty((spec.chunks, STATE_WORDS), np.uint16)
    data[:, :2*CHUNK].view(np.float32)[:] = rng.uniform(-.3, .3, (spec.chunks, CHUNK)).astype(np.float32)
    data[:, 2*CHUNK:] = (rng.uniform(-.1, .1, (spec.chunks, 3*CHUNK)).astype(np.float32).view(np.uint32)>>16).astype(np.uint16)
    data[:, 4*CHUNK:] &= 0x7fff
    data[0, 2*CHUNK:2*CHUNK+4] = [0, 0x8000, 1, 0x8001]
    if tail := spec.values % CHUNK:
        for start, end in ((0, 2*CHUNK), (2*CHUNK, 3*CHUNK), (3*CHUNK, 4*CHUNK), (4*CHUNK, 5*CHUNK)):
            data[-1, start + (2*tail if start == 0 else tail):end] = 0
    state = np.concatenate((data.ravel(), np.zeros((chunks-spec.chunks)*STATE_WORDS, np.uint16),
                            np.full(32, 0xa55a, np.uint16)))
    outputs = [np.full(s.object_layout().bytes+64, 0xa5, np.uint8) for s in spec.recipes]

    def buffer(program, data):
        bo = program.bo(data.nbytes)
        program.put(bo, data)
        return bo

    def run(program, key, targets):
        import time
        base = targets[0][0][0]
        words = program.words(Stream(program.directory, key), targets, base)
        start = time.perf_counter_ns()
        program.dispatch(words, base)
        return len(words), time.perf_counter_ns() - start

    p = Program(pyxrt, device, path)
    sb, cb = buffer(p, state), buffer(p, np.concatenate((prm.view(np.uint16), maps.ravel())))
    fw, dx = (buffer(p, a) for a in outputs)
    new_perf = run(p, key, {i: [(bo, 0)] for i, bo in enumerate((sb, cb, sb, fw, dx))})
    new_state = p.get(sb, state.size, np.uint16)
    new_pack = [p.get(bo, a.size, np.uint8) for bo, a in zip((fw, dx), outputs, strict=True)]
    del sb, cb, fw, dx, p

    directory = root / adam.identity
    p = Program(pyxrt, device, directory)
    control = np.zeros(control_words, np.uint16)
    control[:4*STATE_WORDS].reshape(4, STATE_WORDS)[:, :16] = prm.view(np.uint16)
    sb, cb, empty = buffer(p, state), buffer(p, control), buffer(p, np.zeros(64, np.uint8))
    old_perf = [run(p, legacy_key,
                    {i: [(bo, 0)] for i, bo in enumerate((sb, cb, sb, empty, empty))})]
    old_state = p.get(sb, state.size, np.uint16)
    del sb, cb, empty, p
    p = Program(pyxrt, device, root / pack.identity)
    sb, empty = buffer(p, old_state), buffer(p, np.zeros(64, np.uint8))
    old_pack = []
    for original, direction in zip(outputs, all_recipes, strict=True):
        if not direction:
            old_pack.append(original)
            continue
        initial = np.concatenate((np.zeros(direction[0].packed_offset, np.uint8), original))
        out = buffer(p, initial)
        for recipe in direction:
            headers = buffer(p, np.frombuffer(recipe.headers(), np.uint8))
            scratch = buffer(p, np.zeros(recipe.scratch_bytes, np.uint8))
            old_perf.append(run(p, recipe.key, {0: [(sb, recipe.source_view.offset)], 1: [(headers, 0)],
                                                2: [(out, 0)], 3: [(scratch, 0)], 4: [(empty, 0)]}))
        old_pack.append(p.get(out, initial.size, np.uint8)[direction[0].packed_offset:])
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / f'{root.name}-{key}.npz', source=state, params=prm, old_state=old_state,
                        new_state=new_state, old_f=old_pack[0], new_f=new_pack[0], old_d=old_pack[1], new_d=new_pack[1],
                        old_perf=old_perf, new_perf=new_perf)
    np.testing.assert_array_equal(new_state, old_state)
    for new, old, initial in zip(new_pack, old_pack, outputs, strict=True):
        np.testing.assert_array_equal(new, old)
        np.testing.assert_array_equal(new[-64:], initial[-64:])
    np.testing.assert_array_equal(new_state[-32:], state[-32:])
    print(f'K{spec.kernel} exact P/M/V and F/D, guards intact;', new_perf, 'versus', tuple(np.sum(old_perf, axis=0)), flush=True)
    from conv4_adam_fused import ROWS
    bands = spec.scheduled_bands(args.columns)
    workers = [(sum(min(ROWS, len(b.chunks)) for b in wave),
                sum(bool(row) for b in wave for row in b.workers()))
               for first in range(0, len(bands), args.columns)
               for wave in (bands[first:first + args.columns],)]
    print(f'ns per coefficient (one dispatch sample): resident {new_perf[1] / spec.values:.3f}; '
          f'legacy {sum(ns for _, ns in old_perf) / spec.values:.3f}; '
          f'workers (Adam, F/D) per wave: {workers}', flush=True)


if __name__ == '__main__':
    main()
