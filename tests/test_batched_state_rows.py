"""Host equivalence: old per-batch streams vs one batched stream per phase.

StateRowsInput/RawRowsInput must lower to exactly three parameter_pack
streams (init, gather, finish) regardless of state size, and every batch
phase inside them must move identical transfers with identical RTP as the
old per-batch stream. Growing the state (more batches) must not add
streams.
"""
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

REGION = 1 << 28


def _emit_recorded(family, key, options):
    """Emit via the real designer; record shim transfers, replays, RTP params."""
    from aie.dialects.aie import AIEDevice, device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from dma_program import ProgramDma
    from program_catalogue import ProgramRequest, ParameterPackRequest
    from program_streams import create_program_stream
    import shared_engines
    from shared_program import emit_program, place_program
    import split_transfers

    transfers = []  # (role, direction, offset, length) in configure order
    replays = []    # (task-id, [patches], (roles, offsets, lengths)) per replay
    configured = []  # (task-id, (roles, offsets, lengths)) per shim configure
    params = []     # RTP param tuples per start_dispatch

    orig_configure = ProgramDma.configure
    orig_chain = ProgramDma.replay_shim_chain
    orig_dispatch = split_transfers.start_dispatch

    def configure(self, tile, direction, channel, frames, **kw):
        frames = tuple(frames)
        task = orig_configure(self, tile, direction, channel, frames, **kw)
        if task.lease.channel.row == 0:
            roles, offs, lens = [], [], []
            for f in frames:
                try:
                    role = self.arguments.index(f.data)
                except (AttributeError, ValueError):
                    role = -1
                roles.append(role)
                offs.append(f.offset)
                lens.append(f.length)
                transfers.append((role, direction.name, f.offset, f.length))
            configured.append((task, (direction.name, roles, offs, lens)))
        return task

    def chain(self, task, patches, **kw):
        orig_chain(self, task, patches, **kw)
        shape = next(shape for entry, shape in configured if entry is task)
        replays.append((task, list(patches), shape))
        # replays are resolved by _full_transfers against the template frames

    def dispatch(array, values, columns=range(8)):
        for column in columns:
            for row, binding in enumerate(array.cores[column]):
                try:
                    params.append(tuple(values(column, row)))
                except Exception:
                    pass
        return orig_dispatch(array, values, columns)

    ProgramDma.configure = configure
    ProgramDma.replay_shim_chain = chain
    split_transfers.start_dispatch = dispatch
    try:
        request = ProgramRequest((ParameterPackRequest(),))
        engine = shared_engines.parameter_pack_engine()
        placement = place_program((engine,), stack_bytes=64)
        stream = create_program_stream(request, family, options)
        assert stream.key == key, f"{stream.key} != {key}"
        with mlir_mod_ctx() as ctx:
            @device(AIEDevice.npu2)
            def dev():
                image = emit_program(placement)

                @runtime_sequence(*stream.argument_types)
                def sequence(*arguments):
                    dma = ProgramDma()
                    dma.arguments = arguments
                    stream.emit(image, dma, *arguments)
                    if dma.resources._leases or dma._rings:
                        raise ValueError('emitter left live DMA resources')
            assert ctx.module.operation.verify()
    finally:
        ProgramDma.configure = orig_configure
        ProgramDma.replay_shim_chain = orig_chain
        split_transfers.start_dispatch = orig_dispatch
    return transfers, replays, params, configured


def _full_transfers(transfers, replays, configured):
    """Configured frames plus every replayed task's frames.

    Replay patches are deltas against the task's previous launch, so track
    the running address per task; every BD of a replayed task re-transfers.
    """
    full = list(transfers)
    # configured holds task references, so ids cannot be recycled.
    current = {id(entry): [list(p) for p in zip(roles, offs)]
               for entry, (_, roles, offs, _) in configured}
    lengths = {id(entry): list(lens) for entry, (_, _, _, lens) in configured}
    for task, patches, (direction, _, _, _) in replays:
        key = id(task)
        for i, patch in enumerate(patches):
            if patch is not None:
                current[key][i] = list(patch)
            role, off = current[key][i]
            full.append((role, direction, off, lengths[key][i]))
    return full


def _phase_spec(spec, phase, window=0):
    opts = dict(asdict(spec))
    name = 'raw_row_phase' if 'raw_row_phase' in opts else 'row_phase'
    opts[name] = phase
    opts[name.replace('phase', 'window')] = window
    return opts


def _key_of(spec, phase, window=0):
    name = 'raw_row_phase' if hasattr(spec, 'raw_row_phase') else 'row_phase'
    kwargs = {'first': spec.first, 'count': spec.count,
              name: phase, name.replace('phase', 'window'): window}
    return replace(spec, **kwargs).key


class BatchedRowsEquivalence(unittest.TestCase):
    def _geoms(self, channels):
        from state_rows import StateRows
        read = 2 * (8 + 2) * (8 + 2)
        base = StateRows(2, channels, 8, 8, read, 0, count=32)
        specs, first = [], 0
        while first < base.tile_count:
            count = min(32, base.tile_count - first)
            specs.append(replace(base, first=first, count=count))
            first += count
        return specs

    def _old_new(self, specs):
        from state_rows import batched_stream_key
        old, new = [], {}
        for spec in specs:
            phases = [('init', 0)] + [('gather', w) for w in range(len(spec.gathers))] + [('finish', 0)]
            for phase, window in phases:
                t, r, p, _ = _emit_recorded('parameter_pack', _key_of(spec, phase, window),
                                              _phase_spec(spec, phase, window))
                self.assertEqual(r, [])
                old.append((spec, phase, window, t, p))
        batches = [(s.first, s.count) for s in specs]
        name = 'raw_row_phase' if hasattr(specs[0], 'raw_row_phase') else 'row_phase'
        shared = replace(specs[0], **{name: 'init', name.replace('phase', 'window'): 0})
        for stream_phase in ('init', 'gather', 'finish'):
            opts = _phase_spec(shared, 'init', 0)
            opts.update({'batched_row_batches': ";".join(f"{f},{c}" for f, c in batches),
                         'batched_row_base': 0,
                         'batched_row_stream_phase': stream_phase})
            key = batched_stream_key(shared, batches, 0, stream_phase)
            t, r, p, cfg = _emit_recorded('parameter_pack', key, opts)
            new[stream_phase] = (t, r, p, cfg)
        return old, new

    def _mapped_old(self, specs, old, stream_phase, is_raw=False):
        """Old per-batch transfers mapped to absolute offsets (base 0)."""
        ctrl = specs[0].control_bytes
        scratch_bytes = specs[0].scratch_bytes
        mapped, dispatches = [], []
        for spec, phase, window, transfers, params in old:
            b = specs.index(spec)
            region, region_ctrl = b * scratch_bytes, b * 32 * ctrl
            if phase == 'init' and stream_phase == 'init':
                for role, direction, off, ln in transfers:
                    if role == 1:
                        mapped.append((role, direction, region_ctrl + off, ln))
                    elif role == 3:
                        mapped.append((role, direction, region + off, ln))
                    else:
                        mapped.append((role, direction, off, ln))
            elif phase == 'gather' and stream_phase == 'gather':
                view = spec.gathers[window]
                for role, direction, off, ln in transfers:
                    if role == 0:
                        mapped.append((role, direction, view.view.offset + off, ln))
                    elif role == 3:
                        mapped.append((role, direction, region + off, ln))
                    else:
                        mapped.append((role, direction, off, ln))
            elif phase == 'finish' and stream_phase == 'finish':
                dest = spec.target_view.offset
                for role, direction, off, ln in transfers:
                    if role == 2 and off >= REGION:
                        mapped.append((role, direction, REGION + dest + (off - REGION), ln))
                    elif role == 3:
                        mapped.append((role, direction, region + off, ln))
                    elif role == 1:
                        mapped.append((role, direction, region_ctrl + off, ln))
                    else:
                        mapped.append((role, direction, off, ln))
                dispatches.extend(params)
        return mapped, dispatches

    def _raw_geoms(self):
        from test_raw_gradient_rows import root_descriptor
        from raw_gradient import RawRows
        root = root_descriptor((0, 64, 64, 0, 0, 0))
        probe = RawRows(root, 8, 64, 6, 12, 896, first=0, count=1)
        specs, first = [], 0
        while first < probe.image.tile_count:
            count = min(32, probe.image.tile_count - first)
            specs.append(replace(probe, first=first, count=count))
            first += count
        return specs

    def test_raw_batches_match_old_form(self):
        specs = self._raw_geoms()[:2]
        self.assertGreater(len(specs), 1)
        old, new = self._old_new(specs)
        batches = [(s.first, s.count) for s in specs]
        for stream_phase in ('init', 'gather', 'finish'):
            new_t, new_r, new_p, new_c = new[stream_phase]
            mapped, dispatches = self._mapped_old(specs, old, stream_phase, is_raw=True)
            want = Counter(e for e in mapped if e[0] != 4)
            got = Counter(e for e in _full_transfers(new_t, new_r, new_c) if e[0] != 4)
            self.assertEqual(got, want, f"raw {stream_phase} mismatch")
            if stream_phase == 'finish':
                self.assertEqual(Counter(tuple(p) for p in new_p if p[:1] == (1,)),
                                 Counter(tuple(p) for p in dispatches if p[:1] == (1,)))
            else:
                self.assertEqual(new_p, [])

    def test_stream_count_constant_over_growing_state(self):
        from state_rows import batched_stream_key
        counts = {}
        for channels in (256, 512):
            specs = self._geoms(channels)
            self.assertGreater(len(specs), 1)
            batches = [(s.first, s.count) for s in specs]
            keys = {batched_stream_key(specs[0], batches, 0, phase) for phase in ('init', 'gather', 'finish')}
            self.assertEqual(len(keys), 3)
            counts[channels] = len(specs)
        self.assertGreater(counts[512], counts[256])

    def test_init_matches_old_form(self):
        specs = self._geoms(256)[:2]
        old, new = self._old_new(specs)
        new_t, new_r, new_p, new_c = new['init']
        self.assertEqual(new_p, [])
        want = Counter(e for e in self._mapped_old(specs, old, 'init')[0] if e[0] != 4)
        got = Counter(e for e in _full_transfers(new_t, new_r, new_c) if e[0] != 4)
        self.assertEqual(got, want)

    def test_gather_matches_old_form(self):
        specs = self._geoms(256)[:2]
        old, new = self._old_new(specs)
        new_t, new_r, new_p, new_c = new['gather']
        self.assertEqual(new_p, [])
        want = Counter(e for e in self._mapped_old(specs, old, 'gather')[0] if e[0] != 4)
        got = Counter(e for e in _full_transfers(new_t, new_r, new_c) if e[0] != 4)
        self.assertEqual(got, want)

    def test_finish_matches_old_form(self):
        specs = self._geoms(256)[:2]
        old, new = self._old_new(specs)
        new_t, new_r, new_p, new_c = new['finish']
        mapped, dispatches = self._mapped_old(specs, old, 'finish')
        want = Counter(e for e in mapped if e[0] != 4)
        got = Counter(e for e in _full_transfers(new_t, new_r, new_c) if e[0] != 4)
        self.assertEqual(got, want)
        # One core dispatch per batch with the same RTP as the old streams.
        self.assertEqual(Counter(tuple(p) for p in new_p if p[:1] == (1,)),
                         Counter(tuple(p) for p in dispatches if p[:1] == (1,)))
        self.assertTrue(any(e[0] == 4 for e in new_t))


if __name__ == '__main__':
    unittest.main()
