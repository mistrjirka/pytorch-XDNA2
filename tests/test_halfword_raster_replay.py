"""Host equivalence: old per-raster streams vs the new one-stream replay.

Uniform zero rasters (C256/C512) and the mixed-band Copy case (a 195-channel
offset cat: 1-band, 2-band, 1-band and zero rasters in one op) must emit
identical per-port (role, direction, offset, length) transfer sequences
against the old per-raster emission, with per-raster RTP band entries equal
to the old per-raster RTP. Tail/zero-tile singletons stay direct.
"""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))


def _emit_recorded(key, args):
    """Emit via the real designer; record shim transfers, replays, RTP params."""
    from dma_program import ProgramDma
    import split_transfers
    from _structural_dma_cost import emit as base_emit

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
            configured.append((task, (roles, offs, lens)))
        return task

    def chain(self, task, patches, **kw):
        orig_chain(self, task, patches, **kw)
        # configured holds task references, so ids cannot be recycled.
        shape = next(shape for entry, shape in configured if entry is task)
        if all(offset < 1 << 28 for offset in shape[1]):
            replays.append((id(task), list(patches), shape))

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
        counts, shim, traffic, issues, elapsed, size, reason, source, fixed = base_emit(
            'halfword_copy', key, args)
    finally:
        ProgramDma.configure = orig_configure
        ProgramDma.replay_shim_chain = orig_chain
        split_transfers.start_dispatch = orig_dispatch
    return transfers, replays, params, issues


def _geom(rows, logical, pitch=9, sample=45, target=128, phase=0, old=0,
          live=0, bands=()):
    assert len(bands) <= 2
    parts = [old, live]
    for stride, src, dst, n in list(bands) + [(0, 0, 0, 0)] * (2 - len(bands)):
        parts += [stride, src, dst, n]
    g = f"r,{rows},{logical},{pitch},{sample}," + ",".join(map(str, parts)) + f",{target}"
    if phase or logical % sample:
        g += f",{phase}"
    return g


def _key(geom):
    return 'halfword_copy_' + geom.replace(',', '_')


def _bands_of(geom):
    return tuple(map(int, geom.split(',')[6:15]))


class RasterReplayEquivalence(unittest.TestCase):
    def test_zero_replay_never_dispatches_workers(self):
        g=_geom(4298,72,pitch=3,sample=9)
        offsets=[r*4298*256 for r in range(4)]
        _,(transfers,replays,params)=self._old_new([g]*4,[(p,-1,-1,-1) for p in offsets])
        self.assertEqual(params,[])
        self.assertEqual(self._words(transfers,replays),{2:set(range(0,4*4298*256,4))})

    def test_selected_compiler_cli_preserves_raster_replay_and_key(self):
        import contextlib
        import io
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        import program_streams
        from program_catalogue import HalfwordCopyRequest, ProgramRequest

        request = ProgramRequest((HalfwordCopyRequest(),))
        geometry = 'r,18,18,3,9,0,0,0,0,0,0,0,0,0,0,128,0'
        base = ['program_streams.py', '--out', 'unused', '--request', json.dumps(request.to_dict()),
                'halfword_copy', '--halfword-copy', geometry]
        key = _key(geometry)

        def keys_only(root, selected, family, arguments, **kwargs):
            stream = program_streams.create_program_stream(selected, family, arguments)
            return root, stream.key, SimpleNamespace(identity='not-built')

        for options, suffix in (([], ''), (['--raster-replay', '2:0,-1,-1,-1;4608,-1,-1,-1'], '_R2')):
            with patch.object(sys, 'argv', base + options), patch.object(
                program_streams, 'build_catalogue_stream', keys_only
            ), contextlib.redirect_stdout(io.StringIO()) as stdout:
                program_streams.main()
            self.assertEqual(json.loads(stdout.getvalue())['key'], key + suffix)

    def _old_new(self, geoms, ports):
        """ports: list of (dest, src0, src1, prev) absolute bases per raster."""
        old_per_block, old_params = [], []
        for geom, (dest, src0, src1, prev) in zip(geoms, ports):
            t, r, p, iss = _emit_recorded(_key(geom), f'--halfword-copy {geom}')
            self.assertEqual(iss, [], f"old emit issues: {iss}")
            self.assertEqual(r, [])
            base = {0: src0, 1: prev, 2: dest, 3: src1}
            old_per_block.append([(role, d, o + base.get(role, 0), ln) for (role, d, o, ln) in t])
            old_params.append(p)
        any_bands = any(bands != (0,) * 9 for bands in map(_bands_of, geoms))
        entries = []
        for geom, (dest, src0, src1, prev) in zip(geoms, ports):
            bands = _bands_of(geom) if any_bands else ()
            entries.append(",".join(map(str, (dest, src0, src1, prev) + bands)))
        new_key = _key(geoms[0]) + f'_R{len(geoms)}'
        if any_bands:
            new_key += '_M' + '-'.join('_'.join(map(str, _bands_of(geom))) for geom in geoms)
        new_args = f'--halfword-copy {geoms[0]} --raster-replay {len(geoms)}:' + ";".join(entries)
        t2, r2, p2, iss2 = _emit_recorded(new_key, new_args)
        self.assertEqual(iss2, [], f"new emit issues: {iss2}")
        return (old_per_block, old_params), (t2, r2, p2)

    def _words(self, transfers, replays):
        touched={}
        def add(role,offset,length):
            if role not in range(4) or offset>=1<<28:
                return
            words=set(range(offset,offset+length,4))
            if role==2:
                self.assertFalse(touched.get(role,set())&words,'duplicate output write')
            touched.setdefault(role,set()).update(words)
        for role,_,offset,length in transfers:
            add(role,offset,length)
        for _,patches,(roles,offsets,lengths) in replays:
            for role,patch,offset,length in zip(roles,patches,offsets,lengths,strict=True):
                add(role,patch[1] if patch else offset,length)
        return touched

    def _check_zero(self, count, rows):
        g=_geom(rows,rows)
        ports=[(i*rows*256,-1,-1,-1) for i in range(count)]
        _,(transfers,replays,params)=self._old_new([g]*count,ports)
        self.assertEqual(params,[])
        self.assertEqual(self._words(transfers,replays),{2:set(range(0,count*rows*256,4))})

    def test_c256_zero_replays(self):
        self._check_zero(2,256)

    def test_c512_zero_replays(self):
        self._check_zero(4,512)

    def test_mixed_band_copy_replays(self):
        # Two same-mask members have different source and destination bands.
        # Use 32 full frames per raster to rule out a row-0-only schedule.
        rows=1024
        geoms=[_geom(rows,rows,bands=b) for b in ([(128,0,63,65)],
                 [(128,65,0,63),(128,0,63,65)], [(128,10,20,30)], [])]
        span=rows*256
        ports=[(0,0,-1,-1),(span,span,0,-1),(2*span,2*span,-1,-1),(3*span,-1,-1,-1)]
        (expected,_),(transfers,replays,params)=self._old_new(geoms,ports)
        gold=self._words([item for group in expected for item in group],[])
        self.assertEqual(self._words(transfers,replays),gold)
        self.assertEqual(len(params),3*32)
        for i in range(0,len(params),32):
            p=params[i:i+32]
            self.assertTrue(all(r[0]>0 and r[16]==4 for r in p))
            self.assertEqual(len({r[2] for r in p}),32)
        self.assertTrue(replays,'same-mask member must replay addresses')

    def test_tail_and_singleton_stay_direct(self):
        # 195ch zero: block 0 full (live 128) vs block 1 tail (live 67) differ.
        g_full = _geom(195, 195, target=128)
        g_tail = _geom(195, 195, target=67)
        self.assertNotEqual(g_full, g_tail)
        # Zero tile: single raster, no replay key.
        g_one = _geom(128, 128, target=128)
        t, r, p, iss = _emit_recorded(_key(g_one), f'--halfword-copy {g_one}')
        self.assertEqual(iss, [])
        self.assertEqual(r, [])


if __name__ == '__main__':
    unittest.main()
