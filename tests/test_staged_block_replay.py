"""Host checks of staged window ingress with block replay (the R4 split-part epilogue stream).

A staged replay keeps one resident template per distinct operand geometry,
configured in block 0. Blocks 1-3 replay those templates through the logical
operand map (window_block_patch) without new templates. Within each block the
side drains (S, port 4) follow the main drains (C, port 2) on the shared output
FIFO, the order the replayed core writes them. The single-block sibling keeps
its one-shot side retirement and its counts.
"""
from collections import Counter
import unittest
from unittest.mock import patch

from _structural_dma_cost import emit

KEY = 'g1_w4_c10_s2x128-2x128-2x128-2x128-2x128_t8-2-0-0-0_e128_d128_R4'
ARGS = ('--groups 1 --wp 4 --chunks 10 --srcs 2:128,2:128,2:128,2:128,2:128 '
        '--classes 8,2,0,0,0 --epilogue 128 --epi-dot 128 --block-replay 4')
SELECTION = (('conv', 'coef'), ('epilogue',))
SINGLE_KEY = 'g1_w4_c10_s2x128-2x128-2x128-2x128-2x128_t8-2-0-0-0_e128_d128'
SINGLE_ARGS = ARGS.replace(' --block-replay 4', '')

BLOCKS = 4
LAUNCHES_PER_BLOCK = 50   # 9 wait-part, 33 part-one (8 C drains, 25 feeds), 8 side keys
TEMPLATES = 50            # distinct keys, configured in block 0 only
REFILLS = 3 * LAUNCHES_PER_BLOCK
FENCES = BLOCKS * LAUNCHES_PER_BLOCK  # one shim token sync per resident launch
SHIM_BDS_PER_BLOCK = 114
PHYSICAL_PORTS = frozenset({0, 1, 2, 3, 4})  # X, B, C, Xe, S (argument order)
MAIN_PORT, SIDE_PORT = 2, 4
REGION = 1 << 28


def expected_logical(port, byte, block):
    view, within = divmod(byte, REGION)
    return 5 * (1 + view * 2 + block // 16) + port, (block % 16) * REGION + within


def capture_launches():
    """Emit R4 once and record, per resident launch, the (port, byte) of every shim frame and its remap."""
    from dma_program import ResidentDmaWave
    launch = ResidentDmaWave.launch
    raw, remapped = [], []

    def capture(resident, specs, terminal, **kwargs):
        remap = kwargs.get('remap')
        frames = [frame for _tile, _direction, _channel, fs, _repeat, _token in specs for frame in fs]
        raw.append(tuple(resident._patch(frame) for frame in frames))
        remapped.append(tuple(remap(*item) for item in raw[-1]) if remap else None)
        return launch(resident, specs, terminal, **kwargs)

    cost = Counter()
    with patch.object(ResidentDmaWave, 'launch', capture):
        result = emit('conv3x3w', KEY, ARGS, selection=SELECTION, resident_cost=cost)
    return result, cost, raw, remapped


class StagedBlockReplay(unittest.TestCase):
    def test_block_replay_emits_one_template_per_key_and_fences_every_launch(self):
        cost = Counter()
        result = emit('conv3x3w', KEY, ARGS, selection=SELECTION, resident_cost=cost)
        ir = result[0]
        self.assertFalse(result[3], result[3])  # no leaked resident DMA at the action boundary
        self.assertEqual(cost['templates'], TEMPLATES)
        self.assertEqual(cost['refills'], REFILLS)
        self.assertEqual(cost['templates'] + cost['refills'], BLOCKS * LAUNCHES_PER_BLOCK)
        self.assertEqual(ir['aiex.npu.sync'], FENCES)
        self.assertEqual(ir['aiex.dma_free_task'], ir['aiex.dma_configure_task'])
        self.assertEqual(ir['aiex.npu.address_patch'], (BLOCKS - 1) * SHIM_BDS_PER_BLOCK)  # replayed blocks only

    def test_single_block_sibling_keeps_its_counts(self):
        cost = Counter()
        result = emit('conv3x3w', SINGLE_KEY, SINGLE_ARGS, selection=SELECTION, resident_cost=cost)
        self.assertFalse(result[3], result[3])
        self.assertEqual((cost['templates'], cost['waves']), (TEMPLATES, LAUNCHES_PER_BLOCK))

    def test_block_replay_remaps_every_port_per_block(self):
        _result, _cost, raw, remapped = capture_launches()
        self.assertEqual(len(raw), BLOCKS * LAUNCHES_PER_BLOCK)
        observed = {port for launch in raw for port, _byte in launch}
        self.assertEqual(observed, PHYSICAL_PORTS)  # every physical operand port is exercised
        blocks = [raw[b * LAUNCHES_PER_BLOCK:(b + 1) * LAUNCHES_PER_BLOCK] for b in range(BLOCKS)]
        self.assertTrue(all(len(block) == LAUNCHES_PER_BLOCK for block in blocks))
        self.assertTrue(all(item is None for item in remapped[:LAUNCHES_PER_BLOCK]))  # block 0: physical
        for block in range(1, BLOCKS):
            self.assertEqual(blocks[block], blocks[0])  # same operand offsets in every block
            logical = remapped[block * LAUNCHES_PER_BLOCK:(block + 1) * LAUNCHES_PER_BLOCK]
            for launch, mapped in zip(blocks[block], logical, strict=True):
                self.assertEqual(mapped, tuple(expected_logical(port, byte, block) for port, byte in launch))

    def test_side_port_follows_main_port_in_each_block(self):
        _result, _cost, raw, _remapped = capture_launches()
        for block in range(BLOCKS):
            launches = raw[block * LAUNCHES_PER_BLOCK:(block + 1) * LAUNCHES_PER_BLOCK]
            main = [i for i, launch in enumerate(launches) if any(port == MAIN_PORT for port, _ in launch)]
            side = [i for i, launch in enumerate(launches) if any(port == SIDE_PORT for port, _ in launch)]
            self.assertTrue(main and side, block)
            self.assertGreater(min(side), max(main), block)


if __name__ == '__main__':
    unittest.main()
