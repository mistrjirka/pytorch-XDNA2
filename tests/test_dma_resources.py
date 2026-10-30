"""DMA ownership must match physical banks and bounded hardware queues."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "xdna_train/_designs"))
from dma_program import DmaFrame, DmaLocks
from dma_resources import (DmaChannel, DmaDirection as D, DmaLease, DmaOverflow,
                           DmaResources, memtile_queue_command)


class DmaResourcesTest(unittest.TestCase):
    def test_memtile_banks_follow_channel_parity_and_are_shared_across_directions(self):
        pool = DmaResources()
        a = DmaChannel(0, 1, D.S2MM, 1)
        b = DmaChannel(0, 1, D.MM2S, 3)
        c = DmaChannel(0, 1, D.S2MM, 4)
        self.assertEqual(pool.reserve(a, 2).descriptors, (24, 25))
        self.assertEqual(pool.reserve(b, 2).descriptors, (26, 27))
        self.assertEqual(pool.reserve(c, 2).descriptors, (0, 1))

    def test_core_and_shim_share_sixteen_descriptors_per_tile(self):
        for row in (0, 2):
            with self.subTest(row=row):
                pool = DmaResources()
                a, b = DmaChannel(0, row, D.S2MM, 0), DmaChannel(0, row, D.MM2S, 1)
                self.assertEqual(pool.reserve(a, 16).descriptors, tuple(range(16)))
                self.assertEqual(pool.reserve(b, 1), DmaOverflow("descriptors", b, 1, 0))
                other_tile = replace(b, column=1)
                self.assertEqual(pool.reserve(other_tile, 1).descriptors, (0,))

    def test_failed_reservation_does_not_consume_partial_capacity(self):
        pool = DmaResources()
        channel = DmaChannel(0, 1, D.S2MM, 5)
        self.assertIsInstance(pool.reserve(channel, 25), DmaOverflow)
        self.assertEqual(pool.reserve(channel, 24).descriptors, tuple(range(24, 48)))

    def test_queue_start_is_atomic_and_never_exceeds_four_live_tasks(self):
        pool = DmaResources()
        channel = DmaChannel(0, 2, D.S2MM, 0)
        leases = tuple(pool.reserve(channel, 1) for _ in range(5))
        self.assertEqual(pool.activate(leases), DmaOverflow("queue", channel, 5, 4))
        self.assertIsNone(pool.activate(leases[:4]))
        self.assertEqual(pool.activate(leases[4:]), DmaOverflow("queue", channel, 1, 0))
        pool.require_active(leases[:4])
        with self.assertRaises(ValueError):
            pool.require_active(leases[4:])
        pool.release_after_drain(leases[:4])
        self.assertIsNone(pool.activate(leases[4:]))

    def test_opposite_directions_have_separate_queues_but_shared_descriptors(self):
        pool = DmaResources()
        a = DmaChannel(0, 1, D.S2MM, 1)
        b = replace(a, direction=D.MM2S)
        leases = tuple(pool.reserve(channel, 1) for channel in (a,) * 4 + (b,) * 4)
        self.assertEqual(len({i for lease in leases for i in lease.descriptors}), 8)
        self.assertIsNone(pool.activate(leases))

    def test_only_owned_started_tasks_can_release_storage(self):
        pool = DmaResources()
        channel = DmaChannel(0, 1, D.S2MM, 1)
        lease = pool.reserve(channel, 4)
        with self.assertRaises(ValueError):
            pool.release_after_drain((lease,))
        forged = DmaLease(lease.channel, lease.descriptors)
        for bad in ((forged,), (lease, lease)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pool.activate(bad)
        pool.activate((lease,))
        with self.assertRaises(ValueError):
            pool.activate((lease,))
        pool.release_after_drain((lease,))
        with self.assertRaises(ValueError):
            pool.activate((lease,))
        self.assertEqual(pool.reserve(channel, 4).descriptors, lease.descriptors)

    def test_queue_encoding_keeps_high_descriptor_bits_and_repeat_count(self):
        channel = DmaChannel(2, 1, D.MM2S, 3)
        address, word = memtile_queue_command(channel, 47, 255)
        self.assertEqual(address, (2 << 25) | (1 << 20) | 0xA064C)
        self.assertEqual(word & 63, 47)
        self.assertEqual(word >> 16, 255)
        self.assertEqual(word & 0x80000000, 0)
        channel = replace(channel, direction=D.S2MM)
        self.assertEqual(memtile_queue_command(channel, 24, 2)[0], address - 0x30)
        for bd, repeat in ((0, 0), (48, 0), (24, -1), (24, 256), (True, 0), (24, True)):
            with self.subTest(bd=bd, repeat=repeat), self.assertRaises(ValueError):
                memtile_queue_command(channel, bd, repeat)

    def test_unknown_coordinates_and_directions_fail_before_allocation(self):
        for args in ((8, 1, D.S2MM, 0), (0, 6, D.S2MM, 0), (0, 2, D.S2MM, 2),
                     (0, 1, D.S2MM, 6), (0, 1, "s2mm", 0), (True, 0, D.S2MM, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                DmaChannel(*args)

    def test_invalid_transfer_geometry_does_not_reach_the_compiler(self):
        for kwargs in ({"length": 0}, {"length": True}, {"length": 4, "offset": -1},
                       {"length": 4, "dimensions": ((2, 4), (3, 1))},
                       {"length": 4, "packet": (0, 32)}, {"length": 4, "packet": (8, 0)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DmaFrame(object(), **kwargs)
        for value in (0, -1, 64, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DmaLocks(object(), object(), acquire_value=value)
        self.assertEqual(DmaLocks(object(), object(), 1, 0).release_value, 0)
        self.assertEqual(DmaFrame(object(), 12, dimensions=((3, 8), (4, 1))).length, 12)
        with self.assertRaises(ValueError):
            DmaFrame(object(), 12, dimensions=((3, 0), (4, 1)))
        self.assertEqual(DmaFrame(object(), 12, dimensions=((5, 0), (1, 0), (3, 8), (4, 1))).length, 12)
        dims = ((7, 128), (2, 16), (3, 4), (4, 1))
        self.assertEqual(DmaFrame(object(), 24, dimensions=dims).length, 24)
        with self.assertRaises(ValueError):
            DmaFrame(object(), 168, dimensions=dims)


if __name__ == "__main__":
    unittest.main()
