"""Resource boundary cases for the shared-shim copy route (host only)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))
from dma_resources import DmaChannel, DmaDirection as D, DmaOverflow, DmaResources


def test_copy_shim_chain_accounts_for_both_directions_and_other_reservations():
    dma = DmaResources()
    source = DmaChannel(1, 0, D.MM2S, 1)
    sink = DmaChannel(1, 0, D.S2MM, 1)
    control = dma.reserve(DmaChannel(1, 0, D.MM2S, 0), 2)
    read = dma.reserve(source, 7)
    assert dma.reserve(sink, 8) == DmaOverflow('descriptors', sink, 8, 7)
    write = dma.reserve(sink, 7)
    assert set(control.descriptors + read.descriptors + write.descriptors) == set(range(16))
    assert dma.activate((read, write)) is None
    dma.release_after_drain((read, write))
    assert dma.reserve(source, 14).descriptors == tuple(range(2, 16))


def test_copy_queue_has_four_starts_per_direction_even_with_bd_space_left():
    dma = DmaResources()
    source = DmaChannel(1, 0, D.MM2S, 1)
    sink = DmaChannel(1, 0, D.S2MM, 1)
    read = tuple(dma.reserve(source, 1) for _ in range(5))
    write = tuple(dma.reserve(sink, 1) for _ in range(5))
    assert dma.activate(read[:4] + write[:4]) is None
    assert dma.activate(read[4:]) == DmaOverflow('queue', source, 1, 0)
    assert dma.activate(write[4:]) == DmaOverflow('queue', sink, 1, 0)
    # Waiting only for MM2S frees its own queue, not the S2MM queue.
    dma.release_after_drain(read[:1])
    assert dma.activate(read[4:]) is None
    assert dma.activate(write[4:]) == DmaOverflow('queue', sink, 1, 0)
