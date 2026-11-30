"""Independent command budget for the compact SampleRows mover (no emitter import)."""
from collections import Counter


def compact_sample_cost(key):
    if not key.startswith('sample_stream_0_'):
        return None
    _, batch, channels, _, _, packed, _, _, _, _, _, inverse = map(
        int, key.removeprefix('sample_stream_').split('_'))

    def ceil(a, b):
        return (a + b - 1) // b

    phases = set()
    reads = writes = grants = 0
    templates = set()

    def waves(mode, ins, out, counts, geometry=()):
        nonlocal reads, writes, grants
        if not counts:
            return
        phase = mode, ins, out
        phases.add(phase)
        templates.update((phase, n, geometry) for n in counts)
        reads += len(ins) * len(counts)
        writes += len(counts)
        grants += 3 * sum(ceil(n, 256) + ceil(n * len(ins), 256) for n in counts)

    group = 32 * 4 * 8
    # The largest panel-dependent step is two K64 planes per C iteration.
    panel = min(ceil(batch, group), ((1 << 20)-1)//(group*64)) * group
    physical_chunks = packed // 64
    live_chunks = ceil(channels, 64)

    def padding(rows, chunks):
        if not rows or not chunks:
            return
        row_rects = []
        for ci in range(0, chunks, 128):
            width = min(128, chunks - ci)
            stride = min(rows, 128 // width)
            steps, tail = divmod(rows, stride)
            row_rects.extend((width, stride, min(64, steps - s)) for s in range(0, steps, 64))
            if tail:
                row_rects.append((width, tail, 1))
        column_rects = [(min(128, rows - r), min(1023, chunks - c))
                        for r in range(0, rows, 128) for c in range(0, chunks, 1023)]
        if len(column_rects) < len(row_rects):
            for nr, count in column_rects:
                # After singleton axes are dropped, chunk-outer has the
                # same descriptor as a one-row row-outer rectangle.
                axes = ((count, panel*64), (nr, 64))
                waves('zero', (), nr*64, [count], tuple(axis for axis in axes if axis[0]>1))
        else:
            for nc, nr, count in row_rects:
                axes = ((count, nr*64), (nc, panel*64), (nr, 64))
                waves('zero', (), nc*nr*64, [count], tuple(axis for axis in axes if axis[0]>1))

    for base in range(0, batch, panel):
        rows = min(panel, batch - base)
        parity = 1 + channels % 2
        row_cap = 1023 if parity * channels < 1 << 21 else 1
        full, tail = divmod(channels, 64)
        for shift in range(parity):
            n = ceil(rows - shift, parity)
            counts = [min(row_cap, n - r) for r in range(0, n, row_cap)]
            strip = 31 if shift else 128
            widths = [64 * min(strip, full - c) for c in range(0, full, strip)]
            for live in widths + ([tail] if tail else []):
                if inverse:
                    live -= int(bool(tail and live == tail and parity == 2))
                    if live:
                        waves(('copy', live, shift), (ceil(live + shift, 64) * 64,), live, counts)
                else:
                    waves(('copy', live, shift), (ceil(live + shift, 2) * 2,), ceil(live, 64) * 64, counts)
        if inverse and parity == 2:
            pairs = rows // 2
            # Bridge descriptor consumes one aligned word from each parity.
            for p in range(0, pairs, row_cap):
                words = 2 * min(row_cap, pairs - p)
                waves('bridge', (words, words), words, [1])
            if rows % 2:
                waves('final', (2,), 2, [1])
        if not inverse:
            padding(rows, physical_chunks - live_chunks)
            padding(panel - rows, physical_chunks)

    # Each shape owns three output rings and (if reading) three input rings.
    # Every dispatch except the last has a local four-task completion;
    # the last has one 32-core array completion (8 columns, 4 rows).
    local = len(phases) - 1
    rings = 3 * (len(phases) + sum(bool(ins) for _, ins, _ in phases))
    read_bds = sum(len(ins) for (_, ins, _), _, _ in templates)
    write_bds = len(templates)
    refills = reads + writes - read_bds - write_bds
    tasks = 80 + 4*local + rings + read_bds + write_bds
    return +Counter({
        'operations/aiex.npu.write32': 177 + 3*local + grants + refills,
        'operations/aiex.npu.address_patch': refills,
        'operations/aiex.npu.sync': writes,
        'operations/aiex.npu.rtp_write': 71 + 8*local,
        'operations/aiex.dma_configure_task': tasks,
        'operations/aie.dma_bd': tasks + 24,
        'operations/aie.end': tasks,
        'operations/aie.use_lock': 192 + 6*local + 2*rings,
        'operations/aie.next_bd': 24,
        'operations/aiex.dma_start_task': 40 + 2*local + read_bds + write_bds,
        'operations/aiex.dma_await_task': 8 + local,
        'operations/aiex.dma_free_task': tasks,
        'shim_commands/MM2S_bds': read_bds,
        'shim_commands/MM2S_starts': reads,
        'shim_commands/S2MM_bds': 8 + local + write_bds,
        'shim_commands/S2MM_starts': 8 + local + writes,
    })
