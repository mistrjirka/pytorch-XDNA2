#!/usr/bin/env python3
"""Build and measure isolated max-pool FWD variants; no production source edits.

Build with pinned IRON; measure with system pyxrt under the NPU lock.
Each variant has its own build directory. Only the dispatch is timed.
"""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

DESIGNS = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
sys.path[:0] = [str(DESIGNS), str(DESIGNS.parents[1])]
SIZES = {'vgg1': (8, 64, 128), 'vgg3': (8, 256, 32)}
VARIANTS = ('base', 'repeat2', 'repeat4', 'stub', 'o2-fwd', 'split-o2', 'oz-inline', 'waves', 'cols4', 'cols2', 'cols1',
            'half-lanes', 'stub-half-lanes', 'no-index-dma', 'two-slots')


def spec_for(size, relu=False, backward=False):
    from max_pool_stripe import StripeStream
    batch, channels, width = SIZES[size]
    physical = min(channels, 128)
    out = width // 2

    def layout(w, element):
        pixel = physical * element
        pitch = (w + 2) * pixel
        return 0, pitch, pixel, batch * (w + 2) * pitch

    hi, lo, indices = layout(width, 2), layout(out, 2), layout(out, 8)
    mode = 1 if backward else 2 if relu else 0
    source, target = (lo, hi) if backward else (hi, lo)
    return StripeStream('x'.join(map(str, (batch, channels, width, width, out, out,
        2, 2, 2, 2, 0, 0, 1, 1, mode, *source, *indices, *target))))


def build(path, size, variant, relu, backward):
    import kernel_declarations
    import max_pool_stripe as stripe
    import max_pool_stripe_dma as transport
    import dma_program
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import INPUT_PARTS, lock_value_address
    from program_catalogue import ProgramRequest, MaxPoolStripeRequest
    from program_streams import create_program_stream
    from shared_program import build_program_stream

    path.mkdir(parents=True, exist_ok=True)
    declare = kernel_declarations.declare_kernels
    schedule = transport.worker_schedule
    workers = stripe.stripe_workers
    lanes = stripe.stripe_lane_count
    waves = []
    active = []
    repeats = {'repeat2': 2, 'repeat4': 4}.get(variant, 1)

    class RepeatedCall:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getattr__(self, key):
            return getattr(self.kernel, key)

        def __call__(self, *args):
            # Emit distinct opaque external calls, so the optimizer cannot
            # elide repeated work even though each call writes the same row.
            for _ in range(repeats):
                self.kernel(*args)

    def kernels(source, types, defines, specs, **kw):
        if variant in ('stub', 'stub-half-lanes', 'o2-fwd', 'oz-inline'):
            import re
            text = source.read_text()
            if variant.startswith('stub') and backward:
                sig = 'extern "C" void max_pool_stripe_backward(uint8_t* state,int32_t iy,uint16_t* grad)'
                front, back = text.split(sig)
                assert back.strip().startswith('{') and back.rstrip().endswith('#endif')
                text = front + sig + ' {}\n#endif\n'
            elif variant.startswith('stub'):
                call = '  max_pool_stripe_forward(state,oy,reinterpret_cast<uint16_t*>(out),reinterpret_cast<int64_t*>(out+bytes));'
                assert text.count(call) == 1
                text = text.replace(call, '  return;')
            elif variant == 'o2-fwd':
                # The whole TU at -O2 overflows the core program budget.
                # Keep the external ABI but omit the unused backwards body.
                sig = 'extern "C" void max_pool_stripe_backward(uint8_t* state,int32_t iy,uint16_t* grad)'
                front, back = text.split(sig)
                assert back.strip().startswith('{') and back.rstrip().endswith('#endif')
                text = front + sig + ' {}\n#endif\n'
            else:
                pattern = r'(?m)^(Lanes is_nan|Bits order_key|Bits halves|Lanes half_mask|void store_pixels)\('
                text, n = re.subn(pattern, r'[[gnu::always_inline]] inline \1(', text)
                assert n == 5
                hoisted = '  for (int32_t ox=0;ox<h.x.output;ox+=step) {'
                assert text.count(hoisted) == 1
                text = text.replace(hoisted, '  const Ring first_row(state,y0,bytes);\n' + hoisted)
                original = '      Ring ring(state,y0,bytes);'
                front, marker, back = text.partition('void backward_lanes(')
                assert marker and front.count(original) == 1
                text = front.replace(original, '      Ring ring=first_row;') + marker + back
            source = path / source.name
            source.write_text(text)
            specs = tuple(replace(s, flags=(*s.flags, f'-I{DESIGNS}')) for s in specs)
        if variant in ('o2-fwd', 'o2-whole'):
            specs = tuple(replace(s, flags=tuple('-O2' if f == '-Oz' else f for f in s.flags)) for s in specs)
        result = declare(source, types, defines, specs, **kw)
        if repeats > 1:
            symbol = 'max_pool_stripe_backward' if backward else 'max_pool_stripe_forward_packed'
            result[symbol] = RepeatedCall(result[symbol])
        return result

    def counted_schedule(parts, limit):
        for wave in schedule(parts, 1 if variant == 'waves' else limit):
            waves.append(wave)
            yield wave

    def counted_workers(slabs, batch, affine):
        result = workers(slabs, batch, affine, columns=int(variant[-1]) if variant.startswith('cols') else 8)
        active.append(len(result))
        return result

    def chosen_lanes(*args):
        count = lanes(*args)
        return count // 2 if variant.endswith('half-lanes') else count

    egress = transport.forward_sheet_egress

    def sheet_egress(*args, **kwargs):
        frames, repeat = egress(*args, **kwargs)
        return (frames[:1] if variant == 'no-index-dma' else frames), repeat

    engine = stripe.max_pool_stripe_engine()
    if variant == 'two-slots':
        stage = engine.memory
        # The production arena reserves the largest supported sheet. Reduce
        # unused capacity only; this test still stages V and I identically.
        _, _, width = SIZES[size]
        sheet_bytes = (width//2)**2 * spec_for(size, relu).lanes * (2+8)
        memory = replace(stage, frames=tuple(replace(f, depth=2) if f.name == 'in' else
                         replace(f, shape=(sheet_bytes,)) if f.name == 'out' else f for f in stage.frames))
        engine = replace(engine, memory=memory)
        stride = next(f.stride for f in stage.frames if f.name == 'in')

    class ProbeDma(dma_program.ProgramDma):
        def __init__(self):
            super().__init__()
            self.double_slot = set()

        def configure_ring(self, tile, direction, channel, frames):
            row, column = tile.row.value, tile.col.value
            if variant == 'no-index-dma' and row == 1 and direction == D.MM2S and channel == 1:
                values, indices = frames
                assert values.locks.acquire_value == indices.locks.acquire_value == indices.locks.release_value == 1
                # Memtile S2MM still deposits the full [V,I] sheet and
                # publishes two credits. Read V only and consume both.
                frames = [replace(values, locks=replace(values.locks, acquire_value=2, release_value=1))]
            pingpong = variant == 'two-slots' and row == 1 and (direction, channel) in ((D.S2MM, 4), (D.MM2S, 0))
            if pingpong:
                (frame,) = frames
                frames = [frame, replace(frame, offset=frame.offset + stride)]
                if direction == D.S2MM:
                    npu_write32(address=lock_value_address(column, 1, 0), value=2*INPUT_PARTS)
            ring = super().configure_ring(tile, direction, channel, frames)
            if pingpong:
                self.double_slot.add(id(ring))
            return ring

        def passes(self, ring, n):
            if id(ring) in self.double_slot:
                assert n % 2 == 0  # both diagnostic shapes have an even input height
                return n // 2
            return n

        def queue_ring(self, ring, passes):
            super().queue_ring(ring, self.passes(ring, passes))

        def ring_progress(self, ring, passes):
            super().ring_progress(ring, self.passes(ring, passes))

    def legacy_backward(text):
        start = text.index('  // Disjoint 2x2 pooling')
        stop = text.index('  for (int32_t ix=',start)
        text = text[:start] + '  const int32_t y0=first_output(h.y,iy),y1=output_end(h.y,iy);\n' + text[stop:]
        for position in ('ix', 'ix+1'):
            text = text.replace(f'first(h.x,{position},disjoint_x)', f'first_output(h.x,{position})')
            text = text.replace(f'end(h.x,{position},disjoint_x)', f'output_end(h.x,{position})')
        assert text.count('Ring ring=first_row;') == 1
        return text.replace('Ring ring=first_row;', 'Ring ring(state,y0,bytes);')

    production_kernels = stripe.declare_stripe_kernels

    def diagnostic_kernels(types, include):
        source = DESIGNS / 'max_pool_stripe_kernel_impl.h'
        if variant == 'o2-bwd':
            def old_backward(source_file, types, defines, specs):
                if source_file.name != 'max_pool_stripe_backward.cc':
                    return declare(source_file, types, defines, specs)
                temp = path / source_file.name
                temp.write_text('#define MAX_POOL_STRIPE_BACKWARD_ONLY\n' + legacy_backward(source.read_text()))
                with_includes = tuple(replace(s, flags=(*s.flags, f'-I{DESIGNS}')) for s in specs)
                return declare(temp, types, defines, with_includes)
            with patch.object(kernel_declarations, 'declare_kernels', old_backward):
                return production_kernels(types, include)
        # Expand the common body as a single diagnostic TU, preserving the
        # original all-Oz baseline even when production uses two objects.
        base = path / 'max_pool_stripe_monolithic_probe.cc'
        base.write_text(legacy_backward(source.read_text()))
        baseline_specs = tuple(replace(s, flags=(*s.flags, f'-I{DESIGNS}')) for s in stripe.stripe_kernel_specs(include))
        return kernels(base, types, {}, baseline_specs)

    request = ProgramRequest((MaxPoolStripeRequest(),))
    grouped = variant == 'rows'
    wave_class = dma_program.ResidentDmaWave

    class CountedWave(wave_class):
        def launch(self, specs, terminal, **kwargs):
            waves.append(len(terminal))
            return super().launch(specs, terminal, **kwargs)

    if variant in ('production', 'split-o2', 'o2-bwd-fast', 'rows'):
        declaration = nullcontext()
    else:
        declaration = patch.object(stripe, 'declare_stripe_kernels', diagnostic_kernels)
    with (declaration,
          (patch.object(dma_program, 'ResidentDmaWave', CountedWave) if grouped else
           patch.object(stripe.StripeStream, 'group_lanes', lambda _: 0)),
          patch.object(transport, 'worker_schedule', counted_schedule),
          patch.object(transport, 'forward_sheet_egress', sheet_egress),
          patch.object(dma_program, 'ProgramDma', ProbeDma if variant in ('two-slots', 'no-index-dma') else dma_program.ProgramDma),
          patch.object(stripe, 'stripe_workers', counted_workers),
          patch.object(stripe, 'stripe_lane_count', chosen_lanes)):
        spec = spec_for(size, relu, backward)
        stream = create_program_stream(request, 'max_pool_stripe', {'stripe': spec.stripe})
        build_program_stream(path, (engine,), stream.argument_types,
                             stream.emit, stream.key, keep_prj=True, contract=request.stream_contract)
        assert active and len(set(active)) == 1 and len(waves) % len(active) == 0
        config = dict(size=size, variant=variant, relu=relu, backward=backward, stripe=spec.stripe, key=stream.key,
                      extents=spec.extents, lanes=spec.group_lanes() if grouped else spec.lanes,
                      workers=active[0]*(4 if grouped else 1), waves=len(waves)//len(active))
        assert config['waves'] and config['lanes']
        (path / 'probe.json').write_text(json.dumps(config))


def run(path):
    import numpy as np
    import pyxrt
    from program_catalogue import STREAM_ABI

    config = json.loads((path / 'probe.json').read_text())
    report = json.loads((path / 'program.resources.json').read_text())
    marker = STREAM_ABI['completion']
    assert report['stream_contract']['completion'] == marker
    assert marker['argument'] == 4 and STREAM_ABI['arguments'] == 5
    batch, channels, width = SIZES[config['size']]
    out = width//2
    physical = min(channels, 128)
    extents = config['extents']
    words = np.fromfile(path / (config['key'] + '.bin'), np.uint32)
    dev = pyxrt.device(0)
    image = pyxrt.xclbin(str(path / 'program.xclbin'))
    dev.register_xclbin(image)
    ctx = pyxrt.hw_context(dev, image.get_uuid())
    kernel = pyxrt.kernel(ctx, 'MLIR_AIE')
    todev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
    fromdev = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def alloc(group, size):
        bo = pyxrt.bo(dev, max(4096, size), pyxrt.bo.cacheable if group == 1 else pyxrt.bo.host_only,
                      kernel.group_id(group))
        assert bo.size() >= size
        return bo

    # Include pitch and plane padding even after the final touched address;
    # check the untouched gaps as well as every output element.
    def raster(w, dtype):
        return (channels//physical, batch, w+2, w+2, physical), np.dtype(dtype)

    def shaped_bo(group, w, dtype, extent):
        shape, dtype = raster(w, dtype)
        size = int(np.prod(shape)) * dtype.itemsize
        assert size >= extent
        bo = alloc(group, size)
        return bo, np.frombuffer(bo.map(), dtype, count=int(np.prod(shape))).reshape(shape)

    inst = alloc(1, words.nbytes)
    inst.write(words.tobytes(), 0)
    inst.sync(todev)
    backward = config.get('backward', False)
    src_w, dst_w = (out, width) if backward else (width, out)
    src, x = shaped_bo(3, src_w, np.uint16, extents[0])
    idx, i = shaped_bo(4, out, np.int64, extents[1])
    dst, v = shaped_bo(5, dst_w, np.uint16, extents[2])
    scratch = alloc(6, 4)
    completion = alloc(3+marker['argument'], marker['region_bytes'] + marker['bytes'])
    x.fill(0x7fc0)
    best = np.random.default_rng(237).integers(0x4000, 0x407f, i[:, :, :out, :out].shape, dtype=np.uint16)
    best_index = (2*np.arange(out)[:, None]+1)*width + 2*np.arange(out)+1
    if backward:
        x[:, :, :out, :out] = best
        i.fill(-1)
        i[:, :, :out, :out] = best_index[None, None, :, :, None]
        idx.sync(todev)
        grad = np.zeros(v[:, :, :width, :width].shape, dtype=np.uint16)
        grad[:, :, 1:width:2, 1:width:2] = best
    else:
        for dy in range(2):
            for dx in range(2):
                x[:, :, dy:width:2, dx:width:2] = best - (3 - 2*dy - dx)
        if config.get('relu'):
            x[:, :, 0:width:2, 0:width:2] |= np.uint16(0x8000)
    times = []
    for warm in range(6):
        v.fill(0xa5a5)
        if warm == 0:
            src.sync(todev)
        dst.sync(todev)
        if not backward:
            i.fill(-1)
            idx.sync(todev)
        start = time.perf_counter_ns()
        state = kernel(3, inst, len(words), src, idx, dst, scratch, completion).wait(5000)
        ns = time.perf_counter_ns()-start
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f'dispatch {state}; stop without retry')
        dst.sync(fromdev)
        assert np.all(v[:, :, dst_w:] == 0xa5a5) and np.all(v[:, :, :, dst_w:] == 0xa5a5)
        if not backward:
            idx.sync(fromdev)
            assert np.all(i[:, :, out:] == -1) and np.all(i[:, :, :, out:] == -1)
        if not config['variant'].startswith('stub') and backward:
            np.testing.assert_array_equal(v[:, :, :width, :width], grad)
        elif not config['variant'].startswith('stub'):
            np.testing.assert_array_equal(v[:, :, :out, :out], best)
            if config['variant'] == 'no-index-dma':
                assert np.all(i == -1)
            else:
                assert np.all(i[:, :, :out, :out] == best_index[None, None, :, :, None])
        if warm:
            times.append(ns)
    med = statistics.median(times)
    elements = batch*channels*width*width
    traffic = elements*2 + elements//4*(2 if config['variant'] == 'no-index-dma' else 10)
    return dict(config, words=len(words), timing_ns=times, median_ms=med/1e6,
                ns_per_input=med/elements, traffic_gb_s=traffic/med,
                code_end=max(c['code_end'] for c in report['cores']),
                stack_bytes=max(c['stack']['worst_case'] for c in report['cores']),
                exact=not config['variant'].startswith('stub') and config['variant'] != 'no-index-dma')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('action', choices=('build', 'run', '_worker'))
    parser.add_argument('--sizes', nargs='+', choices=SIZES, default=list(SIZES))
    parser.add_argument('--variants', nargs='+', choices=(*VARIANTS, 'production', 'o2-whole', 'o2-bwd', 'o2-bwd-fast', 'rows'), default=list(VARIANTS),
                        help='o2-whole is a build-only capacity probe expected to overflow')
    parser.add_argument('--relu', action='store_true', help='build the fused ReLU ingress mode used by VGG')
    parser.add_argument('--backward', action='store_true', help='measure dX gather instead of forward')
    args = parser.parse_args()
    if args.backward and (args.relu or set(args.variants) - {'base', 'repeat2', 'repeat4', 'stub', 'production', 'o2-bwd', 'o2-bwd-fast', 'rows'}):
        parser.error('backward controls: base, repeat2, repeat4, stub, production, o2-bwd, o2-bwd-fast, rows')
    if args.action == 'run':
        from run_dma_bandwidth_hw import guarded
        if 'NPU_DISPATCH_TIMEOUT_MS' in os.environ:
            parser.error('NPU_DISPATCH_TIMEOUT_MS must not be set')
        # Six dispatches max 5 s each, plus context and large-BO verification.
        budget = f'{45 * len(args.sizes) * len(args.variants)}s'
        from tempfile import mkdtemp
        journal_dir = Path(mkdtemp(prefix='journal-', dir=args.path.resolve()))
        print(f'Kernel journal: {journal_dir}', file=sys.stderr, flush=True)
        guarded(journal_dir, budget=budget,
                command=[sys.executable, str(Path(__file__).resolve()), str(args.path.resolve()), '_worker',
                         '--sizes', *args.sizes, '--variants', *args.variants,
                         *(['--relu'] if args.relu else []), *(['--backward'] if args.backward else [])])
        sys.exit(0)
    for size in args.sizes:
        for variant in args.variants:
            suffix = '-bwd' if args.backward else '-relu' if args.relu else ''
            path = args.path.resolve() / (size + suffix) / variant
            if args.action == 'build':
                build(path, size, variant, args.relu, args.backward)
            else:
                print(json.dumps(run(path)), flush=True)
