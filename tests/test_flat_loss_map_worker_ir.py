"""Verify flat loss maps with the pinned IRON workers and DMA sequence."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xdna_train/_designs'))


class FlatLossMapIR(unittest.TestCase):
    def test_compact_cast_and_seeded_float_map(self):
        import numpy as np
        from aie.dialects.aie import AIEDevice, device
        from aie.dialects.aiex import runtime_sequence
        from aie.extras.context import mlir_mod_ctx
        from dma_program import ProgramDma
        from float_loss import float_reduce_engine
        from loss_reduce_stream import CompactCast, LossReduce, RasterSigmoid, emit_loss_reduce
        from shared_program import emit_program, place_program

        for spec, fragment in ((CompactCast(786432, True), 'cast'),
                               (LossReduce(32 * 256 - 1, 7), 'map'),
                               (LossReduce(786432, 7), 'map'),
                               (RasterSigmoid(16,128,16768,16640), 'relu'),
                               (RasterSigmoid(130,4,4096,16640), 'relu')):
            with self.subTest(spec=spec), mlir_mod_ctx() as ctx:
                def bytes_type(n):
                    return np.ndarray[(n,), np.dtype[np.uint8]]

                @device(AIEDevice.npu2)
                def array():
                    program = emit_program(place_program((float_reduce_engine((fragment,)),)))

                    @runtime_sequence(bytes_type(spec.bytes), bytes_type(spec.bytes if spec.rhs else 4),
                                      bytes_type(spec.output_bytes), bytes_type(4))
                    def sequence(x, y, target, seed):
                        emit_loss_reduce(program, ProgramDma(), x, y, target, spec, lambda: None, seed=seed)

                ctx.module.operation.verify()

    def test_compact_cast_shim_extents_fit_declared_ports(self):
        from aie.dialects.aie import AIEDevice, device
        from aie.dialects.aiex import runtime_sequence
        from aie.extras.context import mlir_mod_ctx
        from aie.ir import MemRefType
        import dma_program
        from float_loss import float_reduce_engine
        from program_catalogue import FloatReduceRequest, ProgramRequest, STREAM_ABI
        from program_streams import create_program_stream
        from shared_program import emit_program, place_program

        request = ProgramRequest((FloatReduceRequest(('cast',)),))
        for count, widen in ((131072, 1), (786432, 1), (131073, 1), (8191, 0), (513, 1)):
            with self.subTest(count=count, widen=widen), mlir_mod_ctx() as ctx:
                stream = create_program_stream(request, 'float_reduce', {'loss_reduce': f'cast,{count},{widen}'})
                ports = {}
                configured = {}
                waves = {}

                def check(frame, records):
                    arg = frame.data
                    self.assertIn(arg, ports)
                    self.assertEqual(str(MemRefType(arg.type).element_type), 'ui8')
                    extent = frame.length if frame.dimensions is None else 1 + sum(
                        (size - 1) * stride for size, stride in frame.dimensions)
                    end = frame.offset + extent
                    self.assertLessEqual(end, MemRefType(arg.type).shape[0],
                                         f'arg {ports[arg]}: [{frame.offset}, {end})')
                    records.setdefault(ports[arg], []).append((frame.offset, end))

                class ExtentDma(dma_program.ProgramDma):
                    def configure(self, tile, direction, channel, frames, **kwargs):
                        if tile.row.value == 0:
                            for frame in frames:
                                check(frame, configured)
                        return super().configure(tile, direction, channel, frames, **kwargs)

                class ExtentWave(dma_program.ResidentDmaWave):
                    def _patch(self, frame):
                        # Also audit address/length updates that never create a new BD.
                        check(frame, waves)
                        return super()._patch(frame)

                with patch.object(dma_program, 'ResidentDmaWave', ExtentWave):
                    @device(AIEDevice.npu2)
                    def array():
                        program = emit_program(place_program((float_reduce_engine(('cast',)),)))

                        @runtime_sequence(*stream.argument_types)
                        def sequence(*args):
                            ports.update((arg, i) for i, arg in enumerate(args))
                            stream.emit(program, ExtentDma(), *args)

                ctx.module.operation.verify()
                for arg, size in ((0, ((count+1)//2)*4 if widen else count*4),
                                  (2, count*4 if widen else ((count+1)//2)*4)):
                    end = 0
                    for first, last in sorted(waves[arg]):
                        self.assertEqual(first, end, f'port {arg} has a gap or overlapping transfer')
                        end = last
                    self.assertEqual(end, size)
                marker = STREAM_ABI['completion']
                self.assertEqual(set(configured), {0, 2, marker['argument']})
                at = marker['region_bytes']
                self.assertEqual(sorted(configured[marker['argument']]),
                                 [(p, p+16) for p in range(at, at+marker['bytes'], 16)])
