"""Generate the actual window cores in the pinned IRON env; no compilation/device.

An ordinary window image must not grow the dense body. A mixed image must
isolate it behind an RTP branch; ordinary counts alias the dense fields.
"""
from pathlib import Path
import sys
import unittest

DESIGNS = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
sys.path.insert(0, str(DESIGNS))


class DenseCoreIR(unittest.TestCase):
    def test_worker_and_dma_sequence_verify_together(self):
        from aie.extras.context import mlir_mod_ctx
        from aie.dialects.aie import device, AIEDevice
        from aie.dialects.aiex import runtime_sequence
        from dma_program import ProgramDma
        from engine_catalogue import select_window_program
        from program_catalogue import ProgramRequest, WindowRequest
        from program_streams import create_program_stream
        from shared_program import emit_program, place_program
        from shared_engines import window_engine

        selection = select_window_program('dense', 'none')
        request = ProgramRequest((WindowRequest(selection),))
        for batch, chunks, blocks in ((3, 2, 3), (4, 392, 32)):
            with self.subTest(batch=batch, chunks=chunks, blocks=blocks), mlir_mod_ctx() as ctx:
                stream = create_program_stream(request, 'conv3x3w', dict(
                    dense_batch=batch, dense_chunks=chunks, dense_blocks=blocks, dense_bias=1))

                @device(AIEDevice.npu2)
                def array():
                    program = emit_program(place_program((window_engine(selection),)))

                    @runtime_sequence(*stream.argument_types)
                    def sequence(*args):
                        stream.emit(program, ProgramDma(), *args)

                ctx.module.operation.verify()

    def test_selected_modes(self):
        from aie.dialects.aie import device, AIEDevice
        from aie.extras.context import mlir_mod_ctx
        from engine_catalogue import select_window_program
        from shared_engines import window_engine
        from shared_program import emit_program, place_program
        from dense_window_layout import ROWS, COLS

        for engines in ('dense', 'conv+dense', 'conv'):
            with self.subTest(engines=engines), mlir_mod_ctx() as ctx:
                @device(AIEDevice.npu2)
                def array():
                    selection = select_window_program(engines, 'none')
                    emit_program(place_program((window_engine(selection),)))

                ctx.module.operation.verify()
                ir = str(ctx.module)
                cores = ROWS * COLS if 'dense' in engines else 0
                # Per core: one syntactic MAC in the reduction loop, one in
                # the optional bias loop. Neither is generated per data tile.
                self.assertEqual(ir.count('call @dense_window_zero'), cores)
                self.assertEqual(ir.count('call @dense_window_mac'), 2 * cores)
                self.assertEqual(ir.count('call @dense_window_narrow'), cores)
                if engines == 'dense':
                    self.assertNotIn('matmul_window', ir)
                elif engines == 'conv+dense':
                    self.assertEqual(ir.count('scf.if '), cores)
                    self.assertIn('call @matmul_window', ir)


if __name__ == '__main__':
    unittest.main()
