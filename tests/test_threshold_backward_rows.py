"""Host checks of the threshold rows ABI and exact BF16 selection."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_dma_program as dma_test
from dma_program import ProgramDma, ResidentDmaWave
from float_loss import float_loss_engine
from program_catalogue import FloatLossRequest, ProgramRequest
from program_streams import create_program_stream
from stage_storage import plan_stage_storage

ROOT = Path(__file__).resolve().parents[1]


class ThresholdBackwardRowsTest(unittest.TestCase):
    def test_padded_raster_runs_in_plane_aligned_waves(self):
        fixture = dma_test.DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        engine = float_loss_engine(('threshold',))
        cs = plan_stage_storage((engine.core,), persistent_bytes=engine.persistent_bytes).stage('float_loss')
        ms = plan_stage_storage((engine.memory,), persistent_bytes=0, capacity_bytes=524288).stage('float_loss')
        def tile(c,r):
            return SimpleNamespace(col=SimpleNamespace(value=c),row=SimpleNamespace(value=r))
        cores = [[SimpleNamespace(tile=tile(c,r+2), arena=f'core{c}/{r}',
                                  locks=tuple(range(7)), parameters=[None]*engine.parameter_words)
                  for r in range(4)] for c in range(8)]
        memory = [SimpleNamespace(tile=tile(c,1), arena=f'mem{c}', locks=tuple(range(12))) for c in range(8)]
        program = SimpleNamespace(array=SimpleNamespace(cores=cores, memory=memory, shims=[tile(c,0) for c in range(8)]),
                                  placement=SimpleNamespace(core=SimpleNamespace(stage=lambda _: cs),
                                                            memory=SimpleNamespace(stage=lambda _: ms)),
                                  select_engine=lambda name, **_: self.assertEqual(name, 'float_loss'),
                                  complete_stage=lambda *args, **kw: None)
        request = ProgramRequest((FloatLossRequest(('threshold',)),))

        class Arg(str):
            type = SimpleNamespace(element_type='ui8')

        args = tuple(map(Arg, ('grad', 'mask', 'dst', 'scratch', 'marker')))
        launch = ResidentDmaWave.launch
        frame_traces = []

        def traced(wave, legs, terminal, **kwargs):
            for c in range(8):
                self.assertLessEqual(sum(len(fs) for tile,_,_,fs,_,_ in legs if tile.col.value==c),16)
            frame_traces.extend(f for _, _, _, frames, _, _ in legs for f in frames)
            return launch(wave, legs, terminal, **kwargs)

        def emit(stream):
            dma = ProgramDma()
            dma.resident_sequence_arguments = args
            frame_traces.clear()
            with patch.object(ResidentDmaWave, 'launch', traced):
                stream.emit(program, dma, *args)
            self.assertFalse(dma._rings or dma.resources._leases)

        # Counted planes and a plane pitch outside the shim stride field.
        for frames,planes,strides in ((18,32,(1050624,1052672,1050624)),
                                      (18,231,(1050624,1052672,1050624)),
                                      (16900,2,(18000000,18100000,18200000))):
            spec='x'.join(map(str,(frames,planes,*strides)))
            stream=create_program_stream(request,'float_loss',{'bf16_threshold_backward':spec})
            self.assertEqual(stream.key,f'float_loss_bf16threshold{spec}')
            emit(stream)
            counts=[core.parameters[5] for col in cores for core in col]
            self.assertEqual(sum(counts),frames*planes)
            self.assertGreater(min(counts),0)
            for name,stride in zip(('grad','mask','dst'),strides,strict=True):
                plane_bytes=1024*frames
                spans=[]
                for f in frame_traces:
                    if f.data!=name:continue
                    if f.dimensions:
                        self.assertEqual(f.dimensions[1:],((frames,1024),(1024,1)))
                        n,pitch=f.dimensions[0]
                        self.assertEqual((f.length,pitch),(n*plane_bytes,stride))
                        spans.extend((f.offset+i*stride,plane_bytes) for i in range(n))
                    else:spans.append((f.offset,f.length))
                logical=0
                for at,n in sorted(spans):
                    p,start=divmod(logical,plane_bytes)
                    self.assertEqual(at,p*stride+start)
                    self.assertLessEqual(n,plane_bytes-start)
                    logical+=n
                self.assertEqual(logical,planes*plane_bytes)
        with self.assertRaisesRegex(ValueError, 'lacks handler add'):
            create_program_stream(request, 'float_loss', {'bf16_add': 1024})

    def test_native_plane_and_stream_abi(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'raster.cc'
            binary = Path(tmp) / 'raster'
            source.write_text(r'''
#include "threshold_backward_rows.h"
#include <cassert>
int main() {
  using namespace threshold_backward_rows;
  auto frames=plane_frames(72,128);
  assert(frames==18);
  constexpr size_t stride=1050624, prefix=18*1024, blocks=32;
  auto rows=*window_inputs::output_rows(3,72,128,stride/2,stride*blocks);
  auto raster=plane(rows,3,72,128,blocks,*frames);
  assert(raster && raster->offset==0 && raster->stride==stride);
  rows.base+=32;
  raster=plane(rows,3,72,128,blocks,*frames);
  assert(raster && raster->offset==64 && raster->stride==stride);
  rows.bytes=64+(blocks-1)*stride+prefix-1;
  assert(!plane(rows,3,72,128,blocks,*frames));
  assert(!plane(rows,3,72,64,blocks,*frames));
  assert(plane_frames(8*130*130,64)==16900);
  assert(!plane_frames(2000000,128));
  Stream recipe{18,32,{stride,stride+2048,stride}};
  assert(recipe.key()=="bf16threshold18x32x1050624x1052672x1050624");
  assert(recipe.args()=="--bf16-threshold-backward 18x32x1050624x1052672x1050624");

  // The #7--#10 suffix: only #7 writes the clone's input version, and
  // neither the later overwrite nor the saved mask is a gradient writer.
  using namespace step_graph;
  Tensor image{2,{8,4096,1,1},{4096,1,1,1},0,"BFloat16"};
  Tensor matrix{2,{8,4096},{4096,1},0,"BFloat16"};
  Tensor grad=image; grad.sid=3;
  Tensor saved=image; saved.sid=4;
  Tensor result=image; result.sid=5;
  auto t=[](Tensor x) {Value v; v.kind=Value::Tensor_; v.t=std::move(x); return v;};
  auto source=image; source.sid=0;
  auto clone_out=matrix; clone_out.sid=3;
  auto replacement=matrix; replacement.sid=5;
  Graph graph={{"aten::_copy_from.",7,{t(source),t(image),{}},{},{std::nullopt},{1}},
               {"aten::clone.",8,{t(matrix),{}},{},{clone_out},{-1}},
               {"aten::threshold_backward.",9,{t(grad),t(saved),Value::integer(0)},{},{result},{-1}},
               {"aten::_copy_from.",10,{t(replacement),t(matrix),{}},{},{std::nullopt},{1}}};
  auto written=[&](size_t writer)->const Tensor* {return writer==0?&image:nullptr;};
  auto admits=[&] {
    const auto flow=trace(graph);
    return ready_mask(*flow.read(2,1)) && finished_gradient(graph,flow,*flow.read(2,0),written);
  };
  assert(!admits()); // frozen receipt: resident ReLU is not a plain rr root
  graph[2].args[1].t.ready_relu_mask=true;
  assert(admits());
  const auto flow=trace(graph);
  assert(flow.read(1,0)->producer==0 && flow.read(2,0)->producer==1 && !flow.read(2,1)->producer);
  assert(flow.read(3,0)->producer==2 && flow.read(3,1)->producer==0);
  assert(!ready_image(*flow.read(2,1))); // never advertise pre-ReLU values as a copy root
  assert(!finished_gradient(graph,flow,*flow.read(2,0),[](size_t)->const Tensor* {return nullptr;}));
  graph[2].args[0].t.strides={4096,1,4096,4096};
  assert(admits()); // alternate singleton strides preserve every address
  graph[2].args[0].t.strides[0]=4097;
  assert(!admits()); // a different active stride does not
  graph[2].args[0].t=grad;
  graph[1].args[1]=Value::integer(2);
  assert(!admits());

  // A dense singleton result and in-place bare ReLU keep the exact writer
  // identities; a same-shaped affine producer is not a bare mask.
  auto dense_grad=matrix; dense_grad.sid=grad.sid;
  Graph direct={{"xdna::_dense_linear.",1,{},{},{matrix},{-1}},
                {"aten::relu_.",2,{t(matrix)},{0},{},{0}},
                {"xdna::_dense_linear.",3,{},{},{dense_grad},{-1}},
                {"aten::threshold_backward.",4,{t(grad),t(image),Value::integer(0)},{},{result},{-1}}};
  auto step=trace(direct);
  assert(declared_relu_mask(direct,step,*step.read(3,1)));
  assert(direct_dense_gradient(step,*step.read(3,0)));
  direct[0].op="aten::native_batch_norm.";
  step=trace(direct);
  assert(!declared_relu_mask(direct,step,*step.read(3,1)));
  direct[3].args[0].t.strides[0]=4097;
  step=trace(direct);
  assert(!direct_dense_gradient(step,*step.read(3,0)));

  // Spatial-head's out= broadcast is the exact aliased output event, not
  // the previous contents of the destination or a later mutation.
  auto spatial=grad;
  spatial.sizes={16,512,2,2}; spatial.strides={2048,4,2,1};
  Graph broadcast={{"xdna::_broadcast_pixels.out",6,{{},{},{},t(spatial)},{3},{std::nullopt},{3}},
                   {"aten::threshold_backward.",7,{t(spatial)},{},{},{}}};
  auto ledger=trace(broadcast);
  assert(direct_gradient(ledger,*ledger.read(1,0),3));
  assert(!direct_gradient(ledger,*ledger.read(1,0),std::nullopt));
  assert(!direct_gradient(ledger,*ledger.read(1,0),0));
  broadcast.insert(broadcast.begin()+1,Node{"other",66,{t(spatial)},{0},{},{}});
  ledger=trace(broadcast);
  assert(!direct_gradient(ledger,*ledger.read(2,0),3));
  assert(direct_extent(1,4)==2048+dw_stream::direct_tail(4));
  assert(direct_extent(67,130)==67*2048+dw_stream::direct_tail(130));
}
''')
            subprocess.run(['g++', '-std=c++20', '-I', str(ROOT/'xdna_train/_native'),
                            str(source), '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_all_mask_bits_and_selected_grad_bits(self):
        import numpy as np
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp) / 'threshold.so'
            subprocess.run(['g++', '-std=c++17', '-Os', '-shared', '-fPIC',
                            str(ROOT/'xdna_train/_designs/float_loss_kernel.cc'), '-o', str(library)], check=True)
            fn = ctypes.CDLL(str(library)).bf16_threshold_backward_stream_frame
            fn.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_uint32]
            fn.restype = None
            all_bits = np.arange(65536, dtype=np.uint16)
            grad = np.repeat(np.array([0x8000, 0x0001, 0x7f80, 0xff81, 0x3f81], np.uint16), 65536)
            saved = np.tile(all_bits, 5)
            # Also enumerate every original gradient bit pattern with a passing mask.
            grad = np.concatenate((grad, all_bits))
            saved = np.concatenate((saved, np.full_like(all_bits, 0x3f80)))
            out = np.empty_like(grad)
            for i in range(0, len(grad), 512):
                fn(grad.ctypes.data+2*i, saved.ctypes.data+2*i, out.ctypes.data+2*i, 512)
            def bf16(a): return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
            # Torch's scalar comparison (including both NaN signs) controls
            # the selection. The raw gradient bits must survive the selection.
            take = ~(bf16(saved).float() <= 0).numpy()
            self.assertTrue(np.array_equal(take, ~(torch.relu(bf16(saved)).float() <= 0).numpy()))
            self.assertTrue(np.array_equal(out, np.where(take, grad, 0)))
            finite_grad = (grad & 0x7fff) < 0x7f80
            ref = torch.ops.aten.threshold_backward(bf16(grad), bf16(saved), 0).view(torch.int16).numpy().view(np.uint16)
            self.assertTrue(np.array_equal(out[finite_grad], ref[finite_grad]))
