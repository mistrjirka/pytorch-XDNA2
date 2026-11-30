"""Host-only ingress geometry and BF16 worker oracle; no backend import."""
import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ROOT / 'xdna_train/_designs'
sys.path.insert(0, str(DESIGNS))
from dense_state_ingress import Ingress, IN_BYTES, OUT_BYTES, dma_waves, shim_input_frames


class DenseStateIngressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        path = Path(cls.tmp.name)
        lib = path / 'worker.so'
        subprocess.run(['/usr/bin/c++', '-std=c++17', '-O2', '-shared', '-fPIC',
                        str(DESIGNS / 'dense_state_ingress_kernel.cc'), '-o', str(lib)], check=True)
        cls.worker = ctypes.CDLL(str(lib)).dense_state_ingress
        cls.worker.argtypes = [ctypes.POINTER(ctypes.c_uint16)] * 2 + [ctypes.c_int] * 3
        cls.worker.restype = None
        exe = path / 'recipe'
        subprocess.run(['/usr/bin/c++', '-std=c++17', '-I'+str(ROOT/'xdna_train/_native'),
                        '-x', 'c++', '-', '-o', str(exe)], text=True, check=True, input=r'''
#include "dense_state_ingress.h"
#include <cassert>
using namespace dense_state_ingress;
int main() {
  Recipe r{{65, 129, pixel_columns::Layout{13, 5}}, Mode::ParameterMoments};
  int p, m, v, s;
  auto bytes = r.source_bytes();
  assert(bytes == 16772 && r.key() == "dense_ingress_k65_o129_c13_p5_m1");
  std::array<std::optional<Span>,3> src{Span{&p,4,bytes+4}, Span{&m,0,bytes}, Span{&v,0,bytes}};
  Span dst{&s,0,r.state_bytes()};
  r.validate(src, dst);
  auto rejects = [&](auto inputs, Span target) {
    try { r.validate(inputs, target); assert(false); }
    catch (const std::invalid_argument&) {}
  };
  rejects(src, Span{&p,0,dst.extent});
  rejects(src, Span{&s,0,dst.extent-2});
  src[0] = Span{&p,2,bytes+4}; rejects(src, dst);
  src[0] = Span{&p,0,bytes-2}; rejects(src, dst);
  src[0] = Span{&p,0,bytes}; src[1].reset(); rejects(src, dst);
  Recipe only{{65,129}, Mode::ParameterOnly};
  src[2].reset(); only.validate(src, Span{&s,0,only.state_bytes()});
}
''')
        subprocess.run([str(exe)], check=True)

    def check_words(self, spec):
        src = [tuple(((i + 1) * (31 + f * 6)) & 65535 for i in range(spec.source_words * 2)) for f in range(3)]
        inp, out = (ctypes.c_uint16 * (IN_BYTES // 2))(), (ctypes.c_uint16 * (OUT_BYTES // 2))()
        expected = [dict() for _ in range(spec.state_words * 4 // OUT_BYTES)]
        pitch = (spec.channels + 63) // 64 * 64
        for co in range(spec.o):
            for ci in range(spec.k):
                pc = ci % spec.pixels * pitch + ci // spec.pixels if spec.pixels else ci
                chunk = ((co // 128 * (spec.kp // 64) + pc // 64) * 4 + co % 128 // 32) * 2 + pc % 64 // 32
                lane = (pc % 32 // 8 * 4 + co % 32 // 8) * 64 + pc % 8 * 8 + co % 8
                for f in range(3 if spec.moments else 1):
                    expected[chunk][(2 + f) * 1024 + lane] = src[f][co * spec.k + ci]
        seen = set()
        from itertools import product
        from dataclasses import replace
        phases = [(dma_waves(spec),tuple(range(3 if spec.moments else 1)),0)]
        if spec.moments:
            p_only=replace(spec,moments=0)
            phases.extend((dma_waves(p_only),(field,),32) for field in (1,2))
        for waves,sources,flag in phases:
            self.check_phase(waves,sources,flag,src,inp,out,seen,expected,product,spec)
        self.assertEqual(seen, set(range(len(expected))))

    def check_phase(self,waves,sources,flag,src,inp,out,seen,expected,product,spec):
        for w in waves:
            if flag and not w.rows:continue
            frames, repeat = shim_input_frames(w,sources)
            payload = []
            for i in range(repeat+1):
                for frame in frames:
                    step = frame.dimensions[0][1] if repeat else 0
                    axes = frame.dimensions[1:] if len(frame.dimensions)==4 else frame.dimensions
                    for coord in product(*(range(n) for n, _ in axes)):
                        s = 2 * (frame.offset + i*step + sum(j*stride for j, (_, stride) in zip(coord, axes)))
                        payload.extend(src[frame.data][s:s+2])
            size = (1 if w.flags&64 else 2)*w.rows*w.columns*len(sources)
            self.assertEqual(len(payload), size*w.count)
            for i in range(w.count):
                inp[:size] = payload[i*size:(i+1)*size]
                ctypes.memset(out, 0xff, OUT_BYTES)
                self.worker(inp,out,w.rows,w.columns,w.flags|flag)
                chunk = w.chunk + i*w.chunk_step
                want = expected[chunk]
                if flag:
                    at = (2+sources[0])*1024
                    self.assertTrue(all(out[j]==want.get(at+j,0) for j in range(1024)))
                    self.assertTrue(all(x==65535 for x in out[1024:]))
                else:
                    self.assertNotIn(chunk,seen)
                    seen.add(chunk)
                    self.assertTrue(all(actual==want.get(j,0) for j,actual in enumerate(out)),(spec,chunk))

    def test_bit_exact_ordinary_and_persisted_projection_and_padding(self):
        for spec in (Ingress(1, 1, 0, 0, 0), Ingress(67, 137, 0, 0, 1),
                     Ingress(195, 71, 39, 5, 1), Ingress(202, 65, 101, 2, 0), Ingress(96, 33, 96, 1, 1),
                     Ingress(320, 65, 64, 5, 0), Ingress(96, 33, 0, 0, 0)):
            with self.subTest(spec=spec):
                self.check_words(spec)

    def test_classifier_extent_batches_many_tiles(self):
        for spec in (Ingress(25088, 4096, 0, 0, 1), Ingress(25088, 4096, 512, 49, 1),
                     Ingress(6144, 129, 2048, 3, 1)):
            chunks = set()
            waves = list(spec.waves())
            for w in waves:
                self.assertLessEqual(w.count, 64)
                for i in range(w.count):
                    chunk = w.chunk + i * w.chunk_step
                    self.assertNotIn(chunk, chunks)
                    chunks.add(chunk)
            self.assertEqual(chunks, set(range(spec.state_words * 4 // OUT_BYTES)))
            self.assertLess(len(waves) * 10, len(chunks))

    def test_h1_p_ingress_shim_tasks_and_frame_balance(self):
        spec = Ingress(25088, 192, 512, 49, 0)
        old = next(spec.waves())
        self.assertEqual((old.count, len(old.taps)), (25, 2))
        self.assertEqual(old.source_step, 1)
        scheduled = list(dma_waves(spec))
        self.assertEqual(len(scheduled), len(list(spec.waves())))
        chunks = set()
        for w in scheduled:
            frames, repeat = shim_input_frames(w, ('p',))
            self.assertLessEqual(len(frames) + 1, 16)  # shim input chain + terminal output BD
            self.assertLess(w.count - 1, 64)
            if w.rows:
                self.assertEqual((len(frames), repeat), (1, w.count - 1))
                self.assertEqual(frames[0].length, w.rows * w.columns)
            self.assertEqual(sum(f.length for f in frames)*(repeat+1), w.count*w.rows*w.columns)
            for i in range(w.count):
                dst = w.chunk + i*w.chunk_step
                self.assertNotIn(dst, chunks)
                chunks.add(dst)
        self.assertEqual(chunks, set(range(spec.state_words * 4 // OUT_BYTES)))

    def test_panel_order_partial_last_panel_and_bit_exact_fields(self):
        from itertools import product
        spec=Ingress(132,1025,0,0,0)
        width=1024  # floor((2^20-1)/(12*4*2560)) co128 blocks
        src=tuple((i*37+5)&65535 for i in range(spec.source_words*2))
        inp=(ctypes.c_uint16*(IN_BYTES//2))()
        out=(ctypes.c_uint16*(OUT_BYTES//2))()
        seen=set()
        for w in dma_waves(spec,v2=True):
            frames,repeat=shim_input_frames(w,(0,))
            data=[]
            for rep in range(repeat+1):
                for f in frames:
                    dims=f.dimensions
                    base=f.offset+rep*dims[0][1] if len(dims)==4 else f.offset
                    for axes in product(*(range(n) for n,_ in dims[-3:])):
                        at=2*(base+sum(i*s for i,(_,s) in zip(axes,dims[-3:])))
                        data.extend(src[at:at+2])
            size=len(data)//(w.tiles*w.count)
            for rep in range(w.count):
                for i in range(w.tiles):
                    j=rep*w.tiles+i
                    inp[:size]=data[j*size:(j+1)*size]
                    ordinal=w.chunk+rep*w.chunk_step+i*2
                    self.assertNotIn(ordinal,seen)
                    seen.add(ordinal)
                    band,local=divmod(ordinal,width*spec.kp//1024)
                    start=band*width
                    pitch=min(width,spec.op-start)//16
                    k64,row=divmod(local,pitch)
                    first_co=start+row//2*32
                    first_ci=k64*64+row%2*32
                    self.worker(inp,out,w.rows,w.columns,w.flags)
                    for r,c in product(range(32),repeat=2):
                        co,ci=first_co+r,first_ci+c
                        lane=((c//8*4+r//8)*8+c%8)*8+r%8
                        v=src[co*spec.k+ci] if co<spec.o and ci<spec.k else 0
                        self.assertEqual(out[2048+lane],v)
        self.assertEqual(seen,set(range(spec.chunks)))

    def test_bad_source_stride_and_projection(self):
        for shape in ((13, 1, 3, 2, 1), (2**20+1, 1, 0, 0, 1)):
            with self.assertRaises(ValueError):
                Ingress(*shape)


if __name__ == '__main__':
    unittest.main()
