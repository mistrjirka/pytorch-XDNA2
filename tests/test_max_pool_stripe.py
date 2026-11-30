"""CPU Torch oracle for the reusable BF16 pooling row arithmetic."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MaxPoolStripeTest(unittest.TestCase):
    def test_row_compute_kernels_have_separate_flag_sets(self):
        from unittest.mock import patch
        import test_dma_program  # imports the pure design modules by file path
        from max_pool_stripe import declare_stripe_kernels

        work = []

        def capture(source, types, defines, specs):
            work.append((source.name, specs))
            return {spec.symbol: source.name for spec in specs}

        with patch('kernel_declarations.declare_kernels', capture):
            kernels = declare_stripe_kernels({}, '/include')
        self.assertEqual(len(work), 3)
        self.assertEqual(kernels['max_pool_stripe_forward_packed'], 'max_pool_stripe_forward.cc')
        self.assertEqual(kernels['max_pool_stripe_backward'], 'max_pool_stripe_backward.cc')
        self.assertEqual(set(kernels) - {'max_pool_stripe_forward_packed', 'max_pool_stripe_backward'},
                         {'max_pool_stripe_' + symbol for symbol in
                          ('init', 'push_forward', 'push_affine', 'push_backward')})
        for source, specs in work:
            if source in ('max_pool_stripe_forward.cc', 'max_pool_stripe_backward.cc'):
                self.assertEqual([s.flags for s in specs], [('-O2', '-I/include')])
            else:
                self.assertEqual(source, 'max_pool_stripe_kernel.cc')
                self.assertTrue(all(s.flags == ('-Oz', '-I/include', '-DMAX_POOL_STRIPE_NO_FORWARD',
                                                '-DMAX_POOL_STRIPE_NO_BACKWARD') for s in specs))

    def test_bounded_dual_output_chain(self):
        import test_dma_program as dma_test
        from max_pool_stripe_transport import StripeRect, forward_egress, stripe_waves
        from dma_program import ProgramDma

        fixture = dma_test.DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        from aie.dialects.aie import DMAChannelDir
        values = StripeRect(128, 128, 64, 8448, 128, 16)
        indices = StripeRect(512, 128, 64, 33792, 512, 64)
        dma = ProgramDma()
        end = lambda row: min(256, 2*row+2)
        waves = list(stripe_waves(256, 128, end, limit=64))
        self.assertEqual(len(waves), 4)
        for wave in waves:
            frames, repeat = forward_egress(values, indices, 'value', 'index', wave.target_first, wave.target_count)
            task = dma.configure(dma_test.tile(0), DMAChannelDir.S2MM, 0, frames,
                                 repeat_count=repeat, issue_token=True)
            dma.start(task)
            dma.retire_drained([task], [task])
            self.assertEqual(repeat, 31)
        bds = fixture.aie.dma_bd.call_args_list
        self.assertEqual(len(bds), 2*len(waves))
        self.assertEqual(bds[0].kwargs['dimensions'], [(32,8448), (1,0), (64,128), (16,1)])
        self.assertEqual(bds[1].kwargs['dimensions'], [(32,33792), (1,0), (64,512), (64,1)])
        self.assertEqual(bds[2].kwargs['offset'], 128+32*8448)
        self.assertEqual(bds[3].kwargs['offset'], 512+32*33792)
        with self.assertRaises(ValueError):
            forward_egress(values, indices, 'value', 'index', 0, 65)

    def test_shim_wave_watermarks_and_bounds(self):
        import test_dma_program  # imports the pure design modules by file path
        from max_pool_stripe_transport import StripeRect, forward_shim_waves, backward_shim_waves

        src = StripeRect(0, 2048, 128, 32768, 256, 16)
        dst = StripeRect(0, 1024, 64, 16384, 256, 16)
        idx = StripeRect(0, 1024, 64, 65536, 1024, 64)
        writes = list(forward_shim_waves(src, dst, idx, 'in', 'out', 'index', lambda y: (y+1)*2))
        self.assertEqual(len(writes), 16)
        for wave, read, chain, repeat in writes:
            self.assertEqual((wave.source_count, wave.target_count, repeat), (128,64,63))
            self.assertEqual(read.offset, 32768*wave.source_first)
            self.assertEqual([f.offset for f in chain], [16384*wave.target_first, 65536*wave.target_first])
        halos = list(backward_shim_waves(dst, idx, src, 'dy', 'index', 'dx', lambda y: y//2+1))
        self.assertEqual(sum(w.source_count for w, _, _ in halos), 1024)
        self.assertEqual(sum(w.target_count for w, _, _ in halos), 2048)
        for wave, reads, write in halos:
            self.assertEqual([f.offset for f in reads], [16384*wave.source_first,65536*wave.source_first])
            self.assertEqual(write.offset,32768*wave.target_first)

    def test_production_topology_ring_emission(self):
        from types import SimpleNamespace as NS
        import test_dma_program as dma_test
        from dma_program import ProgramDma
        from max_pool_stripe_dma import emit_stripe_dma
        from max_pool_stripe_transport import StripeRect

        fixture = dma_test.DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        shim, mem, core_tile = [dma_test.tile(r) for r in (0, 1, 2)]
        arr = NS(shims=[shim], memory=[NS(tile=mem, arena='mem', locks=tuple(range(12)))],
                 cores=[[NS(tile=core_tile, arena='core', locks=tuple(range(7)))]])
        layout = NS(frame=lambda name: NS(frame=NS(frame_bytes=327680),
                    slot_offset=lambda slot: {'in':0,'indices':4096,'out':12288}[name]))
        placement = NS(core=NS(stage=lambda _:layout),memory=NS(stage=lambda _:layout))
        src = StripeRect(0, 128, 128, 16640, 128, 16)
        dst = StripeRect(0, 64, 64, 8448, 128, 16)
        idx = StripeRect(0, 64, 64, 33792, 512, 64)
        for backward in (False, True):
            fixture.aie.dma_bd.reset_mock()
            fixture.aiex.npu_sync.reset_mock()
            class Port(str):
                type = NS(element_type='ui8')
            done = []
            ports=tuple(map(Port,('source','indices','result')))
            # The resident wave derives runtime ports from the enclosing
            # runtime_sequence in production; the probe declares them directly.
            dma=ProgramDma(); dma.resident_sequence_arguments=ports
            emit_stripe_dma(arr,placement,dma,dst if backward else src,src if backward else dst,
                            idx,ports,(lambda y:y//2+1) if backward else (lambda y:2*(y+1)),
                            backward=backward,complete=done.append)
            self.assertEqual(len(done),1)
            self.assertEqual(len(done[0]),7 if backward else 6)
            self.assertEqual(fixture.aiex.npu_sync.call_count,1)
            external = [(call.args[0],call.kwargs['len']) for call in fixture.aie.dma_bd.call_args_list
                        if call.args[0] in ('source','indices','result')]
            self.assertCountEqual(external,[('source',64*64*16),('indices',64*64*64),('result',128*128*16)]
                                  if backward else [('source',128*128*16),('indices',64*64*64),('result',64*64*16)])

    def test_oversized_sheet_stages_two_bounded_drains(self):
        from types import SimpleNamespace as NS
        import test_dma_program as dma_test
        from dma_program import ProgramDma
        from max_pool_stripe_dma import emit_stripe_dma
        from max_pool_stripe_transport import StripeRect

        fixture = dma_test.DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        shim, mem, core_tile = [dma_test.tile(r) for r in (0,1,2)]
        arr = NS(shims=[shim],memory=[NS(tile=mem,arena='mem',locks=tuple(range(14)))],
                 cores=[[NS(tile=core_tile,arena='core',locks=tuple(range(7)))]])
        layout = NS(frame=lambda _: NS(frame=NS(frame_bytes=327680),slot_offset=lambda _:0))
        placement = NS(core=NS(stage=lambda _:layout),memory=NS(stage=lambda _:layout))
        # A 128x64 sheet cannot fit, but 64 rows can. The worker continues
        # across the drain without recomputing any input or output row.
        src=StripeRect(0,128,64,8448,128,16)
        idx=StripeRect(0,128,64,33792,512,64)
        done=[]
        # The resident wave is constructed (never launched) on this path; the
        # probe declares the runtime ports instead of a runtime_sequence point.
        args=('in','ix','out'); dma=ProgramDma(); dma.resident_sequence_arguments=args
        emit_stripe_dma(arr,placement,dma,src,src,idx,args,lambda y:y+1,
                        backward=False,complete=done.append)
        self.assertEqual(fixture.aiex.dma_await_task.call_count,2)
        self.assertEqual(len(done[0]),4)
        frames=fixture.aie.dma_bd.call_args_list
        self.assertEqual([(c.args[0],c.kwargs['len'],c.kwargs['offset']) for c in frames if c.args[0] in ('ix','out')],
                         [('out',65536,0),('ix',262144,0),('out',65536,64*8448),('ix',262144,64*33792)])

    def test_workers_partition_sheets_over_columns(self):
        import test_dma_program  # noqa: F401 (pure design-module import path)
        from max_pool_stripe import stripe_workers
        from max_pool_stripe_dma import worker_schedule
        for slabs in (1,3,4,8,13):
            for batch in (1,2,4,6,8,32):
                for affine in (False,True):
                    workers=stripe_workers(slabs,batch,affine)
                    self.assertLessEqual(len(workers),8)
                    load=max(len(s)*len(b) for s,b in workers)
                    grids=[(1,min(batch,8))] if affine else [
                        (ws,min(batch,8//ws)) for ws in range(1,min(slabs,8)+1)]
                    self.assertEqual(load,min(-(-slabs//ws)*-(-batch//wb) for ws,wb in grids))
                    if affine:
                        self.assertEqual(len(workers),min(8,batch))
                    owned=sorted((s,b) for ss,bb in workers for s in ss for b in bb)
                    self.assertEqual(owned,[(s,b) for s in range(slabs) for b in range(batch)])
                    if affine:
                        self.assertTrue(all(len(s)==slabs for s,_ in workers))
                    for limit in (1,3,64):
                        seen=[]
                        for t,j,items in worker_schedule(workers,limit):
                            self.assertEqual(len({w for w,*_ in items}),len(items))
                            for w,slab,first,count in items:
                                s,b=workers[w]
                                self.assertEqual(slab,s[t])
                                self.assertTrue(1<=count<=limit and b.start<=first and first+count<=b.stop)
                                seen+=[(slab,first+i) for i in range(count)]
                        self.assertEqual(sorted(seen),owned)
        # VGG pool 1: 8 slabs x B8 runs on all 8 columns, one sheet set each.
        self.assertEqual(len(stripe_workers(8,8,False)),8)
        self.assertEqual(len(stripe_workers(8,4,True)),4)

    def test_columns_emit_disjoint_sheets(self):
        from types import SimpleNamespace as NS
        import test_dma_program as dma_test
        from dma_program import ProgramDma
        from max_pool_stripe import stripe_workers
        from max_pool_stripe_dma import emit_stripe_dma
        from max_pool_stripe_transport import StripeRect

        fixture = dma_test.DmaProgramTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        def tile(col,row):
            return NS(col=NS(value=col),row=NS(value=row))
        arr = NS(shims=[tile(c,0) for c in range(8)],
                 memory=[NS(tile=tile(c,1),arena='mem',locks=tuple(range(12))) for c in range(8)],
                 cores=[[NS(tile=tile(c,r+2),arena='core',locks=tuple(range(7))) for r in range(4)] for c in range(8)])
        layout = NS(frame=lambda name: NS(frame=NS(frame_bytes=327680),
                    slot_offset=lambda slot: {'in':0,'indices':4096,'out':12288}[name]))
        placement = NS(core=NS(stage=lambda _:layout),memory=NS(stage=lambda _:layout))
        slabs,batch=4,4
        def rects(slab,item,backward):
            # Production bases: slab planes apart, batch items one pitch apart.
            def rect(h,w,pitch,pixel,element):
                return StripeRect(slab*(1<<22)+item*(h+2)*pitch,h,w,pitch,pixel,element)
            src,dst,idx=rect(16,16,2048,128,16),rect(8,8,1024,128,16),rect(8,8,4096,512,64)
            return (dst,src,idx) if backward else (src,dst,idx)
        for backward in (False,True):
            fixture.aie.dma_bd.reset_mock()
            class Port(str):
                type = NS(element_type='ui8')
            ports=tuple(map(Port,('source','indices','result')))
            dma=ProgramDma(); dma.resident_sequence_arguments=ports
            sheets=[rects(s,b,backward) for s in range(slabs) for b in range(batch)]
            workers=stripe_workers(slabs,batch,False)
            self.assertEqual(len(workers),8)
            done=[]
            emit_stripe_dma(arr,placement,dma,*sheets[0],ports,
                            (lambda y:y//2+1) if backward else (lambda y:2*(y+1)),
                            backward=backward,complete=done.append,sheets=sheets,batch=batch,workers=workers)
            self.assertEqual(len(done),1)
            # Every sheet's ingress and egress is transferred exactly once.
            def expand(port,rows):
                bases=[]
                for call in fixture.aie.dma_bd.call_args_list:
                    if call.args[0]!=port:
                        continue
                    dims=call.kwargs.get('dimensions') or []
                    count,step=(dims[0] if len(dims)==4 else (1,0))
                    bases+=[call.kwargs['offset']+i*step for i in range(count)]
                return sorted(bases)
            src_port,dst_port=('result','source') if backward else ('source','result')
            self.assertEqual(expand('source',None),sorted(s[0].base for s in sheets))
            self.assertEqual(expand('result',None),sorted(s[1].base for s in sheets))
            if backward:
                self.assertEqual(expand('indices',None),sorted(s[2].base for s in sheets))

    def test_forward_and_inverse_rows(self):
        import numpy as np
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'pool.cc'
            library = Path(tmp) / 'pool.so'
            source.write_text(r'''
#include "max_pool_stripe_kernel.cc"
#include "../_native/max_pool_stripe_plan.h"
#include <initializer_list>
using namespace max_pool_stripe;
extern "C" bool check_affine_pool_tie() {
  alignas(64) uint8_t state[32768] = {}, coefficient[bn_affine_packet::half_bytes] = {};
  uint16_t first[] = {0x3f81, 0x3f80, 0x3f80, 0x4000};
  uint16_t second[] = {0x4000, 0x4000, 0x4040, 0x4040};
  auto* scales = reinterpret_cast<uint16_t*>(coefficient);
  auto* shifts = reinterpret_cast<uint32_t*>(coefficient + bn_affine_packet::shift_bytes);
  for (int lane=0;lane<2;++lane) {
    const auto i=bn_affine_packet::coefficient_word(lane);
    scales[i]=0xbe00;  // -0.125
    shifts[i]=0x40000000;  // 2.0
  }
  uint16_t values[2] = {};
  int64_t indices[2] = {};
  max_pool_stripe_init(state,2,2,1,1,2,2,2,2,0,0,1,1,8,2,2);
  max_pool_stripe_push_affine(state,first,coefficient,0);
  max_pool_stripe_push_affine(state,second,coefficient,0);
  max_pool_stripe_forward(state,0,values,indices);
  // Lane 0 ties after BF16 rounding, so the first pixel still wins.
  // Lane 1's negative scale reverses the input ordering.
  return values[0]==0x3ff0 && values[1]==0x3ff0 && indices[0]==0 && indices[1]==0;
}
extern "C" bool check_empty_classifier() {
  for(int64_t h=1;h<=8;++h)for(int64_t w=1;w<=8;++w)
    for(int64_t k=1;k<=4;++k)for(int64_t s=1;s<=4;++s)
      for(int64_t p=0;p<=k/2;++p)for(int64_t d=1;d<=4;++d)for(bool ceil:{false,true}) {
        Axis y{h,0,k,s,p,d},x{w,0,k,s,p,d};
        y.output=output_size(y,ceil);x.output=output_size(x,ceil);
        if(y.output<=0 || x.output<=0)continue;
        auto expected=EmptyCoverage::None;
        for(int64_t oy=0;oy<y.output;++oy)for(int64_t ox=0;ox<x.output;++ox) {
          if(!empty_window(y,x,oy,ox))continue;
          if(!valid_backward_index(nominal_index(y,x,oy,ox),h*w))expected=EmptyCoverage::OutsidePlane;
          else if(expected==EmptyCoverage::None)expected=EmptyCoverage::WithinPlane;
        }
        if(empty_coverage(y,x)!=expected)return false;
      }
  return true;
}
extern "C" bool fits(int64_t h,int64_t w,int64_t k,int64_t s,int64_t p,int64_t d,bool backward) {
  Axis y{h,0,k,s,p,d},x{w,0,k,s,p,1};
  y.output=output_size(y,false); x.output=output_size(x,false);
  return max_pool_plan::fits({1,64,y,x,backward});
}
extern "C" bool tall_many_channels_fit(bool backward) {
  return max_pool_plan::fits({1,4224,{1024,512,2,2,0,1},{2,1,2,2,0,1},backward});
}
extern "C" int empty_index_case(const uint16_t* grad,const int64_t* indices,uint16_t* dx) {
  Axis y{7,7,1,1,0,1},x{1,1,2,1,1,2};
  for(int64_t oy=0;oy<y.output;++oy)
    if(!valid_backward_index(indices[oy],y.input*x.input))return 1;
  for(int64_t iy=0;iy<y.input;++iy) {
    EmptyContribution map[7];
    int64_t n=0;
    for(int64_t oy=0;oy<y.output;++oy) {
      EmptyContribution item;
      if(empty_contribution(y,x,oy,0,item) && item.destination==iy)map[n++]=item;
    }
    dx[iy]=backward_with_empty(y,x,iy,0,map,n,[&](int64_t ord) {
      return Maximum{grad[ord],indices[ord]};
    });
  }
  return 0;
}
extern "C" void pool(const int64_t* p,const uint16_t* x,uint16_t* v,int64_t* i,
                     const uint16_t* g,uint16_t* dx,int64_t* shape) {
  Axis y{p[0],0,p[2],p[4],p[6],p[8]};
  Axis z{p[1],0,p[3],p[5],p[7],p[9]};
  const auto lanes=p[10];
  shape[0]=y.output=output_size(y,p[11]);
  shape[1]=z.output=output_size(z,p[11]);
  for(int64_t oy=0;oy<y.output;++oy)
    forward_row(y,z,oy,lanes,[&](auto r){return x+r*z.input*lanes;},
        v+oy*z.output*lanes,i+oy*z.output*lanes);
  if(g)for(int64_t iy=0;iy<y.input;++iy)
    backward_row(y,z,iy,lanes,[&](auto r){return g+r*z.output*lanes;},
        [&](auto r){return i+r*z.output*lanes;},dx+iy*z.input*lanes);
}
extern "C" void worker(const int64_t* p,const uint16_t* x,uint16_t* v,int64_t* i,
                       const uint16_t* g,uint16_t* dx,int64_t* shape) {
  Axis y{p[0],0,p[2],p[4],p[6],p[8]};
  Axis z{p[1],0,p[3],p[5],p[7],p[9]};
  const auto lanes=p[10];
  shape[0]=y.output=output_size(y,p[11]);
  shape[1]=z.output=output_size(z,p[11]);
  alignas(8) uint8_t storage[carry_bytes];
  for(bool backward : {false,true}) {
    const int mode=backward ? 1 : (p[12]==4 ? 4 : 0);
    if (p[12]>=0 && p[12]!=mode) continue;
    max_pool_stripe_init(storage,y.input,z.input,y.output,z.output,y.kernel,z.kernel,
        y.stride,z.stride,y.padding,z.padding,y.dilation,z.dilation,mode,lanes,lanes);
    int64_t next=0;
    walk_stripe(y,backward,[&](int64_t) {
      if(backward)max_pool_stripe_push_backward(storage,
          reinterpret_cast<const uint32_t*>(g+next*z.output*lanes),
          reinterpret_cast<const uint32_t*>(i+next*z.output*lanes));
      else max_pool_stripe_push_forward(storage,reinterpret_cast<const uint32_t*>(x+next*z.input*lanes));
      ++next;
    },[&](int64_t row,int64_t) {
      if(backward)max_pool_stripe_backward(storage,row,dx+row*z.input*lanes);
      else max_pool_stripe_forward(storage,row,v+row*z.output*lanes,i+row*z.output*lanes);
    });
  }
}
extern "C" void sweep(const int64_t* p,const uint16_t* x,uint16_t* v,int64_t* i,
                      const uint16_t* g,uint16_t* dx,int64_t* shape) {
  Axis y{p[0],0,p[2],p[4],p[6],p[8]};
  Axis z{p[1],0,p[3],p[5],p[7],p[9]};
  const auto lanes=p[10];
  shape[0]=y.output=output_size(y,p[11]);
  shape[1]=z.output=output_size(z,p[11]);
  for(int64_t oy=0;oy<y.output;++oy)for(int64_t ox=0;ox<z.output;++ox) {
    Maximum max[32];
    for(int64_t c=0;c<lanes;++c)max[c].index=first_input(y,oy)*z.input+first_input(z,ox);
    for(int64_t ky=0;ky<y.kernel;++ky)for(int64_t kx=0;kx<z.kernel;++kx) {
      auto iy=oy*y.stride-y.padding+ky*y.dilation,ix=ox*z.stride-z.padding+kx*z.dilation;
      const auto* tap=iy<0||iy>=y.input||ix<0||ix>=z.input?nullptr:x+(iy*z.input+ix)*lanes;
      forward_tap(y,z,oy,ox,ky,kx,lanes,tap,max);
    }
    for(int64_t c=0;c<lanes;++c){v[(oy*z.output+ox)*lanes+c]=max[c].value();i[(oy*z.output+ox)*lanes+c]=max[c].index;}
  }
  for(int64_t iy=0;iy<y.input;++iy)for(int64_t ix=0;ix<z.input;++ix) {
    auto* sum=dx+(iy*z.input+ix)*lanes;
    for(int64_t c=0;c<lanes;++c)sum[c]=0;
    for(int64_t oy=first_output(y,iy);oy<output_end(y,iy);++oy)
      for(int64_t ox=first_output(z,ix);ox<output_end(z,ix);++ox) {
        auto at=(oy*z.output+ox)*lanes;
        backward_tap(y,z,iy,ix,oy-first_output(y,iy),ox-first_output(z,ix),lanes,g+at,i+at,sum);
      }
  }
}
''')
            subprocess.run(['g++', '-std=c++17', '-Os', '-shared', '-fPIC', '-I',
                            str(ROOT/'xdna_train/_designs'), str(source), '-o', str(library)], check=True)
            lib = ctypes.CDLL(str(library))
            for pool in (lib.pool, lib.sweep, lib.worker):
                pool.argtypes = [ctypes.c_void_p] * 7
                pool.restype = None
            lib.check_affine_pool_tie.restype = ctypes.c_bool
            self.assertTrue(lib.check_affine_pool_tie())
            lib.check_empty_classifier.restype = ctypes.c_bool
            self.assertTrue(lib.check_empty_classifier())
            lib.fits.argtypes = [ctypes.c_int64] * 6 + [ctypes.c_bool]
            lib.fits.restype = ctypes.c_bool
            lib.tall_many_channels_fit.argtypes = [ctypes.c_bool]
            lib.tall_many_channels_fit.restype = ctypes.c_bool
            self.assertTrue(lib.tall_many_channels_fit(False))
            self.assertTrue(lib.tall_many_channels_fit(True))
            lib.empty_index_case.argtypes = [ctypes.c_void_p]*3
            lib.empty_index_case.restype = ctypes.c_int
            # CPU backward does not check `index < plane_size`. Do not call
            # it with the terminal nominal index. -1 is its defined skip.
            x = torch.arange(7).reshape(1, 1, 7, 1).bfloat16()
            options = ((1,2), (1,1), (0,1), (1,2), False)
            vals, indices = torch.ops.aten.max_pool2d_with_indices(x, *options)
            self.assertEqual(indices.flatten().tolist(), list(range(1,8)))
            self.assertEqual(vals.flatten().tolist(), [-float('inf')]*7)
            g = torch.arange(1,8).bfloat16().reshape_as(vals)
            g_bits = g.view(torch.int16).numpy()
            dx = np.empty(7, dtype=np.int16)
            self.assertEqual(lib.empty_index_case(g_bits.ctypes.data, indices.numpy().ctypes.data, dx.ctypes.data), 1)
            indices.flatten()[-1] = -1
            self.assertEqual(lib.empty_index_case(g_bits.ctypes.data, indices.numpy().ctypes.data, dx.ctypes.data), 0)
            ref = torch.ops.aten.max_pool2d_with_indices_backward(g, x, *options, indices)
            np.testing.assert_array_equal(dx, ref.view(torch.int16).numpy().flatten())
            for backward in (False, True):
                self.assertTrue(lib.fits(128, 128, 2, 2, 0, 1, backward))
                self.assertTrue(lib.fits(112, 112, 3, 2, 1, 1, backward))
                self.assertFalse(lib.fits(129, 4096, 3, 1, 0, 64, backward))
            gen = torch.Generator().manual_seed(92)
            cases = [((7, 9), (2, 2), (2, 2), (0, 0), (1, 1), True),
                     ((9, 13), (3, 3), (2, 2), (1, 1), (1, 1), False),
                     ((11, 15), (4, 3), (1, 3), (2, 1), (2, 2), True),
                     ((9, 7), (3, 2), (1, 1), (0, 0), (1, 2), False),
                     ((5, 5), (3, 3), (1, 1), (0, 0), (1, 1), False)]
            def hwc(t):
                a = t[0].permute(1, 2, 0).contiguous()
                return a.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else a.numpy()
            for ((h, w), k, s, p, d, ceil), lanes in ((case, c) for case in cases for c in (8,32)):
                with self.subTest(shape=(h,w), kernel=k, stride=s, padding=p, dilation=d, ceil=ceil):
                    x = torch.randint(-3, 4, (1, lanes, h, w), generator=gen).bfloat16()
                    x[0, 0, 0, :2] = float('nan')
                    x[0, 1].fill_(-0.0)
                    x[0, 1, :, 1] = 0.0
                    x[0, 2].fill_(-float('inf'))
                    x[0, 3].zero_()
                    x[0, 3, h//2, w//2] = 1
                    v, idx = torch.ops.aten.max_pool2d_with_indices(x, k, s, p, d, ceil)
                    g = torch.randn(v.shape, generator=gen).bfloat16()
                    g[0, 3].fill_(2**-9)
                    g[0, 3, 0, 0] = 1
                    ref = torch.ops.aten.max_pool2d_with_indices_backward(g, x, k, s, p, d, ceil, idx)
                    vals, indices, dx = np.empty_like(hwc(v)), np.empty_like(hwc(idx)), np.empty_like(hwc(x))
                    shape = np.zeros(2, dtype=np.int64)
                    config = np.asarray((h,w,*k,*s,*p,*d,lanes,ceil,-1), dtype=np.int64)
                    operands = (config, hwc(x), vals, indices, hwc(g), dx, shape)
                    for pool in (lib.pool, lib.sweep, lib.worker):
                        pool(*(a.ctypes.data for a in operands))
                        np.testing.assert_array_equal(shape, v.shape[-2:])
                        np.testing.assert_array_equal(vals, hwc(v))
                        np.testing.assert_array_equal(indices, hwc(idx))
                        np.testing.assert_array_equal(dx, hwc(ref))
            from max_pool_stripe import stripe_lane_count
            x = torch.randint(-5, 6, (1,512,16,16), generator=gen).bfloat16()
            x[:, :, 0, :2] = float('nan')
            x[:, :, 2:4, :2] = -float('inf')
            x[:, :, 4:6, :2] = 1
            v, idx = torch.ops.aten.max_pool2d_with_indices(x, 2, 2, 0, 1, False)
            g = torch.randn(v.shape, generator=gen).bfloat16()
            ref = torch.ops.aten.max_pool2d_with_indices_backward(g, x, 2, 2, 0, 1, False, idx)
            # Reassemble forward's saved indices before running backward,
            # whose production slabs can have a different width.
            saved = np.empty_like(hwc(idx))
            for backward in (False, True):
                lanes = stripe_lane_count(16,16,8,8,2,2,1,backward,(128,128,128))
                for c0 in range(0,512,lanes):
                    sl = slice(c0,c0+lanes)
                    vals, indices, dx = np.empty_like(hwc(v[:,sl])), np.empty_like(hwc(idx[:,sl])), np.empty_like(hwc(x[:,sl]))
                    config = np.asarray((16,16,2,2,2,2,0,0,1,1,lanes,0,backward), dtype=np.int64)
                    operands = (config, hwc(x[:,sl]), vals, indices, hwc(g[:,sl]), dx, np.zeros(2,dtype=np.int64))
                    if backward: indices[:] = saved[...,sl]
                    lib.worker(*(a.ctypes.data for a in operands))
                    if backward: np.testing.assert_array_equal(dx, hwc(ref[:,sl]))
                    else:
                        np.testing.assert_array_equal(vals, hwc(v[:,sl]))
                        np.testing.assert_array_equal(indices, hwc(idx[:,sl]))
                        saved[...,sl] = indices
                        # Compact feeder streams [row, lane, x], not pixel-major rows.
                        config[12]=4
                        compact=np.ascontiguousarray(hwc(x[:,sl]).transpose(0,2,1))
                        operands=(config,compact,*operands[2:])
                        lib.worker(*(a.ctypes.data for a in operands))
                        np.testing.assert_array_equal(vals,hwc(v[:,sl]))
                        np.testing.assert_array_equal(indices,saved[...,sl])
