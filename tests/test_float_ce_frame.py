"""Focused CPU oracle for the device Float CE frame (no XDNA backend)."""
from pathlib import Path
import ctypes
import struct
import subprocess
import tempfile
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
def bits(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def value(x): return struct.unpack('<f', struct.pack('<I', x))[0]
def put64(frame, offset, value):
    value &= (1 << 64) - 1
    frame[offset], frame[offset + 1] = value & 0xffffffff, value >> 32

class FloatCEFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        source = Path(cls.tmp.name) / 'frame.cc'
        binary = Path(cls.tmp.name) / 'frame.so'
        source.write_text(r'''
#define XDNA_FLOAT_LOSS_SHARED __attribute__((noinline))
#include "float_ce_frame.h"
#include "float_ce_plan.h"
#include "float_ce_nll_sideband.h"
#include <algorithm>
extern "C" void frame(const unsigned* i,unsigned* o){float_ce_frame::evaluate(i,o);}
// Host model only: the first and second passes read original logits; the
// emit pass reads a row cache iff the stream can actually reserve one in L1.
extern "C" unsigned stream(const unsigned* x,unsigned* out,unsigned n) {
  using namespace float_ce_frame;
  const auto plan=float_ce_plan::log_softmax_geometry(1,n,false);
  LogSoftmaxCarry carry;
  unsigned cache[float_ce_plan::row_cache_bytes/sizeof(unsigned)];
  for(const auto op:log_softmax_ops) {
    if(op==RowOp::Normalize)carry.finish(false);
    for(unsigned first=0;first<n;first+=values) {
      auto load=[&](unsigned i) {
        auto index=first+i;
        if(op==RowOp::Normalize && plan.cached())return cache[index];
        const auto v=x[index];
        if(op==RowOp::SumExp && plan.cached())cache[index]=v;
        return v;
      };
      apply_row_op(op,carry,std::min(values,n-first),load,[&](unsigned i,unsigned value){out[first+i]=value;});
    }
  }
  return plan.reads();
}
extern "C" void bounded_nll(const int64_t* labels,const unsigned* logits,const unsigned* weights,
    unsigned* output,unsigned* finals,unsigned rows,unsigned classes,int64_t ignore,unsigned reduction) {
  using namespace float_ce_nll;
  std::vector<Record> sideband;
  for(unsigned r=0;r<rows;++r) {
    auto hit=make(r,labels[r],ignore,classes);
    hit.logit=logits[r];sideband.push_back(hit);
  }
  const uint32_t cap=float_ce_plan::NllWeightLookup::tile_weights;
  for(unsigned first=0;first<classes;first+=cap)
    for(auto& entry:sideband)join(entry,weights+first,first,std::min(cap,classes-first));
  FloatCarry state;
  for(const auto& entry:sideband)output[entry.row]=state.visit(entry,reduction);
  finals[0]=state.finish(reduction);finals[1]=state.total;finals[2]=state.error;
}
extern "C" void indexed_nll_oracle(const int64_t* labels,const unsigned* logits,const unsigned* weights,
    unsigned* output,unsigned* counts,unsigned rows,unsigned classes,int64_t ignore) {
  using namespace float_ce_nll;
  std::vector<Record> indexed;
  for(unsigned r=0;r<rows;++r) {
    auto hit=make(r,labels[r],ignore,classes);
    hit.logit=logits[r];indexed.push_back(hit);
  }
  // CPU emulation of independently replenished bounded FIFOs. A run can
  // leave either input loaded and paused across arbitrarily many refills.
  const auto sort=[&](bool by_row) {
    auto part=std::vector<Record>(rows);
    for(size_t run=1;run<rows;run*=2) {
      for(size_t first=0;first<rows;first+=2*run) {
        size_t mid=std::min(size_t(rows),first+run), last=std::min(size_t(rows),mid+run);
        size_t a=first,b=mid,o=first;
        while(o<last) {
          size_t na=std::min<size_t>(11-a%11,mid-a),nb=std::min<size_t>(11-b%11,last-b);
          auto p=merge_block(indexed.data()+a,na,a+na==mid,indexed.data()+b,nb,b+nb==last,
                             part.data()+o,std::min<size_t>(7-o%7,last-o),by_row);
          if(!p.output)__builtin_trap();
          a+=p.left;b+=p.right;o+=p.output;
        }
      }
      indexed.swap(part);
    }
  };
  sort(false);
  unsigned next=0;
  WeightCursor cursor;
  for(auto& hit:indexed)cursor.visit(hit,[&](){return weights[next++];});
  sort(true);
  for(const auto& hit:indexed)output[hit.row]=hit.weight;
  counts[0]=next;
}
''')
        subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC', '-I', str(ROOT / 'xdna_train/_designs'),
                        '-I', str(ROOT / 'xdna_train/_native'), '-Wno-deprecated-declarations',
                        str(source), str(ROOT/'xdna_train/_designs/float_ce_kernel.cc'), '-o', str(binary)], check=True)
        lib = ctypes.CDLL(str(binary))
        cls.frame = lib.frame
        cls.frame.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
        cls.stream = lib.stream
        cls.stream.argtypes = cls.frame.argtypes + [ctypes.c_uint]
        cls.stream.restype = ctypes.c_uint
        cls.rows = lib.float_ce_log_rows
        cls.rows.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_uint]*4
        cls.begin,cls.step,cls.finish=(getattr(lib, 'float_ce_sweep_'+op) for op in ('begin','step','finish'))
        cls.begin.argtypes=[ctypes.c_void_p]*2+[ctypes.c_uint]
        cls.step.argtypes=[ctypes.c_void_p]*3+[ctypes.c_uint]*4
        cls.finish.argtypes=[ctypes.c_void_p]*2+[ctypes.c_uint]*2
        cls.subtract=lib.float_ce_sweep_subtract
        cls.subtract.argtypes=[ctypes.c_void_p]*3+[ctypes.c_uint]*2
        cls.bounded_nll=lib.bounded_nll
        cls.bounded_nll.argtypes=[ctypes.c_void_p]*5+[ctypes.c_uint]*2+[ctypes.c_int64,ctypes.c_uint]
        cls.indexed_nll=lib.indexed_nll_oracle
        cls.indexed_nll.argtypes=[ctypes.c_void_p]*5+[ctypes.c_uint]*2+[ctypes.c_int64]
        cls.nll_reset=lib.float_ce_nll_reset
        cls.nll_reset.argtypes=[ctypes.c_void_p]
        cls.nll_stream=lib.float_ce_nll_rows_step
        cls.nll_stream.argtypes=[ctypes.c_void_p]*6+[ctypes.c_uint32]*6
        cls.nll_end=lib.float_ce_nll_end
        cls.nll_end.argtypes=[ctypes.c_void_p]*2
        cls.index_finish=lib.float_ce_nll_index_finish
        cls.index_finish.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint32]*3
        cls.index_weight=lib.float_ce_nll_index_weight
        cls.index_weight.argtypes=[ctypes.c_void_p]*3+[ctypes.c_uint32]*2
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def invoke(self, inp):
        out = (ctypes.c_uint32 * 256)()
        self.frame(inp, out)
        return out
    def test_softmax_and_backward(self):
        for count in (3, 64, 128):
            x = torch.linspace(-2, 2, count)
            grad = torch.linspace(-1, 1, count)
            inp = (ctypes.c_uint32 * 1024)(); inp[1] = count
            for i in range(count): inp[64 + i] = bits(x[i].item())
            out = self.invoke(inp)
            expected = torch.log_softmax(x, 0)
            torch.testing.assert_close(torch.tensor([value(out[i]) for i in range(count)]), expected, rtol=2e-6, atol=2e-6)
            inp[0] = 1
            for i in range(count): inp[64+i], inp[192+i] = bits(grad[i].item()), bits(expected[i].item())
            out = self.invoke(inp)
            want = grad - expected.exp() * grad.sum()
            torch.testing.assert_close(torch.tensor([value(out[i]) for i in range(count)]), want, rtol=2e-5, atol=2e-6)
    def test_streamed_log_softmax_passes(self):
        for count, reads in ((128, 2), (129, 2), (4096, 2), (4097, 3), (16385, 3)):
            # Repeated distinct binary-exact logits keep the reference sum
            # well behaved without testing a special constant-logit path.
            x = torch.tensor([(i % 29 - 14) / 32 for i in range(count)])
            inp = (ctypes.c_uint32 * count)(*map(bits, x.tolist()))
            out = (ctypes.c_uint32 * count)()
            self.assertEqual(self.stream(inp, out, count), reads)
            expected = torch.log_softmax(x, 0)
            torch.testing.assert_close(torch.tensor([value(v) for v in out]), expected, rtol=2e-6, atol=2e-6)
            if count <= 128:
                frame = (ctypes.c_uint32 * 1024)()
                frame[1] = count
                frame[64:64+count] = inp[:]
                self.assertEqual(out[:], self.invoke(frame)[:count])
    def test_device_rows_kernel(self):
        for rows, classes in ((7, 37),(1,1001)):
            x=torch.arange(rows*classes,dtype=torch.float32).reshape(rows,classes).remainder(29)/32
            inp=(ctypes.c_uint32 * x.numel())(*map(bits,x.flatten().tolist()))
            out=(ctypes.c_uint32 * x.numel())()
            self.rows(inp,inp,out,rows,classes,0,0)
            for r in range(rows):
                want=(ctypes.c_uint32 * classes)()
                src=(ctypes.c_uint32 * classes)(*inp[r*classes:(r+1)*classes])
                self.stream(src,want,classes)
                self.assertEqual(out[r*classes:(r+1)*classes],want[:])
    def test_raster_log_softmax_preserves_canonical_bits(self):
        channels,spatial,rows=18,7,3
        n=channels*spatial
        logical=[0x3c00+((j*59+j//5)%511) for j in range(rows*n)]
        raster=[logical[r*n+c*spatial+p] for r in range(rows) for p in range(spatial) for c in range(channels)]
        word=ctypes.c_uint16*(rows*n)
        src,packed,out,want=word(*logical),word(*raster),word(),word()
        self.rows(src,src,want,rows,n,1,0)
        self.rows(packed,packed,out,rows,n,1|(channels<<1),0)
        self.assertEqual(out[:],want[:])

    def test_device_sweeps_cross_frame_boundaries(self):
        rows,classes=3,16385
        total=rows*classes
        x=(ctypes.c_uint32*total)(*(bits((i%29-14)/32) for i in range(total)))
        z=(ctypes.c_uint32*total)()
        stats=(ctypes.c_uint32*(rows*2))(*([0x7f81]* (rows*2)))
        carry=(ctypes.c_uint32*8)()
        for phase in range(3):
            for at in range(0,total,1024):
                count=min(1024,total-at)
                j=0
                while j<count:
                    r,pos=divmod(at+j,classes)
                    stat=ctypes.byref(stats,8*r)
                    if pos==0:self.begin(carry,stat,phase)
                    n=min(count-j,classes-pos)
                    self.step(ctypes.byref(x,at*4),carry,ctypes.byref(z,at*4),j,n,phase,0)
                    if pos+n==classes and phase!=2:self.finish(carry,stat,phase,0)
                    j+=n
        ref=(ctypes.c_uint32*classes)()
        for r in range(rows):
            src=(ctypes.c_uint32*classes)(*x[r*classes:(r+1)*classes])
            self.stream(src,ref,classes)
            self.assertEqual(z[r*classes:(r+1)*classes],ref[:])
    def test_device_oversized_backward_keeps_scaled_exp_in_fp32(self):
        for bf16,count in ((0,16385),(1,16386)):
            element=2 if bf16 else 4
            ty=ctypes.c_uint16 if bf16 else ctypes.c_uint32
            def encoded(v): return bits(v)>>(16 if bf16 else 0)
            grad=(ty*count)(*(encoded((i%11-4)/16) for i in range(count)))
            saved=(ty*count)(*(encoded(-9+(i%13)/64) for i in range(count)))
            ref=(ty*count)()
            self.rows(grad,saved,ref,1,count,bf16,1)
            out=(ty*count)(); tmp=(ctypes.c_uint32*count)()
            stats=(ctypes.c_uint32*2)(); carry=(ctypes.c_uint32*8)()
            self.begin(carry,stats,3)
            for j in range(0,count,1024):
                self.step(ctypes.byref(grad,j*element),carry,tmp,0,min(1024,count-j),3,bf16)
            self.finish(carry,stats,3,bf16)
            self.begin(carry,stats,4)
            for j in range(0,count,1024):
                n=min(1024,count-j)
                self.step(ctypes.byref(saved,j*element),carry,ctypes.byref(tmp,j*4),0,n,4,bf16)
                self.subtract(ctypes.byref(grad,j*element),ctypes.byref(tmp,j*4),ctypes.byref(out,j*element),n,bf16)
            self.assertEqual(out[:],ref[:])
    def test_bounded_nll_sideband_preserves_original_order(self):
        classes=4097
        ignore=-(1<<61)+7
        labels=[4096, 17, 4096, ignore, -1, 1<<61, 4097, 17, 4096]
        values=[-1e8,-1.,1e8,-2.,3.,4.,5.,-1.,-1.]
        weights=(ctypes.c_uint32*classes)(*([bits(1.)]*classes))
        encoded=(ctypes.c_uint32*len(labels))(*map(bits,values))
        target=(ctypes.c_int64*len(labels))(*labels)
        for red in (0,1,2):
            result=(ctypes.c_uint32*len(labels))(); finals=(ctypes.c_uint32*3)()
            self.bounded_nll(target,encoded,weights,result,finals,len(labels),classes,ignore,red)
            carry=total=error=0
            for r,(label,logit) in enumerate(zip(labels,values)):
                # Compress the validated class to a one-element old frame;
                # ignore and invalid paths still pass exact int64 targets.
                original=(ctypes.c_uint32*1024)()
                original[0],original[1],original[2]=2,1,red
                original[5],original[6],original[7],original[12]=carry,total,4+int(r==0)+2*int(r==len(labels)-1),error
                original[64],original[320]=bits(logit),bits(1.)
                put64(original,8,0 if 0<=label<classes else label)
                put64(original,10,ignore)
                ref=self.invoke(original)
                if red==0:self.assertEqual(result[r],ref[0])
                carry,total,error=ref[128:131]
            self.assertEqual(finals[:],[carry,total,error])
    def test_indexed_sideband_oracle_skew_and_reverse(self):
        classes=16385
        ignore=-(1<<61)+7
        weights=(ctypes.c_uint32*classes)(*(i+1 for i in range(classes)))
        for labels in ([1]*8193, [0]*8193, list(range(classes-1,-1,-1))+[ignore,-1,classes]):
            count=len(labels)
            inputs=(ctypes.c_int64*count)(*labels)
            data=(ctypes.c_uint32*count)()
            output=(ctypes.c_uint32*count)()
            reads=(ctypes.c_uint32*1)()
            self.indexed_nll(inputs,data,weights,output,reads,count,classes,ignore)
            self.assertEqual(output[:],[i+1 if 0<=i<classes else 0 for i in labels])
            self.assertEqual(reads[0],max(i for i in labels if 0<=i<classes)+1)
    def test_index_weight_worker_only_reads_valid_labels(self):
        class Record(ctypes.Structure):
            _fields_=[('label',ctypes.c_int64),('row',ctypes.c_uint32),('logit',ctypes.c_uint32),
                      ('weight',ctypes.c_uint32),('flags',ctypes.c_uint32)]
        self.assertEqual(ctypes.sizeof(Record),24)
        source=(Record*4)(Record(9821,3,bits(-0.),0,0),Record(9821,9,bits(1.),0,0),
                          Record(-(1<<63),1,0,0,1),Record((1<<63)-1,2,0,0,2))
        target=(Record*4)()
        weights=(ctypes.c_uint32*2)(bits(0.),0x7fa12340)
        for n in range(4):
            self.index_weight(source,weights if n<2 else None,target,n,9820)
            self.assertEqual((target[n].label,target[n].row,target[n].logit),
                             (source[n].label,source[n].row,source[n].logit))
        self.assertEqual([r.weight for r in target],[0x7fa12340,0x7fa12340,0,0])
        self.assertEqual([r.flags for r in target],[4,4,1,2])

    def test_indexed_finish_matches_fitted_weighted_rows_bitwise(self):
        class Record(ctypes.Structure):
            _fields_=[('label',ctypes.c_int64),('row',ctypes.c_uint32),('logit',ctypes.c_uint32),
                      ('weight',ctypes.c_uint32),('flags',ctypes.c_uint32)]
        labels=(ctypes.c_int64*5)(0,-100,5,0,0)
        data=(ctypes.c_uint32*5)(bits(-0.),bits(-1.),bits(-2.),bits(-3.),0x7fc12345)
        params=(ctypes.c_uint32*3)(0,0,bits(0.625))
        records=(Record*5)(*(Record(t,i,data[i],params[2],1 if t==-100 else 2 if t else 4)
                            for i,t in enumerate(labels)))
        for red in (0,1,2):
            states=[(ctypes.c_uint32*16)() for _ in range(2)]
            outputs=[(ctypes.c_uint32*5)() for _ in range(2)]
            work=(ctypes.c_uint32*1280)()
            finals=[(ctypes.c_uint32*3)() for _ in range(2)]
            self.nll_stream(data,labels,params,outputs[0],states[0],work,5,1,5,4|red,(-100)&0xffffffff,0xffffffff)
            self.index_finish(records,outputs[1],states[1],None,5,5,red)
            for state,final in zip(states,finals):self.nll_end(state,final)
            self.assertEqual(list(finals[0]),list(finals[1]))
            self.assertEqual(list(outputs[0]),list(outputs[1]))

    def test_device_nll_rows_torch(self):
        ignore=-(1<<63)
        rows,classes=37,18
        target=torch.tensor([ignore if i%7==0 else i%classes for i in range(rows)])
        labels=(ctypes.c_int64*rows)(*target.tolist())
        for bf16,weighted in ((False,False),(False,True),(True,False)):
            x=-(torch.arange(rows*classes).reshape(rows,classes)%23).float()/16
            weights=torch.arange(1,classes+1).float()/8 if weighted else None
            if bf16:x=x.bfloat16()
            ty=ctypes.c_uint16 if bf16 else ctypes.c_uint32
            elem=ctypes.sizeof(ty)
            def word(v):return bits(v)>>(16 if bf16 else 0)
            def decode(buf,shape):
                return torch.tensor([value(v<<(16 if bf16 else 0)) for v in buf],dtype=x.dtype).reshape(shape)
            data=(ty*x.numel())(*map(word,x.flatten().float().tolist()))
            flags=8*bf16+4*weighted
            for red in ((1,2) if bf16 else (0,1,2)):
                state=(ctypes.c_uint32*16)(); work=(ctypes.c_uint32*1280)()
                params=(ctypes.c_uint32*(classes+2))()
                if weighted:params[2:]=list(map(bits,weights.tolist()))
                out=(ty*rows)(); final=(ctypes.c_uint32*3)()
                self.nll_reset(state)
                hi,lo=ignore>>32&0xffffffff,ignore&0xffffffff
                for start in range(0,rows,5):
                    self.nll_stream(ctypes.byref(data,start*classes*elem),ctypes.byref(labels,start*8),params,
                        ctypes.byref(out,start*elem),state,work,min(5,rows-start),classes,rows,flags+red,lo,hi)
                self.nll_end(state,final)
                expected,total=torch.ops.aten.nll_loss_forward(x,target,weights,red,ignore)
                got=decode(out,(rows,)) if not red else decode(final[:1],())
                torch.testing.assert_close(got,expected,rtol=0,atol=0)
                torch.testing.assert_close(decode(final[1:2],()),total,rtol=0,atol=0)
                self.assertEqual(final[2],0)
                g=torch.ones_like(expected)
                data_grad=(ty*g.numel())(*map(word,g.flatten().float().tolist()))
                params[0]=word(1.)
                params[1]=word(total.item())
                dx=(ty*x.numel())(); self.nll_reset(state)
                for start in range(0,rows,5):
                    self.nll_stream(ctypes.byref(data_grad,0 if red else start*elem),ctypes.byref(labels,start*8),params,
                        ctypes.byref(dx,start*classes*elem),state,work,min(5,rows-start),classes,rows,flags+red+16,lo,hi)
                want_dx=torch.ops.aten.nll_loss_backward(g,x,target,weights,red,ignore,total)
                torch.testing.assert_close(decode(dx,x.shape),want_dx,rtol=0,atol=0)

    def test_nll_ignore_compares_full_signed_target_before_bounds(self):
        for ignore, invalid in ((-(1<<63),-(1<<63)+1),(1<<53,(1<<53)+1)):
            for mode in (2,3):
                f=(ctypes.c_uint32*1024)()
                f[0],f[1],f[7]=mode,3,3
                put64(f,10,ignore)
                put64(f,8,ignore)
                self.assertEqual(self.invoke(f)[130],0)
                put64(f,8,invalid)
                self.assertEqual(self.invoke(f)[130],1)
    def test_nll_weight_ignore_and_invalid(self):
        x = torch.log_softmax(torch.tensor([[1.,2.,3.],[2.,1.,-1.],[0.,1.,2.]]), 1)
        labels = [1,-100,2]; weight = torch.tensor([1.,2.,3.])
        for reduction in (0,1,2):
            carry=weight_sum=error=0; losses=[]
            for row,label in enumerate(labels):
                inp=(ctypes.c_uint32*1024)(); inp[0]=2; inp[1]=3; inp[2]=reduction
                inp[5]=carry; inp[6]=weight_sum; inp[7]=4 | (1 if row==0 else 0) | (2 if row==2 else 0); inp[12]=error
                put64(inp,8,label); put64(inp,10,-100)
                for i in range(3): inp[64+i]=bits(x[row,i].item()); inp[320+i]=bits(weight[i].item())
                out=self.invoke(inp); carry,weight_sum,error=out[128],out[129],out[130]; losses.append(value(out[0]))
            expected, total=torch.ops.aten.nll_loss_forward(x,torch.tensor(labels),weight,reduction,-100)
            actual=torch.tensor(losses) if reduction==0 else torch.tensor(value(carry))
            torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
            self.assertEqual(value(weight_sum),total.item()); self.assertEqual(error,0)
        inp=(ctypes.c_uint32*1024)(); inp[0]=2;inp[1]=3;inp[7]=3
        put64(inp,8,3); put64(inp,10,-100)
        self.assertEqual(self.invoke(inp)[130],1)
    def test_bf16_original_boundaries(self):
        x=torch.linspace(-2,2,100).to(torch.bfloat16)
        inp=(ctypes.c_uint32*1024)();inp[1]=100;inp[7]=8
        halves=(ctypes.c_uint16*2048).from_buffer(inp)
        for i,v in enumerate(x.float().tolist()):halves[128+i]=bits(v)>>16
        out=self.invoke(inp); out16=(ctypes.c_uint16*512).from_buffer(out)
        actual=torch.tensor([value(int(out16[i])<<16) for i in range(100)]).to(torch.bfloat16)
        expected=torch.log_softmax(x,0)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0.03125)
        # Each row carries BF16 NLL partials and a count, not FP32 joins.
        carry=[0]*8;ignored=0
        labels=[3,57]
        for row,label in enumerate(labels):
            inp=(ctypes.c_uint32*1024)();inp[0]=2;inp[1]=100;inp[2]=1;inp[7]=8|(1 if row==0 else 2)
            inp[14]=row;inp[15]=2;inp[24]=ignored
            for i,v in enumerate(carry):inp[16+i]=v
            put64(inp,8,label);put64(inp,10,-100)
            halves=(ctypes.c_uint16*2048).from_buffer(inp)
            for i,v in enumerate(actual.float().tolist()):halves[128+i]=bits(v)>>16
            out=self.invoke(inp);carry=[out[136+i] for i in range(8)];ignored=out[144]
        got=value(int(out[128])<<16)
        want=torch.nn.functional.nll_loss(expected.repeat(2,1),torch.tensor(labels)).float().item()
        self.assertLessEqual(abs(got-want),0.03125)
        self.assertEqual(value(int(out[129])<<16),2.)
        # Original NLL backward narrows the scalar division before the vector
        # result; log-softmax backward then sums BF16 gradients and narrows.
        inp=(ctypes.c_uint32*1024)();inp[0]=3;inp[1]=100;inp[2]=1;inp[7]=8|3
        inp[4]=bits(1.)>>16;inp[13]=bits(2.)>>16;put64(inp,8,3);put64(inp,10,-100)
        result=self.invoke(inp); grad16=(ctypes.c_uint16*512).from_buffer(result)
        grad=torch.tensor([value(int(grad16[i])<<16) for i in range(100)]).to(torch.bfloat16)
        expected_grad=torch.ops.aten.nll_loss_backward(torch.tensor(1.,dtype=torch.bfloat16),
            expected.unsqueeze(0),torch.tensor([3]),None,1,-100,torch.tensor(2.,dtype=torch.bfloat16))[0]
        self.assertTrue(torch.equal(grad,expected_grad))
        inp=(ctypes.c_uint32*1024)();inp[0]=1;inp[1]=100;inp[7]=8
        halves=(ctypes.c_uint16*2048).from_buffer(inp)
        for i in range(100):halves[128+i]=int(grad16[i]);halves[384+i]=bits(actual[i].float().item())>>16
        result=self.invoke(inp);out16=(ctypes.c_uint16*512).from_buffer(result)
        got=torch.tensor([value(int(out16[i])<<16) for i in range(100)]).to(torch.bfloat16)
        want=torch.ops.aten._log_softmax_backward_data(grad,expected,0,torch.bfloat16)
        torch.testing.assert_close(got,want,rtol=0,atol=0.00390625)
    def test_nll_backward_and_all_ignored(self):
        x=torch.log_softmax(torch.tensor([[1.,2.,3.],[2.,1.,-1.]]),1)
        weight=torch.tensor([1.,2.,3.]); labels=torch.tensor([1,-100])
        for reduction in (0,1,2):
            grad=torch.tensor([2.,3.]) if reduction==0 else torch.tensor(2.)
            _,total=torch.ops.aten.nll_loss_forward(x,labels,weight,reduction,-100)
            expected=torch.ops.aten.nll_loss_backward(grad,x,labels,weight,reduction,-100,total)
            for row in range(2):
                inp=(ctypes.c_uint32*1024)();inp[0]=3;inp[1]=3;inp[2]=reduction;inp[7]=4
                inp[4]=bits(grad[row].item() if reduction==0 else grad.item());inp[13]=bits(total.item())
                put64(inp,8,labels[row].item());put64(inp,10,-100)
                for i in range(3):inp[320+i]=bits(weight[i].item())
                out=self.invoke(inp)
                torch.testing.assert_close(torch.tensor([value(out[i]) for i in range(3)]),expected[row],rtol=2e-6,atol=2e-6)
        inp=(ctypes.c_uint32*1024)();inp[0]=2;inp[1]=3;inp[2]=1;inp[7]=3
        put64(inp,8,-100);put64(inp,10,-100)
        out=self.invoke(inp)
        self.assertTrue(torch.isnan(torch.tensor(value(out[128]))));self.assertEqual(value(out[129]),0.)

if __name__ == '__main__': unittest.main()
