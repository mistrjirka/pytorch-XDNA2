"""BF16 MSE frame: original BF16 arithmetic and FP32-only reduction joins."""
from pathlib import Path
import ctypes,struct,subprocess,tempfile,unittest
import torch
ROOT=Path(__file__).resolve().parents[1]
def bits(x):return struct.unpack('<I',struct.pack('<f',x))[0]
def value(x):return struct.unpack('<f',struct.pack('<I',x))[0]
class BF16MSEFrame(unittest.TestCase):
    def test_original_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'frame.cc';binary=Path(d)/'frame.so'
            source.write_text('#include "float_loss_frame.h"\nextern "C" void frame(const unsigned* i,unsigned* o){float_loss_frame::evaluate(i,o);}\n')
            subprocess.run(['g++','-std=c++17','-shared','-fPIC','-I',str(ROOT/'xdna_train/_designs'),str(source),'-o',str(binary)],check=True)
            fn=ctypes.CDLL(str(binary)).frame
            fn.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint32)]
            x=(torch.arange(384).reshape(2,3,64)%17-8).to(torch.bfloat16)/16
            y=(torch.arange(384).reshape(2,3,64)%11-5).to(torch.bfloat16)/32
            x.requires_grad_();loss=torch.nn.functional.mse_loss(x,y);loss.backward()
            partial=[]
            for row in range(2):
                inp=(ctypes.c_uint32*1024)();inp[0]=4;inp[1]=64;inp[2]=1;inp[3]=384;inp[8]=3;inp[9]=4
                words=(ctypes.c_uint16*2048).from_buffer(inp)
                for p in range(64):
                    for c in range(3):
                        words[128+p*4+c]=bits(x[row,c,p].float().item())>>16
                        words[640+c*128+p]=bits(y[row,c,p].float().item())>>16
                out=(ctypes.c_uint32*1024)();fn(inp,out);partial.append(out[0])
                inp[0]=5;inp[4]=bits(1.)>>16;fn(inp,out)
                grad=(ctypes.c_uint16*2048).from_buffer(out)
                actual=torch.tensor([[value(int(grad[p*4+c])<<16) for p in range(64)] for c in range(3)]).to(torch.bfloat16)
                self.assertTrue(torch.equal(actual,x.grad[row]))
            inp=(ctypes.c_uint32*1024)();inp[0]=6;inp[1]=2;inp[2]=1;inp[3]=384;inp[7]=1
            inp[64],inp[65]=partial;out=(ctypes.c_uint32*1024)();fn(inp,out)
            self.assertEqual(value(out[0]<<16),loss.float().item())
if __name__=='__main__':unittest.main()
