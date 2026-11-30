"""Host-only exhaustive oracle for the compact raster sigmoid worker."""
import ctypes
from pathlib import Path
import subprocess


def test_all_bf16_words_and_untouched_fourth_lane(tmp_path):
    import torch

    design = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
    so = tmp_path / 'sigmoid.so'
    subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC', '-DXDNA_REDUCE_SELECT',
                    '-DXDNA_REDUCE_RELU', str(design/'float_loss_kernel.cc'), '-o', str(so)], check=True)
    kernel = ctypes.CDLL(str(so)).loss_map_frame
    kernel.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_uint32]*6
    kernel.restype = None
    enc = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    reference = enc.view(torch.bfloat16).sigmoid().view(torch.int16)
    source = torch.empty((65536,4), dtype=torch.int16)
    source[:,0],source[:,1],source[:,2],source[:,3] = enc,enc.roll(1),enc.flip(0),enc ^ 0x2915
    out = torch.empty_like(source)
    for off in range(0,source.numel(),512):
        kernel(source.data_ptr()+2*off,None,out.data_ptr()+2*off,None,512,17,source.numel(),off//512,0,0)
    assert torch.equal(out[:,0],reference)
    assert torch.equal(out[:,1],reference.roll(1))
    assert torch.equal(out[:,2],reference.flip(0))
    assert torch.equal(out[:,3],source[:,3])
    assert torch.equal(source[:,0],enc)


def test_mse_reads_only_sigmoid_envelopes():
    import sys
    design = Path(__file__).resolve().parents[1] / 'xdna_train/_designs'
    sys.path.insert(0, str(design))
    try:
        from loss_reduce_stream import Bf16RowMean, RasterSigmoid
    finally:
        sys.path.remove(str(design))
    sigmoid = RasterSigmoid(16,128,16768,16640)
    for result_stride in (0,64):
        mse = Bf16RowMean(16,3,128,128,64,130,result_stride)
        assert mse.step == 128
        full,tail = mse.parts
        n = full+1
        assert tail == mse.step
        patches = mse.taps(None,0,n,mse.lengths(mse.step)[0])
        assert len(patches)==sigmoid.batch
        for batch,patch in enumerate(patches):
            assert sigmoid.base+patch.offset==sigmoid.base+batch*sigmoid.sample
            assert patch.dimensions==((128,sigmoid.pitch),(128,128),(8,1))
            assert patch.length==128*128*8
