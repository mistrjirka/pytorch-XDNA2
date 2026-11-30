"""Interpret the projection and compact wave plans with host-built kernels."""
import ctypes
from collections import Counter
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ROOT / 'xdna_train/_designs'
sys.path.insert(0, str(DESIGNS))
from dma_program import DmaFrame
import dw_logical_project as proj


@pytest.fixture(scope='module')
def worker(tmp_path_factory):
    library = tmp_path_factory.mktemp('dw-slab') / 'kernel.so'
    subprocess.run(['c++', '-O2', '-shared', '-fPIC', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    str(DESIGNS / 'dw_logical_project_kernel.cc'), '-o', str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    for name in ('dense', 'compact'):
        fn = getattr(lib, f'dw_project_{name}_slab')
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + ([ctypes.c_uint32] if name == 'compact' else [])
        fn.restype = None
    return lib


def frame_addresses(frame, iteration=0):
    dims = frame.dimensions
    at = frame.offset
    if dims and len(dims) == 4:
        assert iteration < dims[0][0]
        at += iteration * dims[0][1]
        dims = dims[1:]
    if not dims:
        assert not iteration
        return np.arange(at, at + frame.length)
    return np.fromiter((at+sum(i*s for i,(_,s) in zip(coords,dims,strict=True))
                       for coords in product(*(range(n) for n,_ in dims))), dtype=np.int64, count=frame.length)


@pytest.mark.parametrize('k,o,c,p', [(513,3,0,0), (189,3,7,27), (455,37,65,7)])
def test_slabs_roundtrip_and_reuse_scratch_without_panel_rereads(worker, monkeypatch, k, o, c, p):
    monkeypatch.setattr(proj,'SLAB',256)
    spec=proj.DenseProjection(f'{k}x{o}x{c}x{p}')
    src_bytes,target_bytes=spec.sizes
    src=np.full(src_bytes//2,0xdead,dtype='<u2')
    logical=np.full(target_bytes,0xb7,dtype=np.uint8)
    scratch=np.full(proj.SLAB*4,0xa5,dtype=np.uint8)
    bits=np.array([0x7f81,0x8000,0x0001,0xffff,0xff80,0x0080,0x3f80],dtype='<u2')
    expected=bits[np.arange(k*o)%len(bits)]
    pixel_stride=((c+63)//64)*64
    chunks=((pixel_stride*p if c else k)+127)//128*2
    for out,j in product(range(o),range(k)):
        q=j%p*pixel_stride+j//p if c else j
        half=(((out//128)*chunks+q//64)*4+(out%128)//32)*2+(q%64)//32
        lane=(((q%32//8)*4+(out%32)//8)*8+q%8)*8+out%8
        src[half*1024+lane]=expected[out*k+j]
    src=src.view(np.uint8)
    for base,count,rects in spec.partitions():
        original=Counter(at+i*ss for at,*_,n,ss,_ in spec.panels(rects,base) for i in range(n))
        rereads=Counter()
        written=np.zeros(len(scratch),dtype=bool)
        for (rows,visits,_,size,(start,dims),repeat,_),reads,writes in proj.projection_waves(spec,base,rects,'physical','scratch',8):
            assert rows*visits==(repeat+1)*len(reads)
            active=frame_addresses(DmaFrame('core',size,start,dimensions=dims))
            for rd,wr in zip(reads,writes,strict=True):
                for i in range(repeat+1):
                    addresses=frame_addresses(rd,i)
                    rereads[int(addresses[0])]+=1
                    payload=src[addresses]
                    out=np.zeros(8192,dtype=np.uint8)
                    worker.dw_project_dense_slab(payload.ctypes.data,out.ctypes.data)
                    at=frame_addresses(wr,i)
                    assert not written[at].any()
                    written[at]=True
                    scratch[at]=out[active]
        assert rereads==original and written[:4*count].all() and not written[4*count:].any()
        for (rows,visits,src_size,dst_size,_,_,tail),(rd,),(wr,) in proj.compact_waves(base,count,'scratch','logical',8):
            for i in range(rows*visits):
                src_at=rd.offset+i*src_size
                assert written[src_at:src_at+src_size].all()
                written[src_at:src_at+src_size]=False
                dst_at=wr.offset+i*dst_size
                out=np.zeros(dst_size,dtype=np.uint8)
                worker.dw_project_compact_slab(scratch[src_at:].ctypes.data,out.ctypes.data,tail or proj.COMPACT)
                logical[dst_at:dst_at+dst_size]=out
        assert not written.any()
    np.testing.assert_array_equal(logical.view('<u2')[:k*o],expected)
    assert logical.view('<u2')[-1]==0
