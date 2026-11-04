"""Private fixture glue. Layout and instruction relocation use real native headers."""
import ctypes


def load_host(path):
    host=ctypes.CDLL(str(path))
    host.unary_export_error.restype=ctypes.c_char_p
    host.unary_export_region_bytes.restype=ctypes.c_uint64
    host.unary_export_storage.argtypes=[ctypes.c_int64]*5+[ctypes.c_int,ctypes.POINTER(ctypes.c_uint64)]
    host.unary_export_storage.restype=ctypes.c_int
    host.unary_export_relocate.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.c_size_t,
        ctypes.c_uint64,ctypes.c_uint64,ctypes.c_uint64,ctypes.c_uint64,ctypes.POINTER(ctypes.c_uint64),ctypes.c_size_t]
    host.unary_export_relocate.restype=ctypes.c_int
    host.unary_export_encode.argtypes=[ctypes.POINTER(ctypes.c_uint32),ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),ctypes.c_uint,ctypes.POINTER(ctypes.c_uint32),ctypes.c_size_t]
    host.unary_export_encode.restype=ctypes.c_int
    return host


def encode_exports(host,parameters,shape,mask,records):
    assert len(shape)==5
    geometry=(ctypes.c_uint32*5)(*shape)
    data=(ctypes.c_uint32*(len(records)*6))(*(value for record in records for value in record))
    rc=host.unary_export_encode(parameters.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        len(parameters),geometry,mask,data,len(records))
    if rc<0: raise RuntimeError(host.unary_export_error().decode())
    assert rc==len(records)


def output_plan(host,wp,total,stride,allocated_rows,written_rows,exports):
    fields=(wp,total,stride,allocated_rows,written_rows)
    assert all(0 < v < (1<<63) for v in fields)
    values=(ctypes.c_uint64*30)()
    rc=host.unary_export_storage(*fields,exports,values)
    if rc<0: raise RuntimeError(host.unary_export_error().decode())
    assert rc==6+6*exports
    records=[list(map(int,values[6+6*i:12+6*i])) for i in range(exports)]
    return {'bytes':int(values[0]),'region_bytes':int(values[1]),'stride':stride,'regions':records}


def storage_plan(host,wp,total,first,group,core,narrow,exports,step,win):
    stride=64 if narrow else 128
    written_rows=first+(group+(2 if narrow else 1))*step
    allocated_rows=max(total,written_rows)+win
    plan=output_plan(host,wp,total,stride,allocated_rows,written_rows,exports)
    destinations=[]
    for offset,extent,*_ in plan['regions']:
        for half in range(2):
            row=first+group*step+core+wp+1+(half*step if narrow else 0)
            column=0 if narrow else half*64
            at=offset+(row*stride+column)*2
            assert offset<=at and at+((63*stride)+64)*2<=offset+extent
            destinations.append(at)
    return {**plan,'destinations':destinations}


def relocate(host,original,x,parameters,root,offsets,markers=0):
    words=original.copy()
    targets=(ctypes.c_uint64*len(offsets))(*(root+v for v in offsets))
    rc=host.unary_export_relocate(words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),len(words),
        x,x,parameters,markers,targets,len(offsets))
    if rc<0: raise RuntimeError(host.unary_export_error().decode())
    return words
