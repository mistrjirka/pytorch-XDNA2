"""Check the actual fold worker's BF16 bits and its shim emission plan on CPU."""
import ctypes
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ROOT / 'xdna_train/_designs'
sys.path.insert(0, str(DESIGNS))
from dense_sample_fold import FOLD_FIELDS, Fold, ImageRows, fold_key, fold_spec, reserve_fold_storage
from stage_storage import FrameStorage, StageStorage, StorageType, plan_stage_storage


@pytest.fixture(scope='module')
def kernel(tmp_path_factory):
    library = tmp_path_factory.mktemp('fold') / 'fold.so'
    subprocess.run(['c++', '-shared', '-fPIC', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    str(DESIGNS / 'dense_sample_fold_kernel.cc'), '-o', str(library)], check=True)
    fn = ctypes.CDLL(str(library)).dense_sample_fold
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint16)] * 2 + [ctypes.c_uint] * 8
    fn.restype = None
    return fn


def image(batch, c=3, h=7, w=9, sample_stride=0):
    pitch, stride = w + 4, ((c + 63) // 64) * 64
    span = sample_stride or (h + 2) * pitch * stride
    return ImageRows(batch, c, h, w, stride, pitch, span, (pitch + 1) * stride, batch * span)


def addresses(frame):
    sizes, strides = zip(*frame.dimensions, strict=True)
    return [frame.offset + sum(x * s for x, s in zip(index, strides, strict=True))
            for index in product(*(range(n) for n in sizes))]


@pytest.mark.parametrize('projection', [(0, 0), (7, 27)])
def test_roundtrip_bits_and_addresses(kernel, projection):
    src = image(3)
    fold = Fold(src, *projection)
    inverse = Fold(src, *projection, inverse=True)
    expected, image_data = {}, {}
    for b in range(src.batch):
        for c in range(src.channels):
            for p in range(src.pixels):
                j = c * src.pixels + p
                q = j if not projection[0] else (j % projection[1]) * 64 + j // projection[1]
                # Opaque BF16 bits, including infinities, NaNs and signed zero.
                at = src.base + b * src.sample_stride + (p // src.width * src.padded_width + p % src.width) * src.row_stride + c
                bits = (0x8000, 0x7FC1, 0x7F80, 0xFF80)[(b + j) % 4] ^ ((j * 29) & 0x3F)
                image_data[at] = bits
                expected[(q // 64 * 1024 + b) * 64 + q % 64] = bits
    compact = {}

    def run(plan, inp, out):
        for g, r, n, zero in plan.waves():
            a, b = plan.frames(None, None, g, r, n, zero)
            # Even singleton shim axes must have word-aligned BF16 strides.
            sample = a if plan.inverse else b
            assert all(stride % 2 == 0 for _, stride in sample.dimensions[:-1])
            reads = [] if a is None else addresses(a)
            writes = addresses(b)
            assert len(writes) == len(set(writes))
            assert min(writes) >= 0 and max(writes) < (src.extent if plan.inverse else plan.sample_extent)
            assert all(y == x + 1 and x % 2 == 0 for x, y in zip(writes[::2], writes[1::2], strict=True))
            for i in range(n):
                if zero:
                    vals = [0]
                else:
                    vals = [inp.get(at, 0xDEAD) for at in reads[i * a.length:(i + 1) * a.length]]
                ix = (ctypes.c_uint16 * len(vals))(*vals)
                ox = (ctypes.c_uint16 * b.length)()
                kernel(ix, ox, *plan.args(zero=zero))
                out.update(zip(writes[i * b.length:(i + 1) * b.length], ox, strict=True))

    run(fold, image_data, compact)
    assert len(compact) == fold.sample_extent
    assert {at: v for at, v in compact.items() if v} == {at: v for at, v in expected.items() if v}
    restored = {}
    run(inverse, compact, restored)
    assert all(restored[at] == value for at, value in image_data.items())
    assert all(v == 0 for at, v in restored.items() if at not in image_data)
    if projection == (0, 0):
        # j=62 is the last pixel of c0, j=63 is the first of c1. Both belong
        # to the same DMA word despite coming from different image rows.
        assert compact[62] == expected[62] and compact[63] == expected[63]


def test_catalogue_fold_admission_and_storage_overlay():
    from engine_catalogue import WINDOW_STREAM_FIELDS, window_stream_requirements

    sel = dict.fromkeys(WINDOW_STREAM_FIELDS, 0)
    assert window_stream_requirements(dict(sel, fold=1)) == ('copy', ())
    assert window_stream_requirements(dict(sel, fold_worker=1)) == ('fold_worker', ())
    i = image(1)
    options = dict(zip(FOLD_FIELDS, (*vars(i).values(), 7, 27, 1, 0), strict=True))
    with pytest.raises(ValueError, match='prezeroed'):
        fold_spec(options)
    options['fold_worker_image_zero'] = 1
    assert fold_spec(options) == Fold(i, 7, 27, inverse=True)
    assert fold_key(options).startswith('fold_worker_1_3_7_9_')
    frames = tuple(FrameStorage(n, (b,), StorageType.BYTE) for n, b in [('in', 25344), ('out', 16384)])
    normal = StageStorage('window', frames, 2560)
    core, _ = reserve_fold_storage(normal, normal)
    before = plan_stage_storage((normal,), persistent_bytes=512).stage('window')
    after = plan_stage_storage((core,), persistent_bytes=512).stage('window')
    assert after.frames[:2] == before.frames
    assert after.arena_bytes == 56832


def test_actual_shim_command_counts_and_rejections():
    class DMA:
        def __init__(self):
            self.commands = []

        def configure(self, tile, direction, channel, frames, *, repeat_count, issue_token=False):
            assert len(frames) == 1 and repeat_count + 1 == frames[0].dimensions[0][0]
            self.commands.append((direction, repeat_count, issue_token))
            return len(self.commands)

    def emitted(plan):
        dma = DMA()
        issued = []
        plan.emit(dma, 'shim', 'read', 'write', None, None,
                  lambda rd, wr, n, p: issued.append((rd, wr, n, p)))
        assert all(dma.commands[wr - 1][2] for _, wr, _, _ in issued)
        return len(dma.commands), len(issued)

    assert emitted(Fold(image(32))) == emitted(Fold(image(32), 7, 27)) == (18, 17)
    assert emitted(Fold(image(32), 7, 27, inverse=True)) == (2, 1)
    assert emitted(Fold(image(256))) == (20, 16)
    assert emitted(Fold(image(17, sample_stride=1 << 21), inverse=True)) == (34, 17)
    assert Fold(image(1, c=32, h=1, w=444)).fits()
    with pytest.raises(ValueError, match='worker storage'):
        Fold(image(1, c=32, h=1, w=445))
    with pytest.raises(ValueError, match='worker storage'):
        Fold(image(32, c=65, h=15, w=17), 51, 325)
    with pytest.raises(ValueError, match='single channel plane'):
        ImageRows(1, 129, 7, 9, 128, 11, 9 * 11 * 128, 0, 9 * 11 * 128)
