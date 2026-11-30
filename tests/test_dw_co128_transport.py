"""A published co128 row must reach the same 32-channel core quarters as packed dY."""
import ast
from pathlib import Path


def test_co128_memory_tile_slices_have_identical_core_order():
    design = Path(__file__).resolve().parents[1] / 'xdna_train/_designs/weight_update.py'
    module = ast.parse(design.read_text())
    helpers = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name in
               ('dy_interleaved_slice', 'dy_slice')]
    env = dict(STEP=64, K_STEP=64, CO_ROW=32)
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(design), 'exec'), env)
    for row in range(4):
        for helper in ('dy_interleaved_slice', 'dy_slice'):
            base, dims, length = env[helper](row)
            assert length == 64 * 32 * 2
            (nr, rs), (nc, cs) = dims
            assert nr * nc == length and cs == 1
            for r in range(nr):
                for c in range(0, nc, 2):
                    index = (base + r * rs + c) // 2
                    if helper == 'dy_interleaved_slice':
                        pixel, channel = divmod(index, 128)
                    else:
                        block, rem = divmod(index, 64 * 64)
                        pixel, channel = divmod(rem, 64)
                        channel += block * 64
                    assert (pixel, channel) == (r, row * 32 + c // 2)
