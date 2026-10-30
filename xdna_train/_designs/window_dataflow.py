"""The existing window engines' shared, statically allocated data path.

FIFO names, creation order, object sizes and depths are part of the current
program/stream compatibility contract. Keep them stable while extracting the
engines. This is one data-path implementation, not a requirement that every
future engine use window-shaped objects.
"""
from dataclasses import dataclass
import numpy as np
from ml_dtypes import bfloat16
from aie.iron import ObjectFifo
from aie.iron.device import Tile


@dataclass
class WindowDataPath:
    a_inputs: list
    a_windows: list
    c_outputs: list
    c_tiles: list
    copy_inputs: dict
    copy_outputs: dict
    b_input: ObjectFifo
    b_broadcast: ObjectFifo


def create_window_data_path(a_l2_ty, a_l1_ty, b_ty, c_l2_ty, c_l1_ty, *, columns, rows, window_rows,
                            channels, output_rows, output_channels, half_channels, b_depth,
                            copy_elements, copy_columns):
    # The core receives rows in 8-channel blocks. Output halves are streamed
    # as row-major slabs, with the pattern continuing across all core rows.
    a_dims = [(window_rows, 8), (channels // 8, window_rows * 8), (8, 1)]
    c_dims = [(output_rows // 8, 8 * half_channels), (8, 8), (half_channels // 8, 64), (8, 1)]
    a_inputs, a_windows, c_outputs = [], [], []
    c_tiles = [[None] * columns for _ in range(rows)]
    for col in range(columns):
        a = ObjectFifo(a_l2_ty, name=f"A_L3L2_{col}", depth=2)
        a_inputs.append(a)
        a_windows.append(a.cons().split(
            tile=Tile(col, 1), offsets=[row * window_rows * channels for row in range(rows)],
            obj_types=[a_l1_ty] * rows, names=[f"A_L2L1_{col}_{row}" for row in range(rows)],
            depths=[1] * rows, dims_from_stream=[a_dims] * rows))
        c = ObjectFifo(c_l2_ty, name=f"C_L2L3_{col}", depth=2, dims_to_stream=c_dims)
        c_outputs.append(c)
        subs = c.prod().join([output_rows * output_channels * row for row in range(rows)], tile=Tile(col, 1),
                             obj_types=[c_l1_ty] * rows, names=[f"C_L1L2_{col}_{row}" for row in range(rows)],
                             depths=[1] * rows)
        for row in range(rows):
            c_tiles[row][col] = subs[row]
    # Every compatibility program keeps these FIFOs, including streams which
    # do not use them, so shim channel assignment does not vary per stream.
    copy_ty = np.ndarray[(copy_elements,), np.dtype[bfloat16]]
    copy_inputs, copy_outputs = {}, {}
    for col in copy_columns:
        m = ObjectFifo(copy_ty, name=f"M_L3L2_{col}", depth=2)
        copy_inputs[col] = m.prod()
        copy_outputs[col] = m.cons().forward(
            tile=Tile(col, 1), obj_type=copy_ty, name=f"M_L2L3_{col}", depth=2).cons()
    b_input = ObjectFifo(b_ty, name="B_L3L2", depth=2)
    b_broadcast = b_input.cons().forward(tile=Tile(0, 1), obj_type=b_ty, name="B_L2L1", depth=b_depth)
    return WindowDataPath(a_inputs, a_windows, c_outputs, c_tiles, copy_inputs, copy_outputs, b_input, b_broadcast)
