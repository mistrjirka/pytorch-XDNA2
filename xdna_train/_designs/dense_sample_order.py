"""Sample ABI: [group panel][chunk64][group in panel][row][lane]."""
LANES = 64
ARRAY_COLUMNS, CORES_PER_COLUMN = 8, 4
OUTPUT_LANES = 128
# The shared window output slot is 64 rows × 128 BF16 (16 KiB).
# A dense C accumulator lives in that same slot as FP32.
WINDOW_OUTPUT_SLOT_BYTES = 64 * OUTPUT_LANES * 2
ROWS_PER_CORE = WINDOW_OUTPUT_SLOT_BYTES // (OUTPUT_LANES * 4)
GROUP = ARRAY_COLUMNS * CORES_PER_COLUMN * ROWS_PER_CORE
# C advances one 128-channel block (two K64 planes) per shim iteration.
# Its word stride is the largest panel-dependent stride in the shared ABI.
MAX_PANEL_GROUPS = ((1 << 20) - 1) // (2 * GROUP * LANES * 2 // 4)


def panel_groups(groups):
    return max(1, min(groups, MAX_PANEL_GROUPS))


def storage_groups(groups):
    p = panel_groups(groups)
    return (groups + p - 1) // p * p


def at(groups, chunks, group, row, chunk):
    p = panel_groups(groups)
    return (((group // p * chunks + chunk) * p + group % p) * GROUP + row) * LANES
