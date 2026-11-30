"""Versioned dense coefficient order; sample and F/D orders are unchanged."""
STATE_WORDS = 2560
CO_TILE = 32
CO_BLOCK = 128
# 1023 shim rows, whole co128 blocks. A 32-row tile keeps its existing
# 1024-value swizzle. Bound both the fold's two-pixel jump and dW's six ci64s.
MAX_STRIDE = (1 << 20) - 1
MAX_PANEL = MAX_STRIDE // (12 * (CO_BLOCK // CO_TILE) * STATE_WORDS) * CO_BLOCK


def panel_channels(fold_pitch=0):
    jump = max(12, 2 * fold_pitch // CO_TILE)
    blocks = MAX_STRIDE // (jump * (CO_BLOCK // CO_TILE) * STATE_WORDS)
    return max(CO_BLOCK, min(MAX_PANEL, blocks * CO_BLOCK))


def panel(o, padded_o, width):
    start = o // width * width
    return start, min(width, padded_o-start)


def chunk(co, ci, padded_k, padded_o, width):
    start, n = panel(co,padded_o,width)
    return start*padded_k//1024 + ci//64*(n//16) + (co-start)//CO_TILE*2 + ci//32%2
