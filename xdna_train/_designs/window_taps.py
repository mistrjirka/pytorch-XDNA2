"""Pure tap counts and coordinates shared by window and coefficient layouts."""
TAPS = (9, 1, 2, 2, 4)
# A4x4 stride-2 phase(a,b) reads kernel coordinate2*t-1+(a,b).
R4 = ((1, 2), (0, 1))
TAPS4 = (1, 4, 4, 4, 4)


def tap_table(kernel):
    """Tap counts, RTP bases and coordinates of the existing window classes."""
    half = [(1, 1)], [(1, 0), (1, 1)], [(0, 1), (1, 1)], [(0, 0), (0, 1), (1, 0), (1, 1)]
    if kernel == 4:
        lists = [[(1, 1)]] + [[(ty, tx) for ty in R4[a] for tx in R4[b]] for a in range(2) for b in range(2)]
    elif kernel == 2:
        lists = [[(1, 1)]] * 5
    else:
        lists = [[(dy, dx) for dy in range(3) for dx in range(3)]] + list(half)
    n = tuple(len(tl) for tl in lists)
    return n, [6 + sum(n[:c]) for c in range(len(n))], lists
