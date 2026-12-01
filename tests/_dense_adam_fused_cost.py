"""Independent shim command bound for dense Adam's counted co-row bank."""
from itertools import groupby
import re


FORMULA = ('Each co128×ci128 pair is 16 state chunks. A column counts up to 64 pairs; '
           'the 20-bit iteration-stride limit can force single-pair replay. Group eight '
           'columns per wave. A new geometry installs 4 ingress and 12 drain BDs per '
           'active column; an inactive column retains its bank. Equal consecutive '
           'geometry on a column patches addresses and pushes '
           '3 queues behind 1 fence. One fixed scalar broadcast and completion; '
           'an optional 16-chunk padded tail omits F/D.')


def expected_fused_shim(key):
    match = re.fullmatch(r'dense_adam_k(\d+)_o(\d+)_j([01])_p(\d+)',key)
    if not match:
        return None
    k,o,_,panel = map(int,match.groups())
    columns, stride, iterations = 8, (1<<20)-1, 64
    pairs = k//128*(o//128)
    cap = min(iterations,(pairs+columns-1)//columns)
    waves = []
    for width, panels in ((panel,o//panel),(o%panel,1)):
        if not width or not panels:
            continue
        n = cap if max(width//8*2560,o//64*2304)<=stride else 1
        runs = (k//128+n-1)//n
        if k//128 % runs == 0:
            n = k//128//runs
        full, tail = divmod(k//128,n)
        for trip, strips in ((n,full),(tail,bool(tail))):
            jobs=width//128*panels*strips
            waves.extend((width if trip>1 else 0,trip,min(columns,jobs-i)) for i in range(0,jobs,columns))
    configured = sum(1 for col in range(columns)
                     for _, _group in groupby(shape[:2] for shape in waves if col < shape[2]))
    starts = sum(shape[2] for shape in waves)
    padding = pairs%2
    return {
        'MM2S_bds': columns+4*configured+4*padding,
        'MM2S_starts': columns+2*starts+2*padding,
        'S2MM_bds': 2*columns+12*configured+(4+columns)*padding,
        'S2MM_starts': 2*columns+starts+(1+columns)*padding,
    }
