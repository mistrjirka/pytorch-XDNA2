"""Independent absolute command model for V2 dense weight pack.

No emitter imports. Counts include the full 32-worker completion fence.
"""
from collections import Counter
import re


def expected_pack(key):
    match = re.fullmatch(r'adam_dense_pack_k(\d+)_o(\d+)_t([01])_j([01])(?:_f([12])_v(\d+))?_p(\d+)(_bonly)?', key)
    if not match:
        return None
    k, o, transpose, bias, fmt, values, panel = (int(x or 0) for x in match.groups()[:-1])
    bias_only = bool(match[8])
    limit = (1 << 20) - 1  # word stride field
    repeat = 1 << 6  # shim BD iteration field
    # A P-state chunk covers 32x32 coefficients. Five BF16-sized fields
    # (P, and two words each for M and V) vs 64x128 groups of eight
    # packed coefficients in 9-byte kernel records. Shim strides in words.
    state_words = 5 * (32 * 32) * 2 // 4
    object_words = (64 * 128 // 8) * 9 // 4
    def ceil(n, d):
        return (n+d-1)//d

    # Each entry is the number of two-core (matrix) or one-core (bias)
    # slabs consumed by a paired shim BD. Cores are striped round-robin.
    matrix = []
    for left in range(0, o, panel):
        w = min(panel, o-left)
        if transpose:
            q = repeat if max(w//8*state_words, o//64*object_words) <= limit else 1
            matrix += [(min(q,k//128-i),w//128,w) for _ in range(2) for i in range(0,k//128,q)]
        else:
            blocks = w//128
            q = blocks if (k//64+bias)*object_words <= limit else 1
            matrix += [(min(repeat,k//64-i),min(q,blocks-j),w)
                       for j in range(0,blocks,q) for i in range(0,k//64,repeat)]
    phases = [] if bias_only else [(2,matrix)]
    if bias:
        half_count = values//64
        # Consecutive same-parity halves have one co-block DMA stride;
        # the interleaved bias P field resets its affine region at 1024 lanes.
        region = 16 if fmt==2 else max(1,half_count)
        q = repeat if (k//64+1)*object_words <= limit else 1
        whole = []
        for parity in range(2):
            for i in range(0,half_count,region):
                n = (min(region,half_count-i)+1-parity)//2
                whole.extend((min(q,n-j),1,0) for j in range(0,n,q))
        if whole:
            phases.append((1,whole))
        phases.extend((1,[(1,1,0)]) for _ in range(o//64-half_count))

    cost = Counter()
    for rows, runs in phases:
        # Barrier: eight columns, each with 4 core reads, 4 mem fills,
        # one four-BD mem read, and one terminal shim write.
        # A bank covers eight columns; only identical per-port BD shapes
        # replay together. Each refill moves two offsets per active port.
        banks = {}
        for i in range(0,len(runs),8):
            wave=tuple(runs[i:i+8])
            banks[wave]=banks.get(wave,0)+1
        bds_per_direction=sum(map(len,banks))
        patches=2*(len(runs)-bds_per_direction)
        tasks, bds, locks = 80+2*bds_per_direction, 104+2*bds_per_direction, 192
        starts, awaits = 40+2*bds_per_direction, 8
        # Selector/ready/input-credit stores and barrier memtile starts.
        writes = 112+patches
        for col in range(min(8,len(runs))):
            per_col = [n*slabs for wave,count in banks.items() if col<len(wave)
                       for n,slabs,_ in [wave[col]] for _ in range(count)]
            full, tail = divmod(sum(per_col),2)
            templates = bool(full)+bool(tail)
            slots = 2*bool(full)+tail
            tasks += (3+3*rows)*templates
            bds += (1+5*rows)*slots
            locks += 2*(1+5*rows)*slots
            at = queued = entries = 0
            pending = []
            tail_queued = False
            for slabs in per_col:
                # Four queue entries may each grant up to 256 depth-two passes.
                until = min(full, queued + (4-len(pending))*256)
                while queued < until:
                    queued += min(256, until-queued)
                    pending.append(queued)
                    entries += 1
                if queued == full and tail and len(pending) < 4 and not tail_queued:
                    tail_queued = True
                    entries += 1
                at += slabs
                pending = [end for end in pending if end > at//2]
            writes += 1+3*rows+(3+3*rows)*entries
        cost.update({'operations/aiex.npu.write32':writes,'operations/aiex.npu.rtp_write':224,
                     'operations/aiex.npu.address_patch':patches,'operations/aiex.npu.sync':len(runs),
                     'operations/aiex.dma_configure_task':tasks,'operations/aie.dma_bd':bds,
                     'operations/aie.use_lock':locks,'operations/aie.next_bd':bds-tasks,
                     'operations/aie.end':tasks,'operations/aiex.dma_free_task':tasks,
                     'operations/aiex.dma_start_task':starts,'operations/aiex.dma_await_task':awaits,
                     'shim_commands/MM2S_bds':bds_per_direction,'shim_commands/MM2S_starts':len(runs),
                     'shim_commands/S2MM_bds':bds_per_direction+8,'shim_commands/S2MM_starts':len(runs)+8})
    return +cost


FORMULA = ('Pack F: Σpanels stripes × ceil((Kpad/64)/64), stripes = 1 if '
           '2304*(Kpad/64+bias) ≤ 1048575 else panel_width/128. '
           'D: Σpanels 2*ceil((Kpad/128)/q), q=64 if max(2560*panel_width/8, '
           '2304*Opad/64) ≤ 1048575 else 1. Bias: same-parity halves split at '
           '1024-value P regions, ≤64 iterations, and 20-bit target stride. '
           'Equal eight-port shapes share BDs; each refill adds two address patches and pushes per port. One raw sync per data drain; +8 S2MM awaits per full phase barrier.')
