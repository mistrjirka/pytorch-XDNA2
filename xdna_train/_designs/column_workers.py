"""Partition independent (item, batch) work over the array's columns.

Engines whose work items do not interact give each column's row-0 worker
its own complete ingress/egress path (memory tile, shim) and a disjoint
rectangle of items. One owner for that partition, so engines agree on it.
"""


def split_range(n, parts):
    """`parts` contiguous, near-equal, non-empty ranges of range(n)."""
    return tuple(range(n*i//parts, n*(i+1)//parts) for i in range(parts))


def column_workers(items, batch, *, split_items=True, columns=8):
    """(item range, batch range) per worker, minimizing the largest share.

    `split_items=False` keeps every worker on all items (split the batch
    only), for engines whose items must be visited in one global order.
    """
    best = None
    for wi in range(1, (min(items, columns) if split_items else 1) + 1):
        wb = min(batch, columns // wi)
        work = -(-items // wi) * -(-batch // wb)
        if best is None or (work, -wi) < best[0]:
            best = ((work, -wi), wi, wb)
    _, wi, wb = best
    return tuple((s, b) for s in split_range(items, wi) for b in split_range(batch, wb))
