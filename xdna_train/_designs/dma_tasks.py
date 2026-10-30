"""Chained DMA tasks shared by engine stream emitters."""
from aie.dialects.aiex import dma_configure_task_for, shim_dma_bd
from aie.dialects._aiex_ops_gen import dma_start_task
from aie.dialects.aie import bds, next_bd, EndOp
from aie.iron.runtime.dmatask import DMATask


class ChainDrain(DMATask):
    """One shim drain task whose BDs write `parts` [(rt_data, tap)] in order,
    so one stream of objects lands in several buffers."""

    def __init__(self, fifo, parts, task_group):
        DMATask.__init__(self, fifo, parts[0][0], parts[0][1], task_group, wait=True)
        self._parts = parts

    def resolve(self, loc=None, ip=None):
        self._task = dma_configure_task_for(self._object_fifo.op, repeat_count=0, issue_token=True)
        with bds(self._task) as bd:
            for i, (data, tap) in enumerate(self._parts):
                with bd[i]:
                    shim_dma_bd(data.op, tap=tap)
                    if i + 1 < len(self._parts):
                        next_bd(bd[i + 1])
                    else:
                        EndOp()
        dma_start_task(self._task)


class ChainFill(DMATask):
    """One shim task whose BDs read `taps` in order (one per input chunk, from
    several sources): a group's input stays one task on the A channel, so any
    number of sources keeps the groups in flight."""

    def __init__(self, fifo, rt_data, taps, task_group, wait=False):
        DMATask.__init__(self, fifo, rt_data, taps[0], task_group, wait=wait)
        self._taps = taps

    def resolve(self, loc=None, ip=None):
        self._task = dma_configure_task_for(self._object_fifo.op, repeat_count=0, issue_token=self._wait)
        with bds(self._task) as bd:
            for i, tap in enumerate(self._taps):
                with bd[i]:
                    shim_dma_bd(self._rt_data.op, tap=tap)
                    if i + 1 < len(self._taps):
                        next_bd(bd[i + 1])
                    else:
                        EndOp()
        dma_start_task(self._task)


