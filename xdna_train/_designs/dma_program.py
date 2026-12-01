"""Runtime DMA tasks with explicit XDNA2 resource ownership.

The caller supplies terminal shim drains covering every retired task. Queue
accounting and ownership do not prove that dataflow dependency by themselves.
One instance must own every DMA descriptor in its program. Do not mix it
with independently allocated static FIFO chains. All numerical kernels and
their buffer layouts remain outside this module.
"""
from dataclasses import dataclass
from math import prod

from dma_resources import (DMA_QUEUE_MAX_PASSES, DmaChannel, DmaDirection, DmaLease, DmaOverflow,
                           DmaResources, memtile_queue_command, queue_command)
from stage_storage import require_integer


@dataclass(frozen=True)
class DmaLocks:
    acquire: object
    release: object
    acquire_value: int = 1
    release_value: int = 1

    def __post_init__(self):
        # The pinned lowering encodes >= by negating the count, so a zero
        # acquire stays enabled as "wait until the lock equals zero". That
        # deadlocks once a producer is one frame ahead. The lowering also needs
        # both lock operations, so count locks in parts instead of skipping one.
        require_integer(self.acquire_value, "lock acquire count")
        require_integer(self.release_value, "lock release count", minimum=0)
        if max(self.acquire_value, self.release_value) > 63:
            raise ValueError("DMA lock count exceeds its field")


@dataclass(frozen=True)
class DmaFrame:
    data: object
    length: int
    offset: int = 0
    packet: tuple[int, int] | None = None
    locks: DmaLocks | None = None
    dimensions: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self):
        require_integer(self.length, "transfer length")
        require_integer(self.offset, "transfer offset", minimum=0)
        if self.dimensions is not None:
            if not 1 <= len(self.dimensions) <= 4:
                raise ValueError("DMA patterns need one to four dimensions")
            for size, stride in self.dimensions:
                require_integer(size, "dimension size")
                require_integer(stride, "dimension stride", minimum=0)
            # Dimension four moves/repeats the whole BD, not its per-run length.
            if prod(size for size, _ in self.dimensions[-3:]) != self.length:
                raise ValueError("DMA dimensions do not cover the transfer length")
            # Hardware stores stride - 1. Only the iteration dimension treats
            # zero as "repeat in place"; elsewhere it would wrap to -1.
            if any(size > 1 and stride == 0 for size, stride in self.dimensions[-3:]):
                raise ValueError("a counted DMA dimension needs a positive stride")
        if self.packet is not None:
            kind, packet_id = self.packet
            require_integer(kind, "packet type", minimum=0)
            require_integer(packet_id, "packet ID", minimum=0)
            if kind > 7 or packet_id > 31:
                raise ValueError("DMA packet header exceeds its fields")


@dataclass(frozen=True)
class ScheduledDma:
    lease: DmaLease
    operation: object
    repeat_count: int
    issue_token: bool


@dataclass
class _RingState:
    queued: int = 0  # passes queued since configuration
    ends: list = None  # cumulative pass count at the end of each open entry

    def __post_init__(self):
        self.ends = []


class DmaCapacityError(RuntimeError):
    def __init__(self, overflow):
        self.overflow = overflow
        super().__init__(f"DMA {overflow.resource} exhausted on {overflow.channel}: "
                         f"need {overflow.requested}, available {overflow.available}")


class ProgramDma:
    def __init__(self):
        self.resources = DmaResources()
        self._rings = {}
        self._object_route_owner = None

    def _object_route_live(self):
        # Every receiver of the static broadcast belongs to the same route.
        from broadcast_split_dataflow import OBJECT_COLUMN

        return any((ch.column==OBJECT_COLUMN and ch.row==1 and ch.direction==DmaDirection.MM2S and ch.index==2)
                   or (ch.row>=2 and ch.direction==DmaDirection.S2MM and ch.index==1)
                   for ch in self.resources.reserved_channels())

    def begin_object_route(self, owner):
        if self._object_route_owner is not None or self._object_route_live():
            raise ValueError(f'object DMA route overlap: {owner}, previous claim {self._object_route_owner}')
        self._object_route_owner=owner

    def end_object_route(self, owner):
        if self._object_route_owner!=owner or self._object_route_live():
            raise ValueError(f'object DMA route was not fenced before release: {owner}')
        self._object_route_owner=None

    def configure(self, tile, direction, channel, frames, *, repeat_count=0, issue_token=False, active_bds=None):
        from aie.dialects.aie import DMAChannelDir, EndOp, LockAction, dma_bd, next_bd, use_lock
        from aie.dialects.aiex import bds, dma_configure_task

        directions = {DMAChannelDir.S2MM: DmaDirection.S2MM, DMAChannelDir.MM2S: DmaDirection.MM2S}
        if not isinstance(direction, DMAChannelDir) or direction not in directions:
            raise ValueError("unknown DMA direction")
        endpoint = DmaChannel(tile.col.value, tile.row.value, directions[direction], channel)
        require_integer(repeat_count, "repeat count", minimum=0)
        if repeat_count > 255 or type(issue_token) is not bool:
            raise ValueError("invalid DMA queue command")
        # Internal tokens also need controller-ID setup. Until that is needed,
        # use the terminal shim drains for complete stage barriers.
        if endpoint.row != 0 and issue_token:
            raise ValueError("completion tokens require a shim endpoint")
        frames = tuple(frames)
        if active_bds is None:
            active_bds=len(frames)
        if not 0<active_bds<=len(frames) or active_bds!=len(frames) and endpoint.row!=0:
            raise ValueError('invalid initial shim BD chain length')
        lease = self.resources.reserve(endpoint, len(frames))
        if isinstance(lease, DmaOverflow):
            raise DmaCapacityError(lease)
        task = dma_configure_task(tile, direction, channel, issue_token=issue_token, repeat_count=repeat_count)
        with bds(task) as blocks:
            for i, frame in enumerate(frames):
                with blocks[i]:
                    if frame.locks is not None:
                        use_lock(frame.locks.acquire, LockAction.AcquireGreaterEqual, value=frame.locks.acquire_value)
                    # The pinned attribute builder converts lists of tuples,
                    # but interprets a tuple of tuples as already-built attributes.
                    dimensions = list(frame.dimensions) if frame.dimensions is not None else None
                    dma_bd(frame.data, offset=frame.offset, len=frame.length, packet=frame.packet,
                           dimensions=dimensions, bd_id=lease.descriptors[i])
                    if frame.locks is not None:
                        use_lock(frame.locks.release, LockAction.Release, value=frame.locks.release_value)
                    if i + 1 < len(frames):
                        next_bd(blocks[i + 1])
                    else:
                        EndOp()
        return ScheduledDma(lease, task, repeat_count, issue_token)

    def configure_ring(self, tile, direction, channel, frames):
        """A core or memory-tile ring of frames, started by `queue_ring`.

        Long stages exceed one task's 255 repeats and the queue's four tasks.
        One standing chain started several times avoids reconfiguring BDs that
        a running entry still uses. Every start begins at the ring's first slot.
        """
        ring = self.configure(tile, direction, channel, frames)
        if ring.lease.channel.row == 0:
            raise ValueError("shim rings need address patches: use one task per start")
        self.resources.stand(ring.lease)
        self._rings[id(ring)] = _RingState()
        return ring

    def queue_ring(self, ring, passes):
        """Queue `passes` more runs of the whole ring, at most 256 per entry."""
        from aie.dialects.aiex import npu_write32

        require_integer(passes, "ring passes")
        state = self._rings[id(ring)]
        runs = [min(DMA_QUEUE_MAX_PASSES, passes - start)
                for start in range(0, passes, DMA_QUEUE_MAX_PASSES)]
        overflow = self.resources.queue_entries(ring.lease, len(runs))
        if isinstance(overflow, DmaOverflow):
            raise DmaCapacityError(overflow)
        for run in runs:
            address, value = queue_command(ring.lease.channel, ring.lease.descriptors[0], run - 1)
            npu_write32(address=address, value=value)
            state.queued += run
            state.ends.append(state.queued)

    def ring_progress(self, ring, passes):
        """The caller proves the ring's first `passes` runs complete.

        Frees the queue slots of entries that end within them.
        """
        state = self._rings[id(ring)]
        done = 0
        while state.ends and state.ends[0] <= passes:
            state.ends.pop(0)
            done += 1
        self.resources.complete_entries(ring.lease, done)

    def start(self, *tasks):
        from aie.dialects.aiex import dma_start_task, npu_write32

        overflow = self.resources.activate(tuple(task.lease for task in tasks))
        if isinstance(overflow, DmaOverflow):
            raise DmaCapacityError(overflow)
        for task in tasks:
            if task.lease.channel.row == 1:
                address, value = memtile_queue_command(task.lease.channel, task.lease.descriptors[0], task.repeat_count)
                npu_write32(address=address, value=value)
            else:
                dma_start_task(task.operation)

    def sync_shim_replay(self, drain):
        """Retire a replay's sink token without releasing its descriptor."""
        from aie.dialects.aiex import npu_sync

        ch=drain.lease.channel
        self.resources.require_active((drain.lease,))
        if ch.row!=0 or ch.direction!=DmaDirection.S2MM or not drain.issue_token:
            raise ValueError('resident shim replay requires a shim sink token')
        npu_sync(column=ch.column,row=0,direction=0,channel=ch.index,column_num=1,row_num=1)

    def replay_shim(self, task, argument, byte_offset):
        """Repatch one active, drained single-BD shim task, then push it."""
        from aie.dialects.aiex import npu_address_patch, npu_write32

        ch=task.lease.channel
        self.resources.require_active((task.lease,))
        if ch.row!=0 or len(task.lease.descriptors)!=1 or byte_offset<0 or byte_offset%4:
            raise ValueError('resident shim replay requires an aligned single BD')
        bd,=task.lease.descriptors
        npu_address_patch(addr=(ch.column<<25)|(0x1D004+bd*0x20),arg_idx=argument,arg_plus=byte_offset)
        # The first ordinary start already sets the shim token controller.
        # npu_push_queue would repeat that register programming on every replay.
        direction_offset=0x10 if ch.direction==DmaDirection.MM2S else 0
        address=(ch.column<<25)|(0x1D204+8*ch.index+direction_offset)
        value=bd|(task.repeat_count<<16)|(int(task.issue_token)<<31)
        npu_write32(address=address,value=value)

    def sync_shim_token(self, task):
        """Consume a shim task token, keeping the descriptor lease."""
        from aie.dialects.aiex import npu_sync

        ch = task.lease.channel
        self.resources.require_active((task.lease,))
        if ch.row != 0 or not task.issue_token:
            raise ValueError('resident synchronization requires a shim token')
        npu_sync(column=ch.column, row=0, direction=int(ch.direction == DmaDirection.MM2S),
                 channel=ch.index, column_num=1, row_num=1)

    def replay_shim_chain(self, task, patches, *, repeat_count=None, active_lengths=None, entry=0):
        """Replay a drained task with (argument, byte offset) in chain order.

        The caller must prove retirement before changing a descriptor and
        keep the configured BD iteration fields valid for the queue repeat.
        """
        from aie.dialects.aiex import npu_address_patch, npu_write32

        ch = task.lease.channel
        self.resources.require_active((task.lease,))
        patches = tuple(patches)
        if ch.row != 0 or len(patches) != len(task.lease.descriptors) or not 0<=entry<len(patches):
            raise ValueError('resident shim chain needs one address per shim BD')
        repeat = task.repeat_count if repeat_count is None else repeat_count
        require_integer(repeat, 'repeat count', minimum=0)
        if repeat > 255:
            raise ValueError('DMA repeat count exceeds its eight-bit field')
        for patch in patches:
            if patch is None:
                continue  # invariant address in the previous launch
            argument, offset = patch
            require_integer(argument, 'argument index', minimum=0)
            require_integer(offset, 'byte offset', minimum=0)
            if offset >= 1 << 32:
                raise ValueError('resident shim replay byte offset exceeds I32')
            if offset % 4:
                raise ValueError('resident shim replay requires word-aligned addresses')
        for bd, patch in zip(task.lease.descriptors, patches, strict=True):
            if patch is not None:
                argument, offset = patch
                npu_address_patch(addr=(ch.column << 25) | (0x1D004 + bd*0x20), arg_idx=argument, arg_plus=offset)
        address = (ch.column << 25) | (0x1D204 + 8*ch.index + (0x10 if ch.direction == DmaDirection.MM2S else 0))
        npu_write32(address=address, value=task.lease.descriptors[entry] | (repeat << 16) | (int(task.issue_token) << 31))

    def replay_memtile_task(self, task):
        """Push an unchanged, drained local-memory task."""
        from aie.dialects.aiex import npu_write32

        ch = task.lease.channel
        self.resources.require_active((task.lease,))
        if ch.row != 1:
            raise ValueError('expected a resident memtile task')
        address, value = memtile_queue_command(ch, task.lease.descriptors[0], task.repeat_count)
        npu_write32(address=address, value=value)

    def free_synced(self, tasks):
        """Release tasks already proven complete by a consumed terminal token."""
        from aie.dialects.aiex import dma_free_task

        tasks = tuple(tasks)
        if not tasks:
            return
        leases = tuple(task.lease for task in tasks)
        self.resources.require_active(leases)
        dma_free_task(*(task.operation for task in tasks))
        self.resources.release_after_drain(leases)
        for task in tasks:
            self._rings.pop(id(task), None)

    def retire_drained(self, tasks, drains):
        """Finish a stage after its terminal S2MM tokens."""
        self._retire_outputs(tasks, drains)

    def retire_copy_epoch(self, tasks, drain):
        """Progress fence before reprogramming a resident copy BD bank."""
        self._retire_outputs(tasks, (drain,))

    def _retire_outputs(self, tasks, drains):
        from aie.dialects.aiex import dma_await_task, dma_free_task

        tasks, drains = tuple(tasks), tuple(drains)
        self.resources.require_active(tuple(task.lease for task in tasks))
        task_ids = {id(task) for task in tasks}
        if not drains or len({id(task) for task in drains}) != len(drains):
            raise ValueError("DMA retirement needs distinct terminal drains")
        for drain in drains:
            channel = drain.lease.channel
            if (id(drain) not in task_ids or not drain.issue_token or channel.row != 0
                    or channel.direction != DmaDirection.S2MM):
                raise ValueError("terminal drain must be an active shim output with a token")
        for drain in drains:
            dma_await_task(drain.operation)
        dma_free_task(*(task.operation for task in tasks))
        self.resources.release_after_drain(tuple(task.lease for task in tasks))
        for task in tasks:
            self._rings.pop(id(task), None)

    def retire_sources(self, tasks):
        """Await shim input tasks with tokens and free only their descriptors.

        A finished read proves nothing about the data downstream, so this
        retires the awaited tasks alone. Use it to bound shim tasks in flight.
        """
        from aie.dialects.aiex import dma_await_task, dma_free_task

        tasks = tuple(tasks)
        if not tasks or len({id(task) for task in tasks}) != len(tasks):
            raise ValueError("source retirement needs distinct tasks")
        self.resources.require_active(tuple(task.lease for task in tasks))
        for task in tasks:
            channel = task.lease.channel
            if not task.issue_token or channel.row != 0 or channel.direction != DmaDirection.MM2S:
                raise ValueError("a retired source must be an active shim input with a token")
        for task in tasks:
            dma_await_task(task.operation)
        dma_free_task(*(task.operation for task in tasks))
        self.resources.release_after_drain(tuple(task.lease for task in tasks))


class ResidentDmaWave:
    """One fence-proven epoch of compatible descriptor and queue geometry."""
    # Mutable length updates write BDX_0 (length in 32-bit words) and patch
    # byte addresses scaled by the element width, so any whole-word element
    # with a 4-divisible length is safe; only non-word formats stay blocked.
    MUTABLE_WORD_ELEMENTS = frozenset({'i8', 'ui8', 'i16', 'ui16', 'bf16', 'f16',
                                       'i32', 'ui32', 'f32'})

    def __init__(self, dma):
        self.dma = dma
        self.tasks = ()
        self.signature = None
        self.patches = ()
        self.pending = ()
        self._drained = frozenset()
        self._lengths = ()
        self._active_bds = ()
        self.argument_indices = self._ports()

    def _ports(self):
        """Runtime ABI of the enclosing wave: argument object -> port index.

        Host probes without an MLIR context declare their runtime argument
        objects directly on the dma as `resident_sequence_arguments`.
        Production derives the ports from the enclosing runtime_sequence
        instead, including unused ports: a list of only this wave's operands
        would silently renumber BO patches.
        """
        declared = getattr(self.dma, 'resident_sequence_arguments', None)
        if declared is None:
            from aie.ir import InsertionPoint

            block = InsertionPoint.current.block
            if block.owner.operation.name != 'aie.runtime_sequence':
                raise ValueError('resident DMA requires a runtime_sequence insertion point')
            declared = block.arguments
        return {arg: index for index, arg in enumerate(declared)}

    def _patch(self, frame):
        try:
            argument = self.argument_indices[frame.data]
        except KeyError as exc:
            raise ValueError('resident shim BD buffer is not a declared runtime_sequence argument') from exc
        element = str(frame.data.type.element_type)
        widths = {'bf16': 2, 'i8': 1, 'ui8': 1, 'i16': 2, 'ui16': 2, 'i32': 4, 'ui32': 4,
                  'f32': 4, 'f16': 2}
        width = widths.get(element)
        if width is None:
            if 'bfp16ebs8' not in element:
                raise ValueError(f'unsupported shim replay element {element}')
            width = 9
        return argument, frame.offset * width

    @staticmethod
    def _byte_window_fields(frame):
        # NPU2 shim BD fields: BDX_0 length in words, BDX_3/4 wrap+stride
        # and BDX_5 stride. BD strides are in words, biased by one.
        if (str(frame.data.type.element_type) not in ('i8','ui8') or frame.length%4 or
                frame.offset%4 or frame.packet is not None or frame.locks is not None):
            raise ValueError('mutable window needs an aligned byte shim BD')
        if frame.dimensions is None:
            return frame.length//4,0,0,0
        dims = frame.dimensions
        if len(dims)>3 or dims[-1][1]!=1 or dims[-1][0]%4:
            raise ValueError('mutable window needs one to three dimensions of whole words')
        (d0,_), (d1,s1), (d2,s2) = (*reversed(dims), *((1,4),)*(3-len(dims)))
        d0 //= 4
        if max(d0,d1,d2)>=1024 or any(s%4 or not 4<=s<=4*(1<<20) for s in (s1,s2)):
            raise ValueError('mutable window exceeds the shim wrap/stride fields')
        if (d1==1 or s1==4*d0) and (d2==1 or s2==4*d0*d1):
            return frame.length//4,0,0,0
        return (frame.length//4,d0<<20,(d1<<20)|(s1//4-1 if d1>1 else 0),
                s2//4-1 if d2>1 else 0)

    def _update_fields(self, lengths, active_bds=None):
        # NPU2 shim BDX_0 is length in words; BDX_7 bits 30:26 encode next/enable.
        from aie.dialects.aiex import npu_maskwrite32, npu_write32

        active_bds=self._active_bds if active_bds is None else active_bds
        updates=[]
        layout=[]
        links=[]
        for index,(task,old,new,old_count,new_count) in enumerate(zip(
                self.tasks,self._lengths,lengths,self._active_bds,active_bds,strict=True)):
            if old==new and old_count==new_count:
                continue
            if self.pending or index not in self._drained or not task.issue_token or task.lease.channel.row!=0:
                raise ValueError('resident BD field update requires a drained token on that exact shim task')
            self.dma.resources.require_active((task.lease,))
            bank=task.lease.descriptors
            def address(bd):return (task.lease.channel.column<<25)|(0x1D000+bd*0x20)
            for bd,before,after in zip(bank,old,new,strict=True):
                if isinstance(after, tuple):
                    for word, mask, prev, value in zip((0,3,4,5),(0xffffffff,0x3fffffff,0x3fffffff,0xfffff),before,after,strict=True):
                        if prev!=value:
                            if word==0:
                                updates.append((address(bd),value))
                            else:
                                layout.append((address(bd)+4*word,mask,value))
                elif before!=after:
                    updates.append((address(bd),after))
            if old_count!=new_count:
                if old_count<len(bank):
                    links.append((address(bank[old_count-1])+28,0x1f<<26,(bank[old_count]<<27)|(1<<26)))
                if new_count<len(bank):
                    links.append((address(bank[new_count-1])+28,0x1f<<26,0))
        for address,value in updates:
            npu_write32(address=address,value=value)
        for address,mask,value in (*layout,*links):
            npu_maskwrite32(address=address,mask=mask,value=value)

    @staticmethod
    def _task_shape(tile, direction, channel, frames, repeat, token, *, mutable=False):
        return (tile.col.value,tile.row.value,direction,channel,repeat,token,
                tuple((str(f.data.type.element_type),None if mutable else f.length,f.packet,f.locks,f.dimensions)
                      for f in frames)
                if tile.row.value==0 else frames)

    @classmethod
    def fixed_signature(cls, specs, terminal):
        return tuple(cls._task_shape(*spec) for spec in specs), tuple(terminal)

    def launch(self, specs, terminal, *, synchronize=True, remap=None, update_linear_lengths=False, linear_bank=0,
               remap_on_config=False, terminal_short_repeat=False, window_banks=(), uniform_suffix=False):
        if self.pending:
            raise ValueError('previous resident wave has no terminal fence')
        if remap_on_config and remap is None:
            raise ValueError('logical BO reconfiguration requires a remap')
        terminal = tuple(terminal)
        if linear_bank and (len(specs)!=1 or not update_linear_lengths or not 1<=linear_bank<=16 or remap):
            raise ValueError('fixed linear bank requires one mutable shim task')
        if uniform_suffix and (len(window_banks)!=1 or len(specs)!=1):
            raise ValueError('suffix replay needs a single resident shim bank')
        if window_banks and (len(window_banks)!=len(specs) or not 0<sum(window_banks)<=16 or
                             linear_bank or remap or terminal_short_repeat or update_linear_lengths):
            raise ValueError('fixed byte-window banks need independent shim chains')
        shapes, offsets, lengths, active_bds, padded = [], [], [], [], []
        for index,(tile,direction,channel,frames,repeat,token) in enumerate(specs):
            shim=tile.row.value==0
            mutable=(update_linear_lengths and shim and token and index in terminal and
                     all(f.dimensions is None and f.packet is None and f.locks is None for f in frames))
            active_bds.append(len(frames))
            bank = window_banks[index] if window_banks else linear_bank
            if bank:
                if not shim or not token or index not in terminal or repeat or not 0<len(frames)<=bank or (linear_bank and not mutable):
                    raise ValueError('invalid fixed shim bank launch')
                padding=(frames[-1],)*(bank-len(frames))
                frames=padding+tuple(frames) if uniform_suffix else tuple(frames)+padding
            padded.append((tile,direction,channel,frames,repeat,token))
            words=tuple(f.length//4 for f in frames) if mutable else ()
            if mutable and any(str(f.data.type.element_type) not in ResidentDmaWave.MUTABLE_WORD_ELEMENTS or
                               f.length%4 or not 0<f.length//4<1<<32 for f in frames):
                raise ValueError('mutable shim BDs need whole-word, linear byte transfers')
            if terminal_short_repeat and not (shim and token and index in terminal and
                    len(frames) == 1 and 0 <= repeat < 64 and frames[0].dimensions and
                    len(frames[0].dimensions) == 4 and 0 < repeat+1 <= frames[0].dimensions[0][0] <= 64):
                raise ValueError('short replay needs one fenced shim BD with an iteration field')
            if window_banks:
                fields=tuple(self._byte_window_fields(f) for f in frames)
                if uniform_suffix and len(set(fields))!=1:
                    raise ValueError('suffix entry needs identical descriptor geometry')
                shapes.append((tile.col.value,direction,channel,token,bank,fields[0] if uniform_suffix else None))
                lengths.append(fields)
            else:
                shapes.append(self._task_shape(tile,direction,channel,frames,
                                               None if terminal_short_repeat else repeat,token,mutable=mutable))
                lengths.append(words)
            patches = tuple(self._patch(f) for f in frames) if shim else ()
            offsets.append(tuple(remap(*patch) for patch in patches) if remap else patches)
        lengths=tuple(lengths)
        signature = tuple(shapes), tuple(terminal)
        if uniform_suffix:
            # An out-of-stride RHS uses equal-size linear descriptors. Leave
            # the chain fixed and enter at the suffix for a short segment.
            n, = active_bds
            if self.signature is None and n!=window_banks[0]:
                raise ValueError('suffix bank needs a full first segment')
            start = window_banks[0]-n
            if start:
                offsets[0]=self.patches[0][:start]+offsets[0][start:]
            active_bds=[window_banks[0]]
        if (linear_bank or window_banks) and not uniform_suffix and signature==self.signature:
            # Unlinked suffix stays programmed exactly as it was. Remember
            # its addresses/fields so a later expansion patches what changed.
            lengths=tuple(new[:n]+old[n:] for n,old,new in zip(active_bds,self._lengths,lengths,strict=True))
            offsets=[new[:n]+old[n:] for n,old,new in zip(active_bds,self.patches,offsets,strict=True)]
        if signature == self.signature and all(off % 4 == 0 for items in offsets for _, off in items):
            self._update_fields(lengths,active_bds)
            for index,(task,old,new) in enumerate(zip(self.tasks,self.patches,offsets,strict=True)):
                if new:
                    live=active_bds[index]
                    delta=[None if a==b or j>=live else b for j,(a,b) in enumerate(zip(old,new,strict=True))]
                    options = {'active_lengths':lengths[index][:live]} if linear_bank else {}
                    if terminal_short_repeat:
                        repeat = specs[index][4]
                        if task.repeat_count != specs[index][3][0].dimensions[0][0]-1:
                            raise ValueError('short replay can only follow a full shim iteration')
                        options['repeat_count'] = repeat
                    if uniform_suffix and start:
                        options['entry'] = start
                    self.dma.replay_shim_chain(task,delta,**options)
                elif task.lease.channel.row==1:
                    self.dma.replay_memtile_task(task)
                else:
                    from aie.dialects.aiex import npu_write32
                    self.dma.resources.require_active((task.lease,))
                    address,value=queue_command(task.lease.channel,task.lease.descriptors[0],task.repeat_count)
                    npu_write32(address=address,value=value)
        else:
            if remap is not None and not remap_on_config:
                raise ValueError('logical BO replay requires a preconfigured matching template')
            if remap_on_config and (remap is None or self.signature is None or not self._drained or
                                    any(not items for items in offsets)):
                raise ValueError('logical BO reconfiguration requires a previously fenced shim template')
            self.finish()
            self.tasks = tuple(self.dma.configure(t,d,ch,f,repeat_count=r,issue_token=token,
                                                  **({'active_bds':count} if linear_bank or window_banks else {}))
                               for (t,d,ch,f,r,token),count in zip(padded,active_bds,strict=True))
            if linear_bank or window_banks:
                # A configured bank is one MLIR chain. Unlink the inactive
                # suffix after configuration and before the first push.
                from aie.dialects.aiex import npu_maskwrite32
                for task,count in zip(self.tasks,active_bds,strict=True):
                    lease=task.lease
                    if count<len(lease.descriptors):
                        bd=lease.descriptors[count-1]
                        npu_maskwrite32(address=(lease.channel.column<<25)|(0x1D01C+bd*0x20),
                                        mask=0x1f<<26,value=0)
            if remap is not None and remap_on_config:
                # The old bank is fenced and freed above. Override the new
                # descriptors' physical BO patches before their first push.
                from aie.dialects.aiex import npu_address_patch
                for task, items in zip(self.tasks, offsets, strict=True):
                    for bd, (argument, offset) in zip(task.lease.descriptors, items, strict=True):
                        if offset % 4 or not 0 <= offset < 1 << 32:
                            raise ValueError('logical BO reconfiguration requires aligned I32 offsets')
                        npu_address_patch(addr=(task.lease.channel.column << 25) | (0x1D004 + bd * 0x20),
                                          arg_idx=argument, arg_plus=offset)
            self.dma.start(*self.tasks)
            self.signature = signature
        self._drained=frozenset()
        self._lengths=lengths
        self._active_bds=tuple(active_bds)
        self.pending = terminal
        if synchronize:
            self.fence()
        self.patches = offsets
        # A shortened tail stops inside the hardware iteration ring: do not
        # replay it again as though that ring had wrapped back to its start.
        if terminal_short_repeat and any(r+1 < f[0].dimensions[0][0] for _,_,_,f,r,_ in specs):
            self.signature = None

    def fence(self):
        for i in self.pending:
            self.dma.sync_shim_token(self.tasks[i])
        if self.pending:
            self._drained=frozenset(self.pending)
        self.pending = ()

    def finish(self):
        if self.pending:
            raise ValueError('cannot free an unfenced resident wave')
        self.dma.free_synced(self.tasks)
        self.tasks = ()
        self.signature = None
        self.patches = ()
