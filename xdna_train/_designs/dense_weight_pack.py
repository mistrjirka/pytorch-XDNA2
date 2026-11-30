"""Device F/D packing from the native tiled Adam P field via pack_half."""
from dataclasses import dataclass
from math import prod

from adam_engine import PACK_ONLY
from dense_window_stream import _Slots
from dma_program import DmaFrame, DmaLocks, ResidentDmaWave
from stage_storage import require_integer
from dense_state_order import MAX_PANEL

REQUIRED = ('dense_pack_k','dense_pack_o','dense_pack_transpose','dense_pack_bias')
FIELDS = (*REQUIRED,'dense_pack_bias_format','dense_pack_bias_values','dense_pack_panel','dense_pack_bias_only')


def dense_pack_spec(options):
    if set(options)-set(FIELDS) or not set(REQUIRED)<=options.keys():
        raise ValueError('dense pack requires only its four geometry fields and optional bias layout')
    return DensePack(*(options.get(name,0) for name in FIELDS))
CHUNK = 1024
STATE_WORDS = 5 * CHUNK // 2
OBJECT_WORDS = 9216 // 4
HALF_WORDS = OBJECT_WORDS // 2
COLS, ROWS = 8, 4
MAX_ITER, MAX_STRIDE = 64, (1 << 20) - 1


@dataclass(frozen=True)
class DensePack:
    k: int
    o: int
    transpose: int
    bias: int
    bias_format: int = 0
    bias_values: int = 0
    panel: int = 0
    bias_only: int = 0

    def __post_init__(self):
        for n in ('k','o'):
            require_integer(getattr(self,n),n)
        for n in ('transpose','bias','bias_format','bias_values','panel','bias_only'):
            require_integer(getattr(self,n),n,minimum=0)
        if (self.k%128 or self.o%128 or self.transpose>1 or self.bias>1 or
                self.transpose and self.bias or self.panel%128 or self.panel>MAX_PANEL):
            raise ValueError('invalid dense pack padded geometry or mode')
        if self.bias_only not in (0,1) or self.bias_only and (not self.bias or self.transpose):
            raise ValueError('bias-only pack requires a forward bias layout')
        if (self.bias and (self.bias_format not in (1,2) or not self.o-128 < self.bias_values <= self.o)
                or not self.bias and (self.bias_format or self.bias_values)):
            raise ValueError('dense bias needs its actual layout and unpadded output width')

    @property
    def key(self):
        base = f'adam_dense_pack_k{self.k}_o{self.o}_t{self.transpose}_j{self.bias}'
        return (base + (f'_f{self.bias_format}_v{self.bias_values}' if self.bias else '')
                + (f'_p{self.panel}' if self.panel else '') + ('_bonly' if self.bias_only else ''))

    @property
    def bias_words(self):
        if self.bias_format==2:
            return ((self.bias_values+CHUNK-1)//CHUNK)*STATE_WORDS
        return max(1,(self.bias_values+1)//2)

    def bias_phases(self):
        """Full 64-lane runs and at most two partial/padded halves."""
        if not self.bias:
            return
        def source(half):
            base = 64*half
            if self.bias_format==2:
                return base//CHUNK*STATE_WORDS + CHUNK + base%CHUNK//2
            return base//2

        half_count = self.bias_values//64
        step_out = HALF_WORDS + self.reductions*OBJECT_WORDS
        # Consecutive halves have alternating target gaps (bias at the end
        # of each block). Use separate half stripes, and split at P fields.
        columns = [[] for _ in range(COLS)]
        i = 0
        for parity in (0,1):
            half = parity
            while half < half_count:
                frames = (half_count-half+1)//2
                if self.bias_format==2:
                    frames = min(frames,(CHUNK//64-half%(CHUNK//64)+1)//2)
                n = min(MAX_ITER,frames) if step_out+HALF_WORDS <= MAX_STRIDE else 1
                dst = ((half//2)*(self.reductions+1)+self.reductions)*OBJECT_WORDS + parity*HALF_WORDS
                ad = ((n,64),(1,1),(1,1),(32,1)) if n>1 else ((32,1),)
                bd = ((n,step_out+HALF_WORDS),(1,1),(2,HALF_WORDS//2),(HALF_WORDS//2,1)) if n>1 else ((2,HALF_WORDS//2),(HALF_WORDS//2,1))
                columns[i%COLS].append((n,source(half),ad,dst,bd))
                i += 1
                half += 2*n
        if i:
            yield 66,128,columns
        for half in range(half_count,self.blocks*2):
            lanes = max(0,min(64,self.bias_values-64*half))
            words = max(1,(lanes+1)//2)
            dst = ((half//2)*(self.reductions+1)+self.reductions)*OBJECT_WORDS + half%2*HALF_WORDS
            cols = [[] for _ in range(COLS)]
            cols[0].append((1,source(half if lanes else 0),((words,1),),dst,((2,HALF_WORDS//2),(HALF_WORDS//2,1))))
            yield lanes+2,words*4,cols

    @property
    def blocks(self):
        return (self.k if self.transpose else self.o)//128

    @property
    def reductions(self):
        return (self.o if self.transpose else self.k)//64

    @property
    def state_words(self):
        chunks = self.k*self.o//CHUNK
        return ((chunks+31)//32)*32*STATE_WORDS

    @property
    def output_words(self):
        return self.blocks*(self.reductions+self.bias)*OBJECT_WORDS

    @property
    def extent(self):
        return self.blocks if self.transpose else self.reductions

    @property
    def lines(self):
        return self.reductions if self.transpose else self.blocks

    def offsets(self,line,first,half):
        # Keep the word-coordinate ABI of parameter_pack_layout.h:DensePackLayout.
        if self.panel:
            from dense_state_order import chunk as ordinal
            co,ci=(line*64,first*128+half*64) if self.transpose else (line*128+half*64,first*64)
            obj=first*self.reductions+line if self.transpose else line*(self.reductions+self.bias)+first
            return ordinal(co,ci,self.k,self.o,self.panel)*STATE_WORDS+CHUNK,obj*OBJECT_WORDS+half*HALF_WORDS
        if self.transpose:
            chunk = line//2*(self.k//64)*8 + first*16 + half*8 + line%2*4
            obj = first*self.reductions+line
        else:
            chunk = (line*self.reductions+first)*8 + half*4
            obj = line*(self.reductions+self.bias)+first
        return chunk*STATE_WORDS+CHUNK, obj*OBJECT_WORDS+half*HALF_WORDS

    def _panel_runs(self):
        # Adjacent object halves in the counted co rectangle are disjoint.
        # Give groups of four halves to four rows without changing either
        # BO layout or shim repeat; keep the residual halves in a short
        # phase (including a co-block jump beyond the shim stride field).
        columns={rows:[[] for _ in range(COLS)] for rows in (4,2)}
        indices={4:0,2:0}
        def add(rows,run):
            columns[rows][indices[rows]%COLS].append(run)
            indices[rows]+=1
        piece = HALF_WORDS // 2
        block_stride = (self.reductions + self.bias) * OBJECT_WORDS
        # Persistent P panels are bounded by the 20-bit state stride.
        for co in range(0, self.o, self.panel):
            width = min(self.panel, self.o - co)
            if not self.transpose:
                blocks = width // 128
                # A counted co-block jump has a 20-bit word stride. If
                # it cannot fit, count one block and keep the ci repeat.
                stripe = blocks if block_stride <= MAX_STRIDE else 1
                for block in range(0, blocks, stripe):
                    count = min(stripe, blocks - block)
                    bulk=count//2*2
                    for rows,begin,live in ((4,block,bulk),(2,block+bulk,count-bulk)):
                        if not live:continue
                        for first in range(0,self.extent,MAX_ITER):
                            n=min(MAX_ITER,self.extent-first)
                            src,dst=self.offsets(co//128+begin,first,0)
                            ad=((n,width//16*STATE_WORDS),(1,1),(8*live,STATE_WORDS),(CHUNK//2,1))
                            bd=((n,OBJECT_WORDS),(live,block_stride if live>1 else 1),(4,piece),(piece,1))
                            add(rows,(n,src,ad,dst,bd))
            else:
                # Each co64 contributes four consecutive P chunks and
                # one same-half object. Repeat over ci128 when both
                # source and target jumps fit, otherwise split there.
                count = width // 64
                ds, dt = width // 8 * STATE_WORDS, block_stride
                limit = MAX_ITER if max(ds, dt) <= MAX_STRIDE else 1
                bulk=count//4*4
                for rows,begin,live in ((4,0,bulk),(2,bulk,count-bulk)):
                    if not live:continue
                    for half in range(2):
                        for first in range(0,self.extent,limit):
                            n=min(limit,self.extent-first)
                            src,dst=self.offsets(co//64+begin,first,half)
                            ad=((n,ds if n>1 else 0),(1,1),(4*live,STATE_WORDS),(CHUNK//2,1))
                            bd=((n,dt if n>1 else 0),(live,OBJECT_WORDS),(2,piece),(piece,1))
                            add(rows,(n,src,ad,dst,bd))
        for rows in (4,2):
            if indices[rows]:yield rows,columns[rows]

    def phases(self):
        if self.panel:
            yield from self._panel_runs()
            return

        def source_stride(line):
            return (16 if self.transpose else 8)*STATE_WORDS
        ds = max(source_stride(line) for line in range(self.lines))
        dt = (self.reductions if self.transpose else 1)*OBJECT_WORDS
        first = 0
        # A smaller core stripe can retain the fourth-axis repeat when
        # four cores would push the stride beyond the 20-bit field.
        max_step=max(ds,dt)
        candidates=tuple(n for n in (ROWS,ROWS//2,1) if n==1 or max_step<=MAX_STRIDE)
        best=max(candidates,key=lambda n:n*(MAX_ITER if n*max_step<=MAX_STRIDE else 1))
        for rows in (n for n in candidates if n<=best):
            end = self.extent//rows*rows
            if first==end:
                continue
            limit = MAX_ITER if rows*max(ds,dt)<=MAX_STRIDE else 1
            columns = [[] for _ in range(COLS)]
            index = 0
            for line in range(self.lines):
                for half in range(2):
                    for pos in range(first,end,limit*rows):
                        rounds = min(limit,(end-pos)//rows)
                        source,target = self.offsets(line,pos,half)
                        def dims(a,b,last):
                            counted = ((rows,a),b,(last,1))
                            if rounds>1:
                                return ((rounds,rows*a),*counted)
                            return counted if rows>1 else counted[1:]
                        columns[index%COLS].append((rounds,source,dims(source_stride(line),(4,STATE_WORDS),CHUNK//2),
                                                     target,dims(dt,(2,HALF_WORDS//2),HALF_WORDS//2)))
                        index += 1
            yield rows,columns
            first=end


def _emit_phase(program,dma,source,target,transpose,rows,columns,complete,*,mode=0,ib=4*CHUNK*2):
    from aie.dialects.aie import DMAChannelDir as D
    from aie.dialects.aiex import npu_write32
    from broadcast_split_dataflow import PACKET_ROWS, lock_value_address

    array = program.array
    program.select_engine('state', active=lambda col, row: bool(columns[col]) and row < rows)
    cl = program.placement.core.stage('state')
    ml = program.placement.memory.stage('state')
    ci,co = cl.frame('in'),cl.frame('out')
    mi,mo = ml.frame('in'),ml.frame('out')
    ob = HALF_WORDS*4

    def slabs(run):
        n, _, ad, _, bd = run
        incoming = 4 * prod(x for x, _ in ad[-3:])
        outgoing = 4 * prod(x for x, _ in bd[-3:])
        count, tail = divmod(incoming, rows * ib)
        if tail or outgoing != count * rows * ob:
            raise ValueError('dense pack BD does not carry balanced complete core slabs')
        return n * count

    rings = [[] for _ in columns]
    counts = [0]*COLS
    for col,runs in enumerate(columns):
        total = sum(map(slabs, runs))
        mem = array.memory[col]
        locks = mem.locks
        def write(r,lock,value):
            npu_write32(address=lock_value_address(col,r,lock),value=value)
        def ring(tile,direction,ch,layout,fs):
            rings[col].append(_Slots(dma,tile,direction,ch,layout.frame.depth,total,fs))
        if total:
            write(1,0,mi.frame.depth*rows)
            ring(mem.tile,D.S2MM,4,mi,lambda slot:[DmaFrame(mem.arena,rows*ib,mi.slot_offset(slot),
                locks=DmaLocks(locks[0],locks[1],rows,rows))])
            ring(mem.tile,D.MM2S,0,mi,lambda slot:[DmaFrame(mem.arena,ib,mi.slot_offset(slot)+r*ib,
                locks=DmaLocks(locks[1],locks[0]),packet=(0,PACKET_ROWS[r])) for r in range(rows)])
            ring(mem.tile,D.MM2S,1,mo,lambda slot:[DmaFrame(mem.arena,ob,mo.slot_offset(slot)+r*ob,
                locks=DmaLocks(locks[3+2*r],locks[2+2*r])) for r in range(rows)])
        for row,core in enumerate(array.cores[col]):
            active = total if row<rows else 0
            for word,value in enumerate((mode,0,PACK_ONLY,0,0 if transpose else active,active if transpose else 0)):
                core.parameters[word]=value
            if not active:
                continue
            ie,iff,_,_,oe,of,_ = core.locks
            write(row+2,0,ci.frame.depth)
            write(row+2,4,co.frame.depth)
            write(1,2+2*row,mo.frame.depth)
            free,full = locks[2+2*row:4+2*row]
            ring(mem.tile,D.S2MM,row,mo,lambda slot:[DmaFrame(mem.arena,ob,mo.slot_offset(slot)+row*ob,
                locks=DmaLocks(free,full))])
            ring(core.tile,D.S2MM,0,ci,lambda slot:[DmaFrame(core.arena,ib,ci.slot_offset(slot),locks=DmaLocks(ie,iff))])
            ring(core.tile,D.MM2S,0,co,lambda slot:[DmaFrame(core.arena,ob,co.slot_offset(slot),locks=DmaLocks(of,oe))])
    for col,cores in enumerate(array.cores):
        for row in range(len(cores)):
            npu_write32(address=lock_value_address(col,row+2,6),value=1)

    resident=ResidentDmaWave(dma)
    epochs={}
    # Overflow stripes are same-geometry resident replays, not new BDs.
    # Group equal descriptors before launch so only addresses change.
    for index in range(max(map(len,columns))):
        signature=tuple((runs[index][0],runs[index][2],runs[index][4]) if index<len(runs) else () for runs in columns)
        epochs.setdefault(signature,[]).append(index)
    for index in (i for indices in epochs.values() for i in indices):
        tasks,drains=[],[]
        for col,runs in enumerate(columns):
            if index>=len(runs):
                continue
            n,a,ad,b,bd=runs[index]
            counts[col]+=slabs(runs[index])
            for ring in rings[col]:
                # Prequeue up to 4 entries of 256 ring passes; locks protect slots.
                if ring.whole is not None:
                    pending = len(dma._rings[id(ring.whole)].ends)
                    ahead = min(ring.full, ring.starts + (4 - pending) * 256)
                    entries = pending + (ahead - ring.starts + 255) // 256
                else:
                    ahead, entries = 0, 0
                tail = ring.tail if ahead == ring.full and entries < 4 else 0
                ring.queue(dma, min(ring.total, ahead * ring.depth + tail))
                if counts[col] > ahead * ring.depth + (ring.tail if ring.tail_started else 0):
                    raise ValueError('dense pack wave exceeds the 4x256 local DMA queue bound')
            shim=array.shims[col]
            tasks.append((shim,D.MM2S,0,(DmaFrame(source,prod(x for x,_ in ad[-3:]),a,dimensions=ad),),n-1,False))
            drains.append((shim,D.S2MM,0,(DmaFrame(target,prod(x for x,_ in bd[-3:]),b,dimensions=bd),),n-1,True))
        resident.launch((*drains,*tasks),range(len(drains)))
        for col in range(COLS):
            for ring in rings[col]:
                ring.progress(dma,counts[col])
    resident.finish()
    complete(tuple(t for col in rings for ring in col for t in ring.tasks))


def emit_dense_pack(program,dma,state,bias,output,spec,complete):
    if not spec.bias_only:
        for rows,columns in spec.phases():
            _emit_phase(program,dma,state,output,spec.transpose,rows,columns,complete)
    # Only one 64-lane half per output strip; this path is small by construction.
    for mode,length,columns in spec.bias_phases():
        _emit_phase(program,dma,bias,output,False,1,columns,complete,mode=mode,ib=length)
