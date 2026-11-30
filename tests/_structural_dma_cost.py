"""Inspect real, verified runtime-sequence IR with preinstalled mlir-aie bindings.

Static core/image operations are excluded from command counts. A separate
instruction-only encoder is allowed only with matching cached image facts;
no image, kernel, backend or device is built or run.
"""
from collections import Counter
import json
from pathlib import Path
import shlex
import tempfile
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'xdna_train/_designs'))

# Each fixture supplies payload directions independently of the emitted IR.
# Port 4's worker marker never counts as the operator's output.
PORTS = {
    'conv3x3w': {0: 'MM2S', 1: 'MM2S', 2: 'S2MM'},
    'conv3x3w_dw': {0: 'MM2S', 1: 'MM2S', 2: 'S2MM', 3: 'S2MM'},
    'adam': {0: 'MM2S', 2: 'S2MM'},
    'dense_adam': {0:'MM2S', 1:'MM2S', 2:'S2MM', 3:'S2MM', 4:'S2MM'},
    'float_loss': {0: 'MM2S', 2: 'S2MM'},
    'float_ce': {0: 'MM2S', 2: 'S2MM'},
    'float_ce_log': {0: 'MM2S', 2: 'S2MM'},
    'float_mean': {0: 'MM2S', 2: 'S2MM'},
    'float_reduce': {0: 'MM2S', 1: 'MM2S', 2: 'S2MM'},
    'adaptive_sweep': {0: 'MM2S', 2: 'S2MM'},
    'copy': {0: 'MM2S', 2: 'S2MM'},
    'halfword_copy': {0: 'MM2S', 1: 'MM2S', 2: 'S2MM'},
}


def runtime_counts(sequence):
    """Count op kinds separately: equal totals can hide growth in BDs/fences."""
    counts = Counter()

    def visit(operation):
        if operation.name.startswith(('aiex.', 'aie.')):
            counts[operation.name] += 1
        for region in operation.regions:
            for block in region.blocks:
                for child in block.operations:
                    visit(child.operation)

    for region in sequence.regions:
        for block in region.blocks:
            for child in block.operations:
                visit(child.operation)
    return counts


def emit(family, expected_key, args, *, encode_unlinked=False, resident_cost=None, selection=None, mixed_window=False):
    # Import only designs (not the package) and the preinstalled IR bindings.
    from aie.dialects.aie import AIEDevice, device
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from dma_program import ProgramDma
    from engine_catalogue import ProgramSelection
    from program_catalogue import (IMAGE_ENGINES, AdaptiveSweepRequest, CopyRequest, DwRequest,
                                   FloatCELogRequest, FloatCENllRequest, FloatCERequest, FloatLossRequest, FloatMeanRequest,
                                   DenseOptimizerRequest, FloatReduceRequest, HalfwordCopyRequest, OptimizerRequest,
                                   ProgramRequest, WindowRequest)
    from program_streams import create_program_stream
    import shared_engines
    from shared_program import emit_program, program_source_identity
    from xdna_tools.toolchain import cache_root, toolchain_dir

    tokens = shlex.split(args)
    if not tokens or len(tokens) % 2:
        raise ValueError(f'invalid native recipe: {args!r}')
    options = {}
    for opt, value in zip(tokens[::2], tokens[1::2], strict=True):
        name = opt.removeprefix('--').replace('-', '_')
        if family == 'conv3x3w' and name == 'max':
            name = 'maxp'  # native Window Descriptor option spelling
        if not opt.startswith('--') or name in options:
            raise ValueError(f'invalid native recipe option: {opt!r}')
        options[name] = int(value) if value.isdecimal() and name != 'log_softmax_rows' else value
    fold = 'fold_worker_batch' in options
    sample = 'sample_stream_batch' in options
    ordinary = family == 'conv3x3w' and 'groups' in options
    window = ('fold_worker' if fold else 'sample_stream' if sample else
              'copy' if options.get('split') else 'coef' if options.get('coef') else
              'pool' if options.get('pool') else 'sum' if options.get('add') else
              'max' if options.get('maxp') else 'conv' if ordinary else 'dense')
    fragments = tuple(name for name in ('prologue', 'stats', 'epilogue') if options.get(name))
    if selection is not None and family == 'conv3x3w':
        engines, fragments = map(tuple, selection)
        if len(engines) == 1:
            window = engines[0]
    else:
        engines = (window,)
    variant = {
        'conv3x3w': lambda: WindowRequest(ProgramSelection(engines, fragments)),
        'conv3x3w_dw': DwRequest, 'adam': OptimizerRequest, 'dense_adam': DenseOptimizerRequest,
        'float_loss': FloatLossRequest,
        'float_ce': FloatCERequest, 'float_ce_log': FloatCELogRequest, 'float_ce_nll': FloatCENllRequest, 'float_mean': FloatMeanRequest,
        'float_reduce': FloatReduceRequest, 'adaptive_sweep': AdaptiveSweepRequest, 'copy': CopyRequest,
        'halfword_copy': HalfwordCopyRequest,
    }[family]()
    builder = getattr(shared_engines, IMAGE_ENGINES[variant.name].adapter)
    engine = builder(variant.selection) if isinstance(variant, WindowRequest) else builder()
    request = ProgramRequest((variant,DwRequest(),CopyRequest()) if mixed_window else (variant,))
    source = program_source_identity()
    facts_dir = cache_root() / 'programs' / source / request.identity
    placement, bytes_reason = matching_placement(facts_dir, source, request, engine)
    stream = create_program_stream(request, family, options)
    if stream.key != expected_key:
        raise ValueError(f'native recipe key {expected_key!r} != design key {stream.key!r}')
    expected = ({0:'MM2S',1:'MM2S',2:'S2MM'} if family=='float_ce_nll' else dict(PORTS[family]))
    if family=='float_ce_log' and str(options.get('log_softmax_rows','')).count('x')==3:
        expected[1]='MM2S'
    if window == 'copy' or (ordinary and (options.get('merge') or options.get('fold') or options.get('unfold'))):
        del expected[1]  # split transport has no coefficient read
    if ordinary and options.get('add') == 2 and options.get('out_rs') == 128 and options.get('srcs') == '1:64,1:64' and not fragments:
        del expected[1]  # plain fixture uses input 5 for the second X, not B
    if ordinary and options.get('epilogue'):
        expected[3] = 'MM2S'
    if family == 'conv3x3w_dw' and 'dw_project_dense' in options:
        del expected[1]  # unused coefficient port; scratch is a separate BO
        expected[3]='S2MM'
    elif family == 'conv3x3w_dw' and 'map_rows' not in options:
        if not (options.get('flat_cin') or options.get('snapshot')):
            del expected[3]
        if options.get('bias_channels'):
            expected[4] = 'S2MM'  # argument 5 is the worker marker for this variant
    raster_sigmoid = family == 'float_reduce' and str(options.get('loss_reduce', '')).startswith('sigmoid,')
    if fold or sample or raster_sigmoid or (family == 'float_reduce' and
                          len(reduce_fields := str(options.get('loss_reduce', '')).split(',')) == 3 and
                          reduce_fields[1] in ('3', '4', '12', '13', '16')):
        del expected[1]
    if family == 'halfword_copy' and options['halfword_copy'].startswith('n,'):
        del expected[1]  # both lane envelopes use the same NCHW source
    if family == 'halfword_copy' and not options['halfword_copy'].startswith(('a,','l,','n,','q,','r,','s,')):
        text=options['halfword_copy']
        if text.startswith('p,'):
            del expected[1]  # both aligned word envelopes are in argument 0
        else:
            from halfword_copy import HalfwordCopy
            if not any(wave[4] for wave in HalfwordCopy(text).transport()):
                del expected[1]
    if family == 'halfword_copy' and options['halfword_copy'].startswith('r,'):
        from halfword_copy import HalfwordRaster
        _,_,_,_,old,_,first,_,_,_,second,*_ = HalfwordRaster(options['halfword_copy']).fields
        if not first:
            del expected[0]
        if not old:
            del expected[1]
        if second:
            expected[3]='MM2S'
    if options.get('dense_pack_bias') or 'bf16_add' in options:
        expected[1] = 'MM2S'

    traffic = Counter()
    shim_commands = Counter()

    class ProbeDma(ProgramDma):
        def __init__(self, arguments):
            super().__init__()
            self.arguments = arguments
            self.shim = {}

        def configure(self, tile, direction, channel, frames, **kw):
            frames = tuple(frames)
            task = super().configure(tile, direction, channel, frames, **kw)
            if task.lease.channel.row == 0:
                self.shim[id(task)] = task, frames, kw.get('active_bds',len(frames))
                shim_commands[f'{direction.name}_bds'] += len(frames)
            return task

        def start(self, *tasks):
            super().start(*tasks)
            for task in tasks:
                if task.lease.channel.row != 0:
                    continue
                _, frames, active = self.shim[id(task)]
                direction = task.lease.channel.direction.name
                shim_commands[f'{direction}_starts'] += 1
                for frame in frames[:active]:
                    for port, argument in enumerate(self.arguments):
                        if frame.data == argument:
                            traffic[port, direction] += frame.length * (task.repeat_count + 1)

        def replay_shim(self, task, argument, byte_offset):
            super().replay_shim(task, argument, byte_offset)
            direction=task.lease.channel.direction.name
            shim_commands[f'{direction}_starts'] += 1
            traffic[argument,direction] += sum(f.length for f in self.shim[id(task)][1])*(task.repeat_count+1)

        def replay_shim_chain(self, task, patches, *, repeat_count=None, active_lengths=None, entry=0):
            patches = tuple(patches)
            super().replay_shim_chain(task, patches, repeat_count=repeat_count,active_lengths=active_lengths,entry=entry)
            direction = task.lease.channel.direction.name
            shim_commands[f'{direction}_starts'] += 1
            frames = self.shim[id(task)][1]
            repeat = task.repeat_count if repeat_count is None else repeat_count
            active = len(frames) if active_lengths is None else len(active_lengths)
            for i,(f, patch) in enumerate(zip(frames[entry:active], patches[entry:active], strict=True),start=entry):
                argument = self.arguments.index(f.data) if patch is None else patch[0]
                traffic[argument,direction] += (f.length if active_lengths is None else 4*active_lengths[i])*(repeat+1)

    from _resident_dma_probe import measure_resident

    def build(fixed=False, breakdown=False):
      with measure_resident(), mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2)
        def dev():
            image = emit_program(placement)

            @runtime_sequence(*stream.argument_types)
            def sequence(*arguments):
                dma = ProgramDma() if fixed else ProbeDma(arguments)
                dma.probe_fixed = fixed
                dma.model_resident_rings = resident_cost is not None and (family in ('conv3x3w', 'conv3x3w_dw', 'adaptive_sweep', 'float_mean', 'float_loss', 'float_reduce') or is_dense_state or is_flat_cat or raster_sigmoid)
                if dma.model_resident_rings and not fixed:
                    dma.resident_cost = resident_cost
                if breakdown:
                    from unittest.mock import patch
                    from aie.dialects.aiex import npu_write32
                    complete = type(image).complete_stage
                    def marked(instance, *args, **kwargs):
                        npu_write32(address=0x1F060, value=0x1234ABCD)
                        result = complete(instance, *args, **kwargs)
                        npu_write32(address=0x1F060, value=0x1234ABCE)
                        return result
                    with patch.object(type(image), 'complete_stage', marked):
                        stream.emit(image, dma, *arguments)
                else:
                    stream.emit(image, dma, *arguments)
                if dma.resources._leases or dma._rings:
                    raise ValueError('emitter left live DMA resources at the action boundary')

        if not ctx.module.operation.verify():
            raise ValueError('runtime IR failed verification')
        seq, = [op.operation for block in dev.operation.regions[0].blocks
                for op in block.operations if op.operation.name == 'aie.runtime_sequence']
        counts = runtime_counts(seq)
        return counts, str(ctx.module) if bytes_reason is None or encode_unlinked else None

    is_dense_state=family=='adam' and any(k.startswith(('dense_pack_','dense_ingress_')) for k in options)
    is_flat_cat=family=='copy' and str(options.get('row_copy','')).startswith('cat,')
    start = time.perf_counter()
    counts, module = build()
    elapsed = time.perf_counter() - start
    issues = missing_dma(expected, traffic, counts)
    size = fixed_size = None
    if module is not None:
        if Path(sys.prefix).resolve() != (toolchain_dir() / 'env').resolve():
            bytes_reason = 'not running from the pinned compiler environment'
        elif program_source_identity() != source:
            bytes_reason = 'program sources changed during the probe'
        else:
            try:
                size = encode_instructions(module)
                if encode_unlinked and (is_flat_cat or is_dense_state or family in ('conv3x3w', 'conv3x3w_dw') or
                                        family=='halfword_copy' and options['halfword_copy'].startswith('n,')):
                    if resident_cost is not None and (is_flat_cat or is_dense_state or family in ('conv3x3w', 'conv3x3w_dw')):
                        breakdown = Counter()
                        fixed_size = encode_instructions(build(fixed=True, breakdown=True)[1], breakdown=breakdown)
                        resident_cost.update({f'fixed_bytes/{k}':v for k,v in breakdown.items()})
                    else:
                        fixed_size = encode_instructions(build(fixed=True)[1]) if counts['aiex.npu.address_patch'] else size
                elif encode_unlinked and family in ('adaptive_sweep','float_ce_log','float_ce_nll','float_reduce','float_mean','float_loss') and resident_cost is not None:
                    fixed_counts, fixed_module = build(fixed=True)
                    _, tagged_module = build(fixed=True, breakdown=True)
                    breakdown = Counter()
                    fixed_size = encode_instructions(fixed_module)
                    tagged_size = encode_instructions(tagged_module, breakdown=breakdown)
                    if tagged_size != fixed_size:
                        raise ValueError(f'fixed rows byte breakdown {tagged_size} != encoded {fixed_size}')
                    resident_cost.update({f'fixed_bytes/{k}':v for k,v in breakdown.items()})
                    resident_cost.update({f'fixed/{k}':v for k,v in fixed_counts.items()})
                bytes_reason = None
            except (OSError, RuntimeError, ValueError) as error:
                bytes_reason = f'instruction-only encoding failed: {error}'
                issues.append(bytes_reason)
    return counts, shim_commands, traffic, issues, elapsed, size, bytes_reason, source, fixed_size


def matching_placement(directory, source, request, engine):
    """Use exactly the image placement contract used by shared_program."""
    from shared_program import ProgramPlacement, place_program

    facts = directory / 'program.resources.json'
    reason = None
    if not facts.is_file() or not (directory / 'program.xclbin').is_file():
        reason = f'no matching cached image and resource facts at {directory}'
    else:
        try:
            report = json.loads(facts.read_text())
            budget = report['stack_budget']
            if type(budget) is not int or budget <= 0:
                raise ValueError('invalid stack budget')
            placement = place_program((engine,), stack_bytes=budget)
            expected = [[engine.name, engine.variant]]
            if (report['source_identity'] != source or report['request'] != expected or
                    report['stream_contract'] != request.stream_contract or
                    not isinstance(placement, ProgramPlacement) or report['static_identity'] != placement.identity):
                raise ValueError('image source, request or placement mismatch')
            return placement, None
        except (OSError, KeyError, TypeError, ValueError) as error:
            reason = f'incompatible cached resource facts at {facts}: {error}'
    proposal = place_program((engine,), stack_bytes=64)
    if not isinstance(proposal, ProgramPlacement):
        raise ValueError(f'placement rejected: {proposal}')
    return proposal, reason


def fixed_window_bytes(data):
    """Attribute the pinned NPU2 serialized transaction, excluding probe tags."""
    import struct
    words = struct.unpack(f'<{len(data)//4}I', data)
    counts = Counter(header=16)
    i, completion = 4, False
    while i < len(words):
        op = words[i] & 255
        size_index = {0:5, 1:3, 3:6, 128:1, 129:1}.get(op)
        if size_index is None:
            raise ValueError(f'unknown transaction opcode {op} in fixed window probe')
        size = words[i+size_index]
        if not size or size % 4 or i+size//4 > len(words):
            raise ValueError('malformed fixed-window transaction')
        address = words[i+2]
        row, local = (address>>20)&31, address&0xFFFFF
        if op == 0 and address == 0x1F060 and words[i+4] in (0x1234ABCD, 0x1234ABCE):
            completion = words[i+4] == 0x1234ABCD
            i += size//4
            continue
        if completion:
            kind = 'completion'
        elif op == 128:
            kind = 'data_barriers'
        elif op == 129:
            kind = 'address_patches'
        elif op in (0,1) and row >= 2 and local < 0x10000:
            kind = 'rtp'
        elif op == 1:
            kind = 'bd_config'
        elif op == 0 and (row >= 2 and 0x1F000 <= local < 0x1F100 or row == 1 and 0xC0000 <= local < 0xC0400):
            kind = 'lock_setup'
        else:
            kind = 'queue_control'
        counts[kind] += size
        i += size//4
    if completion:
        raise ValueError('unclosed completion marker in fixed-window transaction')
    return counts


def encode_instructions(module, *, breakdown=None):
    from aie.utils.compile.utils import compile_mlir_module

    with tempfile.TemporaryDirectory(prefix='structural-instructions-') as temp:
        binary = Path(temp) / 'stream.bin'
        compile_mlir_module(module, insts_path=str(binary), work_dir=temp,
                            options=['--no-compile', '--no-link', '--alloc-scheme=basic-sequential'])
        size = binary.stat().st_size
        if size == 0 or size % 4:
            raise ValueError(f'invalid encoded instruction length: {size}')
        if breakdown is not None:
            breakdown.update(fixed_window_bytes(binary.read_bytes()))
            return sum(breakdown.values())
        return size


def missing_dma(expected, traffic, counts):
    gaps = [f'port {port} missing {direction}' for port, direction in expected.items()
            if not traffic.get((port, direction), 0)]
    if not (counts.get('aiex.dma_await_task', 0) or counts.get('aiex.npu.sync', 0)):
        gaps.append('no DMA await')
    return gaps
