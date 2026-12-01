"""Compile catalogue-requested streams on their program's final static ABI."""
import inspect
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from program_catalogue import IMAGE_ENGINES, STREAM_ABI, ProgramRequest, WindowRequest
from shared_program import ProgramStream, build_program_image, build_program_stream, program_source_identity
from program_outcome import export_program_outcome
from program_resources import ResourceOverflow


def bind_stream_options(function, options, *, exclude=()):
    """Parse CLI/JSON values once, before entering trusted design functions."""
    if not isinstance(options, dict) or any(not isinstance(k, str) for k in options):
        raise ValueError("stream options must be an object with named fields")
    parameters = {name: p for name, p in inspect.signature(function).parameters.items() if name not in exclude}
    try:
        bound = inspect.Signature(parameters.values()).bind(**options)
    except TypeError as error:
        raise ValueError(f"invalid stream options: {error}") from error
    bound.apply_defaults()
    for name, value in bound.arguments.items():
        # An Optional field left at its None default (e.g. a non-stem
        # conv4_adam stream's stem_stride/stem_padding) passes through;
        # provided values still face the exact-type check below.
        if value is None and parameters[name].default is None:
            continue
        expected = str if parameters[name].annotation is str or isinstance(parameters[name].default, str) else int
        if type(value) is not expected:
            raise ValueError(f"stream option {name} must be {expected.__name__}")
    return dict(bound.arguments)


def create_program_stream(request, family, options):
    engine = request.engine_for(family)
    completion = STREAM_ABI["completion"]
    marker_offset = completion["region_bytes"]
    marker_type = np.ndarray[(marker_offset + completion["bytes"],), np.dtype[np.uint8]]

    def complete(program, dma, marker, upstream=()):
        program.complete_stage(engine.name, dma, marker, marker_offset, element_bytes=1, upstream=upstream)

    if engine.name == 'conv4_adam':
        from conv4_adam_fused import Conv4AdamFused, STATE_WORDS, emit as emit_four
        spec = Conv4AdamFused(**bind_stream_options(Conv4AdamFused, options))
        state = spec.chunks * STATE_WORDS
        maps = spec.controls()
        extents = (state, marker_offset//2 + maps.size, state, spec.recipes[0].object_layout().bytes//2,
                   (marker_offset + completion['bytes'])//2)
        types = tuple(np.ndarray[(n,), np.dtype[np.uint16]] for n in extents)
        def emit(program, dma, *args):
            emit_four(program, dma, *args, spec, lambda tasks: program.complete_stage(
                engine.name, dma, args[4], marker_offset//2, element_bytes=2, upstream=tasks),
                columns=8, map_offset=marker_offset//2)
        return ProgramStream(spec.key, types, emit)

    if engine.name == 'conv_adam':
        from adam import IN_OBJ
        from conv_adam_fused import ConvAdamFused
        from dense_adam_fused import emit_fused
        from state_gradient_input import NativeGradientInput, emit_native_gradient_input
        values = dict(options)
        copy_g = values.pop('copy_g', 0)
        g_s2 = values.pop('g_s2', 0)
        if copy_g not in (0, 1) or g_s2 not in (0, 1) or (g_s2 and not copy_g):
            raise ValueError('invalid resident convolution Adam G source')
        spec=ConvAdamFused(**bind_stream_options(ConvAdamFused,values))
        gradient = NativeGradientInput(spec.cin, spec.cout, g_s2, 1) if copy_g else None
        state=spec.state_chunks*IN_OBJ//2
        extents=(gradient.argument_words//2 if gradient else state,16,state,spec.pack_plan['F']//4,(marker_offset+completion['bytes'])//4)
        types=tuple(np.ndarray[(n,),np.dtype[np.int32]] for n in extents)
        def emit(program,dma,*args):
            if gradient:
                from conv3x3w_dw import S2_COLS
                emit_native_gradient_input(program,dma,args[0],gradient,s2_columns=S2_COLS,
                                           stage=engine.name,words_per_element=2)
            emit_fused(program,dma,*args,spec,lambda tasks:program.complete_stage(
                engine.name,dma,args[4],marker_offset//4,element_bytes=4,upstream=tasks),native_conv=True)
        return ProgramStream(spec.key+(f'_G{g_s2}' if gradient else ''),types,emit)

    if engine.name == 'dense_adam':
        from dense_adam_fused import DenseAdamFused, REGION_WORDS, emit_fused
        spec = DenseAdamFused(**bind_stream_options(DenseAdamFused,options))
        state = spec.forward.state_words
        extents = (state, REGION_WORDS+state//5, state, spec.forward.output_words,
                   REGION_WORDS+completion['bytes']//4)
        types = tuple(np.ndarray[(n,),np.dtype[np.int32]] for n in extents)
        def emit(program,dma,*args):
            emit_fused(program,dma,*args,spec,lambda tasks:program.complete_stage(
                engine.name,dma,args[4],marker_offset//4,element_bytes=4,upstream=tasks))
        return ProgramStream(spec.key,types,emit)

    if engine.name=='dw_spatial':
        from spatial_dw import SpatialDwStream
        return SpatialDwStream(**bind_stream_options(SpatialDwStream,options)).stream()
    if engine.name=='dw_dilated':
        from dilated_dw import DilatedDwStream
        return DilatedDwStream(**bind_stream_options(DilatedDwStream,options)).stream()

    from grouped_spatial import FAMILIES, GroupedSpatialStream
    if engine.name in FAMILIES:
        opts = bind_stream_options(GroupedSpatialStream,dict(options,name=engine.name))
        return GroupedSpatialStream(**opts).stream()

    if engine.name in ('spatial_window','spatial_window_bias'):
        from spatial_window import SpatialStream
        from window_stream import BufferTarget, WindowBuffers, WindowPlacement, create_window_stream
        shape=SpatialStream(**bind_stream_options(SpatialStream,options))
        key, recipe=shape.describe(with_bias=engine.name=='spatial_window_bias')
        descriptor=create_window_stream(**recipe)
        def emit(program,dma,x,b,c,xe,s):
            program.select_engine(engine.name)
            placement=WindowPlacement(program.placement.core,program.placement.memory)
            targets=WindowBuffers(*(BufferTarget(arg) for arg in (x,b,c,xe,s)))
            create_window_stream(placement=placement,**recipe).emit(
                program.array,dma,program.completed,targets,
                complete=lambda tasks: program.complete_stage(engine.name,dma,s,marker_offset//2,
                                                               element_bytes=2,upstream=tasks))
        return ProgramStream(IMAGE_ENGINES[engine.name].prefix+key,descriptor.argument_types,emit)

    if isinstance(engine, WindowRequest):
        from dense_sample_stream import FIELDS as SAMPLE_FIELDS, emit_sample_stream, sample_key, sample_spec
        if isinstance(options, dict) and set(SAMPLE_FIELDS) & options.keys():
            from ml_dtypes import bfloat16
            engine.selection.require('sample_stream')
            spec = sample_spec(options)
            a, c = (spec.sample_extent, spec.extent) if spec.inverse else (spec.extent, spec.sample_extent)
            args = tuple(np.ndarray[(n,), np.dtype[bfloat16]] for n in (a, 2, c, 2))

            def emit(program, dma, src, unused_b, dst, unused_xe, marker):
                emit_sample_stream(program, dma, spec, src, dst, marker, marker_offset,
                                   lambda: complete(program, dma, marker))

            return ProgramStream(sample_key(options), (*args, marker_type), emit)
        from dense_sample_fold import FOLD_FIELDS, emit_fold_stream, fold_key, fold_spec
        if isinstance(options, dict) and set(FOLD_FIELDS) & options.keys():
            from ml_dtypes import bfloat16
            engine.selection.require('fold_worker')
            spec = fold_spec(options)
            a, c = spec.image.extent, spec.sample_extent
            if spec.inverse:
                a, c = c, a
            args = tuple(np.ndarray[(n,), np.dtype[bfloat16]] for n in (a, 2, c, 2))

            def emit(program, dma, src, unused_b, dst, unused_xe, marker):
                emit_fold_stream(program, dma, spec, src, dst, lambda: complete(program, dma, marker))

            return ProgramStream(fold_key(options), (*args, marker_type), emit)
        from dense_window_stream import DENSE_FIELDS, argument_types, dense_key, dense_spec, emit_dense_window

        if isinstance(options, dict) and set(options).intersection(DENSE_FIELDS):
            if 'dense' not in engine.selection.engines:
                raise ValueError('dense stream requires a dense-capable window image')
            spec = dense_spec(options)

            def emit(program, dma, x, b, c, xe, s):
                program.select_engine(engine.name)
                emit_dense_window(program.array,dma,program.placement,x,b,c,spec,
                    complete=lambda tasks: program.complete_stage(engine.name,dma,s,marker_offset//2,
                                                                   element_bytes=2,upstream=tasks))

            return ProgramStream(dense_key(spec),argument_types(spec),emit)
        import conv3x3w as cw
        from window_stream import BufferTarget, WindowBuffers, WindowPlacement, create_window_stream

        options = bind_stream_options(cw.stream_schedule, options, exclude=("program", "engines"))
        options.update(engines="+".join(engine.selection.engines), program="+".join(engine.selection.fragments) or "none")
        descriptor = create_window_stream(**options)
        # Private carry in C's second patch region. Phase-local B and X
        # use origins into the original BOs, not a repack.
        phases = []
        region = 1 << 27
        if options['epi_phases']:
            from window_stage import K, OBJ, WIN, window_storage

            _, memory, _ = window_storage(epi_ingress=True)
            slots = {frame.name: frame.frame_bytes for frame in memory.frames}
            x_bytes = (WIN + (cw.ROWS-1)*cw.M_CORE)*K*2
            ntaps, _, _ = cw.tap_table(0)
            objects_per_chunk = ntaps[0] + int(bool(options['prologue'] & 1))
            # The 512-KiB placement reserves separate in, B, carry/Xe and C
            # slots. One final B object is reserved for the epilogue itself.
            phase_chunks = min(slots['in']//x_bytes,
                               (slots['epi_b']//OBJ-1)//objects_per_chunk)
            if not phase_chunks:
                raise ValueError('epilogue carry phase does not fit its memtile slots')
            sources = ([tuple(map(int, src.split(':'))) for src in options['srcs'].split(',')]
                       if options['srcs'] else [(options['chunks'], options['in_cin'])])
            if (not options['epilogue'] or options['chunks'] < 3
                or any(options[k] for k in ('classes', 'narrow', 'stats', 'epi_dot',
                                            'exports', 'saved', 'saved_buffer', 'kernel', 'out_rs'))
                or options['wp'] > 66 or options['groups']*cw.GROUP_OUT_ROWS*cw.N > region
                or not 0 < options['epilogue'] < 1024
                or sum(n for n, _ in sources) != options['chunks']
                or any(not 0 < n*64 <= stride < 1024 for n,stride in sources)
                or any(n % phase_chunks for n,_ in sources[:-1])):
                raise ValueError('unsupported epilogue phase recipe')
            first = 0
            for source, (count, stride) in enumerate(sources):
                # ceil(K / phase_chunks), bounded by the reserved X and B slabs.
                for lane in range(0, count, phase_chunks):
                    n = min(phase_chunks, count-lane)
                    mode = int(first > 0) + 2*int(first+n != options['chunks'])
                    phases.append((dict(options, chunks=n, in_cin=stride, srcs='', epi_carry=mode),
                                   source*region+lane*K, first*objects_per_chunk*1024,
                                   bool(mode & 2)))
                    first += n
        key = cw.stream_key(**{name: options[name] for name in inspect.signature(cw.stream_key).parameters})
        def emit(program, dma, x, b, c, xe, s):
            program.select_engine(engine.name)
            placement = WindowPlacement(program.placement.core, program.placement.memory)
            def bind(entry):
                _, ax, bb, save = entry
                return WindowBuffers(BufferTarget(x, ax), BufferTarget(b, bb), BufferTarget(c, region if save else 0),
                                     BufferTarget(xe), BufferTarget(s), BufferTarget(c, region) if phases else None)

            def complete(tasks):
                program.complete_stage(engine.name, dma, s, marker_offset//2, element_bytes=2, upstream=tasks)

            if not phases:
                create_window_stream(placement=placement, **options).emit(
                    program.array,dma,program.completed,bind((options,0,0,False)),complete=complete,
                    export_parts=program.engine_resources(engine.name).get('export_parts'))
                return
            assert len(phases) >= 2
            assert phases[0][0]['epi_carry'] == 2 and phases[-1][0]['epi_carry'] == 1
            assert all(p[0]['epi_carry'] == 3 for p in phases[1:-1])
            roles = [(phases[0], ()), (phases[-1], ())]
            if len(phases) > 2:
                middle = phases[1:-1]
                if any(p[0] != middle[0][0] for p in middle):
                    raise ValueError('middle epilogue phases require one physical stride template')
                roles.insert(1, (middle[0], tuple(bind(p) for p in middle[1:])))
            # At most three role templates; the 24-BD memtile bank is reused
            # only after the preceding role's final numerical drain.
            for i, (entry, repeats) in enumerate(roles):
                create_window_stream(placement=placement, **entry[0]).emit(
                    program.array,dma,program.completed,bind(entry),complete=complete,
                    phase_params=(len(phases),phases[-1][0]['chunks']) if i==0 else None,
                    phase_tail=i==len(roles)-1,repeats=repeats)
        args = descriptor.argument_types
        if phases:
            from ml_dtypes import bfloat16
            args = (*args[:2], np.ndarray[(region + options['groups']*cw.GROUP_OUT_ROWS*cw.N,), np.dtype[bfloat16]], *args[3:])
        return ProgramStream(key, args, emit)

    if engine.name=='float_ce_nll':
        from float_ce_nll import NllRows, IndexedNll, emit_nll, emit_index_nll
        if 'nll_indexed' in options:
            engine.require('indexed')
            spec=IndexedNll(**bind_stream_options(IndexedNll,options))
            def emit_index(program,dma,x,aux,y,scratch,marker):
                emit_index_nll(program,dma,x,aux,y,scratch,spec,
                    lambda upstream:complete(program,dma,marker,upstream))
            return ProgramStream(spec.key,tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in spec.args)+(marker_type,),emit_index)
        engine.require('fitted')
        spec=NllRows(**bind_stream_options(NllRows, options))
        def arg(n): return np.ndarray[(n,),np.dtype[np.uint8]]
        def emit(program,dma,x,aux,y,status,marker):
            emit_nll(program,dma,x,aux,y,status,spec)
            complete(program,dma,marker)
        return ProgramStream(spec.key,tuple(map(arg,(*spec.args,4)))+(marker_type,),emit)

    if engine.name=='float_ce_log' and 'log_softmax_sweeps' in options:
        engine.require('sweeps')
        from float_ce_sweeps import LogSoftmaxSweeps, emit_log_softmax_sweeps
        spec = LogSoftmaxSweeps(**bind_stream_options(LogSoftmaxSweeps, options))
        def bytes_type(n): return np.ndarray[(n,), np.dtype[np.uint8]]
        def emit(program, dma, source, aux, target, scratch, marker):
            emit_log_softmax_sweeps(program, dma, source, aux, target, scratch, spec,
                                    lambda upstream: program.complete_stage(engine.name,dma,marker,marker_offset,element_bytes=1,upstream=upstream))
        return ProgramStream(spec.key, (bytes_type(spec.bytes), bytes_type(spec.bytes if spec.backward else 4),
                                       bytes_type(spec.bytes), bytes_type(spec.scratch_bytes), marker_type), emit)

    if engine.name=='float_ce_log':
        engine.require('rows')
        from float_ce import LogSoftmaxRows, emit_log_softmax_rows
        spec = LogSoftmaxRows(**bind_stream_options(LogSoftmaxRows, options))
        payload = np.ndarray[(spec.bytes,), np.dtype[np.uint8]]
        unused = np.ndarray[(4,), np.dtype[np.uint8]]
        def emit(program, dma, source, aux, target, scratch, marker):
            emit_log_softmax_rows(program, dma, source, aux, target, spec)
            complete(program, dma, marker)
        source_type = np.ndarray[(spec.source_bytes,), np.dtype[np.uint8]]
        return ProgramStream(spec.key, (source_type, payload if spec.backward else unused, payload, unused, marker_type), emit)

    if engine.name=='float_ce':
        from float_ce import FloatCE, emit_float_ce, INPUT_BYTES, OUTPUT_BYTES
        spec = FloatCE(**bind_stream_options(FloatCE, options))
        types = (np.ndarray[(spec.tasks * INPUT_BYTES,), np.dtype[np.uint8]], np.ndarray[(4,), np.dtype[np.uint8]],
                 np.ndarray[(spec.tasks * OUTPUT_BYTES,), np.dtype[np.uint8]], np.ndarray[(4,), np.dtype[np.uint8]], marker_type)
        def emit(program, dma, source, unused, target, scratch, marker):
            emit_float_ce(program, dma, source, target, spec)
            complete(program, dma, marker)
        return ProgramStream(spec.key, types, emit)

    if engine.name == 'float_loss':
        handlers = {'tasks': 'frame', 'bf16_add': 'add', 'bf16_threshold_backward': 'threshold',
                    'bf16_column_sum': 'bias', 'bf16_adam_widen': 'legacy_widen'}
        selected = [handler for option, handler in handlers.items() if option in options]
        if len(selected) != 1:
            raise ValueError('float_loss requires exactly one stream mode')
        engine.require(selected[0])

    if engine.name == 'float_loss' and 'bf16_column_sum' in options:
        from float_loss import Bf16ColumnSumStream, emit_bf16_column_sum
        spec = Bf16ColumnSumStream(**bind_stream_options(Bf16ColumnSumStream, options))
        def byte_array(n): return np.ndarray[(n,), np.dtype[np.uint8]]
        types = (byte_array(spec.source_bytes), byte_array(4), byte_array(spec.destination_bytes),
                 byte_array(spec.partials_bytes), marker_type)
        def emit(program, dma, dy, unused, target, scratch, marker):
            emit_bf16_column_sum(program,dma,dy,target,spec,lambda: complete(program,dma,marker),partials=scratch)
        return ProgramStream(spec.key, types, emit)

    if engine.name == 'float_loss' and {'bf16_add', 'bf16_adam_widen', 'bf16_threshold_backward'}.intersection(options):
        from float_loss import (Bf16AddStream, Bf16AdamWidenStream, Bf16ThresholdBackwardStream,
                                emit_bf16_rows, emit_bf16_adam_widen_columns)
        widen = 'bf16_adam_widen' in options
        threshold = 'bf16_threshold_backward' in options
        factory = Bf16ThresholdBackwardStream if threshold else Bf16AdamWidenStream if widen else Bf16AddStream
        spec = factory(**bind_stream_options(factory, options))
        def byte_array(n): return np.ndarray[(n,), np.dtype[np.uint8]]
        extents = spec.extents if threshold else (spec.bytes, 4 if widen else spec.bytes,
                                                spec.destination_bytes if widen else spec.bytes)
        types = (*(byte_array(n) for n in extents), byte_array(4), marker_type)
        def emit(program, dma, lhs, rhs, target, scratch, marker):
            if widen:
                emit_bf16_adam_widen_columns(program,dma,lhs,target,spec)
            else:
                emit_bf16_rows(program, dma, lhs, rhs, target, spec)
            complete(program, dma, marker)
        return ProgramStream(spec.key, types, emit)

    if engine.name == 'float_reduce':
        from loss_reduce_stream import Bf16BlockedRows, Bf16OddPlanar, Bf16RowMean, CompactCast, RasterCast, LossReduce, RasterSigmoid, StatsMean, PARTIALS_BYTES, emit_loss_reduce
        if set(options) != {'loss_reduce'}:
            raise ValueError('loss reduction cannot combine stream modes')
        raw=options['loss_reduce'].split(',')
        if raw[0]=='cast':
            engine.require('cast')
            count,widen,*geometry=map(int,raw[1:])
            if widen not in (0,1):raise ValueError('cast direction must be 0 or 1')
            spec=RasterCast(count,bool(widen),*geometry) if geometry else CompactCast(count,bool(widen))
            byte_array=lambda n:np.ndarray[(n,),np.dtype[np.uint8]]
            def emit(program,dma,source,unused,target,scratch,marker):
                emit_loss_reduce(program,dma,source,unused,target,spec,lambda:complete(program,dma,marker))
            return ProgramStream('float_reduce_cast_'+'_'.join(raw[1:]),
                tuple(byte_array(n) for n in (spec.bytes,4,spec.output_bytes,4))+(marker_type,),emit)
        if raw[0]=='sigmoid':
            spec=RasterSigmoid(*map(int,raw[1:]))
        elif raw[0]=='odd':
            spec=Bf16OddPlanar(*map(int,raw[1:]))
        elif raw[0]=='blocked':
            spec=Bf16BlockedRows(*map(int,raw[1:]))
        else:
            fields=tuple(map(int,raw))
            spec=StatsMean(*fields) if len(fields)==5 else Bf16RowMean(*fields) if len(fields) in (6,7,8,9) else LossReduce(*fields)
        handler=('relu' if isinstance(spec,RasterSigmoid) else 'stats' if isinstance(spec,StatsMean) else ('blocked_map' if spec.map else 'blocked') if isinstance(spec,Bf16BlockedRows) else
                 'edge' if isinstance(spec,Bf16OddPlanar) else
                 ('bf16_map' if spec.map else 'bf16') if isinstance(spec,Bf16RowMean) else
                 {3:'norm',4:'norm',5:'bf16',16:'relu'}.get(spec.reduce_kind,'map' if spec.map else 'float'))
        engine.require(handler)
        word = np.ndarray[(4,),np.dtype[np.uint8]]
        source = np.ndarray[(spec.bytes,),np.dtype[np.uint8]]
        rhs = np.ndarray[(spec.rhs_bytes,),np.dtype[np.uint8]] if spec.rhs else word
        dst = np.ndarray[(spec.output_bytes,),np.dtype[np.uint8]]
        partials = (isinstance(spec,LossReduce) and spec.reduce_kind in (1,2,5)
                    or isinstance(spec,Bf16RowMean) and not spec.map)
        auxiliary = np.ndarray[(PARTIALS_BYTES,),np.dtype[np.uint8]] if partials else word
        def emit(program,dma,x,y,target,aux,marker):
            emit_loss_reduce(program,dma,x,y,target,spec,lambda: complete(program,dma,marker),
                             seed=None if partials else aux,partials=aux if partials else None)
        return ProgramStream(spec.key,(source,rhs,dst,auxiliary,marker_type),emit)

    if engine.name == 'float_mean':
        from float_loss import FloatMeanStream, emit_float_mean
        spec = FloatMeanStream(**bind_stream_options(FloatMeanStream, options))
        from loss_reduce_stream import PARTIALS_BYTES
        word = np.ndarray[(4,), np.dtype[np.uint8]]
        partials = np.ndarray[(PARTIALS_BYTES,), np.dtype[np.uint8]]
        types = (np.ndarray[(spec.reduce_mean * 4,), np.dtype[np.uint8]], word, word, partials, marker_type)
        def emit(program, dma, source, unused, target, scratch, marker):
            emit_float_mean(program,dma,source,target,spec,scratch,lambda:complete(program,dma,marker))
        return ProgramStream(spec.key, types, emit)

    if engine.name == 'float_bn' and 'tracked_bn' in options:
        from float_bn import TrackedBN, STATS_EXTENT, emit_tracked_bn
        spec = TrackedBN(**bind_stream_options(TrackedBN, options))
        def byte_array(n): return np.ndarray[(n,), np.dtype[np.uint8]]
        state = byte_array(spec.geometry[0]*2)
        def emit(program, dma, stats, mean, variance, unused, marker):
            emit_tracked_bn(program, dma, stats, mean, variance, spec)
            complete(program, dma, marker)
        return ProgramStream(spec.key, (byte_array(STATS_EXTENT), state, state, byte_array(4), marker_type), emit)

    if engine.name == 'float_elementwise' and 'div_out' in options:
        from float_loss import FloatDivOut, emit_float_div_out
        spec = FloatDivOut(**bind_stream_options(FloatDivOut, options))
        word = np.ndarray[(4,), np.dtype[np.uint8]]
        output = np.ndarray[(spec.div_out * 4,), np.dtype[np.uint8]]
        def emit(program, dma, source, unused, target, scratch, marker):
            emit_float_div_out(program,dma,source,target,spec,lambda legs:complete(program,dma,marker,legs))
        return ProgramStream(spec.key,(word,word,output,word,marker_type),emit)

    if engine.name in ('float_loss', 'float_elementwise', 'float_sigmoid', 'float_bn'):
        from float_loss import FloatLoss, FloatElementwise, FloatSigmoid, FloatBN, emit_float_loss, INPUT_BYTES, OUTPUT_BYTES
        factory = {'float_loss': FloatLoss, 'float_elementwise': FloatElementwise,
                   'float_sigmoid': FloatSigmoid, 'float_bn': FloatBN}[engine.name]
        spec = factory(**bind_stream_options(factory, options))
        types = (np.ndarray[(spec.tasks * INPUT_BYTES,), np.dtype[np.uint8]], np.ndarray[(4,), np.dtype[np.uint8]],
                 np.ndarray[(spec.tasks * OUTPUT_BYTES,), np.dtype[np.uint8]], np.ndarray[(4,), np.dtype[np.uint8]], marker_type)
        def emit(program, dma, source, unused, target, scratch, marker):
            emit_float_loss(program, dma, source, target, spec, engine_name=engine.name)
            complete(program, dma, marker)
        return ProgramStream(spec.key, types, emit)

    if engine.name == 'max_pool_stripe':
        from max_pool_stripe import StripeStream, emit_stripe
        spec = StripeStream(**bind_stream_options(StripeStream, options))
        coefficient_extent=spec.coefficient_bytes or 4
        types = (*(np.ndarray[(n,),np.dtype[np.uint8]] for n in (*spec.extents,coefficient_extent)),marker_type)
        def emit(program,dma,source,indices,result,scratch,marker):
            emit_stripe(program,dma,source,indices,result,spec,lambda tasks: complete(program,dma,marker,tasks),
                        coefficients=scratch if spec.coefficient_width else None)
        return ProgramStream(spec.key,types,emit)

    if engine.name=='adaptive_sweep':
        from adaptive_pool_sweep import AdaptiveSweep, emit_sweep
        spec = AdaptiveSweep(**bind_stream_options(AdaptiveSweep, options))
        a, c = spec.extents
        def byte_array(n): return np.ndarray[(n,), np.dtype[np.uint8]]
        types = (byte_array(a), byte_array(4), byte_array(c), byte_array(4), marker_type)
        def emit(program, dma, source, unused, target, scratch, marker):
            emit_sweep(program, dma, source, target, spec, lambda tasks: complete(program, dma, marker, tasks))
        return ProgramStream(spec.key, types, emit)

    if engine.name=='adaptive_pool':
        from adaptive_pool import AdaptivePool,emit_adaptive_pool,INPUT_BYTES,OUTPUT_BYTES
        spec=AdaptivePool(**bind_stream_options(AdaptivePool,options))
        types=(np.ndarray[(spec.tasks*INPUT_BYTES,),np.dtype[np.uint8]],np.ndarray[(4,),np.dtype[np.uint8]],
               np.ndarray[(spec.tasks*OUTPUT_BYTES,),np.dtype[np.uint8]],np.ndarray[(4,),np.dtype[np.uint8]],marker_type)
        def emit(program,dma,source,unused,target,scratch,marker):
            emit_adaptive_pool(program,dma,source,target,spec)
            complete(program,dma,marker)
        return ProgramStream(spec.key,types,emit)

    if engine.name == 'compact_phase_split':
        from compact_phase_split import CompactPhaseSplit, emit_compact_phase_split
        spec = CompactPhaseSplit(**bind_stream_options(CompactPhaseSplit, options))
        def byte_array(n): return np.ndarray[(n,), np.dtype[np.int8]]
        types = (byte_array(spec.batch * spec.source_image_bytes), byte_array(4),
                 byte_array(spec.batch * spec.padded_image_bytes),
                 byte_array(spec.batch * spec.compact_image_bytes), marker_type)
        def emit(program,dma,source,unused,padded,compact,marker):
            emit_compact_phase_split(program,dma,source,padded,compact,marker,spec)
        return ProgramStream(spec.key,types,emit)

    if engine.name == 'halfword_copy':
        from halfword_copy import (HalfwordCopy, HalfwordRaster, HalfwordRasterReplay, PairAssembly,
                                   emit_halfword_copy, emit_halfword_raster, emit_halfword_raster_replay,
 emit_pair_assembly)
        geometry = bind_stream_options(HalfwordCopy, options)
        # Only 'r,' rasters replay a template; other geometries have no such field.
        replay_args = geometry.pop('raster_replay')
        if replay_args and not geometry['halfword_copy'].startswith('r,'):
            raise ValueError('raster_replay applies only to r, halfword rasters')
        if geometry['halfword_copy'].startswith('z,'):
            from dma_zero import emit_linear_zeros
            size = int(geometry['halfword_copy'][2:])
            if not 0 < size <= marker_offset or size % 4:
                raise ValueError('compact DMA zero requires a whole aligned binding')
            word = np.ndarray[(4,), np.dtype[np.uint8]]
            target_type = np.ndarray[(size,), np.dtype[np.uint8]]
            def emit(program, dma, source, old, target, scratch, marker):
                # Each wave fences its destination. No compute workers or
                # per-tensor host zero buffer are needed.
                emit_linear_zeros(program, dma, target, 0, size)
            return ProgramStream(f'halfword_copy_z_{size}', (word, word, target_type, word, marker_type), emit)
        if geometry['halfword_copy'].startswith('s,'):
            from affine_word_copy import QuadraticScatter, emit_affine_words
            spec=QuadraticScatter(**geometry)
            types=tuple(np.ndarray[(n,),np.dtype[np.uint32]] for n in (*spec.sizes,1))
            def emit(program,dma,source,old,target,scratch,marker):
                emit_affine_words(program,dma,old,source,target,spec,lambda: complete(program,dma,marker))
            return ProgramStream(spec.key,(*types,marker_type),emit)
        if geometry['halfword_copy'].startswith('t,'):
            from affine_word_copy import StemRasterWords,emit_affine_words
            from dma_zero import emit_linear_zeros
            spec=StemRasterWords(**geometry)
            src,dst=spec.sizes
            types=tuple(np.ndarray[(n,),np.dtype[np.uint32]] for n in (src,1,dst,1))
            def emit(program,dma,source,unused,target,scratch,marker):
                emit_linear_zeros(program,dma,target,0,4*dst,element_bytes=4)
                emit_affine_words(program,dma,source,source,target,spec,lambda: complete(program,dma,marker),
                                  cross_args=(source,source),marker=marker,marker_offset=marker_offset)
            return ProgramStream(spec.key,(*types,marker_type),emit)
        if geometry['halfword_copy'].startswith(('a,','l,','n,')):
            from affine_word_copy import AffineWords, NchwRaster, emit_affine_words
            nchw=geometry['halfword_copy'].startswith('n,')
            spec=(NchwRaster if nchw else AffineWords)(**geometry)
            left,right,dst=(spec.sizes[0],1,spec.sizes[1]) if nchw else spec.sizes
            types=tuple(np.ndarray[(n,),np.dtype[np.uint32]] for n in (left,right,dst,1))
            def emit(program,dma,source,other,target,scratch,marker):
                emit_affine_words(program,dma,source,source if nchw else other,target,spec,
                                  lambda: complete(program,dma,marker),
                                  marker=marker if nchw else None,marker_offset=marker_offset)
            return ProgramStream(spec.key,(*types,marker_type),emit)
        if geometry['halfword_copy'].startswith(('p,','q,')):
            spec=PairAssembly(**geometry)
            left,right,dst=spec.geometry[-3:]
            shared=geometry['halfword_copy'].startswith('p,')
            types=tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in (left,4 if shared else right,dst,4))
            def emit(program,dma,source,other,target,scratch,marker):
                emit_pair_assembly(program,dma,source,source if shared else other,target,spec,
                                   lambda: complete(program,dma,marker))
            return ProgramStream(spec.key,(*types,marker_type),emit)
        if geometry['halfword_copy'].startswith('r,'):
            if replay_args:
                replay = HalfwordRasterReplay(halfword_copy=geometry['halfword_copy'],
                                              raster_replay=replay_args)
                spec = replay.base
                offsets = [entry[:4] for entry in replay.groups]
                types = tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in replay.sizes)
                def emit(program,dma,source,old,target,other,marker):
                    emit_halfword_raster_replay(program,dma,source,old,target,other,spec,offsets,replay.bands,
                                                marker,marker_offset)
                return ProgramStream(replay.key, (*types,marker_type), emit)
            spec = HalfwordRaster(**geometry)
            if all(spec.fields[i] for i in (4,6,10)):
                from affine_word_copy import CrossRasterWords, emit_affine_words
                cross = CrossRasterWords(spec)
                types = tuple(np.ndarray[(n//4,),np.dtype[np.uint32]] for n in spec.sizes)
                def emit(program,dma,source,old,target,other,marker):
                    emit_affine_words(program,dma,source,old,target,cross,lambda: complete(program,dma,marker),
                                      cross_args=(source,old,target,other))
                return ProgramStream(spec.key,(*types,marker_type),emit)
            types = tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in spec.sizes)
            def emit(program,dma,source,old,target,other,marker):
                emit_halfword_raster(program,dma,source,old,target,other,spec,lambda: complete(program,dma,marker))
            return ProgramStream(spec.key,(*types,marker_type),emit)
        spec = HalfwordCopy(**geometry)
        src,dst = spec.fields[3:5]
        types = tuple(np.ndarray[(n,),np.dtype[np.uint8]] for n in (src,dst,dst,4))
        def emit(program,dma,source,old,target,unused,marker):
            emit_halfword_copy(program,dma,source,old,target,spec,lambda: complete(program,dma,marker))
        return ProgramStream(spec.key,(*types,marker_type),emit)

    if engine.name == 'parameter_pack':
        engine.require('bias' if 'bias_values' in options and options.get('bias_all') else 'pack')

    if engine.name in ('copy', 'parameter_pack') and isinstance(options,dict) and 'row_copy' in options:
        from row_copy import MultiRowCopy, RowCopy, emit_row_copy
        parsed=bind_stream_options(RowCopy,options)
        if parsed['row_copy'].startswith('cat,'):
            if engine.name!='copy':
                raise ValueError('multi-source cat requires the copy mover')
            spec=MultiRowCopy(**parsed)
            source_bytes,target_bytes=spec.sizes
            key=spec.key
        else:
            spec=RowCopy(**parsed)
            source_bytes,target_bytes,_=spec.parts
            key=spec.engine_key(engine.name)
        types=(np.ndarray[(source_bytes,),np.dtype[np.uint8]],
               np.ndarray[(4,),np.dtype[np.uint8]],
               np.ndarray[(target_bytes,),np.dtype[np.uint8]],
               np.ndarray[(4,),np.dtype[np.uint8]],marker_type)
        def emit(program,dma,source,unused,target,scratch,marker):
            # No worker is dispatched; the last shim drain is the barrier.
            emit_row_copy(program,dma,source,target,spec,stage=engine.name)
        return ProgramStream(key,types,emit)

    if engine.name=='parameter_pack' and isinstance(options,dict) and 'norm_raw_source' in options:
        from gradient_norm import RawNormGather
        from bf16_gradient import emit_gradient_gather
        spec=RawNormGather(**bind_stream_options(RawNormGather,options))
        types=(np.ndarray[(spec.source_view.bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.header_bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.argument_bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.scratch_bytes,),np.dtype[np.uint8]],marker_type)
        def emit(program,dma,source,headers,output,scratch,marker):
            emit_gradient_gather(program,dma,source,headers,output,scratch,spec,lambda:complete(program,dma,marker))
        return ProgramStream(spec.key,types,emit)

    if engine.name=='parameter_pack' and isinstance(options,dict) and 'linear_frames' in options:
        from image_linear_transport import LinearFrames, emit_linear_frames
        spec=LinearFrames(**bind_stream_options(LinearFrames,options))
        types=(np.ndarray[(spec.input_bytes,),np.dtype[np.uint8]],
               np.ndarray[(16,),np.dtype[np.uint8]],
               np.ndarray[(spec.result_bytes,),np.dtype[np.uint8]],
               np.ndarray[(4,),np.dtype[np.uint8]],marker_type)
        def emit(program,dma,frames,unused,output,scratch,marker):
            emit_linear_frames(program,dma,frames,output,spec)
            complete(program,dma,marker)
        return ProgramStream(spec.key,types,emit)

    if engine.name=='parameter_pack' and isinstance(options,dict) and 'norm_values' in options:
        from gradient_norm import GradientNorm, emit_gradient_norm
        spec=GradientNorm(**bind_stream_options(GradientNorm,options))
        types=(np.ndarray[(spec.source_view.bytes,),np.dtype[np.uint8]],
               np.ndarray[(32*spec.control_bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.result_bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.scratch_bytes,),np.dtype[np.uint8]],marker_type)
        def emit(program,dma,source,headers,output,scratch,marker):
            emit_gradient_norm(program,dma,source,headers,output,scratch,spec)
            complete(program,dma,marker)
        return ProgramStream(spec.key,types,emit)

    if engine.name=='parameter_pack' and isinstance(options,dict):
        from row_gradient import RowGradient
        from field_gradient import FieldGradient
        from bf16_gradient import emit_gradient_gather
        for marker,factory in (('gradient_row_batch',RowGradient),('gradient_field_values',FieldGradient)):
            if marker not in options:continue
            spec=factory(**bind_stream_options(factory,options))
            types=(np.ndarray[(spec.source_view.bytes,),np.dtype[np.uint8]],
                   np.ndarray[(spec.header_bytes,),np.dtype[np.uint8]],
                   np.ndarray[(spec.argument_bytes,),np.dtype[np.uint8]],
                   np.ndarray[(spec.scratch_bytes,),np.dtype[np.uint8]],marker_type)
            def emit(program,dma,source,headers,output,scratch,marker):
                emit_gradient_gather(program,dma,source,headers,output,scratch,spec,
                                     lambda:complete(program,dma,marker))
            return ProgramStream(spec.key,types,emit)

    if engine.name == 'parameter_pack' and isinstance(options,dict) and 'batched_row_batches' in options:
        from state_rows import (StateRows, batched_stream_key, emit_batched_rows,
                                parse_batched_batches)
        from raw_gradient import RawRows
        is_raw = 'raw_row_source' in options
        factory = RawRows if is_raw else StateRows
        phase_opt = 'raw_row_phase' if is_raw else 'row_phase'
        window_opt = 'raw_row_window' if is_raw else 'row_window'
        batched = dict(options)
        batches = parse_batched_batches(batched.pop('batched_row_batches'))
        base = int(batched.pop('batched_row_base'))
        stream_phase = batched.pop('batched_row_stream_phase')
        if stream_phase not in ('init', 'gather', 'finish'):
            raise ValueError('batched state rows need a phase stream')
        if base < 0:
            raise ValueError('batched state rows need a non-negative state base')
        batched['first'], batched['count'] = batches[0]
        batched[phase_opt], batched[window_opt] = 'init', 0
        shared = factory(**bind_stream_options(factory, batched))
        if (shared.first, shared.count) != batches[0]:
            raise ValueError('batched state rows need the shared template to match batch zero')
        key = batched_stream_key(shared, batches, base, stream_phase)
        total_rows = shared.total_words * 2 if not is_raw else shared.image.total_words * 2
        state_bytes = shared.root.bytes if is_raw else shared.state_bytes
        types = (np.ndarray[(state_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(len(batches) * 32 * shared.control_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(shared.argument_bytes + total_rows,), np.dtype[np.uint8]],
                 np.ndarray[(len(batches) * shared.scratch_bytes,), np.dtype[np.uint8]], marker_type)
        def emit(program, dma, state, headers, output, scratch, marker):
            done = (lambda: complete(program, dma, marker)) if stream_phase == 'finish' else (lambda: None)
            emit_batched_rows(program, dma, state, headers, output, scratch, shared, batches, base,
                             stream_phase, done)
        return ProgramStream(key, types, emit)

    if engine.name == 'parameter_pack' and isinstance(options,dict) and ('row_batch' in options or 'raw_row_source' in options):
        from state_rows import Finish, StateRows, emit_state_rows
        from raw_gradient import RawRows
        factory=RawRows if 'raw_row_source' in options else StateRows
        spec=factory(**bind_stream_options(factory,options))
        types=(np.ndarray[(spec.source_view.bytes,),np.dtype[np.uint8]],
               np.ndarray[(32*spec.control_bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.argument_bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.scratch_bytes,),np.dtype[np.uint8]],marker_type)
        def emit(program,dma,state,headers,output,scratch,marker):
            emit_state_rows(program,dma,state,headers,output,scratch,spec)
            # DMA-only preparation already retires its transfers. Waiting for
            # undispatched core tails here would block the final core phase.
            if isinstance(spec.phase,Finish):
                complete(program,dma,marker)
        return ProgramStream(spec.key,types,emit)

    if engine.name == 'parameter_pack' and isinstance(options, dict) and 'bias_values' in options:
        from parameter_pack import ParameterBias, emit_parameter_bias
        spec = ParameterBias(**bind_stream_options(ParameterBias, options))
        types = (np.ndarray[(spec.source_view.bytes,), np.dtype[np.uint8]],
                 np.ndarray[(spec.header_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(spec.argument_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(spec.scratch_bytes,), np.dtype[np.uint8]], marker_type)
        def emit(program, dma, state, headers, output, scratch, marker):
            emit_parameter_bias(program, dma, state, headers, output, scratch, spec)
            complete(program, dma, marker)
        return ProgramStream(spec.key, types, emit)

    if engine.name=='parameter_pack' and isinstance(options,dict) and 'gradient_values' in options:
        from parameter_pack import ParameterGradient,emit_parameter_gradient
        spec=ParameterGradient(**bind_stream_options(ParameterGradient,options))
        field=spec.field
        types=(np.ndarray[(field.source_view.bytes,),np.dtype[np.uint8]],
               np.ndarray[(32*field.control_bytes,),np.dtype[np.uint8]],
               np.ndarray[(spec.argument_bytes,),np.dtype[np.uint8]],
               np.ndarray[(field.scratch_bytes,),np.dtype[np.uint8]],marker_type)
        def emit(program,dma,state,headers,output,scratch,marker):
            emit_parameter_gradient(program,dma,state,headers,output,scratch,spec)
            complete(program,dma,marker)
        return ProgramStream(spec.key,types,emit)

    if engine.name == 'parameter_pack' and isinstance(options, dict) and 'width' in options:
        from parameter_pack import ParameterField, emit_parameter_field
        spec = ParameterField(**bind_stream_options(ParameterField, options))
        types = (np.ndarray[(spec.source_view.bytes,), np.dtype[np.uint8]],
                 np.ndarray[(32 * spec.control_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(spec.result_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(spec.scratch_bytes,), np.dtype[np.uint8]], marker_type)
        def emit(program, dma, state, headers, output, scratch, marker):
            emit_parameter_field(program, dma, state, headers, output, scratch, spec)
            complete(program, dma, marker)
        return ProgramStream(spec.key, types, emit)

    if engine.name == 'parameter_pack':
        from parameter_pack import (ParameterPack, canonical_parameter_bytes,
                                    emit_canonical_parameter_pack, emit_parameter_pack)
        values = dict(options)
        canonical = values.pop('canonical_input', False)
        spec = ParameterPack(**bind_stream_options(ParameterPack, values))
        source_bytes = canonical_parameter_bytes(spec) if canonical else spec.source_view.bytes
        emitter = emit_canonical_parameter_pack if canonical else emit_parameter_pack
        types = (np.ndarray[(source_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(32 * spec.control_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(spec.result_bytes,), np.dtype[np.uint8]],
                 np.ndarray[(spec.scratch_bytes,), np.dtype[np.uint8]], marker_type)
        def emit(program, dma, state, headers, output, scratch, marker):
            emitter(program, dma, state, headers, output, scratch, spec)
            complete(program, dma, marker)
        return ProgramStream(spec.key + ('_canonical' if canonical else ''), types, emit)

    import weight_update as wu
    if engine.name == 'dw' and 'dw_project_dense' in options:
        from dw_logical_project import DenseProjection, SLAB, emit_dense_projection
        spec = DenseProjection(**bind_stream_options(DenseProjection, options))
        a, c = spec.sizes
        def bytes_type(n): return np.ndarray[(n,), np.dtype[np.uint8]]
        def emit(program, dma, source, unused, target, scratch, marker):
            emit_dense_projection(program,dma,source,target,scratch,spec,marker=marker,marker_offset=marker_offset)
        return ProgramStream(spec.key, (bytes_type(a),bytes_type(4),bytes_type(c),bytes_type(4*SLAB),marker_type), emit)
    if engine.name == 'dw' and isinstance(options, dict) and 'map_rows' in options:
        from dw_flat_output import MAP_GROUP, MapOutput, MapSchedule
        required = {'map_rows', 'map_cin', 'map_cout'}
        if not required <= options.keys() or not options.keys() <= required | {'map_state', 'map_bias','map_panel'}:
            raise ValueError('1x1 dW requires its row and coefficient geometry only')
        state = options.get('map_state', 0)
        bias = options.get('map_bias', 0)
        if any(type(flag) is not int or flag not in (0, 1) for flag in (state, bias)):
            raise ValueError('1x1 dW state/bias flags must be 0 or 1')
        spec = MapOutput(options['map_cin'], options['map_cout'], bool(state), options.get('map_panel',0))
        schedule = MapSchedule(options['map_rows'], spec)
        from dense_sample_order import storage_groups
        padded_rows = (storage_groups(schedule.groups) if spec.panel else schedule.groups) * MAP_GROUP
        lengths = (padded_rows * spec.ci_chunks * 64, padded_rows * spec.co_blocks * 128,
                   spec.values, spec.co_blocks * 128 if bias else 8)
        types = tuple(np.ndarray[(n,), np.dtype[wu.bfloat16]] for n in lengths) + (marker_type,)
        key = (IMAGE_ENGINES[engine.name].prefix + f'map1x1_r{schedule.rows}_c{spec.cin}_d{spec.cout}'
               + ('_G' if state else '') + ('_B' if bias else '') + (f'_p{spec.panel}' if spec.panel else ''))

        def emit(program, dma, x, d, c, db, marker):
            program.select_engine(engine.name)
            wu.dw_map_sequence(program.array, dma, x, d, c, schedule,
                               core_layout=program.placement.core.stage(engine.name),
                               memory_layout=program.placement.memory.stage(engine.name), bias=db if bias else None,
                               complete_wave=lambda upstream: complete(program, dma, marker, upstream))

        return ProgramStream(key, types, emit)
    if engine.name == 'state' and isinstance(options, dict) and any(name.startswith('dense_ingress_') for name in options):
        from dense_state_ingress import ingress_spec, emit_ingress
        spec = ingress_spec(options)
        moment = spec.source_words if spec.moments else 1
        types = tuple(np.ndarray[(n,), np.dtype[np.int32]] for n in
                      (spec.source_words, moment, spec.state_words, moment)) + (marker_type,)
        def emit(program, dma, p, m, state, v, marker):
            emit_ingress(program, dma, p, m, state, v, spec, lambda upstream: complete(program, dma, marker, upstream), panel_order=True)
        return ProgramStream(spec.key, types, emit)
    if engine.name == 'state' and isinstance(options,dict) and any(name.startswith('dense_pack_') for name in options):
        from dense_weight_pack import dense_pack_spec, emit_dense_pack
        spec = dense_pack_spec(options)
        types = tuple(np.ndarray[(n,),np.dtype[np.int32]] for n in
                      (1 if spec.bias_only else spec.state_words,spec.bias_words,spec.output_words,1)) + (marker_type,)
        def emit(program,dma,state,bias,output,unused,marker):
            emit_dense_pack(program,dma,state,bias,output,spec,lambda tasks:complete(program,dma,marker,tasks))
        return ProgramStream(spec.key,types,emit)

    if engine.name == 'state' and isinstance(options,dict) and 'parameter_chunks' in options:
        from state_parameter_input import ParameterInput, emit_parameter_fields
        if set(options)!={'parameter_chunks'}:
            raise ValueError('parameter transfer cannot contain optimizer arithmetic options')
        spec=ParameterInput(options['parameter_chunks'])
        state_type=np.ndarray[(spec.chunks*spec.object_words,),np.dtype[wu.bfloat16]]
        unused=np.ndarray[(16,),np.dtype[np.uint8]]
        def emit(program,dma,destination,unused_p,source,unused_f,marker):
            emit_parameter_fields(program,dma,destination,source,spec)
        return ProgramStream(f'adam_param_n{spec.chunks}',(state_type,unused,state_type,unused,marker_type),emit)
    if engine.name == "state" and isinstance(options, dict) and any(name.startswith('raw_') for name in options):
        from dw_flat_output import FlatOutput
        from raw_flat_copy import RawFlatCopy, emit_raw_flat_copy
        if any(not name.startswith('raw_') for name in options):
            raise ValueError('raw-gradient copy cannot contain optimizer arithmetic options')
        parsed = bind_stream_options(RawFlatCopy, {name[4:]: value for name, value in options.items()})
        copy = RawFlatCopy(**parsed)
        next(copy.drains(s2_columns=wu.dw_layout.S2_COLS))
        words = FlatOutput(copy.cin, copy.cout, copy.kernel, copy.phase_stride,
                           copy.stem_stride, copy.stem_padding, copy.pixel_channels, copy.pixels).state_words(wu.CHUNK, wu.IN_OBJ // 2)
        types = (np.ndarray[(words,), np.dtype[np.float32]], np.ndarray[(16,), np.dtype[np.uint8]],
                 np.ndarray[(6 * 4 * 6144,), np.dtype[np.float32]], np.ndarray[(16,), np.dtype[np.uint8]], marker_type)
        def emit(program, dma, state, unused, raw, unused_f, marker):
            # No core dispatch. Terminal DMA retirement is the complete barrier.
            emit_raw_flat_copy(program, dma, raw, state, copy, s2_columns=wu.dw_layout.S2_COLS)
        return ProgramStream(copy.key, types, emit)
    copy_p = copy_g = g_s2 = 0
    if engine.name == 'state' and isinstance(options, dict):
        options = dict(options)
        copy_p = options.pop('copy_p', 0)
        copy_g = options.pop('copy_g', 0)
        g_s2 = options.pop('g_s2', 0)
        if any(type(value) is not int or value not in (0, 1) for value in (copy_p,copy_g,g_s2)):
            raise ValueError('state input copy flags must be 0 or 1')
        if g_s2 and not copy_g:
            raise ValueError('gradient stride requires a device G input')
    flat = None
    snapshot = 0
    bias_channels = 0
    if engine.name == "dw" and isinstance(options, dict):
        from dw_flat_output import FlatOutput
        options = dict(options)
        bias_channels = options.pop('bias_channels', 0)
        snapshot = options.pop('snapshot', 0)
        if type(snapshot) is not int or snapshot not in (0, 1):
            raise ValueError('native dW snapshot must be 0 or 1')
        cin, cout = options.pop("flat_cin", 0), options.pop("flat_cout", 0)
        kernel = options.pop("flat_kernel", 3)
        phase_stride = options.pop("flat_phase_stride", 0)
        stem_stride, stem_padding = options.pop("flat_stem_stride", 0), options.pop("flat_stem_padding", 0)
        pixel_channels, pixels = options.pop("flat_pixel_channels", 0), options.pop("flat_pixels", 0)
        if any(type(value) is not int for value in (cin, cout, kernel, phase_stride, stem_stride, stem_padding, pixel_channels, pixels)):
            raise ValueError("flat dW dimensions must be integers")
        if cin or cout:
            flat = FlatOutput(cin, cout, kernel, phase_stride, stem_stride, stem_padding, pixel_channels, pixels)
        elif kernel != 3 or phase_stride or stem_stride or stem_padding or pixel_channels or pixels:
            raise ValueError("flat dW kernel requires a flat output shape")
    factory = wu.dw_program if engine.name == "dw" else wu.adam_program
    options = bind_stream_options(factory, options)
    if flat is not None and options["g_state"]:
        raise ValueError("flat dW output cannot also target native optimizer state")
    if snapshot and not options['g_state']:
        raise ValueError('native dW snapshot requires its state drain')
    key, descriptor = factory(**options)
    types = descriptor._argument_types
    if engine.name == "dw":
        sizes = [int(t.__args__[0][0]) for t in types]
        state = (np.ndarray[(flat.state_words(wu.CHUNK, wu.IN_OBJ // 2),), np.dtype[np.float32]] if flat is not None
                 else np.ndarray[(wu.DW_COLS * 4 * wu.ACC,), np.dtype[np.float32]] if snapshot
                 else np.ndarray[(16,), np.dtype[np.uint8]])
        if snapshot:
            key += '_R'
        if flat is not None:
            key = flat.key(key)
            # Validate the complete output request before compilation/publication.
            next(flat.drains(chunks=options['chunks'], cochunks=options['cochunks'], ci_pass=options['ci_pass'],
                             co_pass=options['co_pass'], chunk=wu.CHUNK, object_words=wu.IN_OBJ // 2,
                             s2=options['s2'], s2_columns=wu.dw_layout.S2_COLS))
        types = (*types, state)
        if bias_channels:
            if (type(bias_channels) is not int or bias_channels <= 0 or options['ci_pass'] != 0 or
                    (bias_channels + 63) // 64 != options['cochunks']):
                raise ValueError('attached dY sum requires the first ci pass for its actual dY layout')
            key += f'_B{bias_channels}'
        # Native binds bias at port 4 region 0, and installs completion at
        # region 1 of that same byte-addressed port (with or without bias).
        types += (marker_type,)
        arguments = dict(options, x_elems=sizes[0], d_elems=sizes[1], c_elems=sizes[2])

        def emit(program, dma, x, d, c, state, marker):
            bias_arg = marker if bias_channels else None
            program.select_engine(engine.name)
            layouts = dict(core_layout=program.placement.core.stage(engine.name),
                           memory_layout=program.placement.memory.stage(engine.name))
            wu.dw_sequence(program.array, dma, x, d, c, **arguments, **layouts, bias=bias_arg)
            if flat is not None:
                from dw_flat_output import emit_flat_output
                emit_flat_output(program, dma, state, flat, chunks=options['chunks'], cochunks=options['cochunks'],
                                 ci_pass=options['ci_pass'], co_pass=options['co_pass'], chunk=wu.CHUNK,
                                 object_words=wu.IN_OBJ // 2, s2=options['s2'], s2_columns=wu.dw_layout.S2_COLS)
            if snapshot:
                from dw_flat_output import emit_raw_snapshot
                emit_raw_snapshot(program, dma, state, columns=wu.DW_COLS, values_per_column=4 * wu.ACC)
            if bias_arg is not None:
                wu.dw_conv_bias_sequence(program.array, dma, bias_arg, **layouts)
            complete(program, dma, marker)
    else:
        if int(types[4].__args__[0][0]) > marker_offset:
            raise ValueError("optimizer output overlaps the private completion region")
        arguments = dict(options, s_elems=int(types[0].__args__[0][0]), p_elems=int(types[1].__args__[0][0]),
                         scratch=4 * wu.IN_OBJ)
        parameter_input = None
        if copy_p:
            from state_parameter_input import ParameterInput
            if not options['cin'] or not options['cout']:
                raise ValueError('parameter input copy requires a native state context')
            parameter_input = ParameterInput(options['chunks'])
            key += '_P'
            types = (np.ndarray[(parameter_input.argument_words,), types[0].__args__[1]], *types[1:])
        gradient_input = None
        if copy_g:
            from state_parameter_input import ParameterInput
            from state_gradient_input import NativeGradientInput
            ParameterInput(options['chunks'])
            gradient_input = NativeGradientInput(options['cin'],options['cout'],g_s2,2 if copy_p else 1)
            key += f'_G{g_s2}'
            types = (np.ndarray[(gradient_input.argument_words,), types[0].__args__[1]], *types[1:])
        types = (*types[:4], marker_type)

        def emit(program, dma, s, p, o, f, d):
            program.select_engine(engine.name)
            if parameter_input is not None:
                from state_parameter_input import emit_parameter_input
                emit_parameter_input(program, dma, s, parameter_input)
            if gradient_input is not None:
                from state_gradient_input import emit_native_gradient_input
                emit_native_gradient_input(program,dma,s,gradient_input,s2_columns=wu.dw_layout.S2_COLS)
            wu.adam_sequence(program.array, dma, s, p, o, f, d, **arguments,
                             core_layout=program.placement.core.stage(engine.name),
                             memory_layout=program.placement.memory.stage(engine.name))
            complete(program, dma, d)
    return ProgramStream(key, types, emit)


def build_catalogue_stream(root, request, family, options, *, keep_prj=False):
    stream = create_program_stream(request, family, options)
    payload=None
    if family=='parameter_pack':
        from parameter_pack import ParameterPack
        from field_gradient import FieldGradient
        from row_gradient import RowGradient
        from raw_gradient import RawRows
        from gradient_norm import RawNormGather
        spec_type=(RawNormGather if 'norm_raw_source' in options else RawRows if 'raw_row_source' in options else FieldGradient if 'gradient_field_values' in options else
                   RowGradient if 'gradient_row_batch' in options else None)
        if 'row_copy' in options:
            from row_copy import RowCopy
            payload=dict(family=family,options=bind_stream_options(RowCopy,options))
        elif options.get('projection')=='channels' or spec_type in (RawRows,RawNormGather) or spec_type is not None and '_jh' in stream.key:
            # Batched replay args ride alongside the shared spec options;
            # validate the shared spec without them, then preserve everything.
            extra={key:value for key,value in options.items() if key.startswith('batched_row_') or key == 'canonical_input'}
            shared={key:value for key,value in options.items() if key not in extra}
            parsed=bind_stream_options(spec_type or ParameterPack,shared)
            payload=dict(family=family,options=dict(parsed,**extra))
    directory, placement = _build_catalogue_program(root, request, stream, keep_prj=keep_prj)
    if family == 'conv4_adam':
        import struct
        import tempfile
        from conv4_adam_fused import Conv4AdamFused
        controls = Conv4AdamFused(**bind_stream_options(Conv4AdamFused, options)).controls()
        with tempfile.NamedTemporaryFile(mode='wb', prefix='.conv4-controls.', dir=directory, delete=False) as temporary:
            path = Path(temporary.name)
            try:
                temporary.write(struct.pack('<I', controls.nbytes))
                temporary.write(controls.astype('<u2', copy=False).tobytes())
                temporary.flush()
                path.replace(directory / (stream.key + '.controls'))
            finally:
                path.unlink(missing_ok=True)
    if payload is not None:
        import json
        import tempfile
        # Preserve full validated arguments; a bounded fingerprint is not
        # invertible and cannot stand in for the logical read's native shape.
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',prefix='.parameter.args.',dir=directory,delete=False) as temporary:
            path=Path(temporary.name)
            try:
                json.dump(payload,temporary,sort_keys=True)
                temporary.flush()
                path.replace(directory/(stream.key+'.arguments.json'))
            finally:
                path.unlink(missing_ok=True)
    return directory, stream.key, placement


def build_catalogue_image(root, request, *, keep_prj=False):
    return _build_catalogue_program(root, request, None, keep_prj=keep_prj)


def _build_catalogue_program(root, request, stream, *, keep_prj=False):
    import shared_engines
    engines = []
    for variant in request.engines:
        adapter = getattr(shared_engines, IMAGE_ENGINES[variant.name].adapter)
        engines.append(adapter(variant.selection) if isinstance(variant, WindowRequest) else
                       adapter(variant.fragments) if variant.name in ('float_ce_nll','float_ce_log','float_reduce','float_loss','parameter_pack') else adapter())
    # A request has one measured layout, shared by all of its streams. Other
    # requests or compilers cannot overwrite this image or reuse its blobs.
    source = program_source_identity()
    directory = Path(root) / source / request.identity
    try:
        if stream is None:
            placement = build_program_image(directory, engines, keep_prj=keep_prj, contract=request.stream_contract)
        else:
            placement = build_program_stream(directory, engines, stream.argument_types, stream.emit, stream.key,
                                             keep_prj=keep_prj, contract=request.stream_contract)
    except ResourceOverflow:
        export_program_outcome(root, source, request.to_dict())
        raise
    export_program_outcome(root, source, request.to_dict())
    return directory, placement


def main():
    import argparse
    import json
    import conv3x3w as cw
    import weight_update as wu
    from parameter_pack import ParameterPack, ParameterBias
    from state_rows import StateRows
    from row_gradient import RowGradient
    from field_gradient import FieldGradient
    from raw_gradient import RawRows
    from adaptive_pool import AdaptivePool
    from float_loss import FloatLoss, FloatElementwise, FloatSigmoid, FloatBN
    from float_ce import FloatCE

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--request", required=True, help="program request as JSON from the catalogue")
    parser.add_argument("--keep-prj", action="store_true")
    kinds = parser.add_subparsers(dest="family", required=True)
    from grouped_spatial import FAMILIES, GroupedSpatialStream
    for family in FAMILIES:
        command=kinds.add_parser(family)
        for name in inspect.signature(GroupedSpatialStream).parameters:
            if name!='name': command.add_argument('--'+name.replace('_','-'),type=int,required=True)
    from spatial_dw import SpatialDwStream
    from dilated_dw import DilatedDwStream
    for family, spec in (('dw_spatial', SpatialDwStream), ('dw_dilated', DilatedDwStream)):
        command=kinds.add_parser(family)
        for name in inspect.signature(spec).parameters:
            command.add_argument('--'+name.replace('_','-'),type=int,required=True)
    from spatial_window import SpatialStream
    for family in ('spatial_window','spatial_window_bias'):
        spatial=kinds.add_parser(family)
        for name, parameter in inspect.signature(SpatialStream).parameters.items():
            flags = dict(required=True) if parameter.default is inspect.Parameter.empty else dict(default=parameter.default)
            spatial.add_argument('--'+name.replace('_','-'),type=str if name=='bands' else int,**flags)
    kinds.add_parser('float_reduce').add_argument('--loss-reduce', required=True)
    kinds.add_parser('float_mean').add_argument('--reduce-mean', type=int, required=True)
    kinds.add_parser('adaptive_sweep').add_argument('--sweep', required=True)
    kinds.add_parser('max_pool_stripe').add_argument('--stripe', required=True)
    nll_options=kinds.add_parser('float_ce_nll').add_mutually_exclusive_group(required=True)
    nll_options.add_argument('--nll-rows')
    nll_options.add_argument('--nll-indexed')
    ce_log = kinds.add_parser('float_ce_log').add_mutually_exclusive_group(required=True)
    ce_log.add_argument('--log-softmax-rows')
    ce_log.add_argument('--log-softmax-sweeps')
    kinds.add_parser("image", help="compile the requested image without a seed stream")
    for family, factory, exclude in (("conv3x3w", cw.stream_schedule, ("program", "engines")),
                                      ("conv3x3w_dw", wu.dw_program, ()), ("adam", wu.adam_program, ()),
                                      ("parameter_pack", ParameterPack, ()), ("adaptive_pool", AdaptivePool, ()),
                                      ("float_loss", FloatLoss, ()), ("float_elementwise", FloatElementwise, ()),
                                      ("float_sigmoid", FloatSigmoid, ()),
                                      ("float_bn", FloatBN, ()), ("float_ce", FloatCE, ())):
        # For dW, distinguish options explicitly supplied on the CLI from
        # defaults applied by the selected stream mode.
        command = kinds.add_parser(family, **({'argument_default': argparse.SUPPRESS} if family == 'conv3x3w_dw' else {}))
        for name, parameter in inspect.signature(factory).parameters.items():
            if name in exclude:
                continue
            flag = "max" if name == "maxp" else name.replace("_", "-")
            options = {"type": str if isinstance(parameter.default, str) else int, "dest": name}
            if family == 'conv3x3w_dw':
                pass  # Required fields and defaults depend on the selected mode.
            elif parameter.default is inspect.Parameter.empty:
                # Adam owns arithmetic and DMA-only state preparation. Their
                # required fields are checked after selecting that input ADT.
                options["required"] = family not in ("adam", "parameter_pack", "float_loss", "float_ce", "float_bn", "float_elementwise", "float_sigmoid")
            else:
                options["default"] = parameter.default
            command.add_argument("--" + flag, **options)
        if family == 'conv3x3w':
            from dense_window_stream import DENSE_FIELDS
            from dense_sample_fold import FOLD_FIELDS
            from dense_sample_stream import FIELDS as SAMPLE_FIELDS
            for field in (*DENSE_FIELDS, *FOLD_FIELDS, *SAMPLE_FIELDS):
                command.add_argument('--'+field.replace('_','-'),type=int)
        if family == 'float_elementwise':
            command.add_argument('--div-out',type=int)
        if family == 'float_bn':
            command.add_argument('--tracked-bn')
        if family == 'float_loss':
            command.add_argument('--bf16-add', type=int)
            command.add_argument('--bf16-threshold-backward')
            command.add_argument('--bf16-adam-widen', type=int)
            command.add_argument('--bf16-column-sum')
        if family == "parameter_pack":
            command.add_argument('--row-copy')
            command.add_argument('--canonical-input', type=int, choices=(1,), default=argparse.SUPPRESS)
            command.add_argument('--linear-frames',type=int)
            command.add_argument('--linear-raw',type=int,default=0)
            command.add_argument('--linear-bias',type=int,default=0)
            gradient_options=set()
            for shape in (StateRows,RowGradient,FieldGradient,RawRows):
                for name, parameter in inspect.signature(shape).parameters.items():
                    if name not in ('first','count') and name not in gradient_options:
                        gradient_options.add(name)
                        command.add_argument('--'+name.replace('_','-'),dest=name,
                            type=str if parameter.annotation is str or isinstance(parameter.default,str) else int,
                            default=None if parameter.default is inspect.Parameter.empty else parameter.default)
            command.add_argument('--gradient-values',type=int)
            command.add_argument('--norm-values',type=int)
            command.add_argument('--norm-phase',default='square')
            command.add_argument('--norm-field',type=int,default=-1)
            command.add_argument('--norm-raw-source',default='')
            command.add_argument('--norm-raw-phase',default='finish')
            command.add_argument('--norm-raw-window',type=int,default=0)
            # ParameterField: a rank-1 parameter's FP32 coefficient field.
            for name in ('values', 'width', 'targets', 'offset'):
                command.add_argument('--field-' + name, type=int, dest='field_' + name)
            for name, parameter in inspect.signature(ParameterBias).parameters.items():
                if name not in ('first', 'count'):
                    command.add_argument('--' + name.replace('_', '-'), type=int,
                                         default=None if parameter.default is inspect.Parameter.empty else parameter.default)
        if family == "conv3x3w_dw":
            command.add_argument('--dw-project-dense')
            for name in ('map-rows', 'map-cin', 'map-cout', 'map-state', 'map-bias', 'map-panel'):
                command.add_argument('--' + name, type=int)
            for name in ('snapshot', 'bias-channels', 'flat-cin', 'flat-cout', 'flat-kernel',
                         'flat-phase-stride', 'flat-stem-stride', 'flat-stem-padding', 'flat-pixel-channels', 'flat-pixels'):
                command.add_argument('--' + name, type=int)
        if family == "adam":
            from dense_weight_pack import FIELDS as DENSE_PACK_FIELDS
            from dense_state_ingress import FIELDS as DENSE_INGRESS_FIELDS
            for field in (*DENSE_PACK_FIELDS, *DENSE_INGRESS_FIELDS):
                command.add_argument('--'+field.replace('_','-'),type=int)
            command.add_argument('--parameter-chunks',type=int)
            command.add_argument('--copy-p', type=int, default=0)
            command.add_argument('--copy-g', type=int, default=0)
            command.add_argument('--g-s2', type=int, default=0)
            for name in ('cin', 'cout', 'kernel', 'ci_pass', 'co_pass', 's2', 'phase_stride', 'stem_stride', 'stem_padding', 'pixel_channels', 'pixels'):
                command.add_argument('--raw-' + name.replace('_', '-'), type=int, dest='raw_' + name)
    dense_adam = kinds.add_parser('dense_adam')
    for field in ('k','o','bias','panel'):
        dense_adam.add_argument('--'+field,type=int,required=True)
    conv_adam=kinds.add_parser('conv_adam')
    for field in ('cin','cout','f_obs','d_obs','d_slot','f_s2','d_s2'):
        conv_adam.add_argument('--'+field.replace('_','-'),type=int,required=True)
    conv_adam.add_argument('--copy-g', type=int, default=0)
    conv_adam.add_argument('--g-s2', type=int, default=0)
    conv4_adam=kinds.add_parser('conv4_adam')
    for field in ('cin', 'cout', 'forward_mode', 'reverse_bias', 'directions'):
        conv4_adam.add_argument('--'+field.replace('_','-'), type=int, required=True)
    for field in ('stem_stride', 'stem_padding'):
        conv4_adam.add_argument('--'+field.replace('_','-'), type=int, required=False, default=None)
    conv4_adam.add_argument('--kernel', type=int, default=4)
    conv4_adam.add_argument('--dx-slot', type=int, default=10)
    kinds.add_parser('copy').add_argument('--row-copy', required=True)
    compact_split = kinds.add_parser('compact_phase_split')
    for field in ('batch', 'height', 'width'):
        compact_split.add_argument('--'+field, type=int, required=True)
    compact_split.add_argument('--source-pitch', type=int, default=argparse.SUPPRESS)
    halfword_copy = kinds.add_parser('halfword_copy')
    halfword_copy.add_argument('--halfword-copy', required=True)
    halfword_copy.add_argument('--raster-replay', default=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    root, value, keep, family = (args.pop(name) for name in ("out", "request", "keep_prj", "family"))
    request = ProgramRequest.from_dict(json.loads(value))
    if family == 'conv3x3w':
        dense = {field:args.pop(field) for field in DENSE_FIELDS}
        fold = {field:args.pop(field) for field in FOLD_FIELDS}
        sample = {field:args.pop(field) for field in SAMPLE_FIELDS}
        if any(value is not None for value in sample.values()):
            if any(value is None for value in sample.values()) or any(value is not None for value in (*dense.values(), *fold.values())) or any(
                    value != kinds.choices[family].get_default(name) for name, value in args.items()):
                parser.error('sample stream requires its full geometry and no other window mode')
            args = sample
        elif any(value is not None for value in fold.values()):
            if any(value is None for value in fold.values()) or any(value is not None for value in dense.values()) or any(
                    value != kinds.choices[family].get_default(name) for name, value in args.items()):
                parser.error('fold worker requires its full geometry and no other window mode')
            args = fold
        elif any(value is not None for value in dense.values()):
            if any(value is None for value in dense.values()) or any(
                    value!=kinds.choices[family].get_default(name) for name,value in args.items()):
                parser.error('dense window requires all four dense options and no ordinary window overrides')
            args = dense
    if family in ('float_loss', 'float_elementwise', 'float_sigmoid', 'float_ce', 'float_ce_log', 'float_ce_nll', 'float_bn'):
        args = {name: value for name, value in args.items() if value is not None}
        if len(args) != 1:
            parser.error(f'{family} requires exactly one stream mode option')
    if family=='parameter_pack' and args.get('row_copy') is not None:
        if any(value!=kinds.choices[family].get_default(name) for name,value in args.items() if name!='row_copy'):
            parser.error('row copy cannot contain another preparation format')
        args={'row_copy':args['row_copy']}
    elif family=='parameter_pack' and args.get('linear_frames') is not None:
        selected={'linear_frames','linear_raw','linear_bias'}
        if any(value!=kinds.choices[family].get_default(name) for name,value in args.items() if name not in selected):
            parser.error('linear extraction cannot contain another preparation format')
        args={name:args[name] for name in selected}
    elif family == 'parameter_pack':
        args.pop('row_copy')
        args.pop('linear_frames')
        if args.pop('linear_raw') or args.pop('linear_bias'):
            parser.error('linear extraction selectors require their frame count')
        norm_raw_source=args.pop('norm_raw_source')
        norm_raw_phase=args.pop('norm_raw_phase')
        norm_raw_window=args.pop('norm_raw_window')
        has_norm_raw=bool(norm_raw_source)
        if not has_norm_raw and (norm_raw_phase!='finish' or norm_raw_window):
            parser.error('raw norm phase/window require their actual source descriptor')
        norm_values=args.pop('norm_values')
        norm_phase=args.pop('norm_phase')
        norm_field=args.pop('norm_field')
        has_norm=norm_values is not None
        if not has_norm and (norm_phase!='square' or norm_field!=-1):
            parser.error('norm phase requires norm values')
        gradient_read=args.pop('gradient_read_view')
        raw_rows={name:args.pop(name) for name in inspect.signature(RawRows).parameters if name not in ('first','count','gradient_read_view')}
        has_raw_rows=any(raw_rows[name]!=(None if parameter.default is inspect.Parameter.empty else parameter.default)
                         for name,parameter in inspect.signature(RawRows).parameters.items() if name in raw_rows)
        gradient_fields={name:args.pop(name) for name in inspect.signature(FieldGradient).parameters if name not in ('first','count','gradient_read_view')}
        has_gradient_fields=any(gradient_fields[name]!=(None if parameter.default is inspect.Parameter.empty else parameter.default)
                                for name,parameter in inspect.signature(FieldGradient).parameters.items() if name in gradient_fields)
        gradient_rows={name:args.pop(name) for name in inspect.signature(RowGradient).parameters if name not in ('first','count','gradient_read_view')}
        has_gradient_rows=any(gradient_rows[name]!=(None if parameter.default is inspect.Parameter.empty else parameter.default)
                              for name,parameter in inspect.signature(RowGradient).parameters.items() if name in gradient_rows)
        rows={name:args.pop(name) for name in inspect.signature(StateRows).parameters if name not in ('first','count')}
        has_rows=any(rows[name]!=(None if parameter.default is inspect.Parameter.empty else parameter.default)
                     for name,parameter in inspect.signature(StateRows).parameters.items() if name in rows)
        field = {name[6:]: args.pop(name) for name in tuple(args) if name.startswith('field_')}
        bias = {name: args.pop(name) for name in inspect.signature(ParameterBias).parameters
                if name not in ('first', 'count')}
        has_bias = bias['bias_values'] is not None
        if not has_bias and any(bias[name] != parameter.default for name, parameter in
                                inspect.signature(ParameterBias).parameters.items()
                                if name not in ('bias_values', 'first', 'count')):
            parser.error('bias consumer options require bias values')
        gradient_values=args.pop('gradient_values')
        has_gradient=gradient_values is not None
        has_field = any(value is not None for value in field.values())
        if gradient_read and not (has_gradient_fields or has_gradient_rows or has_raw_rows or has_norm_raw):
            parser.error('gradient read views need an actual field or row source')
        if sum((has_field,has_bias,has_rows,has_gradient,has_gradient_rows,has_gradient_fields,has_raw_rows,has_norm,has_norm_raw))>1:
            parser.error('parameter packing must select one consumer format')
        if has_field or has_bias or has_rows or has_gradient or has_gradient_rows or has_gradient_fields or has_raw_rows or has_norm or has_norm_raw:
            from parameter_pack import ParameterPack
            if args.get('canonical_input'):
                parser.error('canonical input requires a matrix parameter pack')
            if has_raw_rows and any(raw_rows[name] is None for name,parameter in inspect.signature(RawRows).parameters.items()
                                    if name in raw_rows and parameter.default is inspect.Parameter.empty):
                parser.error('raw rows need their full root descriptor and destination geometry')
            if has_gradient_fields and any(gradient_fields[name] is None for name,parameter in inspect.signature(FieldGradient).parameters.items()
                                           if name in gradient_fields and parameter.default is inspect.Parameter.empty):
                parser.error('gradient fields need their actual value count and role')
            if has_gradient_rows and any(gradient_rows[name] is None for name,parameter in inspect.signature(RowGradient).parameters.items()
                                         if name in gradient_rows and parameter.default is inspect.Parameter.empty):
                parser.error('gradient rows need their full physical source geometry')
            if has_rows and any(rows[name] is None for name,parameter in inspect.signature(StateRows).parameters.items()
                                if name in rows and parameter.default is inspect.Parameter.empty):
                parser.error('state rows need their full shape, row extent and field')
            if has_field and any(value is None for value in field.values()):
                parser.error('a parameter field needs values, width, targets and offset')
            window = {name: args.pop(name) for name in ('first', 'count')}
            for name, parameter in inspect.signature(ParameterPack).parameters.items():
                expected = None if parameter.default is inspect.Parameter.empty else parameter.default
                if name in args and args[name] != expected:
                    parser.error('a field, bias or row input cannot contain matrix packing options')
            args = dict(raw_rows if has_raw_rows else gradient_fields if has_gradient_fields else gradient_rows if has_gradient_rows else rows if has_rows else field if has_field else bias if has_bias else
                        {'norm_raw_source':norm_raw_source,'norm_raw_phase':norm_raw_phase,'norm_raw_window':norm_raw_window} if has_norm_raw else
                        {'norm_values':norm_values,'norm_phase':norm_phase,'norm_field':norm_field} if has_norm else {'gradient_values':gradient_values}, **window)
            if has_gradient_fields or has_gradient_rows or has_raw_rows or has_norm_raw:args['gradient_read_view']=gradient_read
        else:
            missing = [name for name, parameter in inspect.signature(ParameterPack).parameters.items()
                       if parameter.default is inspect.Parameter.empty and args[name] is None]
            if missing:
                parser.error('required parameter packing arguments: ' + ', '.join(missing))
    if family == 'conv3x3w_dw':
        command = kinds.choices[family]
        if 'dw_project_dense' in args:
            if len(args) != 1:
                command.error('logical projection cannot contain dW contraction arguments')
        elif any(name.startswith('map_') for name in args):
            if any(not name.startswith('map_') for name in args):
                command.error('1x1 dW cannot contain a legacy pass description')
            required = ('map_rows', 'map_cin', 'map_cout')
            missing = [name for name in required if name not in args]
            if missing:
                command.error('1x1 dW requires: ' + ', '.join('--' + name.replace('_', '-') for name in missing))
        else:
            missing = [name for name, parameter in inspect.signature(wu.dw_program).parameters.items()
                       if parameter.default is inspect.Parameter.empty and name not in args]
            if missing:
                command.error('legacy dW requires: ' + ', '.join('--' + name.replace('_', '-') for name in missing))
    pack = ingress = {}
    if family == 'adam':
        pack = {name:value for name in DENSE_PACK_FIELDS if (value:=args.pop(name)) is not None}
        ingress = {name:value for name in DENSE_INGRESS_FIELDS if (value:=args.pop(name)) is not None}
        if pack or ingress:
            if (pack and ingress) or any(value!=kinds.choices[family].get_default(name) for name,value in args.items()):
                parser.error('dense preparation must select one mode and cannot contain optimizer or state-input options')
            args = pack or ingress
    if family == 'adam' and not (pack or ingress):
        raw = {name: args.pop(name) for name in tuple(args) if name.startswith('raw_')}
        parameter_chunks=args.pop('parameter_chunks')
        raw_copy=any(value is not None for value in raw.values())
        if raw_copy and parameter_chunks is not None:
            parser.error('state preparation must select one input transfer')
        if raw_copy or parameter_chunks is not None:
            copies=[args.pop(name) for name in ('copy_p','copy_g','g_s2')]
            if any(copies):
                parser.error('state preparation cannot also prepare a native context')
            for name, parameter in inspect.signature(wu.adam_program).parameters.items():
                value = args.pop(name)
                expected = None if parameter.default is inspect.Parameter.empty else parameter.default
                if value != expected:
                    parser.error('state preparation cannot contain optimizer arithmetic options')
            args = ({name: value for name, value in raw.items() if value is not None} if raw_copy else
                    {'parameter_chunks':parameter_chunks})
        else:
            missing = [name for name, parameter in inspect.signature(wu.adam_program).parameters.items()
                       if parameter.default is inspect.Parameter.empty and args[name] is None]
            if missing:
                parser.error('required optimizer arguments: ' + ', '.join(missing))
    if family == "image":
        directory, placement = build_catalogue_image(root, request, keep_prj=keep)
        result = {"directory": str(directory), "static_identity": placement.identity}
    else:
        directory, key, placement = build_catalogue_stream(root, request, family, args, keep_prj=keep)
        result = {"directory": str(directory), "key": key, "static_identity": placement.identity}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
