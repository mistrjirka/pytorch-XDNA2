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
        expected = str if isinstance(parameters[name].default, str) else int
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

    if isinstance(engine, WindowRequest):
        import conv3x3w as cw
        from window_stream import BufferTarget, WindowBuffers, WindowPlacement, create_window_stream

        options = bind_stream_options(cw.stream_schedule, options, exclude=("program", "engines"))
        options.update(engines="+".join(engine.selection.engines), program="+".join(engine.selection.fragments) or "none")
        descriptor = create_window_stream(**options)
        key = cw.stream_key(**{name: options[name] for name in inspect.signature(cw.stream_key).parameters})
        def emit(program, dma, x, b, c, xe, s):
            program.select_engine(engine.name)
            stream = create_window_stream(placement=WindowPlacement(program.placement.core, program.placement.memory), **options)
            # Keep the numerical S type. Completion is the same physical region,
            # with offsets expressed in its two-byte elements.
            stream.emit(program.array, dma, program.completed,
                        WindowBuffers(*(BufferTarget(arg) for arg in (x, b, c, xe, s))),
                        complete=lambda tasks: program.complete_stage(engine.name, dma, s, marker_offset // 2,
                                                                       element_bytes=2, upstream=tasks),
                        export_parts=program.engine_resources(engine.name).get("export_parts"))
        # S is also the numerical statistics argument. Do not change its element
        # type merely to make completion look uniform in the host contract.
        return ProgramStream(key, descriptor.argument_types, emit)

    import weight_update as wu
    factory = wu.dw_program if engine.name == "dw" else wu.adam_program
    options = bind_stream_options(factory, options)
    key, descriptor = factory(**options)
    types = descriptor._argument_types
    if engine.name == "dw":
        sizes = [int(t.__args__[0][0]) for t in types]
        types = (*types, np.ndarray[(16,), np.dtype[np.uint8]], marker_type)
        arguments = dict(options, x_elems=sizes[0], d_elems=sizes[1], c_elems=sizes[2])

        def emit(program, dma, x, d, c, unused, marker):
            program.select_engine(engine.name)
            wu.dw_sequence(program.array, dma, x, d, c, **arguments,
                           core_layout=program.placement.core.stage(engine.name),
                           memory_layout=program.placement.memory.stage(engine.name))
            complete(program, dma, marker)
    else:
        if int(types[4].__args__[0][0]) > marker_offset:
            raise ValueError("optimizer output overlaps the private completion region")
        arguments = dict(options, s_elems=int(types[0].__args__[0][0]), p_elems=int(types[1].__args__[0][0]),
                         scratch=4 * wu.IN_OBJ)
        types = (*types[:4], marker_type)

        def emit(program, dma, s, p, o, f, d):
            program.select_engine(engine.name)
            wu.adam_sequence(program.array, dma, s, p, o, f, d, **arguments,
                             core_layout=program.placement.core.stage(engine.name),
                             memory_layout=program.placement.memory.stage(engine.name))
            complete(program, dma, d)
    return ProgramStream(key, types, emit)


def build_catalogue_stream(root, request, family, options, *, keep_prj=False):
    stream = create_program_stream(request, family, options)
    directory, placement = _build_catalogue_program(root, request, stream, keep_prj=keep_prj)
    return directory, stream.key, placement


def build_catalogue_image(root, request, *, keep_prj=False):
    return _build_catalogue_program(root, request, None, keep_prj=keep_prj)


def _build_catalogue_program(root, request, stream, *, keep_prj=False):
    import shared_engines
    engines = []
    for variant in request.engines:
        adapter = getattr(shared_engines, IMAGE_ENGINES[variant.name].adapter)
        engines.append(adapter(variant.selection) if isinstance(variant, WindowRequest) else adapter())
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

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--request", required=True, help="program request as JSON from the catalogue")
    parser.add_argument("--keep-prj", action="store_true")
    kinds = parser.add_subparsers(dest="family", required=True)
    kinds.add_parser("image", help="compile the requested image without a seed stream")
    for family, factory, exclude in (("conv3x3w", cw.stream_schedule, ("program", "engines")),
                                      ("conv3x3w_dw", wu.dw_program, ()), ("adam", wu.adam_program, ())):
        command = kinds.add_parser(family)
        for name, parameter in inspect.signature(factory).parameters.items():
            if name in exclude:
                continue
            flag = "max" if name == "maxp" else name.replace("_", "-")
            options = {"type": str if isinstance(parameter.default, str) else int, "dest": name}
            if parameter.default is inspect.Parameter.empty:
                options["required"] = True
            else:
                options["default"] = parameter.default
            command.add_argument("--" + flag, **options)
    args = vars(parser.parse_args())
    root, value, keep, family = (args.pop(name) for name in ("out", "request", "keep_prj", "family"))
    request = ProgramRequest.from_dict(json.loads(value))
    if family == "image":
        directory, placement = build_catalogue_image(root, request, keep_prj=keep)
        result = {"directory": str(directory), "static_identity": placement.identity}
    else:
        directory, key, placement = build_catalogue_stream(root, request, family, args, keep_prj=keep)
        result = {"directory": str(directory), "key": key, "static_identity": placement.identity}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
