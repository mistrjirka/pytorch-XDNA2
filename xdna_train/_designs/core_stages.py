"""Compose chunk-processing stages into one core worker.

Stages load their runtime parameters before releasing the dispatch barrier.
Shared FIFO handles, kernels and buffers are passed once, by identity. The
caller must provide compatible data-path bindings, not merely matching names.
"""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class CoreStage:
    name: str
    arguments: tuple
    parameter_indices: tuple[int, ...]
    emit: Callable
    enable_index: int | None = None


def bind_stage_arguments(stages, prefix=()):
    arguments, bindings = list(prefix), []
    positions = {id(argument): i for i, argument in enumerate(arguments)}
    names = set()
    for stage in stages:
        if stage.name in names:
            raise ValueError(f"duplicate core stage: {stage.name}")
        names.add(stage.name)
        bound = []
        for argument in stage.arguments:
            key = id(argument)
            if key not in positions:
                positions[key] = len(arguments)
                arguments.append(argument)
            bound.append(positions[key])
        bindings.append(tuple(bound))
    if not stages:
        raise ValueError("a core worker needs at least one stage")
    return arguments, bindings


def compose_core_worker(stages, rtp, barrier, *, tile, stack_size):
    from aie.iron import Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile

    stages = tuple(stages)
    arguments, bindings = bind_stage_arguments(stages, (rtp, barrier))

    def core_fn(*actual):
        params, ready = actual[:2]
        ready.wait_for_value(1)
        counts = [tuple(params[i] for i in stage.parameter_indices) for stage in stages]
        enabled = [params[stage.enable_index] if stage.enable_index is not None else None for stage in stages]
        # An early release is safe only after every stage has captured its
        # values. Otherwise the next dispatch can overwrite a later stage's.
        ready.release_with_value(1)
        for stage, bound, values, active in zip(stages, bindings, counts, enabled):
            args = tuple(actual[i] for i in bound)
            if active is None:
                stage.emit(*args, *values)
            else:
                for _ in range_(active):
                    stage.emit(*args, *values)

    return Worker(core_fn, arguments, tile=Tile(*tile), stack_size=stack_size)
