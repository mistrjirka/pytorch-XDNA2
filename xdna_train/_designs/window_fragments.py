"""Prologue and epilogue fragments attached to window engine stages.

A fragment runs per chunk inside its engine's stage: read -> prologue ->
engine -> epilogue -> write. It owns its kernel calls and saved state, not the
FIFOs or the engine's control loop. Attach a fragment only to an engine whose
chunk interface it accepts (`engine_catalogue.ENGINES[...].fragments`).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class WindowPorts:
    """Shared data path of one window core: A windows, B objects, C tiles."""
    windows: object
    objects: object
    tiles: object
    rtp: object
    fields: dict

    def field(self, name, offset=0):
        return self.rtp[self.fields[name] + offset]


@dataclass(frozen=True)
class InputPrologue:
    """Transforms a 64-row bf16 window in place before an engine reads it.

    Each B object is one source's BatchNorm/activation parameters, padding
    mask or pad value. The count per window comes from the stage parameters.
    """
    ports: WindowPorts
    apply_window: object
    state: object

    def apply(self, window, count):
        from aie.iron.controlflow import range_

        for _ in range_(count):
            params = self.ports.objects.acquire(1)
            self.apply_window(window, params, self.ports.rtp, self.state)
            self.ports.objects.release(1)


@dataclass(frozen=True)
class TileEpilogue:
    """Activation backward on a finished output tile, plus channel sums.

    Reads the saved forward window (and a second one per dot phase) and one
    B parameter object. The sums leave as extra output tiles after the stage.
    """
    ports: WindowPorts
    apply_half: object
    emit_sums: object
    sums: object
    window_rows: int

    def apply(self, tile, count):
        from aie.iron.controlflow import range_

        ports = self.ports
        for _ in range_(count):
            window = ports.windows.acquire(1)
            params = ports.objects.acquire(1)
            self._halves(window, params, tile, 0)
            ports.windows.release(1)
            for _ in range_(ports.field("EPID")):
                second = ports.windows.acquire(1)
                self._halves(second, params, tile, 1)
                ports.windows.release(1)
            ports.objects.release(1)

    def _halves(self, window, params, tile, phase):
        self.apply_half(window, params, tile, 0, 0, phase, self.ports.rtp, self.sums)
        self.apply_half(window, params, tile, 1, self.window_rows // 2, phase, self.ports.rtp, self.sums)

    def drain(self, count):
        _drain_sums(self.ports, self.emit_sums, self.sums, count)


@dataclass(frozen=True)
class OutputStatistics:
    """BatchNorm forward sums of each output tile's valid pixels.

    The geometry object arrives on the B stream before the engine starts.
    It shares the sum buffer and emitter with `TileEpilogue`.
    """
    ports: WindowPorts
    load_geometry: object
    sum_tile: object
    emit_sums: object
    sums: object
    geometry: object

    def load(self):
        from aie.iron.controlflow import range_

        for _ in range_(self.ports.field("STAT")):
            params = self.ports.objects.acquire(1)
            self.load_geometry(params, self.geometry)
            self.ports.objects.release(1)

    def apply(self, tile):
        from aie.iron.controlflow import range_

        for _ in range_(self.ports.field("STAT")):
            self.sum_tile(tile, self.ports.rtp, self.sums, self.geometry)

    def drain(self):
        _drain_sums(self.ports, self.emit_sums, self.sums, self.ports.field("STAT"))


def _drain_sums(ports, emit_sums, sums, count):
    from aie.iron.controlflow import range_

    for _ in range_(count):
        tile = ports.tiles.acquire(1)
        emit_sums(tile, sums)
        ports.tiles.release(1)
