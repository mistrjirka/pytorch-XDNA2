"""Tagged output attachment for existing window producers.

Use the original ports for reduction tails and auxiliary engines. Only producer
ports use this wrapper, so a sums tile cannot consume another parameter object.
The host must validate a uniform output action for the whole stage.
"""
from dataclasses import dataclass
from pathlib import Path
from kernel_declarations import KernelSpec

CONTROL_SOURCE = Path(__file__).with_name("window_output_control.cc")


def control_kernel_specs():
    return (KernelSpec("window_output_control", ("b", "control"),
                       ("-Oz", "-I" + str(CONTROL_SOURCE.parent.parent / "_native"),)),)


def reset_output_control(control):
    for index in range(5):
        control[index] = 0


@dataclass(frozen=True)
class OutputAttachment:
    """One core's export resources, shared by its producer loops.

    The worker resets the control words once per dispatch. Only one producer
    loop runs per stage, so the tile counter in word 3 starts at zero for it.
    """
    parts: object
    read_control: object
    export_part: object
    control: object
    recycle_tile: object
    prepare_saved: object = None

    def initialize(self):
        reset_output_control(self.control)

    def producer(self, ports, legacy=None, statistics=None):
        return TileOutputs(ports, self.parts, self.read_control, self.export_part, self.control,
                           self.recycle_tile, legacy, statistics, self.prepare_saved)


@dataclass
class TileOutputs:
    ports: object
    parts: object
    read_control: object
    export_part: object
    control: object
    recycle_tile: object
    legacy: object = None
    statistics: object = None
    prepare_saved: object = None

    def release(self, count):
        from aie.dialects.arith import index_cast, subi
        from aie.extras.dialects.arith import constant
        from aie.ir import IntegerType
        from aie.iron.controlflow import range_

        if count != 1:
            raise ValueError("tile outputs release one producer tile")
        tile = self.tile
        attached = self.ports.field("EPI")
        for _ in range_(attached):
            # Forward exports have no saved A. Decode B before acquiring A,
            # unlike the legacy caller's fixed saved-window-first protocol.
            parameters = self.ports.objects.acquire(1)
            self.read_control(parameters, self.control)
            if self.legacy is not None:
                for _ in range_(self.control[0]):
                    saved = self.ports.windows.acquire(1)
                    self.legacy._halves(saved, parameters, tile, 0)
                    self.ports.windows.release(1)
                    for _ in range_(self.ports.field("EPID")):
                        dot = self.ports.windows.acquire(1)
                        self.legacy._halves(dot, parameters, tile, 1)
                        self.ports.windows.release(1)
            if self.statistics is not None:
                self.statistics.apply(tile)

            for _ in range_(self.control[1]):
                # Word 4 names saved windows acquired after the packet.
                # One export call site for all cases: a second copy of the
                # loop cost 1.9 KB of core code and overflowed the head image.
                # Without a saved window the cursor's frame is passed unlocked
                # and the kernel never reads it.
                windows = self.ports.windows
                saved_count = self.control[4]
                if self.prepare_saved is not None:
                    from aie.dialects.arith import shrui
                    # Counts 0/1 retain the existing protocol. Count 2 first
                    # preserves X's predicate in the held B slot, then frees A
                    # before acquiring the real buffer in the same A slot.
                    first_count = shrui(saved_count, constant(1))
                    saved_count = subi(saved_count, first_count)
                    for _ in range_(first_count):
                        windows.wait()
                        self.prepare_saved(windows.current(), parameters)
                        windows.release(1)
                for _ in range_(saved_count):
                    windows.wait()
                saved = windows.current()
                for output in range_(self.control[2]):
                    for ordinal in range_(16):
                        part = self.parts.acquire(1)
                        self.export_part(tile, saved, parameters, part, self.ports.rtp, self.control[3],
                                         index_cast(IntegerType.get_signless(32), output),
                                         index_cast(IntegerType.get_signless(32), ordinal))
                        self.parts.release(1)
                for _ in range_(saved_count):
                    windows.release(1)
                self.recycle_tile(1)
            for _ in range_(self.control[0]):
                self.ports.tiles.release(1)
            self.ports.objects.release(1)
        for _ in range_(subi(constant(1), attached)):
            if self.statistics is not None:
                self.statistics.apply(tile)
            self.ports.tiles.release(1)
        self.control[3] = self.control[3] + 1

    def initialize(self):
        reset_output_control(self.control)

    def acquire(self, count):
        # The mutable view is generation-time bookkeeping, not a runtime owner.
        # This wrapper is not frozen because each producer loop has its own SSA view.
        if count != 1:
            raise ValueError("tile outputs acquire one producer tile")
        self.tile = self.ports.tiles.acquire(1)
        return self.tile

    def drain_epilogue(self, count):
        from aie.iron.controlflow import range_

        if self.legacy is not None:
            for _ in range_(self.control[0]):
                self.legacy.drain(count)
