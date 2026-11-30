"""Compact half-grid pool rectangles: no intermediate packed input or output."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PoolRaster:
    batch: int
    height: int
    pitch: int
    window: int
    lanes: int

    @property
    def half_rows(self):
        return self.height // 2 + 2

    @property
    def half_pitch(self):
        return self.pitch // 2 + 1

    @property
    def input_sample(self):
        return (self.height + 2) * self.pitch

    @property
    def output_sample(self):
        return self.half_rows * self.half_pitch

    @property
    def bands(self):
        return (self.half_rows + 31) // 32

    def admits(self):
        # The existing worker holds 64 spatial positions per core. Four
        # clamped windows in a column need at most WIN + 6*pitch pixels.
        # Two four-dimensional shim descriptors iterate complete samples.
        return (self.batch > 0 and self.height % 2 == self.pitch % 2 == 0 and
                self.half_rows >= 32 and 2 < self.pitch and 2*self.pitch <= self.window and
                self.half_pitch <= 64 and self.input_sample >= self.window and
                self.window + 6*self.pitch <= 4*self.window and
                max(self.input_sample, 2*self.output_sample)*self.lanes//2 < 1 << 20)

    def band(self, band, column):
        """(first output row, input start, input extent, four window offsets)."""
        first = min(band * 32, self.half_rows - 32) + column * 4
        starts = [min(max((2*y-1)*self.pitch, 0), self.input_sample-self.window)
                  for y in range(first, first+4)]
        return first, starts[0], starts[-1] + self.window - starts[0], tuple(s-starts[0] for s in starts)
