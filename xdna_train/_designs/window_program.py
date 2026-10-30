"""Program selection for the compatibility window builder.

TODO: replace the additive estimates with compiler resource manifests before
whole-step partitioning. These sizes still mirror the existing C++ planner.
"""

# Phase programs (design: split programs when code memory forces it).  All
# fragments together exceed the 16 KB program memory, so a program leaves the
# bodies of some out.  Instruction streams do not depend on the program (only
# the xclbin does), so every program shares the cache dir's streams and has
# its own xclbin (xclbin_name).  A stream that needs a left-out fragment must
# not run on that program's xclbin (it would silently compute nothing there).
# A program is named by the optional fragments it keeps, joined by "+" in
# FRAGMENTS order ("stats+coef": a forward chain with BatchNorm, "coef+epilogue":
# its backward); "base" keeps only the epilogue (the per-op convs' program).
# The step planner picks the set a submission needs (torch_xdna_device.cpp
# step_plan, which mirrors FRAGMENTS and FRAGMENT_BYTES).  Not every set
# fits the 16 KB program memory (below).
FRAGMENTS = ("stats", "coef", "epilogue", "phase", "pool", "max")
# .text bytes per fragment body and the core without any (2026-10-29, with
# wide grids and the pool mode; from the .text of 10 programs, e.g. core =
# phase + pool - (phase+pool)): the planner's code-memory check (design case
# A).  The sums are exact for every set measured; coef + epilogue = 16368 B
# (16 B left), stats + coef + pool overflows.  max (2026-10-29): stats +
# coef + max = 16368 B.
FRAGMENT_BYTES = {"core": 9552, "stats": 1584, "coef": 4736, "epilogue": 2080, "phase": 2016, "pool": 2096, "max": 496}
PROGRAM_BYTES = 16384


def program_keeps(program):
    if program == "base":
        return ("epilogue",)
    kept = tuple(program.split("+"))
    assert kept and all(f in FRAGMENTS for f in kept) and kept == tuple(f for f in FRAGMENTS if f in kept), \
        f"program {program}: fragments in FRAGMENTS order, joined by +"
    return kept


def xclbin_name(program="base"):
    return "conv3x3w.xclbin" if program == "base" else f"conv3x3w-{program}.xclbin"

