"""Program selection for the compatibility window builder.

Phase programs (design: split programs when code memory forces it): all
fragments together exceed the 16 KB program memory, so a program leaves the
bodies of some out. Instruction streams do not depend on the program (only
the xclbin does), so every program shares the cache dir's streams and has its
own xclbin (xclbin_name). A stream that needs a left-out fragment must not
run on that program's xclbin (it would silently compute nothing there).

A program is named by the optional fragments it keeps, joined by "+" in
FRAGMENTS order ("stats+coef": a forward chain with BatchNorm); "base" keeps
only the epilogue (the per-op convs' program); "none" keeps none (the
code-size probe). Which sets fit is not tabulated here: every build writes a
linked resource report beside its xclbin, and the step planner reads those
(exact for a built program; for an unbuilt set, the "none" probe plus each
single-fragment probe's increment).
"""

FRAGMENTS = ("stats", "coef", "epilogue", "phase", "pool", "max")
# The probe programs a cache needs for the planner's code estimates.
PROBE_PROGRAMS = ("none", *FRAGMENTS)


def program_keeps(program):
    if program == "base":
        return ("epilogue",)
    if program == "none":
        return ()
    kept = tuple(program.split("+"))
    assert kept and all(f in FRAGMENTS for f in kept) and kept == tuple(f for f in FRAGMENTS if f in kept), \
        f"program {program}: fragments in FRAGMENTS order, joined by +"
    return kept


def xclbin_name(program="base"):
    return "conv3x3w.xclbin" if program == "base" else f"conv3x3w-{program}.xclbin"

