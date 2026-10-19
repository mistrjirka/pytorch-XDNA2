#!/usr/bin/env python3
"""Regressions found by PyTorch's own OpInfo suite (tests/upstream): XDNA must
behave like CPU for broadcasting copies, weak scalar promotion, memory-overlap
errors, mixed-device arguments, cat edge cases, RNG state and ops that reach a
device-specific dispatch stub.  Every check compares with the CPU result or
requires the error CPU raises.

Run with a Python with PyTorch 2.14 and PYTHONPATH=<repo>.
"""
import sys

import torch
import xdna_train

xdna_train.register_xdna_device()
failures = []


def check(name, cond):
    print(f"{name}: {'OK' if cond else 'FAIL'}")
    if not cond:
        failures.append(name)


def same_error(name, fn):
    """fn(device) must raise a RuntimeError on CPU and on XDNA (cases that are
    about mixing devices build their XDNA tensors themselves and ignore it)."""
    outcome = {}
    for dev in ("cpu", "xdna"):
        try:
            fn(dev)
            outcome[dev] = None
        except RuntimeError as e:
            outcome[dev] = str(e)[:60]
    check(f"{name} (cpu: {outcome['cpu']!r})", outcome["cpu"] is not None and outcome["xdna"] is not None)


def same_result(name, fn):
    """fn(device) results must match."""
    a, b = fn("cpu"), fn("xdna")
    check(name, a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b.cpu()))


# copy_ broadcasts its source (the backend used to require identical shapes)
same_result("copy_ 0-d into 1-d", lambda d: torch.zeros(3, device=d).copy_(torch.tensor(2.0, device=d)))
same_result("copy_ row into 3-d", lambda d: torch.zeros(2, 3, 4, device=d).copy_(torch.arange(4.0, device=d)))
same_error("copy_ non-broadcastable", lambda d: torch.zeros(3, device=d).copy_(torch.ones(2, device=d)))

# a Python scalar is a weak operand: float32 0-d tensor + 2.5 stays float32
for name, fn in (("radd", lambda x: 2.5 + x), ("add", lambda x: x + 2.5), ("mul", lambda x: x * 2.5),
                 ("sub", lambda x: 2.5 - x), ("div", lambda x: x / 2.5), ("pow", lambda x: x ** 2.5)):
    same_result(f"0-d float32 {name} Python scalar", lambda d, fn=fn: fn(torch.tensor(1.5, device=d)))

# RNG state API used by torch.testing and by user code
s = torch.xdna.get_rng_state()
a = torch.rand(4, device="xdna")
torch.xdna.set_rng_state(s)
check("rng state restore", torch.equal(a.cpu(), torch.rand(4, device="xdna").cpu()))
torch.xdna.manual_seed(5); a = torch.rand(3, device="xdna"); torch.xdna.manual_seed(5)
check("manual_seed reproducible", torch.equal(a.cpu(), torch.rand(3, device="xdna").cpu()) and torch.xdna.initial_seed() == 5)

# memory overlap: the CPU kernels only see it when the aliases share a storage
same_error("add out= partially overlapping an input",
           lambda d: (lambda y: torch.add(y[1:], 1, out=y[:-1]))(torch.randn(8, device=d)))
same_error("sin out= partially overlapping an input",
           lambda d: (lambda y: torch.sin(y[1:], out=y[:-1]))(torch.randn(8, device=d)))
same_error("gather out= the input",
           lambda d: (lambda x: torch.gather(x, 0, torch.tensor([0, 1, 2], device=d), out=x))(torch.randn(3, device=d)))
same_error("cat out= a view of an input",
           lambda d: (lambda y, z: torch.cat((y, z), out=z[:2]))(torch.randn(4, 6, device=d), torch.zeros(4, 6, device=d)))
same_error("cat out= the (empty) input",
           lambda d: (lambda x, y: torch.cat((x, y), dim=0, out=x))(torch.zeros(0, device=d), torch.randn(4, 6, device=d)))

# mixed devices raise like on any other device (CPU raises for CPU/meta, the
# reference here is the message); 0-d CPU scalars and CPU lengths stay legal
x = torch.ones(3, device="xdna")
same_error("dot with a CPU operand", lambda d: torch.dot(x, torch.ones(3)))
same_error("sin out= on the CPU", lambda d: torch.sin(x, out=torch.empty(3)))
same_error("in-place CPU tensor with an XDNA operand", lambda d: torch.ones(3).add_(x))
same_error("cat with a CPU tensor", lambda d: torch.cat([x, torch.ones(3)]))
same_error("addr out= on the CPU", lambda d: torch.addr(torch.ones(5, 10, device="xdna"), torch.ones(5, device="xdna"),
                                                      torch.ones(10, device="xdna"), out=torch.empty(5, 10)))
check("0-d CPU tensor scalar operand", (x + torch.tensor(2.0)).device.type == "xdna")
packed = torch.nn.utils.rnn.pack_padded_sequence(torch.ones(3, 2, 4, device="xdna"), torch.tensor([3, 2]))
check("pack_padded_sequence with CPU lengths", packed.data.shape == (5, 4))

# cat: empty 1-d tensors are skipped, errors have CPU's wording, odd dtypes work
same_result("cat skips an empty 1-d tensor",
            lambda d: torch.cat([torch.zeros(0, dtype=torch.complex64, device=d),
                                 torch.ones(5, 5, dtype=torch.complex64, device=d)], 1))
same_error("cat size mismatch", lambda d: torch.cat([torch.ones(2, 3, device=d), torch.ones(3, 3, device=d)], 1))
same_error("cat rank mismatch", lambda d: torch.cat([torch.ones(2, 3, device=d), torch.ones(2, 3, 1, device=d)]))
same_error("cat 0-d tensors", lambda d: torch.cat([torch.tensor(1.0, device=d), torch.tensor(2.0, device=d)]))
same_result("cat negative dim", lambda d: torch.cat([torch.ones(2, 3, device=d), torch.zeros(2, 1, device=d)], -1))
o = torch.empty(0, device="xdna"); torch.cat([x, x], out=o)
check("cat out= resizes an empty out", o.shape == (6,))

# ops whose composite kernel ends in a stub without an XDNA entry run on the CPU kernel
same_result("conj_physical complex64", lambda d: torch.conj_physical(torch.tensor([1 + 2j, 3 - 1j], device=d)))
same_result("mode out=", lambda d: (lambda o: (torch.mode(torch.tensor([[1., 2, 2], [3, 3, 1]], device=d), 1, out=o), o[0])[1])(
    (torch.empty(2, device=d), torch.empty(2, dtype=torch.long, device=d))))

# gradients through ops that were routed to the CPU kernel keep their autograd formula
xr = torch.tensor([0.3, -0.5, 2.0], dtype=torch.float64, device="xdna", requires_grad=True)
torch.conj_physical(xr).sum().backward()
check("conj_physical keeps its gradient", xr.grad is not None and xr.grad.cpu().tolist() == [1.0, 1.0, 1.0])
xc = torch.tensor([1 + 2j, 3 - 1j], dtype=torch.complex128, device="xdna", requires_grad=True)
torch.conj_physical(xc).abs().sum().backward()
cc = torch.tensor([1 + 2j, 3 - 1j], dtype=torch.complex128, requires_grad=True)
torch.conj_physical(cc).abs().sum().backward()
check("conj_physical complex gradient", torch.allclose(xc.grad.cpu(), cc.grad))

# conj() / _neg_view() are real lazy views that share storage with their base
cx = torch.tensor([1 + 2j, 3 - 1j], dtype=torch.complex64, device="xdna")
view = cx.conj()
check("conj() is a lazy view", view.is_conj() and not cx.is_conj() and view.untyped_storage().data_ptr() == cx.untyped_storage().data_ptr())
check("conj view reads", torch.equal(view.resolve_conj().cpu(), torch.tensor([1 - 2j, 3 + 1j], dtype=torch.complex64)))
view.mul_(2)
check("write through a conj view reaches the base", torch.equal(cx.cpu(), torch.tensor([2 + 4j, 6 - 2j], dtype=torch.complex64)))
nv = torch.tensor([1.0, -2.0], device="xdna")._neg_view()
check("neg view", nv.is_neg() and torch.equal((nv * 3).cpu(), torch.tensor([-3.0, 6.0])))
check("conj view of an XDNA complex copies to the CPU resolved", torch.equal(cx.conj().cpu(), cx.cpu().conj()))

# a functional result that is a lazy conj view stays one (CPU's vdot with a conjugated operand)
va = torch.randn(5, dtype=torch.complex64)
vb = torch.randn(5, dtype=torch.complex64).conj()
check("vdot result keeps its conj flag",
      torch.vdot(va.to("xdna"), vb.to("xdna")).is_conj() == torch.vdot(va, vb).is_conj()
      and torch.allclose(torch.vdot(va.to("xdna"), vb.to("xdna")).cpu().resolve_conj(), torch.vdot(va, vb).resolve_conj()))

# an op that flips the conjugate bit of its out= (lu_solve(left=False) solves through out.mH())
torch.manual_seed(0)
lu, piv = torch.linalg.lu_factor(torch.randn(3, 3, dtype=torch.complex128))
rhs = torch.randn(2, 3, dtype=torch.complex128)
want = torch.linalg.lu_solve(lu, piv, rhs, left=False)
got = torch.linalg.lu_solve(lu.to("xdna"), piv.to("xdna"), rhs.to("xdna"), left=False)
check("lu_solve(left=False) complex", torch.allclose(want.resolve_conj(), got.cpu().resolve_conj()))

# result layouts follow the stride order of the operands, like CPU's TensorIterator
import torch.nn.functional as F


def layouts(dev):
    t = torch.randn(5, 5, device=dev).t()
    sq = torch.randn(1, 1, 5, 5, device=dev)
    a4 = torch.randn(3, 2, 1, 2, device=dev)
    return {
        "add": (t + t).stride(), "add T + dense": (sq + sq.transpose(-1, -2)).stride(), "abs": t.abs().stride(),
        "leaky_relu": F.leaky_relu(t).stride(), "mse none": F.mse_loss(t, t, reduction="none").stride(),
        "sqrt": t.abs().sqrt().stride(), "cat": torch.cat([a4, a4], 1).stride(),
        "cat permuted": torch.cat([a4.permute(0, 2, 3, 1), a4.permute(0, 2, 3, 1)], 3).stride(),
    }


lc, lx = layouts("cpu"), layouts("xdna")
for k in lc:
    check(f"layout of {k}: cpu {lc[k]}", lc[k] == lx[k])

# torch._lazy_clone (copy-on-write) is a copy on this device
src = torch.arange(6.0, device="xdna").reshape(2, 3)
dup = torch._lazy_clone(src)
dup[0, 0] = 100
check("_lazy_clone gives an independent tensor", src[0, 0].item() == 0.0 and dup[0, 0].item() == 100.0)

# out= that shrinks a non-empty tensor to nothing (storage pointer disappears)
o = torch.ones(4, device="xdna")
torch.cat([torch.zeros(0, device="xdna"), torch.zeros(0, device="xdna")], out=o)
check("out= shrinking to zero elements", o.numel() == 0)

# an NPU kernel family that cannot be opened (hardware contexts taken by other
# processes) degrades to the CPU kernels instead of disabling the device
import warnings
from xdna_train import device as _device


def _cannot_open(*args):
    raise RuntimeError("DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-22)")


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    _device._optional_family("GEMM", _cannot_open, "x")
check("family load failure only warns", len(caught) == 1 and "run on the CPU" in str(caught[0].message))

if failures:
    print("FAILED:", ", ".join(failures))
    sys.exit(1)
print("all OK")
