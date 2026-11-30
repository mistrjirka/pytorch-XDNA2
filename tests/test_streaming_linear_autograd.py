"""CPU dispatcher checks for the actual dense autograd registrations; no backend import."""
import importlib.util
from pathlib import Path
import unittest
import torch


def frontend():
    p = Path(__file__).resolve().parents[1] / 'xdna_train/streaming_linear.py'
    spec = importlib.util.spec_from_file_location('streaming_linear_frontend', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StreamingLinearAD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = frontend()
        cls.lib = lib = torch.library.Library('xdna', 'FRAGMENT')
        lib.define('_dense_linear(Tensor input, Tensor other, Tensor? bias, Tensor weight_root, int[] input_shape, int direction, bool folded=False) -> Tensor')
        lib.define('_dense_linear_backward(Tensor input, Tensor grad_output, Tensor weight, int[] image_shape, bool need_weight, bool need_bias) -> (Tensor?, Tensor?)')
        cls.calls = []

        def matrix(x, w, bias, root, shape, direction, folded=False):
            if direction:
                return (x @ w).reshape(shape)
            y = (x.flatten(1) if folded else x) @ w.T
            return y if bias is None else y + bias

        def gradients(x, dy, w, shape, need_w, need_b):
            cls.calls.append((need_w, need_b))
            return (dy.reshape(-1, w.size(0)).T @ x.reshape(-1, w.size(1)) if need_w else None,
                    dy.reshape(-1, w.size(0)).sum(0) if need_b else None)

        lib.impl('_dense_linear', matrix, 'CPU')
        lib.impl('_dense_linear_backward', gradients, 'CPU')
        cls.mod.install_autograd(lib)

    @classmethod
    def tearDownClass(cls):
        cls.lib._destroy()

    def test_gradient_and_gradgrad(self):
        for shape, fold in (((2, 3, 4), False), ((2, 3, 2, 2), True), ((5,), False)):
            k = shape[-1] if not fold else 12
            x, w, b = [torch.randn(s, requires_grad=True, dtype=torch.double) for s in (shape, (3,k), (3,))]
            layout = shape if fold else None
            op = lambda x,w,b: self.mod.linear(x.flatten(1) if fold else x, w, b, layout)
            with self.subTest(shape=shape):
                self.assertTrue(torch.autograd.gradcheck(op, (x,w,b), fast_mode=True))
                self.assertTrue(torch.autograd.gradgradcheck(op, (x,w,b), fast_mode=True))

    def test_bias_only_and_paired(self):
        for need_x, need_w, need_b in ((False,False,True),(True,True,False),(True,True,True),(True,False,False)):
            x = torch.randn(3,4, requires_grad=need_x)
            w = torch.randn(5,4, requires_grad=need_w)
            b = torch.randn(5, requires_grad=need_b)
            out = self.mod.linear(x,w,b)
            self.calls.clear()
            if not need_w:
                with torch.no_grad(): x.add_(1)
            out.sum().backward()
            self.assertEqual(self.calls, [(need_w,need_b)] if need_w or need_b else [])
            if need_b: torch.testing.assert_close(b.grad, torch.full_like(b, 3))

    def test_saved_input_version(self):
        x = torch.randn(2,3,4,5)
        w = torch.randn(7,60, requires_grad=True)
        out = self.mod.linear(x.flatten(1), w, None, x.shape)
        x.add_(1)
        with self.assertRaisesRegex(RuntimeError, 'modified by an inplace operation'):
            out.sum().backward()


if __name__ == '__main__': unittest.main()
