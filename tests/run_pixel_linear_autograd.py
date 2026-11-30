"""Saved original inputs and double backward survive the pixel layout rewrite."""
import torch
import xdna_train

xdna_train.register_xdna_device()
xdna_train.set_npu_mode(0)


def operands(device,input_grad,weight_grad):
    x=torch.arange(8*27,dtype=torch.float32).reshape(8,3,3,3).div(256).bfloat16().to(device)
    x.requires_grad_(input_grad)
    w=torch.full((17,27),1/32,dtype=torch.bfloat16,device=device).requires_grad_(weight_grad)
    return x,w


for device in ('cpu','xdna'):
    x,w=operands(device,False,True)
    y=torch.nn.functional.linear(x.flatten(1),w)
    with torch.no_grad():x.add_(1)
    try:y.sum().backward()
    except RuntimeError as error:
        assert 'modified by an inplace operation' in str(error),str(error)
    else:raise AssertionError((device,'original saved input mutation was accepted'))

    x,w=operands(device,False,True)
    original=x.cpu().clone()
    y=torch.nn.functional.linear(x.flatten(1),w)
    # dW needs the input, not the weight value. Do not add a weight-version guard.
    with torch.no_grad():w.add_(1)
    y.sum().backward()
    expected=original.flatten(1).sum(0).expand(17,-1)
    assert torch.equal(w.grad.cpu(),expected),(device,'unnecessary saved weight')

    x,w=operands(device,True,False)
    y=torch.nn.functional.linear(x.flatten(1),w)
    with torch.no_grad():x.add_(1)
    y.sum().backward()
    assert torch.equal(x.grad.cpu(),torch.full_like(x.cpu(),17/32)),(device,'input-only derivative')

    x,w=operands(device,True,True)
    y=torch.nn.functional.linear(x.flatten(1),w)
    y.relu_().sum().backward()
    assert torch.isfinite(x.grad.cpu()).all() and torch.isfinite(w.grad.cpu()).all(),(device,'in-place output')

    x,w=operands(device,True,True)
    y=torch.nn.functional.linear(x.flatten(1),w)
    dw=torch.autograd.grad(y.sum(),w,create_graph=True)[0]
    dx=torch.autograd.grad(dw.sum(),x)[0]
    assert torch.equal(dx.cpu(),torch.full_like(x.cpu(),17)),(device,'mixed second derivative')
    print(device,'PIXEL LINEAR SAVED VERSIONS/IN-PLACE OUTPUT/DOUBLE BACKWARD PASS',flush=True)
print('ALL OK',flush=True)
