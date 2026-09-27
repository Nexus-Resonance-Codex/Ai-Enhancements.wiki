# QRT Kernel Convolution (`QRTKernelConvolution`)

## 1. What it is
A drop-in `nn.Conv2d`-style layer whose kernel is passed through the QRT damping tensor (`execute_qrt_damping_tensor`) on every forward pass before `F.conv2d` runs the spatial extraction. Weights and bias initialize like `nn.Conv2d` (kaiming uniform weights; bias uniform in ±1/√fan_in) via `reset_parameters()`. Constructor params are `in_channels`, `out_channels`, `kernel_size` (int), `stride=1`, `padding=0` — no dilation, groups, or bias toggle.

## 2. When to use it
- Vision/spatial feature extraction where you want the kernel re-bounded by QRT damping each forward pass. Read the gradient pitfall below before training with it.

## 3. Minimal working example
```python
import torch
from nrc_ai import QRTKernelConvolution

conv = QRTKernelConvolution(in_channels=3, out_channels=16, kernel_size=3, padding=1)
x = torch.randn(2, 3, 32, 32)
y = conv(x)
assert y.shape == (2, 16, 32, 32)
```

## 4. Parameter reference
Constructor `QRTKernelConvolution(in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `in_channels` | int | (required) | Input channels |
| `out_channels` | int | (required) | Output channels |
| `kernel_size` | int | (required) | Square kernel size (int only) |
| `stride` | int | `1` | Convolution stride |
| `padding` | int | `0` | Zero padding |

`forward(x: torch.Tensor) -> torch.Tensor` — `(N, C_in, H, W)` in, `(N, C_out, H_out, W_out)` out.
`reset_parameters() -> None` — re-initializes weights/bias like `nn.Conv2d`.

## 5. Common pitfalls
- The damped kernel is built from `self.weight.detach()` via numpy, so **no gradient flows into `self.weight`** (verified: `weight.grad is None` after `backward()`); gradients reach the input and the bias. The kernel is effectively frozen at its (re-damped) initialization unless you work around this.
- `kernel_size` is int-only — no tuple kernels, and unlike `nn.Conv2d` there is no dilation, groups, or `bias=False` option.
- Like the other QRT modules, each forward does a CPU/numpy round-trip of the kernel.

## 6. See also
- [[Navier-Stokes-Damping|Navier-Stokes Damping Regularizer]] — the same QRT damping as an activation regularizer
- [[QRT-Turbulence-Optimizer|QRT Turbulence Optimizer]]
- [[QRT-Geometric-Attention-Bias|QRT Geometric Attention Bias]]
