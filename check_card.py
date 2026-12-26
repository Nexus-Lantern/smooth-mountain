"""check_card.py  ·  is the gradient of a layer norm right on your card and your torch? Compares it with the processor.
Anything around 1e-6 is fine. Mine said 0.7. (fixnorm.py is the way around it, and everything here already uses it.)"""
import torch, torch.nn.functional as F

if not torch.cuda.is_available(): raise SystemExit("no card here, so there is nothing to compare: the processor is the reference")
print("torch", torch.__version__, "·", torch.cuda.get_device_name(0))
bad = False
for shape in ((64, 11, 64), (32, 200, 768), (8, 768), (4096, 64)):
    torch.manual_seed(0); d = shape[-1]; x, g, grads = torch.randn(shape), torch.randn(shape), {}
    for dev in ("cpu", "cuda"):
        w, b, X = (t.to(dev).detach().clone().requires_grad_() for t in (torch.full((d,), 1.3), torch.full((d,), .1), x))
        F.layer_norm(X, (d,), w, b, 1e-5).backward(g.to(dev)); grads[dev] = [t.grad.cpu() for t in (w, b, X)]
    off = [((a - c).norm() / c.norm()).item() for a, c in zip(grads["cuda"], grads["cpu"])]; bad |= max(off) > 1e-3
    print(f"  {str(shape):15s} weight off by {off[0]:.1e} · bias {off[1]:.1e} · x {off[2]:.1e}")
print("WRONG on this machine. Don't train without fixnorm." if bad else "fine")
