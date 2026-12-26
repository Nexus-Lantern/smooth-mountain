"""fixnorm.py  ·  torch 2.12.0+rocm7.14.0 on an AMD Radeon AI PRO R9700 returns a wrong gradient for a layer norm's own weight
and bias (about 70 % off against the processor; found 2026-12-25). Nothing crashes and nothing looks strange: a practice just
learns badly. The norm itself and the gradient into x are right, so here the scale is applied by hand. On every other machine
this is the same sum done another way. python check_card.py tells you about yours."""
import torch.nn as nn, torch.nn.functional as F


def forward(self, x):
    y = F.layer_norm(x, self.normalized_shape, None, None, self.eps)
    return y * self.weight + self.bias if self.elementwise_affine else y


nn.LayerNorm.forward = forward
