"""3CAD g3's learned restorer: the exploration architecture, unchanged, so the bound checkpoint loads.

Spec: docs/superpowers/specs/2026-11-08-cad3-g3-design.md, section C. A three-level U-Net with a global-context
bottleneck and a global residual; for the 512 px capture it works on a 4x pixel-unshuffled tensor. Inputs and outputs
are floats in [0, 1]; the output is clamped at inference.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(.1, inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(.1, inplace=True))


class Restorer(nn.Module):
    def __init__(self, unshuffle=1, width=32):
        super().__init__()
        self.unshuffle = int(unshuffle)
        io = 3 * self.unshuffle ** 2
        self.e1, self.e2, self.e3 = block(io, width), block(width, 2 * width), block(2 * width, 4 * width)
        self.context = nn.Sequential(nn.Linear(4 * width, 4 * width), nn.LeakyReLU(.1, inplace=True),
                                     nn.Linear(4 * width, 4 * width))
        self.d2, self.d1 = block(6 * width, 2 * width), block(3 * width, width)
        self.out = nn.Conv2d(width, io, 3, padding=1)

    def forward(self, x):
        y = F.pixel_unshuffle(x, self.unshuffle) if self.unshuffle > 1 else x
        a = self.e1(y)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        c = c + self.context(c.mean(dim=(2, 3)))[:, :, None, None]
        b2 = self.d2(torch.cat([F.interpolate(c, scale_factor=2, mode="nearest"), b], 1))
        a2 = self.d1(torch.cat([F.interpolate(b2, scale_factor=2, mode="nearest"), a], 1))
        r = y + self.out(a2)
        r = F.pixel_shuffle(r, self.unshuffle) if self.unshuffle > 1 else r
        return r if self.training else r.clamp(0, 1)


def load(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = Restorer(saved["unshuffle"], saved["width"])
    net.load_state_dict(saved["state_dict"])
    return net.to(device).eval(), {k: v for k, v in saved.items() if k != "state_dict"}


def restore(net, images, device, chunk=32):
    """uint8 H x W x 3 captures in, restored uint8 captures out (rounded), in order."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), chunk):
            x = torch.from_numpy(np.stack(images[i:i + chunk])).to(device).permute(0, 3, 1, 2).float() / 255.
            y = (net(x) * 255.).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            out.extend(list(y))
    return out


def restore_one(net, image, device):
    """The priced step: one host uint8 capture to one host uint8 result."""
    with torch.inference_mode():
        x = torch.from_numpy(image).to(device).permute(2, 0, 1)[None].float() / 255.
        return (net(x) * 255.).round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
