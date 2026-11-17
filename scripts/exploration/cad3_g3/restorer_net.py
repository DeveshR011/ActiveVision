"""A small blind restorer for exploration: a three-level U-Net with a global-context bottleneck (so a global exposure
change can be inferred) and a global residual. For 512 px inputs it works on a 4x pixel-unshuffled tensor, so its
compute is that of the 128 px network with wider input and output layers."""
import torch
from torch import nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(.1, inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(.1, inplace=True))


class Restorer(nn.Module):
    def __init__(self, unshuffle=1, width=32, zero_init=False):
        super().__init__()
        self.unshuffle = int(unshuffle)
        io = 3 * self.unshuffle ** 2
        self.e1, self.e2, self.e3 = block(io, width), block(width, 2 * width), block(2 * width, 4 * width)
        self.context = nn.Sequential(nn.Linear(4 * width, 4 * width), nn.LeakyReLU(.1, inplace=True), nn.Linear(4 * width, 4 * width))
        self.d2, self.d1 = block(6 * width, 2 * width), block(3 * width, width)
        self.out = nn.Conv2d(width, io, 3, padding=1)
        if zero_init:  # start as the identity (the 512 net collapsed without it; the 128 net stalls with it)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        """x: float in [0, 1], N x 3 x H x W; returns the restored image in the same space."""
        y = F.pixel_unshuffle(x, self.unshuffle) if self.unshuffle > 1 else x
        a = self.e1(y)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        c = c + self.context(c.mean(dim=(2, 3)))[:, :, None, None]
        b2 = self.d2(torch.cat([F.interpolate(c, scale_factor=2, mode="nearest"), b], 1))
        a2 = self.d1(torch.cat([F.interpolate(b2, scale_factor=2, mode="nearest"), a], 1))
        r = y + self.out(a2)
        r = F.pixel_shuffle(r, self.unshuffle) if self.unshuffle > 1 else r
        # Clamp only at inference: a clamp in training passes no gradient through overshooting pixels, which
        # froze both nets in earlier attempts.
        return r if self.training else r.clamp(0, 1)
