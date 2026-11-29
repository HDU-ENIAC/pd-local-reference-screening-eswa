"""Matched reference-feature ablations used by the current manuscript."""
import torch
from torch.nn import functional as F
from .model import LocalReferenceNet


class LocalVariant(LocalReferenceNet):
    def __init__(self, method='proposed'):
        super().__init__()
        if method not in ('proposed', 'synthetic', 'measured', 'candidate', 'mean', 'global'):
            raise ValueError(method)
        self.method = method

    def forward(self, x, refs, inverse=None):
        n, k, f, t = refs.shape
        q = self.encoder(x[:, None])
        z = self.encoder(refs.reshape(n*k, 1, f, t)).reshape(n, k, *q.shape[1:])
        if inverse is not None:
            z = z[inverse]
        if self.method == 'global':
            pooled = z.mean((-2, -1))
            mu = pooled.mean(1)[..., None, None].expand_as(q)
            var = pooled.var(1, unbiased=False)[..., None, None].expand_as(q)
        else:
            mu, var = z.mean(1), z.var(1, unbiased=False)
        scale = torch.sqrt(F.softplus(self.floor) + 1e-3)
        residual = q / scale if self.method == 'candidate' else (q-mu) / scale
        variance = torch.zeros_like(q) if self.method in ('candidate', 'mean') else torch.log1p(var)
        h = F.silu(self.project(torch.cat([residual, variance], 1))).mean(2)
        logits = self.head(self.body(h))
        dense = F.conv_transpose1d(logits, self.interpolation, stride=4, padding=3)
        return torch.cat([dense, dense[:, :, -1:].expand(-1, -1, 3)], 2)[:, 0]
