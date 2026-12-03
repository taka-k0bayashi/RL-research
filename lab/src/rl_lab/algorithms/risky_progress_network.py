"""Shared MLP bandit policies and component gradients in NN parameter space."""
import torch
from torch import nn


class SharedPolicies(nn.Module):
    def __init__(self, seeds, copies=10, device='cuda'):
        super().__init__()
        if not torch.cuda.is_available() and str(device).startswith('cuda'):
            raise RuntimeError('CUDA required; no fallback')
        # Independent networks batched in axis 0; methods receive identical seeds.
        values = {key: [] for key in ('w1', 'b1', 'w2', 'b2', 'wo', 'bo')}
        for _ in range(copies):
            for seed in range(seeds):
                generator = torch.Generator().manual_seed(seed)
                values['w1'].append(torch.randn(16, generator=generator)*.25)
                values['b1'].append(torch.zeros(16))
                values['w2'].append(torch.randn(16, 16, generator=generator)*.25)
                values['b2'].append(torch.zeros(16))
                values['wo'].append(torch.randn(16, 2, generator=generator)*.01)
                values['bo'].append(torch.zeros(2))
        for key, rows in values.items():
            self.register_parameter(key, nn.Parameter(torch.stack(rows).to(device)))
        with torch.no_grad():
            self.register_buffer('offset', self.unshifted().detach().clone())

    def unshifted(self):
        hidden = (self.w1+self.b1).tanh()
        hidden = (torch.einsum('mi,mij->mj', hidden, self.w2)+self.b2).tanh()
        return torch.einsum('mi,mij->mj', hidden, self.wo)+self.bo

    def forward(self):
        return self.unshifted()-self.offset


def component_parameter_gradients(theta, components, parameters):
    return [torch.autograd.grad((theta*component.detach()).sum(), parameters, retain_graph=i < len(components)-1)
            for i, component in enumerate(components)]


def parameter_dot(left, right):
    return sum((a*b).flatten(1).sum(1) for a, b in zip(left, right))


def parameter_project(gg, extra):
    norm = parameter_dot(gg, gg)
    ratio = torch.where(norm > 0, torch.minimum(parameter_dot(gg, extra), torch.zeros_like(norm))/norm.clamp_min(1e-30), 0.)
    return [e-ratio.reshape((-1,)+((1,)*(e.ndim-1)))*g for e, g in zip(extra, gg)]
