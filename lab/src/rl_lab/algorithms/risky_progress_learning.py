"""Vectorized sufficient-statistic learning on the unchanged discrete model."""
import numpy as np

from rl_lab.envs.risky_progress import failure_probability

V = np.linspace(0., 1., 5)
U = np.linspace(-1., 1., 5)
BASE = np.array([.01, .04, .90, .04, .01])
Q = failure_probability(1., U)
VV, UU, FF = (x.ravel() for x in np.meshgrid(V, U, [0., 1.], indexing='ij'))


def normalize(logits):
    exp = np.exp(logits-logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def moments(theta, coupling, frozen):
    pv = normalize(theta[:, :1]*V)
    pu = normalize((theta[:, 1]-coupling*theta[:, 0])[:, None]*U+np.log(BASE))
    g, mu, q = pv @ V, pu @ U, pu @ Q
    var = (pv * (V-g[:, None])**2).sum(-1)
    r = -g * (pu * (U-mu[:, None])*Q).sum(-1)
    gg = np.stack((var, np.zeros_like(var)), -1)
    gc = np.stack((-coupling*r, r), -1)
    ge = gc.copy(); ge[:, 0] -= var*q
    ge[frozen, 1] = 0.; gc[frozen, 1] = 0.
    return {'objective': g, 'skill': 1-q, 'failure_rate': g*q, 'reference_failure': q,
            'gg': gg, 'ge': ge, 'gc': gc, 'pv': pv, 'pu': pu, 'mean_u': mu}


def project(gg, component):
    norm = (gg*gg).sum(-1)
    ratio = np.divide(np.minimum(0., (gg*component).sum(-1)), norm,
                      out=np.zeros_like(norm), where=norm > 0)
    return component-ratio[:, None]*gg


def select_direction(stats, methods, penalty):
    gg, ge, gc = (stats[k] for k in ('gg', 'ge', 'gc'))
    result = gg.copy()
    for method, extra in [('B', ge), ('C', gc), ('D', project(gg, ge)), ('E', project(gg, gc))]:
        mask = methods == method
        result[mask] += np.broadcast_to(np.asarray(penalty), (len(gg),))[mask, None]*extra[mask]
    return result


def outcome_distribution(stats):
    failure = failure_probability(VV, UU)
    return (stats['pv'][:, :, None, None]*stats['pu'][:, None, :, None]
            *np.where(np.array([0., 1.])[None, None, None, :] == 1,
                      failure.reshape(5, 5, 2), 1-failure.reshape(5, 5, 2))).reshape(-1, 50)


def count_gradients(counts, stats, coupling, frozen):
    """Multinomial counts are exact sufficient statistics of N independent draws.

    The formula equals explicit self-excluding LOO, including singleton zero.
    No oracle gradient is used in any update.
    """
    n = counts.sum(-1)
    if np.any(n < 2):
        raise ValueError('At least two samples required')
    dv = VV-stats['objective'][:, None]
    du = UU-stats['mean_u'][:, None]
    z = np.stack((dv-coupling[:, None]*du, np.broadcast_to(du, dv.shape)), -1)
    z[frozen, :, 1] = 0.
    zsum = (counts[..., None]*z).sum(1)
    def loo_gradient(signal):
        product = (counts[..., None]*signal[None, :, None]*z).sum(1)
        signal_sum = counts @ signal
        return (product - signal_sum[:, None]*zsum/n[:, None])/(n-1)[:, None]
    gg = loo_gradient(VV)
    ge = -loo_gradient(FF)
    gc = np.zeros_like(gg)
    singleton_samples = np.zeros(len(counts))
    for v in V:
        mask = VV == v
        subgroup = counts[:, mask]
        size = subgroup.sum(-1)
        zs = (subgroup[..., None]*z[:, mask]).sum(1)
        fs = subgroup @ FF[mask]
        fz = (subgroup[..., None]*FF[mask][None, :, None]*z[:, mask]).sum(1)
        # sum_i (mean_{-i}(F)-F_i) Z_i for each same-speed group.
        numerator = fs[:, None]*zs-size[:, None]*fz
        gc += np.divide(numerator, (size-1)[:, None], out=np.zeros_like(gc), where=(size>1)[:, None])/n[:, None]
        singleton_samples += np.where(size == 1, size, 0)
    return {'gg': gg, 'ge': ge, 'gc': gc, 'singleton_fraction': singleton_samples/n}


def auxiliary_gradient(stats, coupling, frozen, conditional=False):
    cost = (U-.5)**2/4
    mean = stats['pu'] @ cost
    covariance = (stats['pu']*(U-stats['mean_u'][:, None])*cost).sum(-1)
    r = -stats['objective']*covariance
    grad = np.stack((-coupling*r, r), -1)
    if not conditional:
        grad[:, 0] -= stats['gg'][:, 0]*mean
    grad[frozen, 1] = 0.
    return grad
