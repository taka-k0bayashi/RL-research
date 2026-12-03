"""Exact Fisher geometry in independent coordinates, without damping."""
import numpy as np

from rl_lab.algorithms.risky_progress_learning import V, U, Q, BASE, normalize


def geometry(phi):
    phi = np.asarray(phi, dtype=float)
    pv = normalize(phi[:, :1]*V)
    pu = normalize(phi[:, 1:]*U+np.log(BASE))
    objective, mean_u, reference = pv@V, pu@U, pu@Q
    var_v = (pv*(V-objective[:, None])**2).sum(-1)
    var_u = (pu*(U-mean_u[:, None])**2).sum(-1)
    # Center BOTH factors: E[(u-mu)q] loses relative accuracy when mu rounds
    # to an endpoint, even though the tiny covariance/variance ratio matters.
    covariance = (pu*(U-mean_u[:, None])*(Q-reference[:, None])).sum(-1)
    skill_signal = -objective*covariance
    gg = np.stack((var_v, np.zeros_like(var_v)), -1)
    gc = np.stack((np.zeros_like(var_v), skill_signal), -1)
    ge = np.stack((-var_v*reference, skill_signal), -1)
    return dict(phi=phi, objective=objective, skill=1-reference, failure_rate=objective*reference,
                var_v=var_v, var_u=var_u, pv=pv, pu=pu, gg_phi=gg, ge_phi=ge, gc_phi=gc)


def to_phi(theta, coupling):
    return np.stack((theta[:, 0], theta[:, 1]-coupling*theta[:, 0]), -1)


def covector_to_theta(covector, coupling, frozen):
    result = np.stack((covector[:, 0]-coupling*covector[:, 1], covector[:, 1]), -1)
    result[frozen, 1] = 0.
    return result


def tangent_to_theta(tangent, coupling, frozen):
    result = np.stack((tangent[:, 0], tangent[:, 1]+coupling*tangent[:, 0]), -1)
    result[frozen, 1] = 0.
    return result


def fisher_matrix(state, coupling, frozen):
    v, u = state['var_v'], state['var_u']
    result = np.zeros((len(v), 2, 2))
    result[:, 0, 0] = v+coupling**2*u
    result[:, 0, 1] = result[:, 1, 0] = -coupling*u
    result[:, 1, 1] = u
    result[frozen, 1, :] = 0.; result[frozen, :, 1] = 0.
    return result


def inverse_fisher(covector_phi, state, coupling, frozen):
    """Return a tangent in phi; P3 uses its scalar restricted metric."""
    variances = np.stack((state['var_v'], state['var_u']), -1)
    result = np.divide(covector_phi, variances, out=np.zeros_like(covector_phi), where=variances > 0)
    restricted = state['var_v']+coupling**2*state['var_u']
    numerator = covector_phi[:, 0]-coupling*covector_phi[:, 1]
    da = np.divide(numerator, restricted, out=np.zeros_like(numerator), where=restricted > 0)
    result[frozen, 0] = da[frozen]
    result[frozen, 1] = -coupling[frozen]*da[frozen]
    return result


def metric_project(gg_phi, extra_phi, state, coupling, frozen):
    natural_g = inverse_fisher(gg_phi, state, coupling, frozen)
    natural_h = inverse_fisher(extra_phi, state, coupling, frozen)
    denominator = (gg_phi*natural_g).sum(-1)
    numerator = (gg_phi*natural_h).sum(-1)
    ratio = np.divide(np.minimum(0., numerator), denominator,
                      out=np.zeros_like(numerator), where=denominator > 0)
    projected = extra_phi-ratio[:, None]*gg_phi
    # For this model gG=(V,0): eliminate an opposing first component exactly,
    # rather than leaving ulp-sized remnants that an inverse Fisher amplifies.
    diagonal_case = (~frozen) & (gg_phi[:, 1] == 0) & (gg_phi[:, 0] > 0) & (numerator < 0)
    projected[diagonal_case, 0] = 0.
    result = inverse_fisher(projected, state, coupling, frozen)
    # In one dimension an opposing component is exactly zero. Avoid a spurious
    # residual from subtracting two large covectors in the redundant phi chart.
    result[frozen & (numerator < 0)] = 0.
    return result, denominator == 0


def update_directions(state, coupling, frozen, methods, penalty=5.):
    gg, ge, gc = (state[key] for key in ('gg_phi', 'ge_phi', 'gc_phi'))
    gg_theta = covector_to_theta(gg, coupling, frozen)
    ge_theta = covector_to_theta(ge, coupling, frozen)
    gc_theta = covector_to_theta(gc, coupling, frozen)
    norm = (gg_theta**2).sum(-1)
    ratio = np.divide(np.minimum(0., (gg_theta*ge_theta).sum(-1)), norm,
                      out=np.zeros_like(norm), where=norm > 0)
    euclidean_projected = ge_theta-ratio[:, None]*gg_theta
    euclidean_projected[frozen & ((gg_theta*ge_theta).sum(-1) < 0)] = 0.
    theta_direction = np.zeros_like(gg)
    for method, direction in [('A', gg_theta+penalty*ge_theta),
                              ('B', gg_theta+penalty*gc_theta),
                              ('C', gg_theta+penalty*euclidean_projected)]:
        theta_direction[methods == method] = direction[methods == method]
    natural_g = inverse_fisher(gg, state, coupling, frozen)
    projected_e, zero = metric_project(gg, ge, state, coupling, frozen)
    projected_c, _ = metric_project(gg, gc, state, coupling, frozen)
    phi_direction = to_phi(theta_direction, coupling)
    for method, direction_phi in [
            ('D', natural_g+penalty*inverse_fisher(ge, state, coupling, frozen)),
            ('E', natural_g+penalty*inverse_fisher(gc, state, coupling, frozen)),
            ('F', natural_g+penalty*projected_e),
            ('G', natural_g+penalty*projected_c)]:
        converted = tangent_to_theta(direction_phi, coupling, frozen)
        theta_direction[methods == method] = converted[methods == method]
        phi_direction[methods == method] = direction_phi[methods == method]
    return theta_direction, phi_direction, zero


def _expm1_minus_x(x):
    series = x*x/2
    term = series.copy()
    for degree in range(3, 11):
        term = term*x/degree; series += term
    return np.where(abs(x) < .01, series, np.expm1(x)-x)


def _log1p_minus_x(x):
    series = -x*x/2
    for degree in range(3, 11):
        series += (-1.)**(degree+1)*x**degree/degree
    return np.where(abs(x) < .01, series, np.log1p(x)-x)


def exact_kl(state, delta_phi):
    """KL(old||new), using centered log-partition remainders near concentration."""
    result = np.zeros(len(delta_phi))
    for j, (p, values) in enumerate(((state['pv'], V), (state['pu'], U))):
        # Anchor at the MODE, not always the right endpoint. Otherwise a
        # distribution concentrated at u=-1 subtracts O(.01) constants to get
        # an O(1e-12) KL and injects false policy changes through cancellation.
        anchor = values[np.argmax(p, axis=-1)]
        z = delta_phi[:, j:j+1]*(values-anchor[:, None])
        increment = (p*np.expm1(z)).sum(-1)
        result += _log1p_minus_x(increment)+(p*_expm1_minus_x(z)).sum(-1)
    # Roundoff may yield negative values at the last ulp, never a KL budget gain.
    return np.maximum(0., result)


def matched_steps(state, phi_direction, max_kl=1e-5, max_increment=.1, stationary_tolerance=1e-12, minimum_kl=1e-12,
                  coupling=None, frozen=None):
    magnitude = np.max(abs(phi_direction), axis=-1)
    active = magnitude > stationary_tolerance
    upper = np.divide(max_increment, magnitude, out=np.zeros_like(magnitude), where=active)
    def realized_delta(rates):
        proposed = state['phi']+rates[:, None]*phi_direction
        if frozen is not None:
            proposed[frozen, 1] = -coupling[frozen]*proposed[frozen, 0]
        return proposed-state['phi']
    attainable = exact_kl(state, realized_delta(upper))
    active &= attainable >= minimum_kl
    target = min(max_kl, float(attainable[active].min())) if active.any() else 0.
    lower = np.zeros_like(upper)
    for _ in range(48):
        middle = (lower+upper)/2
        candidate = exact_kl(state, realized_delta(middle))
        under = candidate < target
        lower = np.where(under & active, middle, lower)
        upper = np.where(~under & active, middle, upper)
    steps = np.where(active, (lower+upper)/2, 0.)
    return steps, target, ~active
