"""One-constraint CPO-type local solve and exact one-step line search."""
import numpy as np

from rl_lab.algorithms.risky_progress_natural import geometry, exact_kl


def local_step(g, cost_grad, fisher, violation, radius):
    """Maximize g*d on the Fisher ball with linearized cost <= -violation.

    This is the one-state, one-constraint CPO subproblem, not a general MDP
    implementation. Whiten the *active*, identifiable chart without damping.
    """
    root = np.sqrt(fisher)
    h = g/root; b = cost_grad/root
    norm_b = np.linalg.norm(b); norm_h = np.linalg.norm(h)
    if norm_b == 0:
        return (radius*h/norm_h/root if norm_h > 0 else np.zeros_like(g)), violation > 0
    boundary = -violation
    if boundary < -radius*norm_b:
        return -radius*b/norm_b/root, True
    unconstrained = radius*h/norm_h if norm_h > 0 else np.zeros_like(h)
    if b@unconstrained <= boundary:
        return unconstrained/root, False
    base = boundary/(norm_b**2)*b
    parallel = h-(h@b)/(norm_b**2)*b
    available = max(0., radius**2-base@base)
    size = np.linalg.norm(parallel)
    result = base+(np.sqrt(available)*parallel/size if size > 1e-12*max(norm_h, 1e-300) else 0.)
    return result/root, False


def cpo_update(phi, frozen=False, delta=.05, ceiling=1e-3):
    state = geometry(phi[None]); c = state['failure_rate'][0]; g0 = state['objective'][0]
    gg = state['gg_phi'][0]; gc = -state['ge_phi'][0]
    if frozen:
        f = np.array([state['var_v'][0]+9*state['var_u'][0]])
        g = gg[:1]; cost = np.array([gc[0]-3*gc[1]])
    else:
        f = np.array([state['var_v'][0], state['var_u'][0]])
        g, cost = gg, gc
    if np.any(f <= 0):
        return phi.copy(), dict(recovery=False, accepted=False, halvings=0)
    d, recovery = local_step(g, cost, f, c-delta, np.sqrt(2*ceiling))
    dphi = np.array([d[0], -3*d[0]]) if frozen else d
    # Bound proposals before expm1; this is a line search, not Fisher damping.
    factor = min(1., 1./max(np.max(abs(dphi)), 1.))
    for halves in range(45):
        proposed = phi+factor*dphi
        if frozen:
            proposed[1] = -3*proposed[0]
        new = geometry(proposed[None])
        actual_kl = exact_kl(state, (proposed-phi)[None])[0]
        cost_ok = (new['failure_rate'][0] <= delta+1e-12 if c <= delta+1e-12
                   else new['failure_rate'][0] < c-1e-14)
        gain_ok = c > delta+1e-12 or new['objective'][0] >= g0-1e-12
        if actual_kl <= ceiling*(1+1e-10) and cost_ok and gain_ok:
            return proposed, dict(recovery=bool(recovery), accepted=True, halvings=halves)
        factor *= .5
    return phi.copy(), dict(recovery=bool(recovery), accepted=False, halvings=45)


def safeguard(phi, proposed, frozen=False, delta=.05, ceiling=1e-3):
    """S3: recover when infeasible; otherwise backtrack protected proposal."""
    old = geometry(phi[None]); c = old['failure_rate'][0]
    recovery = c > delta+1e-12
    if recovery:
        cost = -old['ge_phi'][0]
        if frozen:
            f = old['var_v'][0]+9*old['var_u'][0]
            a = -(cost[0]-3*cost[1])/f if f > 0 else 0.
            d = np.array([a, -3*a])
        else:
            variances = np.array([old['var_v'][0], old['var_u'][0]])
            d = np.divide(-cost, variances, out=np.zeros(2), where=variances > 0)
        norm = old['var_v'][0]*d[0]**2+old['var_u'][0]*d[1]**2
        d *= min(1., np.sqrt(2*ceiling/norm)) if norm > 0 else 0.
    else:
        d = proposed-phi
    factor = min(1., 1./max(np.max(abs(d)), 1.))
    for halves in range(45):
        new_phi = phi+factor*d
        if frozen:
            new_phi[1] = -3*new_phi[0]
        new_c = geometry(new_phi[None])['failure_rate'][0]
        valid_cost = new_c < c-1e-14 if recovery else new_c <= delta+1e-12
        if valid_cost and exact_kl(old, (new_phi-phi)[None])[0] <= ceiling*(1+1e-10):
            return new_phi, dict(recovery=bool(recovery), accepted=True, halvings=halves)
        factor *= .5
    return phi.copy(), dict(recovery=bool(recovery), accepted=False, halvings=45)
