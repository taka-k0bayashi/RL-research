"""Small constrained subproblems; gradients use ascent/cost-increase signs."""
import itertools
import torch


def project_halfspaces(candidate, rows, bounds, tolerance=1e-9):
    """Exact Euclidean projection onto <= halfspaces by active-set enumeration.

    Only two constraints are used by this study. Infeasibility is explicit.
    A singular active set is skipped; smaller equivalent sets are also tested.
    """
    original_dtype = candidate.dtype
    x, a, b = candidate.double(), rows.double(), bounds.double()
    best = None
    for size in range(len(b)+1):
        for subset in itertools.combinations(range(len(b)), size):
            if not subset:
                d = x
            else:
                aa, bb = a[list(subset)], b[list(subset)]
                gram = aa@aa.T
                if torch.linalg.matrix_rank(gram, atol=1e-18, rtol=1e-12) < size:
                    continue
                multipliers = torch.linalg.solve(gram, aa@x-bb)
                if (multipliers < -tolerance).any():
                    continue
                d = x-aa.T@multipliers
            if (a@d-b <= tolerance).all():
                distance = (d-x).square().sum()
                if best is None or distance < best[0]:
                    best = distance, d
    return None if best is None else best[1].to(original_dtype)


def critical_weight(goal, cost, previous, cfg, split_gradients):
    """Bounded controller using agreement of two disjoint episode subsets.

    This is a noisy operational controller, not a confidence bound. An uncertain
    or tiny goal estimate turns the cost weight off for this update; no claim of
    safety follows. A decreasing estimated cap is applied immediately.
    """
    desired = cfg['failure_penalty']
    norm, dot = float(goal@goal), float(goal@cost)
    critical = norm/dot if dot > 1e-12 else desired
    pairs = [(float(g@g), float(g@f)) for g, f in split_gradients]
    if norm <= 1e-12 or any(n <= 1e-12 for n, _ in pairs):
        cap, uncertain = 0., True
    elif dot <= 0 and all(d <= 0 for _, d in pairs):
        cap, uncertain = desired, False
    elif dot > 1e-12 and all(d > 1e-12 for _, d in pairs):
        cap = min(desired, cfg['critical_fraction']*min([critical]+[n/d for n,d in pairs]))
        uncertain = False
    else:
        cap, uncertain = 0., True
    weight = min(cap, (1-cfg['critical_smoothing'])*previous+cfg['critical_smoothing']*cap)
    return weight, dict(critical_weight=critical, critical_dot=dot, critical_norm=norm,
                        critical_cap=cap, critical_uncertain=int(uncertain))


def conjugate_gradient(multiply, rhs, steps):
    x = torch.zeros_like(rhs); r = rhs.clone(); p = r.clone(); rr = r@r
    for _ in range(steps):
        if rr <= 1e-20: break
        ap = multiply(p); denominator = p@ap
        if denominator <= 1e-20: break
        alpha = rr/denominator; x = x+alpha*p; r = r-alpha*ap
        new = r@r; p = r+(new/rr)*p; rr = new
    return x


def cpo_direction(goal, cost, inv_goal, inv_cost, violation, epsilon):
    """Linear goal/cost constrained quadratic trust-region solution.

    inv_* are CG approximations using a damped empirical Fisher. Recovery is
    the trust-region direction of greatest predicted cost decrease.
    """
    q = float(goal@inv_goal); r = float(cost@inv_goal); s = float(cost@inv_cost)
    zero = torch.zeros_like(goal)
    if s <= 1e-16:
        return (zero, 'flat_cost_infeasible') if violation > 0 else (
            inv_goal*(2*epsilon/max(q,1e-16))**.5, 'flat_cost')
    recovery = -(2*epsilon/s)**.5*inv_cost
    if violation > (2*epsilon*s)**.5:
        return recovery, 'recovery_infeasible'
    if q <= 1e-16:
        return (recovery, 'recovery_flat_goal') if violation > 0 else (zero, 'flat_goal')
    free = inv_goal*(2*epsilon/q)**.5
    if float(cost@free)+violation <= 0:
        return free, 'unconstrained'
    tangent = inv_goal-r/s*inv_cost
    available = max(0.,2*epsilon-violation**2/s)
    tangent_norm = max(0.,q-r*r/s)
    d = -violation/s*inv_cost
    if tangent_norm > 1e-16:
        d = d+(available/tangent_norm)**.5*tangent
    return d, 'active_cost'
