"""Offline decisions under one shared, partly known, first-event law.

The physical inputs are integrated *collision* hazards including returns.
All commands must address exactly the same preparation and collision law.
These calculations never fill a missing entry in an event library.
"""
import numpy as np
from scipy.special import betaincinv, betaln, xlogy


def shared_rate_bounds(weights, confirmed, trials, *, forecast=None, alpha=.05):
    """Simultaneous bounds on linear combinations of binary verification rates.

    Each row of weights is a query. For example, use collision hazards for
    one focus, or the signed difference of hazards between two foci. The
    rates being combined are probabilities of the specified verified mark,
    not probabilities conditional on successful classification.

    Fix the strata, binary marks and optional forecast before sampling.
    Draw independently within each selected stratum. The next stratum
    may depend on earlier results. Count every attempt including failures.
    Do not select or reorder within a stream using impulses, outcomes or run
    times. Duplicate or paired impulses across strata violate independence.
    A forecast must come from independent evidence. Its accuracy affects
    width, never the nominal coverage. None uses Jeffreys prediction alone.

    The region covers every query and inspection time together. Its scope
    excludes model error. An upper bound for verified returns does not bound
    physical returns among the unresolved trajectories.
    """
    a = np.asarray(weights, float)
    k, n = np.asarray(confirmed), np.asarray(trials)
    if (a.ndim != 2 or not a.size or not np.isfinite(np.abs(a).sum(1)).all()
            or k.shape != (a.shape[1],) or n.shape != k.shape
            or k.dtype.kind not in 'iu' or n.dtype.kind not in 'iu'
            or np.any(k < 0) or np.any(n < k) or not 0 < alpha < 1):
        raise ValueError("Expected finite query rows and one valid count pair per stratum")
    k, n = k.astype(float), n.astype(float)
    mean = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    best = (xlogy(k, mean) + xlogy(n - k, 1 - mean)).sum()
    # Ordered sequence probabilities, without combinatorial factors.
    log_q = (betaln(k + .5, n - k + .5) - betaln(.5, .5)).sum()
    if forecast is not None:
        q = np.asarray(forecast, float)
        if q.shape != k.shape or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
            raise ValueError("Expected a fixed forecast probability for each stratum")
        fixed = (xlogy(k, q) + xlogy(n - k, 1 - q)).sum()
        log_q = np.logaddexp(fixed, log_q) - np.log(2.)
    # Ville's inequality for Q / likelihood(true rates) gives one KL budget.
    budget = best - log_q - np.log(alpha)

    # Minimize both a and -a. Reflect probabilities of negative coefficients
    # so that all remaining costs are positive. Unmeasured cells are free.
    rows = np.concatenate((a, -a))
    offset = np.minimum(rows, 0.).sum(1)
    norm = np.abs(rows).sum(1, keepdims=True)
    w = np.abs(rows) / np.where(norm > 0, norm, 1.)
    hits = np.where(rows < 0, n - k, k)
    miss = n - hits
    lower = np.zeros_like(norm)
    upper = np.full_like(norm, 1. / budget)
    # The smaller quadratic root minimizes cost + lambda * KL in each cell.
    # At lambda = 1/budget the penalty cannot exceed the unit cost range.
    for _ in range(48):
        lam = (lower + upper) / 2
        v = lam * n
        denom = w + v + np.sqrt((w - v)**2 + 4 * lam * w * miss)
        p = np.divide(2 * lam * hits, denom, out=np.zeros_like(denom), where=denom > 0)
        p = np.minimum(p, 1.)
        penalty = best - (xlogy(hits, p) + xlogy(miss, 1 - p)).sum(1, keepdims=True)
        lower = np.where(penalty > budget, lam, lower)
        upper = np.where(penalty > budget, upper, lam)
    # Use the dual objective, not a possibly infeasible primal estimate.
    dual = (w * p).sum(1, keepdims=True) + lam * (penalty - budget)
    bound = offset + (norm * np.maximum(dual, 0.)).ravel()
    return dict(lower=bound[:len(a)], upper=-bound[len(a):], budget=float(budget))


def progress_ratio_limit(damage, other, pool_size, min_fraction, *, alpha=.05):
    """Upper confidence limit on first progress per first damage.

    Use one fixed iid pool in one stratum. Every allowed focus must put at
    least min_fraction of its total collision rate in that stratum. Count
    confirmed damage and disjoint confirmed nonprogress (including returns).
    Treat everything else, even uninspected draws and all other strata, as
    progress. Keep the full denominator under any inspection order. Fix the
    menu and stratum in advance, or adjust alpha for multiple tests.

    Multiply by a damage cap to bound first progress even with switching
    before the first change, assuming renewal. Infinity gives no exclusion.
    Designed for small quantum pools, with quadratic work and storage.
    See docs/verified-exposure.md for the finite-sample argument.
    """
    from scipy.stats import binom

    if (any(not isinstance(k, (int, np.integer)) or k < 0
            for k in (damage, other, pool_size)) or pool_size == 0
            or int(damage) + int(other) > pool_size
            or not 0 <= min_fraction <= 1 or not 0 < alpha < 1):
        raise ValueError("Expected disjoint counts, a positive pool and a collision fraction")
    if not damage or not min_fraction:
        return np.inf
    n, m = int(pool_size), float(min_fraction)
    observed = damage / (n - m * other)
    # Under d/(1-m*r) <= z the upper frontier mixes two laws. Condition
    # on j draws from the damage-or-other law and n-j from damage-or-free.
    # With x damages among j, how many more tie or exceed our statistic?
    j, x = np.ogrid[:n+1, :n+1]
    cutoff = observed * (n - m * (j - x)) - x
    need = np.maximum(1 - x, np.ceil(cutoff - 1.e-12 * n))
    lo, hi = 0., 1.
    for _ in range(45):
        z = (lo + hi) / 2
        prob_x = binom.pmf(x, j, z * (1 - m) / (1 - m * z))
        tail = binom.sf(need - 1, n - j, z)
        # Max over j dominates any mixing distribution. Both endpoint
        # damage probabilities increase with z, so invert by bisection.
        if np.max((prob_x * tail).sum(1)) <= alpha:
            lo = z
        else:
            hi = z
    return 1 / (m * lo) - 1 if m * lo else np.inf


def witness_floor(confirmed, pool_size, *, alpha=.05):
    """One-sided limit on one event after inspecting any part of a fixed iid pool.

    Fix the event, reference protocol, stratum and pool size before sampling.
    Inspect candidates in any order, including ranking by a cheaper model.
    Count each confirmed reference success once. Keep the ENTIRE pool in the
    denominator through every inspection, including failures and uninspected
    draws. The count can never exceed the unknown full binomial count and its
    exact lower limit is monotone. Thus one coverage statement holds at all
    inspection stops. This does not apply to increasing the pool size after
    seeing outcomes. Split alpha across multiple pools or event definitions.
    """
    k, n = np.asarray(confirmed), np.asarray(pool_size)
    if (k.dtype.kind not in "iu" or n.dtype.kind not in "iu" or np.any(n <= 0)
            or np.any(k < 0) or np.any(k > n) or not 0 < alpha < 1):
        raise ValueError("Expected confirmed counts within positive fixed pool sizes")
    return np.where(k > 0, betaincinv(np.maximum(k, 1), n.astype(float) - k + 1, alpha), 0.)


def channel_floors(counts, trials, *, alpha=.05):
    """Simultaneous lower confidence limits for four disjoint outcomes.

    Predeclare rows (collision strata) and columns (desired change, damage,
    other stopping change, verified return). Missing counts are unknown.
    Each stratum supplies an iid stream in random order. Allocation across
    streams may depend on earlier results, never on unseen impulses or marks.
    Include all attempts, even failures. A whole unmeasured stratum can also
    be added afterwards with all four limits fixed at zero.

    One-sided exact binomial limits spend alpha over strata, causes and
    every sample size. Coverage excludes systematic model error and assumes
    a verified outcome is correct. For several targets split alpha again.
    """
    k, n = np.asarray(counts), np.asarray(trials)
    if (k.ndim != 2 or not len(k) or k.shape[1] != 4 or n.shape != (len(k),)
            or k.dtype.kind not in "iu" or n.dtype.kind not in "iu"
            or np.any(k < 0) or np.any(n < 0) or np.any(k.sum(1) > n)
            or not 0 < alpha < 1):
        raise ValueError("Expected four disjoint counts per stratum and valid trial totals")
    n = n.astype(float)[:, None]
    tail = alpha / (k.size * np.maximum(n, 1) * (n + 1))
    return np.where(k > 0, betaincinv(np.maximum(k, 1), n - k + 1, tail), 0.)


def _live_fraction(x):
    return np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x > 0)


def _inputs(exposure, floors):
    w, p = np.asarray(exposure, float), np.asarray(floors, float)
    if (w.ndim != 2 or not w.size or p.shape != (w.shape[1], 4)
            or not np.isfinite(w.sum(axis=1)).all() or np.any(w < 0)
            or not np.isfinite(p).all() or np.any(p < 0) or np.any(p.sum(1) > 1 + 1e-12)):
        raise ValueError("Expected nonnegative exposures and feasible channel floors")
    return w, p


def progress_under_damage_cap(exposure, floors, cap):
    """Maximize guaranteed first progress subject to a first-damage probability cap.

    Rows give integrated collision hazards for each stationary focus at the
    SAME maximum dwell. Use all strata and the four columns of channel_floors.
    Verified returns renew. All other marks stop irradiation immediately.
    The response and beam must be stationary, with continuous blanking.

    A single admissible completion puts all free mass into damage. It minimizes
    progress and maximizes damage for every focus and dwell simultaneously.
    For each focus return the largest feasible fraction of the maximum dwell,
    its progress floor and damage ceiling. If no progress can be guaranteed,
    choice is None (abstain). The schedule ceiling bounds the best guaranteed
    progress even allowing switching among these foci before a mark, with
    no side information about the law and the same deadline and risk cap.
    It does not bound actual success under a more favorable response.
    """
    w, p = _inputs(exposure, floors)
    if np.ndim(cap) or not 0 <= cap <= 1:
        raise ValueError("Expected a first-damage probability between zero and one")
    good, other = (w @ p[:, [0, 2]]).T
    bad = w @ (p[:, 1] + np.maximum(0., 1. - p.sum(1)))
    stop = good + other + bad
    fraction = np.ones(len(w))
    share = np.divide(bad, stop, out=np.zeros_like(bad), where=stop > 0)
    cut = share * -np.expm1(-stop) > cap
    # Invert P(damage) = bad / stop * (1 - exp(-stop * fraction)).
    fraction[cut] = -np.log1p(-cap / share[cut]) / stop[cut]
    live = fraction * _live_fraction(stop * fraction)
    progress = good * live
    # Along any surviving schedule, the two event densities have a common
    # survival factor. Also, success requires at least one progress arrival.
    ceiling = -np.expm1(-good.max())
    if not np.any((bad == 0) & (good > 0)):
        odds = np.divide(good, bad, out=np.zeros_like(good), where=bad > 0)
        ceiling = min(ceiling, cap * odds.max())
    return dict(choice=int(progress.argmax()) if progress.max() > 0 else None,
                fraction=fraction, progress=progress, damage=bad * live,
                schedule_ceiling=float(ceiling))


def first_event_regret(exposure, floors):
    """Bound regret among stationary commands until first change or blanking.

    exposure[a, i] = dwell in seconds times the hazard of retained collisions
    in stratum i for command a. Include every nucleus, phase and angular cell.
    A zero row represents beam off. floors[i] gives lower probabilities in
    the order used by channel_floors. Remaining mass can be ANY mixture of
    the four outcomes, shared across commands. Pass deterministic bounds
    for a finite audit or simultaneous confidence limits for inference.

    Score +1 for the same specified progress event under every command,
    -1 for damage, 0 for other stops and timeout. Verified returns renew.
    'upper'[a,b] bounds score(b) - score(a) from above, 'independent' is
    the separate-interval comparison. 'witness' is an attainable gap for
    one admissible completion per pair. The largest upper entry in a row
    bounds its worst-case regret. A witness need not be chemically possible.
    'linear' bounds differences in integrated signed rates before stopping.
    'influence'[i] scores where resolving one unit of uncertain probability
    could affect the leading contrast. This is an acquisition heuristic.
    """
    w, p = _inputs(exposure, floors)
    remaining = np.maximum(0., 1. - p.sum(1))
    y = w @ (p[:, 0] - p[:, 1])
    low = w @ p[:, :3].sum(1)
    free = w @ remaining
    high = low + free
    # Every free collision scoring +1 (or -1) attains the marginal extremum.
    fmin, fmax = _live_fraction(high), _live_fraction(low)
    limits = np.column_stack(((y - free) * fmin, (y + free) * fmin))
    independent = limits[:, 1] - limits[:, :1]
    np.fill_diagonal(independent, 0.)

    def contrast(q):
        # Factor out the rival b's live fraction. The support function
        # of the remaining score interval is convex in the ratio q.
        coeff = w[None, :, :] - q[..., None] * w[:, None, :]
        return y - q * y[:, None] + np.abs(coeff) @ remaining

    delta = w[None, :, :] - w[:, None, :]
    linear = y - y[:, None] + np.abs(delta) @ remaining
    # q=f(R_a)/f(R_b). The log derivative of f is between -1/2 and 0.
    # Bound R_b-R_a using the same return probabilities on both sides.
    rise = low - low[:, None] + np.maximum(delta, 0.) @ remaining
    log_max = np.minimum(np.log(fmax)[:, None] - np.log(fmin), .5 * np.maximum(rise, 0.))
    qlo, qhi = np.exp(-log_max.T), np.exp(log_max)
    gap = np.maximum(contrast(qlo), contrast(qhi))
    upper = np.minimum(independent, np.where(gap >= 0, gap * fmax, gap * fmin))
    # A feasible adversary assigns every free collision to a signed stop.
    witness = contrast(fmin[:, None] / fmin) * fmin
    np.fill_diagonal(upper, 0.)
    np.fill_diagonal(witness, 0.)
    regret = upper.max(axis=1)
    a = int(np.argmin(regret))
    b = int(np.argmax(upper[a]))
    influence = np.maximum(abs(w[b] - qlo[a, b] * w[a]), abs(w[b] - qhi[a, b] * w[a]))
    return dict(limits=limits, independent=independent, linear=linear, upper=upper,
                witness=witness, regret=regret, choice=a, rival=b, influence=influence)


def opportunity_regret(neighbors, branches, target, horizon, *, choice=None, activity=None):
    """Certify a spatial decision table without specifying the common clock.

    neighbors[s,j] is the destination of branch j at site s. branches[s,a,j]
    gives its conditional probability given an exchange under command a.
    One fixed-duration command yields a miss, an exchange or terminal damage.
    Objective: reach target within horizon commands before damage. The
    conditional destinations are stationary and independent of the clock.

    If the sequence of misses, exchanges and loss is exogenous, conditioning
    on the number of available moves bounds regret by the worst gap to a
    planner told this number in advance. This also permits dependent waiting
    times when they convey no information about the spatial outcomes.

    Optionally supply positive activity[s,a] multiplying an unknown common
    hazard. With a constant exchange fraction given a hit, a stationary
    exponential race and the same command budget, 'bound' adds a uniform
    penalty for variation of this multiplier. Other action-dependent clocks
    require a separate analysis. No claim is made for changed structures,
    exposure costs, identifying loss with a return or varying dwell controls.
    """
    d, p = np.asarray(neighbors), np.asarray(branches, float)
    if (d.ndim != 2 or not d.size or d.dtype.kind not in "iu"
            or np.any(d < 0) or np.any(d >= len(d)) or p.ndim != 3
            or p.shape[::2] != d.shape or not p.shape[1] or np.any(p < 0)
            or not np.allclose(p.sum(-1), 1., rtol=0., atol=1e-12)
            or any(type(x) is not int for x in (target, horizon))
            or not 0 <= target < len(d) or horizon < 1):
        raise ValueError("Expected valid destinations, conditional laws, target and horizon")
    clock = 0.
    if activity is not None:
        a = np.asarray(activity, float)
        if a.shape != p.shape[:2] or not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError("Expected a positive hazard multiplier per command")
        # The derivative of exp(-exp(x)) has magnitude at most 1/e.
        # Compare to the midpoint on the log scale, for both policies.
        clock = horizon * np.ptp(np.log(a)) / np.e
    state = np.arange(len(d))
    optimum = np.zeros((horizon + 1, len(d)))
    optimum[0, target] = 1.
    total = np.zeros(p.shape[:2])
    for k in range(1, horizon + 1):
        q = np.einsum("saj,sj->sa", p, optimum[k-1, d])
        optimum[k] = q.max(axis=1)
        optimum[k, target] = 1.
        total += q
    # If a common maximizer exists it also maximizes the sum. Otherwise
    # the sum is a proposal only. Evaluate its true worst horizon below.
    policy = total.argmax(1) if choice is None else np.asarray(choice)
    if (policy.shape != state.shape or policy.dtype.kind not in "iu"
            or np.any(policy < 0) or np.any(policy >= p.shape[1])):
        raise ValueError("Expected one available spatial choice per state")
    fixed = p[state, policy]
    reach = optimum[0].copy()
    gap = np.zeros(len(d))
    for k in range(1, horizon + 1):
        reach = (fixed * reach[d]).sum(1)
        reach[target] = 1.
        gap = np.maximum(gap, optimum[k] - reach)
    return dict(choice=policy, gap=gap, clock_penalty=clock, bound=np.minimum(1., gap + clock))


def first_event_variation(exposure):
    """Bound pairwise total variation of first-mark distributions, including timeout.

    Use the same integrated collision hazards as first_event_regret. Each
    stratum may have its own arbitrary mark probabilities but they must be
    shared across commands. Verified returns renew. Applies to a terminal
    mark or its product, not the event time, dose, or an unobserved successor.

    For a set of marks, write D for the probability difference. The common
    part of the two clocks damps D. When D >= 0 the two excess clocks can
    increase D at most at rate max(excess_a, excess_b)*(1-D) in normalized
    time. Interchanging the commands gives the same bound for -D.
    """
    w = np.asarray(exposure, float)
    if w.ndim != 2 or not w.size or np.any(w < 0) or not np.isfinite(w.sum(1)).all():
        raise ValueError("Expected a nonnegative exposure matrix")
    # Sum the differences before taking the larger of the two directed
    # excesses. Avoid materializing a commands x commands x cells tensor.
    extra = np.array([np.maximum(row - w, 0.).sum(1) for row in w])
    return -np.expm1(-np.maximum(extra, extra.T))
