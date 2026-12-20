"""Randomized audits of finite recoil samples, separate from the event clock.

A stratum contains independent draws from its conditional scattering law.
Its mass can be a probability, a cross section or a hazard. Keep the
physical mass even if no calculated event in the stratum is resolved.
"""
from heapq import heapify, heappop, heapreplace

import numpy as np
from scipy.special import betaincinv, gammainc, rel_entr
from scipy.stats import hypergeom


def exposure_allocation(expected_hits, exposures, *, exhaustion=.000001):
    """Fixed trial counts for EventLibrary.finite_probabilities.

    Rows are beam commands on one preparation, columns are independent
    measured cells. Supply dwell times times *unthinned* collision rates.
    Before drawing any outcomes, bound each command's variance by that
    of averaging 'exposures' fresh runs with the same censoring rules.
    This holds for any bounded first-mark observable, separately per
    command. Commands sharing evidence are correlated.

    A cell with mean mu and n records uses a particular record with
    probability at most mu/n in a random schedule. The largest inclusion
    probability bounds the variance ratio by orthogonal decomposition
    over independent records. Also bound the chance of exhausting any
    measured cell by a union bound on Poisson tails. Unmeasured cells,
    unresolved products and the global hit limit are separate censoring.
    """
    mu = np.asarray(expected_hits, float)
    if (mu.ndim != 2 or not mu.size or not np.isfinite(mu).all() or np.any(mu < 0)
            or type(exposures) is not int or exposures < 1 or not 0 < exhaustion < 1):
        raise ValueError("Supply a nonnegative command-by-cell matrix and positive exposure count")
    peak = mu.max(axis=0)
    if exposures > 2**52 or np.any(peak > 2**52 / exposures):
        raise ValueError("Trial counts too large")
    size = np.ceil(peak * exposures).astype(np.int64)
    # gammainc(n+1, mu) = P(Poisson(mu) > n). Binary search the smallest
    # admissible count, including when a quantile near one rounds to one.
    tail = exhaustion / len(peak)
    lo, hi = size - 1, size.copy()
    while np.any(too_small := gammainc(hi + 1, peak) > tail):
        hi = np.where(too_small, 2 * hi + 1, hi)
    while np.any(hi - lo > 1):
        mid = (lo + hi + 1) // 2
        increase = gammainc(mid + 1, peak) > tail
        lo, hi = np.where(increase, mid, lo), np.where(increase, hi, mid)
    return hi


def _zero_limit(weights, sizes, log_tail):
    """Largest mean with probability of no detections at least exp(log_tail)."""
    # Maximize w @ p subject to sum(n log(1-p)) >= log_tail.
    # The active cells have 1-p = multiplier * n/w. Find their prefix.
    log_share = np.log(weights) - np.log(sizes)
    order = np.argsort(-log_share)
    n, a = sizes[order], log_share[order]
    cut = (log_tail + np.cumsum(n * a)) / np.cumsum(n)
    # Adding a smaller share raises the cut until the next cell is inactive.
    return float(weights @ -np.expm1(np.minimum(cut.max() - log_share, 0.)))


def stratified_indicators(mass, sizes, hits, *, alpha=.05):
    """Fixed-design recoil probabilities, variances and simultaneous limits.

    Supply positive physical masses and independent draw counts per stratum.
    hits[h, j] counts a prespecified binary indicator on *all* draws of h.
    Columns can overlap. Include failures in sizes and use separate columns
    for e.g. verified exchange, exchange or unresolved, and unresolved.
    Do not use adaptive counts or fill unevaluated draws with predictions.

    Each draw has weight a = normalized mass / stratum size. For any
    indicator with unknown probability p, m = 1/max(a) guarantees variance
    <= p(1-p)/m and probability of zero detections <= (1-p)**m. It need
    not be an integer. The confidence limits use the corresponding
    Bernoulli Chernoff bound and the sharp zero-detection limit. They cover
    sampling uncertainty conditional on the preparation and verifier.
    """
    w, n, k = np.asarray(mass, float), np.asarray(sizes), np.asarray(hits)
    if (w.ndim != 1 or not w.size or not np.isfinite(w).all() or np.any(w <= 0)
            or n.shape != w.shape or n.dtype.kind not in "iu" or np.any(n < 2)
            or k.ndim != 2 or len(k) != len(w) or not k.shape[1] or k.dtype.kind not in "iu"
            or np.any(k < 0) or np.any(k > n[:, None]) or not 0 < alpha < 1):
        raise ValueError("Use positive masses, >=2 draws per stratum and valid indicator counts")
    w = w / w.max()
    w /= w.sum()
    if np.any(w == 0):
        raise ValueError("Relative masses underflow")
    n = n.astype(float)
    m = 1 / np.max(w / n)
    rates = k / n[:, None]
    estimate = np.clip(w @ rates, 0., 1.)
    variance = (w**2 / (n - 1)) @ (rates * (1 - rates))
    limits = _indicator_limits(w, n, estimate, np.clip(w @ (1 - rates), 0., 1.), alpha)
    return dict(estimate=estimate, variance=variance, iid_floor=float(m), interval=limits)


def _indicator_limits(w, n, upper_bound, complement, alpha):
    """Outer limits when the complete weighted frequencies lie in a box."""
    m = 1 / np.max(w / n)
    log_tail = np.log(alpha) - np.log(2 * len(upper_bound))
    unseen = _zero_limit(w, n, log_tail)

    def upper(x):
        # Invert m * KL(x || p) = -log_tail, rounding outwards.
        lo, hi = x, np.ones_like(x)
        for _ in range(54):
            mid = (lo + hi) / 2
            inside = rel_entr(x, mid) + rel_entr(1-x, 1-mid) < -log_tail / m
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        return np.where(x == 0, unseen, hi)

    return np.column_stack((1 - upper(complement), upper(upper_bound)))


def paired_screen_variance(verified, predicted, *, alpha=.05):
    """Measure the variance remaining after correcting a hard outcome forecast.

    Supply two one-hot matrices (independent draws, possible marks) for one
    stratum. Pair each forecast with the reference on the same impulse.
    Include unresolved as a mark. Freeze the predictor and sample size before
    drawing these observations. Do not pool dependent draws from other sheets.

    Return per-draw sums of channel variances, with simultaneous intervals
    conditional on the reference model. With n reference observations among
    r*n predictions, the unbiased estimate mean(Y-X, paired) + mean(X, all)
    has summed variance (direct/r + (1-1/r)*residual)/n. This assumes the
    paired subset is chosen independently of the outcomes and predictions.
    Compare at equal total cost, including the predictions on paired draws.
    """
    y, x = np.asarray(verified), np.asarray(predicted)
    if (y.ndim != 2 or x.shape != y.shape or min(y.shape) < 2 or not 0 < alpha < 1
            or any(not np.isin(a, [0, 1]).all() or not (a.sum(1) == 1).all()
                   for a in (x, y))):
        raise ValueError("Expected paired one-hot outcomes, at least two draws and 0 < alpha < 1")
    n, k = y.shape
    mismatch = np.any(x != y, axis=1)
    # Simultaneous exact binomial limits on disagreement and each true mark.
    tail = alpha / (2 * (k + 1))
    hits = np.r_[mismatch.sum(), y.sum(0)].astype(int)

    def lower(count):
        return np.array([betaincinv(h, n - h + 1, tail) if h else 0. for h in count])

    lo, hi = lower(hits), 1 - lower(n - hits)
    # V(Y) = 1 - sum p_j^2. Lumping all but one mark only reduces V.
    edge = np.minimum(lo[1:] * (1 - lo[1:]), hi[1:] * (1 - hi[1:]))
    direct_min = max(1 - max(hi[1:]), 2 * max(edge))
    direct_max = min(1 - 1 / k, 1 - lo[1:] @ lo[1:])
    # On disagreement, ||Y-X||^2 = 2. Jensen bounds the squared mean
    # by 2*d^2, where d is the population probability of disagreement.
    a, b = lo[0], hi[0]
    residual_min = 2 * min(a * (1 - a), b * (1 - b))
    return dict(direct=y.var(axis=0, ddof=1).sum(),
                residual=(y.astype(float) - x).var(axis=0, ddof=1).sum(),
                mismatch=mismatch.mean(), mismatch_interval=(a, b),
                direct_interval=(direct_min, direct_max),
                residual_interval=(residual_min, 2 * b))


def paired_mark_contrast(weights, marks, *, alpha=.05):
    """Estimate a signed rate contrast and its squared magnitude by mark.

    Each row of weights gives signed masses for the preparations in one
    independent stratum. Each element of marks has shape (replicates,
    preparations, indicators). Match the same random input across a row.
    Use at least two independent rows per stratum. Count every attempt,
    including unresolved outcomes. Fix weights and sample sizes beforehand.

    Squaring a sample contrast confounds an interaction with sampling noise.
    Subtract its unbiased variance estimate, equivalently using products of
    distinct independent repeats. Negative estimates are possible. The
    unpaired variance describes independent draws with the same marginals.
    Intervals are simultaneous Hoeffding bounds for the signed means only,
    conditional on these preparations, marks and physical model.
    """
    w = np.asarray(weights, float)
    if (w.ndim != 2 or not w.size or len(marks) != len(w)
            or not np.isfinite(w).all() or not 0 < alpha < 1):
        raise ValueError("Expected one finite mass vector per stratum and 0 < alpha < 1")
    mean = variance = independent = scale = 0.
    channels = None
    for a, sample in zip(w, marks):
        y = np.asarray(sample)
        if (y.ndim != 3 or len(y) < 2 or y.shape[1] != len(a) or not y.shape[2]
                or channels not in (None, y.shape[2]) or not np.all((y == 0) | (y == 1))):
            raise ValueError("Expected paired binary marks with independent replication")
        channels = y.shape[2]
        z = a @ y
        mean += z.mean(axis=0)
        variance += z.var(axis=0, ddof=1) / len(y)
        independent += (a**2 @ y.var(axis=0, ddof=1)) / len(y)
        scale += np.abs(a).sum()**2 / len(y)
    radius = np.sqrt(.5 * scale * np.log(2 * channels / alpha))
    return dict(estimate=mean, variance=variance, unpaired_variance=independent,
                squared_effect=mean**2 - variance,
                lower=np.maximum(mean - radius, np.minimum(w, 0.).sum()),
                upper=np.minimum(mean + radius, np.maximum(w, 0.).sum()))


def allocate_audit(mass, risk, available, budget, *, minimum=1):
    """Allocate a fixed number of new reference calculations across strata.

    For estimated within-stratum variances (or covariance traces) risk[h],
    minimize sum(mass[h]**2 * risk[h] / count[h]) at equal cost per draw.
    Gains decrease at each draw, so taking the largest available gain is
    integer optimal. Estimates may come from other sheets or a pilot.
    If using a pilot, supply the remaining sizes and remaining fractions
    of the physical masses. Exclude exhausted strata. A wrong risk estimate
    can increase cost at fixed precision but cannot eliminate support.
    """
    w, v, cap = np.asarray(mass, float), np.asarray(risk, float), np.asarray(available)
    floor = np.asarray(minimum)
    if (w.ndim != 1 or not w.size or w.shape != v.shape or cap.shape != w.shape
            or not np.isfinite(w).all() or not np.isfinite(v).all()
            or np.any(w <= 0) or np.any(v < 0)):
        raise ValueError("Expected positive masses and nonnegative risks, one per stratum")
    if (cap.dtype.kind not in "iu" or floor.dtype.kind not in "iu"
            or (floor.ndim and floor.shape != w.shape) or np.any(floor < 1)
            or np.any(floor > cap) or not isinstance(budget, (int, np.integer))
            or isinstance(budget, (bool, np.bool_))):
        raise ValueError("Use integer capacities and positive feasible minimum counts")
    counts = np.broadcast_to(floor, cap.shape).astype(int)
    if not counts.sum() <= budget <= cap.sum():
        raise ValueError("Infeasible audit budget")
    score = (w / w.max())**2 * v

    def priority(h):
        n = int(counts[h])
        return -score[h] / (n * (n + 1)), h

    gains = [priority(h) for h in range(len(w)) if counts[h] < cap[h]]
    heapify(gains)
    for _ in range(int(budget - counts.sum())):
        h = gains[0][1]
        counts[h] += 1
        if counts[h] < cap[h]:
            heapreplace(gains, priority(h))
        else:
            heappop(gains)
    return counts


def _minimum_total(hits, draws, size, tail):
    """Invert P(X >= hits) for X hypergeometric in the unknown total."""
    lo, hi = hits, size - draws + hits
    while lo < hi:
        mid = (lo + hi) // 2
        if hypergeom.sf(hits - 1, size, mid, draws) < tail:
            lo = mid + 1
        else:
            hi = mid
    return lo


def return_audit(predicted_return, fraction, rng):
    """Select dense continuations for a fixed batch of independent impulses.

    Screen every impulse in one scattering stratum. Pass False for failed
    or ambiguous forecasts. Verify all False entries and a simple random
    sample of the True entries. Keep at least two for variance estimation
    unless the group has only one member. Use a separate random stream.
    """
    mask = np.asarray(predicted_return)
    if (mask.ndim != 1 or mask.dtype.kind != "b" or len(mask) < 2
            or not 0 < fraction <= 1):
        raise ValueError("Expected a boolean forecast vector and 0 < fraction <= 1")
    candidates = np.flatnonzero(mask)
    count = min(len(candidates), max(2, int(np.ceil(len(candidates) * fraction))))
    verify = ~mask
    verify[rng.choice(candidates, count, replace=False)] = True
    return np.flatnonzero(verify)


def audited_mark_law(predicted_return, indices, marks, *, alpha=.05):
    """Estimate the verifier's conditional mark distribution after return_audit.

    Supply one row of one-hot marks per selected index in the same order,
    including a column for unresolved outcomes. Never discard failures.
    The independent impulse count, screen and sampling rule must be fixed
    before verification. Do not mix scattering laws or preparations.

    Variances are per channel. 'audit_variance' estimates the additional
    variance from subsampling, 'variance' also includes drawing the batch.
    'pool' and 'population' jointly cover the empirical and underlying
    verifier probabilities at level 1-alpha, conditional on the force
    model. The latter assumes iid impulses. These are statistical summaries,
    not verified trajectories or entries for an EventLibrary.
    """
    mask, ix, y = map(np.asarray, (predicted_return, indices, marks))
    if (mask.ndim != 1 or mask.dtype.kind != "b" or len(mask) < 2
            or ix.ndim != 1 or ix.dtype.kind not in "iu"
            or np.any(ix < 0) or np.any(ix >= len(mask)) or len(np.unique(ix)) != len(ix)
            or y.ndim != 2 or y.shape[0] != len(ix) or y.shape[1] < 2
            or not np.isin(y, [0, 1]).all() or not (y.sum(1) == 1).all()
            or not 0 < alpha < 1):
        raise ValueError("Expected boolean forecasts, unique indices, one-hot marks and 0 < alpha < 1")
    n, channels = len(mask), y.shape[1]
    r = int(mask.sum())
    sampled = mask[ix]
    m = int(sampled.sum())
    if len(ix) - m != n - r or m < min(2, r):
        raise ValueError("Missing dense outcomes or insufficient randomized audit")

    known = y[~sampled].sum(0).astype(int)
    audit = y[sampled].astype(float)
    hits = audit.sum(0).astype(int)
    p = (known + r * hits / max(m, 1)) / n
    extra = np.zeros(channels)
    if m < r:
        extra = (r / n)**2 * (1 - m / r) * audit.var(0, ddof=1) / m
    # E[p_hat (1-p_hat)] = p (1-p) (1-1/n) - E[extra].
    variance = (p * (1 - p) + n * extra) / (n - 1)

    # Forecast group sizes are random. First bound the hidden counts
    # conditional on the entire finite batch, then invert the binomial
    # law for the *whole* iid batch. Reserve half the error for each step
    # even if this particular batch happened to require a census.
    tail = alpha / (4 * channels)
    pool, population = np.empty((2, channels, 2))
    for j, count in enumerate(hits.tolist()):
        lo = known[j] + _minimum_total(count, m, r, tail)
        hi = known[j] + r - _minimum_total(m - count, m, r, tail)
        pool[j] = lo / n, hi / n
        population[j, 0] = betaincinv(lo, n - lo + 1, tail) if lo else 0.
        population[j, 1] = 1 - betaincinv(n - hi, hi + 1, tail) if hi < n else 1.
    return dict(estimate=p, variance=variance, audit_variance=extra,
                pool=pool, population=population)


def stratified_mark_audit(mass, samples, *, recovery, alpha=.05):
    """Combine return audits with a simultaneous bound on missed reactions.

    Each sample is (predicted_return, indices, marks) as for audited_mark_law,
    one per independent scattering cell. Use independent uniform audits with
    counts fixed given the forecasts. Pass the column index of verified returns
    as recovery. Unresolved outcomes MUST have their own column.

    Estimates and variances correct for verification probabilities. Intervals
    cover all population marks jointly. With no observed forecast errors,
    bound the total physical weight of hidden errors across the finite batch
    by inverting the probability of seeing none. Otherwise allow all possible
    completions of the missing records. Reserve half the error for this audit
    and half for sampling the original independent impacts. Never use the
    estimated marks as verified records or change the design after inspection.
    """
    samples = list(samples)
    w = np.asarray(mass, float)
    if (not samples or w.shape != (len(samples),) or not np.isfinite(w).all()
            or np.any(w <= 0) or not 0 < alpha < 1):
        raise ValueError("Expected positive masses and one audit per stratum")
    w = w / w.max()
    w /= w.sum()
    if np.any(w == 0):
        raise ValueError("Relative masses underflow")
    rows, sizes, counted, missing, increments = [], [], [], [], []
    clean = True
    for weight, (mask, ix, y) in zip(w, samples):
        mask, ix, y = map(np.asarray, (mask, ix, y))
        row = audited_mark_law(mask, ix, y)
        if (not isinstance(recovery, (int, np.integer)) or isinstance(recovery, bool)
                or not 0 <= recovery < y.shape[1]
                or counted and y.shape[1] != len(counted[0])):
            raise ValueError("Expected matching columns and a valid return index")
        rows.append(row)
        sizes.append(len(mask))
        counted.append(y.sum(0, dtype=int))
        r, m = int(mask.sum()), int(mask[ix].sum())
        clean &= bool(y[mask[ix], recovery].all())
        missing.append(r - m)
        # With f hidden errors the no-detection probability is
        # product_{j < f} (r-m-j)/(r-j). Each successive error costs more.
        for remaining in range(r - m, 0, -1):
            price = np.log1p(m / remaining)
            increments.append((price * len(mask) / weight, price, weight / len(mask)))

    def combine(field, weights):
        return weights @ np.array([row[field] for row in rows])

    sizes = np.asarray(sizes)
    hits = np.asarray(counted)
    free = np.asarray(missing)[:, None]
    low, high = hits.copy(), hits + free
    # Fractional knapsack relaxes the integer problem outward. Any true
    # hidden mass beyond this bound passes the clean audit with probability
    # at most alpha/2, conditional on the complete finite batch.
    hidden = float(w @ (free[:, 0] / sizes))
    if clean:
        budget = np.log(2.) - np.log(alpha)
        cap = 0.
        for _, price, value in sorted(increments):
            cap += value * min(1., budget / price)
            budget -= price
            if budget <= 0:
                break
        hidden = min(hidden, cap)
    # Bound the unknown complete *counts* before Chernoff inversion. A
    # fractional total bound cannot be rounded independently in each cell.
    high_mass = w @ (high / sizes[:, None])
    low_mass = w @ (low / sizes[:, None])
    if clean:
        low_mass[recovery] = high_mass[recovery] - hidden
        others = np.arange(len(low_mass)) != recovery
        high_mass[others] = low_mass[others] + hidden
    limits = _indicator_limits(w, sizes, np.clip(high_mass, 0., 1.),
                               np.clip(1 - low_mass, 0., 1.), alpha / 2)
    return dict(estimate=combine("estimate", w), variance=combine("variance", w**2),
                audit_variance=combine("audit_variance", w**2), interval=limits,
                clean=clean, hidden_mass=hidden)


def audit_indicators(mass, sizes, pilots, fresh, *, alpha=.05):
    """Estimate weighted sums of binary observables under two-stage sampling.

    For each stratum supply original pool size, pilot and fresh arrays of
    shape (observations, channels). Empty pilots have shape (0, channels).
    Choose pilots uniformly without replacement. Freeze all fresh counts
    using only pilot information and independent data, then sample uniformly
    without replacement among remaining indices. Include every failure.
    At least one fresh observation is required in every stratum.

    'estimate' includes each pilot once and expands the fresh observations
    only to the unobserved remainder. 'pool' gives simultaneous finite-pool
    bounds conditional on the pilot. 'population' uses fresh observations
    alone for simultaneous binomial bounds on the underlying scattering law.
    Each family has its own coverage 1-alpha. Population coverage assumes
    independent pool draws, no selection by unseen features and a fixed
    verifier. Neither interval accounts for error of the physical model.
    """
    w, sizes = np.asarray(mass, float), np.asarray(sizes)
    if (w.ndim != 1 or not len(w) or not np.isfinite(w).all() or np.any(w <= 0)
            or sizes.shape != w.shape or sizes.dtype.kind not in "iu"
            or len(pilots) != len(w) or len(fresh) != len(w) or not 0 < alpha < 1):
        raise ValueError("Expected one mass, size, pilot and fresh sample per stratum and 0 < alpha < 1")
    first = np.asarray(fresh[0])
    if first.ndim != 2 or not first.shape[1]:
        raise ValueError("Supply binary matrices with at least one channel")
    k = first.shape[1]
    tail = alpha / (2 * k * len(w))
    estimate = np.zeros(k)
    pool = np.zeros((k, 2))
    population = np.zeros_like(pool)
    for weight, size, p, f in zip(w, sizes, pilots, fresh):
        p, f = np.asarray(p), np.asarray(f)
        if any(a.ndim != 2 or a.shape[1] != k or not np.isin(a, [0, 1]).all() for a in (p, f)):
            raise ValueError("Pilot and fresh indicators must be binary matrices with matching channels")
        size, n = int(size), len(f)
        left = size - len(p)
        if not 1 <= n <= left:
            raise ValueError("Need a nonempty fresh sample within the remaining pool")
        known, hits = p.sum(0), f.sum(0).astype(int)
        estimate += weight * (known + left * (hits / n)) / size
        for j, x in enumerate(hits.tolist()):
            lo = _minimum_total(x, n, left, tail)
            hi = left - _minimum_total(n - x, n, left, tail)
            pool[j] += weight * (known[j] + np.array([lo, hi])) / size
            population[j, 0] += weight * (betaincinv(x, n - x + 1, tail) if x else 0.)
            population[j, 1] += weight * (1 - betaincinv(n - x, x + 1, tail) if x < n else 1.)
    return dict(estimate=estimate, pool=pool, population=population)


def condition_on_counts(mass, sizes, counts, pilot_size, allocate_fresh):
    """Average an adaptive estimate over compatible choices of the pilot.

    Use only for the two uniform sampling stages in audit_indicators.
    Counts[h,j] includes both stages, with exactly one mark per trial.
    Pilot sizes are fixed before sampling. The original deterministic
    allocate_fresh(pilot_counts) must depend only on pilot mark totals and
    frozen external inputs. Return one weighted estimate per mark.

    Given final samples, compatible pilots have equal probability at the
    index level. Count multiplicities of identical marks rather than
    treating distinct count vectors as equally likely. The resulting
    Rao-Blackwell estimate is unbiased for the pool and has no greater
    variance for any linear combination of marks. Enumeration is intended
    for small pilots and few strata. Continue to use the actual stage
    split for intervals, never select an allocation rule after sampling.
    """
    from itertools import product
    from math import comb, prod

    w, cap, c = np.asarray(mass, float), np.asarray(sizes), np.asarray(counts)
    pilot = np.asarray(pilot_size)
    if (w.ndim != 1 or not w.size or not np.isfinite(w).all() or np.any(w <= 0)
            or cap.shape != w.shape or cap.dtype.kind not in 'iu'
            or c.ndim != 2 or len(c) != len(w) or not c.shape[1] or c.dtype.kind not in 'iu'
            or np.any(c < 0) or pilot.dtype.kind not in 'iu' or np.any(pilot < 0)
            or (pilot.ndim and pilot.shape != w.shape)):
        raise ValueError("Expected positive masses, integer capacities and nonnegative counts")
    pilot = np.broadcast_to(pilot, w.shape)
    observed = c.sum(1)
    if np.any(observed > cap) or np.any(observed <= pilot):
        raise ValueError("Need at least one fresh draw per stratum within capacity")
    fresh = observed - pilot
    scale = ((cap - pilot) / fresh)[:, None]

    def possible(row, n):
        # Enumerate bounded compositions of n with their index multiplicities.
        if len(row) == 1:
            if n <= row[0]:
                yield (n,), comb(row[0], n)
            return
        for k in range(max(0, n - sum(row[1:])), min(n, row[0]) + 1):
            for tail, ways in possible(row[1:], n-k):
                yield (k, *tail), comb(row[0], k) * ways

    weighted = np.zeros(c.shape[1])
    probability = 0.
    total = prod(comb(int(n), int(a)) for n, a in zip(observed, pilot))
    for choice in product(*(possible(row.tolist(), int(a)) for row, a in zip(c, pilot))):
        p = np.array([item[0] for item in choice])
        if np.array_equal(allocate_fresh(p), fresh):
            q = prod(item[1] for item in choice) / total
            weighted += q * ((w / cap) @ (p + scale * (c-p)))
            probability += q
    if not probability:
        raise ValueError("Final sample incompatible with the pilot allocation rule")
    return weighted / probability
