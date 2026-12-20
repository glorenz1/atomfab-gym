"""Constant competing hazards. One clock runs until a first change or blanking."""
from hashlib import sha256
import json

import numpy as np
from scipy.special import factorial, gammainc, gammaincinv, gammainccinv
from scipy.stats import poisson

from .collision_response import next_hit


def competing(rates, seconds):
    """Probability of no mark followed by probabilities of each first mark."""
    rate = np.asarray(rates, float)
    t = np.asarray(seconds, float)
    if (not rate.ndim or not rate.shape[-1] or not np.isfinite(rate).all()
            or np.any(rate < 0) or not np.isfinite(t).all() or np.any(t < 0)):
        raise ValueError("Invalid rates or dwell")
    total = rate.sum(-1)
    hazard = total * t
    frac = np.divide(rate, total[..., None], out=np.zeros_like(rate), where=total[..., None] > 0)
    return np.concatenate(
        (np.exp(-hazard)[..., None], -np.expm1(-hazard)[..., None] * frac), axis=-1
    )


def probabilities(rates, seconds):
    if np.ndim(seconds):
        raise ValueError("One dwell duration required")
    p = competing(list(rates.values()), seconds)
    return dict(zip(("miss", *rates), p.tolist()))


def _finite_race(shares, counts, mean, max_hits):
    """Average over all collision orders and within-cell permutations.

    Column zero counts verified returns. Remaining columns count stopping
    marks. The last three outputs are unmeasured, exhausted and hit limit.
    Each polynomial coefficient is a probability divided by k factorial.
    This turns the binomial interleaving of two independent streams into
    convolution. Limit the order so double precision factorials stay finite.
    """
    if type(max_hits) is not int or not 1 <= max_hits <= 128:
        raise ValueError("Use a hit limit from 1 to 128")
    if np.ndim(mean) or not np.isfinite(mean) or mean < 0:
        raise ValueError("Require a finite nonnegative expected collision count")
    survive = np.ones(1)
    stop = np.zeros((counts.shape[1] + 1, 1))
    for share, row in zip(shares, counts):
        if not share:
            continue
        n, r = row.sum(), row[0]
        k = np.arange(min(r, max_hits) + 1)
        # First k draws are returns, then a specified stopping mark.
        a = np.ones(len(k))
        a[1:] = np.cumprod(share * (r - k[:-1]) / ((n - k[:-1]) * k[1:]))
        b = np.zeros((len(stop), len(k)))
        b[:-2] = row[1:, None] * (share * a / np.maximum(1, n - k))
        if k[-1] == n:
            b[-1 if n else -2, -1] = share * a[-1]

        # The next stopping mark can come from either stream.
        stop = np.array([np.convolve(old, a) + np.convolve(survive, new)
                         for old, new in zip(stop, b)])[:, :max_hits+1]
        survive = np.convolve(survive, a)[:max_hits+1]

    k = np.arange(len(survive))
    fact = factorial(k)
    blank = (survive * fact) @ poisson.pmf(k, mean)
    tails = gammainc(k + 1, mean)  # P(Poisson(mean) > k)
    first = stop[:, :max_hits] @ (fact * tails)[:max_hits]
    limit = survive[-1] * fact[-1] * tails[-1] if k[-1] == max_hits else 0.
    return np.r_[blank, first, limit]


def uncertainty(intervals, total, seconds, alpha):
    """Propagate simultaneous cause and total rate limits, including censoring.

    P_i = r_i integral_0^t exp(-R s) ds. Use R >= r_i for the upper bound.
    Unresolved identities may contribute to any cause, never to all at once.
    """
    if not 0 < alpha < 1 or not np.isfinite(seconds) or seconds < 0:
        raise ValueError("Check confidence level and dwell seconds")
    lo, hi = total

    def probability(rate, hazard):
        return float(-np.expm1(-hazard * seconds) * (rate / hazard)) if hazard else 0.

    limits = {"miss": (float(np.exp(-hi * seconds)), float(np.exp(-lo * seconds)))}
    for name, (low, high) in intervals.items():
        limits[name] = (probability(low, hi), probability(high, max(lo, high)))
    return dict(confidence=1-alpha, rate_intervals_s=intervals, total_interval_s=total,
                probability_intervals=limits)


class MeasuredRates:
    """First-change counts at fixed live exposure for one registered preparation.

    Load with MeasuredRates(**json.load(file)). Each record covers one focus,
    including all off-target branches. No symmetry or probe rescaling is assumed.
    See docs/transition_rates.md for the acquisition contract.
    """
    model_id = "measured_first_event_v1"

    def __init__(self, *, protocol, source, preparation, nx, ny, initial, temperature_K,
                 beam_keV, current_pA, fwhm_A, convergence_mrad, max_dwell_s, records):
        if protocol != self.model_id or not all(isinstance(s, str) and s.strip() for s in (source, preparation)):
            raise ValueError("Require the first-event protocol, source and preparation ID")
        if (not records or not all(type(i) is int for i in (nx, ny, *initial))
                or not 1 <= len(initial) <= 2 or sorted(set(initial)) != list(initial)):
            raise ValueError("Require records for one Si or a sorted pair of distinct sites")
        scales = (temperature_K, beam_keV, current_pA, fwhm_A, max_dwell_s)
        if (not all(type(x) in (int, float) and np.isfinite(x) for x in (*scales, convergence_mrad))
                or min(scales) <= 0
                or not 0 <= convergence_mrad < 500*np.pi):
            raise ValueError("Invalid physical scales")
        self.source, self.preparation = source, preparation
        self.temperature_K, self.max_dwell_s = temperature_K, max_dwell_s
        self._sheet = (nx, ny, tuple(initial))
        self._beam = (beam_keV, current_pA, fwhm_A, convergence_mrad)
        self._records = {}
        for row in records:
            self._add(**row)
        snapshot = (protocol, source, preparation, self._sheet, temperature_K, self._beam, max_dwell_s, records)
        self.digest = sha256(json.dumps(snapshot, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def _add(self, focus_site, live_s, exchanges, damage, unresolved):
        if (type(focus_site) is not int or focus_site in self._records
                or type(live_s) not in (int, float) or not np.isfinite(live_s) or live_s <= 0):
            raise ValueError("Require a unique carbon focus and positive fixed live seconds")
        counts = {}
        for si, carbon, n in exchanges:
            if type(si) is not int or type(carbon) is not int or (si, carbon) in counts:
                raise ValueError("Duplicate or invalid exchange branch")
            counts[si, carbon] = n
        if not all(type(n) is int and n >= 0 for n in (*counts.values(), damage, unresolved)):
            raise ValueError("Require explicit nonnegative integer counts")
        self._records[focus_site] = (live_s, counts, damage, unresolved)

    def check(self, lattice, initial, keV, probe):
        if ((lattice.nx, lattice.ny, initial) != self._sheet or any(probe.drift_A_s)
                or (keV, probe.current_pA, probe.fwhm_A, probe.convergence_mrad) != self._beam):
            raise ValueError("Unmeasured sheet, silicon sites or beam settings")
        branches = {(s, int(c)) for s in initial for c in lattice.neighbors[s] if c not in initial}
        carbons = {c for _, c in branches}
        for focus, (_, counts, _, _) in self._records.items():
            if focus not in carbons or counts.keys() != branches:
                raise ValueError("Require a neighboring focus and every directed Si–C branch, including zeros")

    def coverage(self, destinations, dwell):
        # Include a decimal endpoint such as 3 × 0.1 s at a 0.3 s limit.
        limit = np.nextafter(float(self.max_dwell_s), np.inf)
        return np.isin(destinations, tuple(self._records))[..., None] & (dwell <= limit)

    def _counts(self, origin, focus):
        live, counts, damage, unknown = self._records[focus]
        intended = counts[origin, focus]
        return live, {"exchange": intended, "unintended exchange": sum(counts.values())-intended,
                      "damage": damage}, unknown

    def rates(self, origin, focus):
        live, known, unknown = self._counts(origin, focus)
        return {k: n/live for k, n in dict(known, unresolved=unknown).items()}

    def bounds(self, origin, focus, seconds, alpha):
        """Garwood tails for fixed aggregate live seconds, with a common total."""
        live, known, unknown = self._counts(origin, focus)
        total = sum(known.values()) + unknown
        tail = alpha/(2*(len(known)+1))

        def limits(k, possible):
            lower = gammaincinv(k, tail)/live if k else 0.
            return float(lower), float(gammainccinv(possible+1, tail)/live)

        intervals = {name: limits(k, k+unknown) for name, k in known.items()}
        return dict(uncertainty(intervals, limits(total, total), seconds, alpha), live_s=live,
                    counts=dict(known, unresolved=unknown), scope="fixed live time, complete change detection")

    def expose(self, focus, atoms, dwell, rng):
        live, counts, damage, unknown = self._records[focus]
        wait, hit = next_hit(np.array([*counts.values(), damage, unknown])/live, dwell, rng)
        if hit is None:
            return wait, []
        if hit < len(counts):
            s, c = tuple(counts)[hit]
            pair = int(atoms[s]), int(atoms[c])
            mark = dict(atom=pair[1], exchanges=(pair,), outcome="exchange", damage=False)
        elif hit == len(counts):
            mark = dict(outcome="damage", damage=True)
        else:
            mark = dict(outcome="unresolved", damage=None, reason="unclassified first change")
        return wait, [dict(mark, time_s=wait, continuation_supported=False)]
