"""Counting uncertainty for binary events with unresolved outcomes."""
from math import sqrt
from statistics import NormalDist


def probability_summary(values):
    """Pointwise 95% Wilson interval on classified trials; report incomplete coverage."""
    classified = [v for v in values if v is not None]
    n, k, total = len(classified), sum(classified), len(values)
    lo = hi = rate = None
    if n:
        rate = k / n
        z = NormalDist().inv_cdf(.975)
        scale = 1 + z*z/n
        center = (rate + z*z/(2*n)) / scale
        radius = z * sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / scale
        lo = 0. if k == 0 else center - radius
        hi = 1. if k == n else center + radius
    return dict(events=k, classified=n, total=total, unknown=total-n, probability=rate,
                wilson95=[lo, hi], sample_bounds=[k/total, (k+total-n)/total] if total else [None, None])
