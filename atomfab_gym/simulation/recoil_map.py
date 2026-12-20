"""Offline integration and independent audits of angular recoil hypotheses."""

import numpy as np
from scipy.special import betaincinv


def _positive_area(vertices):
    """Fraction of each triangle above zero under affine interpolation."""
    a, b, c = np.sort(vertices, axis=-1).T
    out = (c > 0).astype(float)
    # Clip the triangle at the two edge crossings. For two positive
    # vertices subtract the triangle at the negative vertex instead.
    one = (b <= 0) & (c > 0)
    two = (a < 0) & (b > 0)
    for mask, u, v, w, sign in ((one, c, a, b, 1), (two, a, b, c, -1)):
        h = u[mask]
        part = (h / (h - v[mask])) * (h / (h - w[mask]))
        out[mask] = part if sign == 1 else 1 - part
    return out


class RecoilMap:
    """Piecewise linear score in elastic scattering mass and azimuth.

    Supply one fixed ElasticCollisions law, atom and increasing x grid
    ending at 1, where x = sin²(theta_CM/2). Row i contains finite scores
    at x[i], with columns at 2*pi*j/n radians in the same frame as the
    queries. Use one score at the pole, repeated across its row.

    The integrated positive fraction belongs to this interpolant alone.
    It has no chemical interpretation without independent outcome data.
    Keep the collision law fixed throughout construction and use.
    """

    def __init__(self, law, atom, x, scores):
        x = np.asarray(x, float)
        s = np.array(scores, dtype=float, copy=True)
        if (x.ndim != 1 or len(x) < 2 or not 0 < x[0] or x[-1] != 1
                or not (np.diff(x) > 0).all()):
            raise ValueError("Require increasing 0 < x <= 1 ending at the pole")
        if (s.ndim != 2 or len(s) != len(x) or s.shape[1] < 3
                or not np.isfinite(s).all() or not (s[-1] == s[-1, 0]).all()):
            raise ValueError("Require finite, aligned score rings with a single pole value")
        if not isinstance(atom, (int, np.integer)) or not 0 <= atom < len(law.scale):
            raise ValueError("Unknown atom")
        tail = law.cross_section(x, atom=atom)
        if not (np.isfinite(tail).all() and (np.diff(tail) < 0).all() and tail[-1] == 0):
            raise ValueError("Cannot resolve elastic mass on this grid")
        self.band_area_A2 = float(tail[0])
        self._law, self._atom, self._xmin = law, atom, x[0]
        self._s = s
        self._u = 1 - tail / tail[0]
        du = np.diff(self._u)
        if not (du > 0).all():
            raise ValueError("Indistinguishable mass coordinates")
        # Every rectangle uses the same lower-left to upper-right diagonal.
        a, b = s[:-1], s[1:]
        c, d = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
        def area(mid):
            tri = np.stack((a, mid, d), axis=-1).reshape(-1, 3)
            return _positive_area(tri).reshape(a.shape).mean(axis=1)
        self.positive_fraction = float(du @ ((area(b) + area(c)) / 2))

    def __call__(self, x, phi):
        """Evaluate the frozen score at broadcastable angles. No extrapolation."""
        x, phi = np.broadcast_arrays(np.asarray(x, float), np.asarray(phi, float))
        if not (((x >= self._xmin) & (x <= 1)).all() and np.isfinite(phi).all()):
            raise ValueError("Require finite directions inside the mapped band")
        u = 1 - self._law.cross_section(x, atom=self._atom) / self.band_area_A2
        i = np.searchsorted(self._u, u).clip(1, len(self._u)-1) - 1
        t = ((u - self._u[i]) / (self._u[i+1] - self._u[i])).clip(0, 1)
        s = self._s
        n = s.shape[1]
        v = (phi % (2*np.pi)) * (n / (2*np.pi))
        j, z = np.floor(v).astype(int) % n, v % 1
        k = (j+1) % n
        return ((1 - np.maximum(t, z)) * s[i, j] + np.minimum(t, z) * s[i+1, k]
                + np.maximum(t-z, 0) * s[i+1, j] + np.maximum(z-t, 0) * s[i, k])

    def audit(self, x, phi, outcomes, *, alpha=.05):
        """Bound a binary outcome probability conditional on the mapped band.

        Freeze the map and sample size first. Supply fresh independent draws
        from law.sample_angles(rng, atom, xmin), with the same azimuth origin
        as the table. Labels are 1, 0 or NaN (unresolved). Prescribed angles,
        adaptive stopping and reuse of training data invalidate coverage.

        The target equals the map fraction plus missed mass minus spurious
        mass. Bound both errors and the direct frequency simultaneously via
        six one-sided binomial tails, allowing every resolution of NaNs.
        Intervals cover sampling error only, conditional on this protocol.
        """
        pred = self(x, phi) > 0
        y = np.asarray(outcomes, float)
        if (y.ndim != 1 or not y.size or y.shape != pred.shape or not 0 < alpha < 1
                or not ((y == 1) | (y == 0) | np.isnan(y)).all()):
            raise ValueError("Require aligned binary labels or NaN and 0 < alpha < 1")
        n = len(y)

        def lower(k):
            return float(betaincinv(k, n-k+1, alpha/6)) if k else 0.

        def bounds(event, possible):
            return lower(np.count_nonzero(event)), 1 - lower(np.count_nonzero(~possible))

        direct = bounds(y == 1, y != 0)
        missed = bounds(~pred & (y == 1), ~pred & (y != 0))
        spurious = bounds(pred & (y == 0), pred & (y != 1))
        p = self.positive_fraction
        lo = max(direct[0], p + missed[0] - spurious[1])
        hi = min(direct[1], p + missed[1] - spurious[0])
        return dict(trials=n, positive=int((y == 1).sum()), unresolved=int(np.isnan(y).sum()),
                    missed=int((~pred & (y == 1)).sum()), spurious=int((pred & (y == 0)).sum()),
                    interval=(lo, hi) if lo <= hi else direct, inconsistent=lo > hi)
