"""Finite-field irradiation hypotheses. One clock per exposed carbon, independent of intent."""
from dataclasses import dataclass, replace
from itertools import combinations, product
from math import ceil

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra, shortest_path
from scipy.sparse.linalg import expm_multiply
from scipy.special import ndtr
from scipy.stats import poisson

from atomfab_gym.physics.interacting_si import category, scenario_channels
from atomfab_gym.physics.literature_rates import (
    DFT, EFFECTIVE_FWHM_A, EXCHANGE_60_BARN, FIT, event_sections, normal_flux,
)
from atomfab_gym.physics.probe import ScanningProbe
from atomfab_gym.physics.geometry import rotation

from .collision_response import local_cache, next_hit

OPEN = (False, False, False)


def _finite_fluence_bound(edges, rates, goal, fluence, ceiling):
    """Uniformize a relaxed control problem. See docs/stem-preservation.md."""
    dest, src = np.asarray(edges).T
    incoming, total = np.asarray(rates).T
    n = len(ceiling)
    clock = np.bincount(src, weights=total, minlength=n).max()
    mean = clock*fluence
    if not np.isfinite(mean):
        return ceiling
    # Give the controller the number of opportunities in advance. For
    # extremely large exposures, bound the uncomputed tail by the unlimited
    # solution. No truncation discards mass or favors a tighter certificate.
    last = int(min(2048, np.ceil(mean + 10*np.sqrt(mean) + 20)))
    weights = poisson.pmf(np.arange(last+1), mean)
    value = np.zeros(n)
    value[goal] = 1.
    bound = weights[0]*value
    for weight in weights[1:]:
        # Independent carbon intensities in [0,1]. Keep all profitable
        # edges at their peak simultaneously. Rivals at the same C remain.
        gain = np.maximum(incoming*value[dest] - total*value[src], 0.)
        value += np.bincount(src, weights=gain, minlength=n)/clock
        bound += weight*value
    return np.minimum(ceiling, bound + poisson.sf(last, mean)*ceiling)

# Radial projections of one relaxed Si31 PBE preparation. See docs/stem-calibration.md.
FIRST_SHELL_A = .18451651
SECOND_SHELL_A = .06182945


def projected_offsets(lattice, sites):
    """Two-shell superposition on ideal graphene, in specimen xy Å.

    A geometric sensitivity case only. This projects no out-of-plane information
    and supplies neither forces, reaction energies nor branch probabilities.
    """
    offsets = np.zeros((len(lattice.ids), 2))
    for site in sites:
        vectors = lattice.delta(lattice.positions-lattice.positions[site])[:, :2]
        r = np.linalg.norm(vectors, axis=1)
        for length, delta in ((lattice.bond, FIRST_SHELL_A),
                              (np.sqrt(3.)*lattice.bond, SECOND_SHELL_A)):
            mask = np.isclose(r, length)
            offsets[mask] += vectors[mask]*(delta/length)
    return offsets


def _escape_ratio(xy, leaving, arriving, profile):
    """Lower bound on target escape rate divided by one arrival rate.

    xy gives displacements from the incoming carbon to the outgoing carbons.
    A triangle surrounding the origin cancels the unknown focus in the
    weighted geometric mean of Gaussian flux ratios. See docs/stem-feedback.md.
    """
    widths = np.array([p.fwhm_A for _, p in profile])
    center = np.array([w for w, _ in profile])/widths**2
    best = np.zeros_like(widths)
    for triple in combinations(np.flatnonzero(leaving > 0), 3):
        ids = list(triple)
        points = xy[ids]
        system = np.vstack([points.T, np.ones(3)])
        if abs(np.linalg.det(system)) < 1.e-9:
            continue
        weights = np.linalg.solve(system, [0., 0., 1.])
        if weights.min() <= 1.e-10:
            continue
        radius2 = weights @ np.sum(points**2, axis=1)
        log_area = weights @ np.log(leaving[ids]/(arriving*weights))
        ratio = np.exp(log_area - 4*np.log(2)*radius2/widths**2)
        best = np.maximum(best, ratio)
    # Each bound increases with width. Moving away from the arrival site
    # shifts relative intensity to wider components, so center is conservative.
    return float(best @ (center / center.sum()))


@dataclass(frozen=True)
class STEMScenario:
    """A single, persistent sensitivity case. None restricts the model to isolated Si.

    The interaction grid is hypothetical. At multiply owned C, a stress case may route
    the exchange window to a competing outcome instead, conserving its entire mass.
    An optional axis selects the most aligned owner as a limiting branch allocation.
    Neither the grid nor these extremes have measured probabilities.
    """

    fwhm_A: float = EFFECTIVE_FWHM_A
    thresholds: str = "fit"
    interaction: str | None = None
    shared: str = "exchange"
    owner_axis: tuple | None = None
    offset_A: tuple = (0., 0.)       # initial image translation of the sheet
    drift_A_s: tuple = (0., 0.)      # sheet motion in the instrument frame
    pointing_std_A: float = 0.       # independent per-coordinate error per pulse
    settle_s: float = 0.             # blanked delay before each pulse
    blank_delay_s: float = 0.        # additional beam-on time after a pulse
    field_scale: float = 1.         # actual Å per nominal image/command Å
    rotation_deg: float = 0.        # around field center, clockwise in image axes
    surround: bool = False          # continue the carbon texture beyond the modeled sites
    core_halo_A: tuple | None = None  # alternative pulse profile at fixed peak and current
    pbe_projection: bool = False    # opt-in projected geometry, same reaction law
    loss_image: str | None = None   # optional frozen detector image hypothesis after C loss
    scan_blur_A: float = 0.        # extra Gaussian FWHM in scan contrast only
    scan_fraction: float = 1.      # fraction of modeled counts retained in images
    exchange_reference: str | None = None  # 60 keV sensitivity case, fitted loss retained
    scan_halo: tuple | None = None  # fraction of image signal, total Gaussian FWHM in Å
    scan_background_Hz: float = 0.  # uniform independent counts per live second
    drift_changes: tuple = ()  # (elapsed s, new vx, new vy) in instrument Å/s

    def __post_init__(self):
        if self.thresholds not in ("fit", "dft"):
            raise ValueError("Use fit or dft thresholds")
        if self.exchange_reference is not None and (
                self.thresholds != "fit" or self.exchange_reference not in EXCHANGE_60_BARN):
            raise ValueError("Use a known exchange_reference with the fitted loss threshold")
        if self.interaction not in (None, "nominal", "favorable", "conservative"):
            raise ValueError("Unknown interaction sensitivity case")
        if self.shared not in ("exchange", "return", "reconstruction", "damage", "unresolved"):
            raise ValueError("Unknown shared-carbon branch")
        if (self.shared != "exchange" or self.owner_axis is not None) and self.interaction is None:
            raise ValueError("Shared-carbon alternatives require an explicit interaction scenario")
        if self.owner_axis is not None and self.shared != "exchange":
            raise ValueError("Owner allocation requires the exchange branch")
        for key in ("offset_A", "drift_A_s", "owner_axis"):
            xy = getattr(self, key)
            if xy is not None or key != "owner_axis":
                if np.shape(xy) != (2,) or not np.isfinite(xy).all():
                    raise ValueError(f"Expected a finite xy pair for {key}")
                object.__setattr__(self, key, tuple(map(float, xy)))
        if self.owner_axis == (0., 0.):
            raise ValueError("The owner axis must be nonzero")
        changes = np.asarray(self.drift_changes, float)
        if changes.shape != (0,) and (
                changes.ndim != 2 or changes.shape[1] != 3 or not len(changes)
                or not np.isfinite(changes).all() or changes[0, 0] <= 0
                or np.any(np.diff(changes[:, 0]) <= 0)):
            raise ValueError("Expected (time_s, vx_A_s, vy_A_s) at increasing positive times")
        object.__setattr__(self, "drift_changes", tuple(map(tuple, changes.tolist())))
        if (not np.isfinite([self.field_scale, self.rotation_deg]).all()
                or self.field_scale <= 0 or type(self.surround) is not bool):
            raise ValueError("Specify positive field scale, finite rotation and boolean surround")
        if type(self.pbe_projection) is not bool:
            raise ValueError("Choose whether to use the PBE projection hypothesis")
        if self.loss_image not in (None, "vacancy", "contracted"):
            raise ValueError("Use None, 'vacancy' or 'contracted' for loss_image")
        if (not np.isfinite([self.scan_blur_A, self.scan_fraction]).all()
                or self.scan_blur_A < 0 or not 0 < self.scan_fraction <= 1):
            raise ValueError("Use nonnegative scan blur and a scan fraction in (0, 1]")
        if self.scan_halo is not None:
            if (np.shape(self.scan_halo) != (2,) or not np.isfinite(self.scan_halo).all()
                    or not 0 < self.scan_halo[0] < 1 or self.scan_halo[1] <= self.scan_blur_A):
                raise ValueError("Expected a halo fraction in (0, 1) and a broader image FWHM in Å")
            object.__setattr__(self, "scan_halo", tuple(map(float, self.scan_halo)))
        if not np.isfinite(self.scan_background_Hz) or self.scan_background_Hz < 0:
            raise ValueError("Expected a nonnegative scan background count rate in Hz")
        if self.core_halo_A is not None:
            if (np.shape(self.core_halo_A) != (2,) or not np.isfinite(self.core_halo_A).all()
                    or not 0 < self.core_halo_A[0] < self.fwhm_A < self.core_halo_A[1]):
                raise ValueError("Core and halo widths must bracket the effective FWHM")
            object.__setattr__(self, "core_halo_A", tuple(map(float, self.core_halo_A)))
        if (not np.isfinite([self.fwhm_A, self.pointing_std_A, self.blank_delay_s, self.settle_s]).all()
                or self.fwhm_A <= 0 or min(self.pointing_std_A, self.blank_delay_s, self.settle_s) < 0):
            raise ValueError("Invalid width, pointing error or blanking delay")


@dataclass(frozen=True)
class Mark:
    site: int
    kind: str
    origin: int | None = None


class PulseTrace:
    """Accumulate detector means over successive structural intervals.

    The count trigger sees neither event marks nor segment boundaries. Counts
    after the first trigger are discarded. The readout RNG must be independent
    of all jump, position and image streams.
    """

    def __init__(self, monitor, request_s, delay_s, detector_areas, rng):
        self.monitor, self.rng = monitor, rng
        self.detector = detector_areas
        self.ends = monitor.sample_times(request_s)
        self.means = np.zeros(len(self.ends))
        self.counts = []
        self.delay_s = delay_s
        self.deadline = request_s + delay_s
        self.trigger_s = None

    def integrate(self, start, end, rate):
        if self.trigger_s is not None or len(self.counts) == len(self.ends):
            return
        lo = len(self.counts)
        hi = int(np.searchsorted(self.ends, end, side="right"))
        # At most one more window can be partly occupied. Integrate only
        # its overlap so an exchange midway through a reading has no timestamp
        # in the readout. Radiation during a readout gap still drives changes.
        window = slice(lo, hi+1)
        stops = self.ends[window]
        starts = stops - self.monitor.integration_s
        left = np.maximum(start, starts)
        live = np.maximum(0., np.minimum(end, stops) - left)
        if callable(rate):
            if not live.any():
                return
            # Two Gauss points per overlap. Freezing the signal at the jump
            # clock's coarser drift slices can itself create false triggers.
            mid = left + live/2
            delta = live/np.sqrt(12)
            rate = rate(np.stack([mid-delta, mid+delta])).mean(axis=0)
        self.means[window] += (rate + self.monitor.background_Hz)*live
        if hi <= lo:
            return
        self.counts.extend(self.rng.poisson(self.means[lo:hi]).tolist())
        index = self.monitor.trigger_index(self.counts)
        if index is not None:
            self.trigger_s = float(self.ends[index])
            self.deadline = self.trigger_s + self.delay_s
            del self.counts[index+1:]


class _Raster:
    """Row-major scan. Integrate the Gaussian over each pixel's rectangular area.

    The fluence up to any pixel is separable into completed rows and a partial
    line. Use this integral to skip directly to the next change of state.
    """

    def __init__(self, camera, positions, box):
        self.rows, self.cols = camera.pixels
        self.dt = camera.pixel_dwell_s
        self.sigma = camera.fwhm_A / np.sqrt(8*np.log(2))
        self.scale = camera.electron_rate*camera.duration_s/np.prod(box[:2])
        self.positions = positions
        self.x = np.linspace(0, box[0], self.cols+1)
        self.y = np.linspace(0, box[1], self.rows+1)

    def _cdf(self, edges, centers):
        return ndtr((edges - centers[:, None])/self.sigma)

    def fluence(self, t, sites=slice(None)):
        """Integrated local fluence through t seconds, including fractional pixels."""
        p = min(t/self.dt, self.rows*self.cols)
        row, col = divmod(int(p), self.cols)
        # Evaluate only the required edges. A hit search needs just the
        # reactive columns, independent of the native camera resolution.
        x0, x1, xl, xr = self._cdf(self.x[[0, -1, col, col+1]], self.positions[sites, 0]).T
        y0, yl, yr = self._cdf(self.y[[0, row, min(row+1, self.rows)]], self.positions[sites, 1]).T
        integral = (yl-y0)*(x1-x0)
        if row < self.rows:
            x = xl + (p-int(p))*(xr-xl)
            integral += (yr-yl)*(x-x0)
        return self.scale*integral

    def hit(self, areas, sites, start, end, rng, *, threshold=None):
        base = self.fluence(start, sites)

        def hazard(t):
            return areas @ (self.fluence(t, sites) - base)

        if threshold is None:
            threshold = rng.exponential()
        if threshold >= hazard(end):
            return end - start, None
        # The cumulative hazard is linear inside each pixel.
        lo, hi = int(start/self.dt), ceil(end/self.dt)
        while hi - lo > 1:
            mid = (lo+hi)//2
            if hazard(mid*self.dt) <= threshold:
                lo = mid
            else:
                hi = mid
        left, right = max(start, lo*self.dt), min(end, hi*self.dt)
        # Use this pixel's own intensity for the mark. Subtracting two large
        # cumulative fluences loses small branches in the probe tails.
        row, col = divmod(lo, self.cols)
        xl, xr = self._cdf(self.x[col:col+2], self.positions[sites, 0]).T
        yl, yr = self._cdf(self.y[row:row+2], self.positions[sites, 1]).T
        mass = self.scale*areas*(xr-xl)*(yr-yl)
        offset = np.clip((threshold-hazard(left))*self.dt/mass.sum(), 0., right-left)
        return left-start + offset, int(rng.choice(len(mass), p=mass/mass.sum()))

    def fractions(self, start, end):
        p = np.arange(self.rows*self.cols).reshape(self.rows, self.cols)
        return np.clip(end/self.dt-p, 0., 1.) - np.clip(start/self.dt-p, 0., 1.)

    def accumulate(self, image, columns, weights, start, end):
        """Sum expected native counts into detector bins over one intact interval.

        Completed lines telescope at bin edges. At most two native lines
        need separate integration, even for a change within a pixel.
        """
        size = self.rows // image.shape[0]
        x, y = columns[:, 0], columns[:, 1]
        edges = self._cdf(self.x[::size], x)
        areas = self.scale * weights
        r0, c0 = divmod(min(start/self.dt, self.rows*self.cols), self.cols)
        r1, c1 = divmod(min(end/self.dt, self.rows*self.cols), self.cols)
        r0, r1 = int(r0), int(r1)

        def cut(c):
            if c == self.cols:
                return edges[:, -1:]
            i = int(c)
            pair = self._cdf(self.x[i:i+2], x)
            return pair[:, :1] + (c-i)*(pair[:, 1:]-pair[:, :1])

        def partial(row, left, right):
            lo, hi = self._cdf(self.y[row:row+2], y).T
            dx = np.diff(np.clip(edges, cut(left), cut(right)), axis=1)
            image[row//size] += (areas*(hi-lo)) @ dx

        if r0 == r1:
            if c1 > c0:
                partial(r0, c0, c1)
            return
        if c0:
            partial(r0, c0, self.cols)
            r0 += 1
        if c1:
            partial(r1, 0., c1)
        if r1 > r0:
            lo, hi = r0//size, (r1-1)//size + 1
            rows = np.clip(np.arange(lo, hi+1)*size, r0, r1)
            dy = np.diff(self._cdf(self.y[rows], y), axis=1)
            image[lo:hi] += (dy.T * areas) @ np.diff(edges, axis=1)


class STEMResponse:
    """Continuous-time jump process, recomputed after every exchange.

    The specimen is a registered, flat field. Use open neighbors even when the
    design was drawn on a torus. Only C adjacent to Si has modeled cross sections.
    """

    def __init__(self, lattice, scenario, beam_keV, current_pA, *, scan_order="interleaved",
                 raster_bin=None):
        if scan_order not in ("interleaved", "raster"):
            raise ValueError("Use interleaved or raster scanning")
        self.scan_order = scan_order
        if raster_bin is not None and (scan_order != "raster" or type(raster_bin) is not int
                                      or raster_bin < 1):
            raise ValueError("Use a positive integer raster_bin with raster scanning")
        self.raster_bin = raster_bin
        if any(lattice.pbc):
            raise ValueError("Use a finite field without periodic images")
        if not 55 <= beam_keV <= 60 or not np.isfinite(current_pA) or current_pA <= 0:
            raise ValueError("Require 55–60 keV and a positive current in pA")
        self.lattice, self.scenario = lattice, scenario
        self.beam_keV = beam_keV
        self.box = lattice.box.copy()
        self.box[:2] *= scenario.field_scale
        self._rotation = rotation(scenario.rotation_deg)
        self.probe = ScanningProbe(current_pA=current_pA, fwhm_A=scenario.fwhm_A)
        self._profile = ((1., self.probe),)
        if scenario.core_halo_A is not None:
            core, halo = scenario.core_halo_A
            # Match the centered density and integral of the original Gaussian.
            share = (scenario.fwhm_A**-2 - halo**-2)/(core**-2 - halo**-2)
            self._profile = ((share, replace(self.probe, fwhm_A=core)),
                             (1-share, replace(self.probe, fwhm_A=halo)))
        self.sections = event_sections(beam_keV, thresholds=FIT if scenario.thresholds == "fit" else DFT)
        if scenario.exchange_reference is not None:
            if beam_keV != 60.:
                raise ValueError("Exchange reference alternatives require exactly 60 keV")
            # Reduce only productive exchange. The rest of the original
            # window returns silently. Count the knock-on window once.
            self.sections[0] = EXCHANGE_60_BARN[scenario.exchange_reference] * 1e-8
        self._channels = local_cache(self._channels, 128)
        self._offsets = local_cache(self._offsets, 128)

    def image_shape(self, camera):
        """Detector readout shape after optional summation of native pixels."""
        size = self.raster_bin or 1
        if any(n % size for n in camera.pixels):
            raise ValueError("raster_bin must divide both camera dimensions")
        sc = self.scenario
        if sc.scan_halo and sc.scan_halo[1] <= np.hypot(camera.fwhm_A, sc.scan_blur_A):
            raise ValueError("Image halo must be broader than the blurred camera core")
        return tuple(n//size for n in camera.pixels)

    def _offsets(self, sites):
        return projected_offsets(self.lattice, sites) @ self._rotation.T

    def _channels(self, sites):
        """Return a list of marks and their exclusive cross sections in Å²."""
        lat, sc = self.lattice, self.scenario
        if not 1 <= len(sites) <= 3 or len(set(sites)) != len(sites) or any(
                i < 0 or i >= len(lat.ids) or len(lat.neighbors[i]) != 3 for i in sites):
            raise ValueError("Expected one to three distinct interior Si sites")
        if len(sites) > 1 and sc.interaction is None:
            raise ValueError("Multi-Si requires explicit uncalibrated interaction scenarios")
        # Distances are only used to separate categories within four bonds.
        distances = None
        if len(sites) > 1:
            distances = shortest_path(lat.topology, directed=False, unweighted=True,
                                      indices=list(sites), method="D")[:, list(sites)]
        owners = {}
        for i, origin in enumerate(sites):
            for c in lat.neighbors[origin]:
                if c not in sites:
                    owners.setdefault(int(c), []).append(i)
        marks, areas = [], []
        for carbon, indices in sorted(owners.items()):
            sections = self.sections
            if distances is not None:
                kind = category(distances, np.isin(np.arange(len(sites)), indices))
                sections = scenario_channels(sections, sc.interaction, kind)
            exchange, loss = sections
            marks.append(Mark(carbon, "knock-on"))
            areas.append(loss)
            if len(indices) > 1 and sc.shared != "exchange":
                # Returns thin the process: under renewal they need no explicit draw.
                if sc.shared != "return":
                    marks.append(Mark(carbon, sc.shared))
                    areas.append(exchange)
                continue
            candidates = np.array([sites[i] for i in indices])
            if len(indices) > 1 and sc.owner_axis is not None:
                vectors = lat.positions[candidates, :2] - lat.positions[carbon, :2]
                score = vectors @ sc.owner_axis
                candidates = candidates[np.isclose(score, score.max(), rtol=1e-12, atol=0.)]
            for origin in candidates:
                marks.append(Mark(carbon, "exchange", int(origin)))
                areas.append(exchange / len(candidates))
        return tuple(marks), np.asarray(areas), np.array([m.site for m in marks], int)

    def rates(self, sites, flux):
        """Cause-specific rates in s⁻¹ from incident electrons/(Å² s) at each site."""
        marks, areas, indices = self._channels(tuple(sorted(sites)))
        return marks, areas * flux[indices]

    def translate(self, time, sites=(), *, vacancy=None):
        """Projected column coordinates. A vacancy retains a zero-weight index.

        In the contracted sensitivity case each neighboring Si shares one
        vacant site equally. Its projected center is the centroid of its
        own site and 1/n of the lost carbon's site. No dynamics are inferred.
        """
        sc = self.scenario
        pos = self.lattice.positions.copy()
        if sc.rotation_deg or sc.field_scale != 1:
            pos[:, :2] = (pos[:, :2]-self.lattice.box[:2]/2) @ self._rotation.T + self.box[:2]/2
        velocity = np.asarray(sc.drift_A_s)
        pos[:, :2] += sc.offset_A + velocity * time
        for at, vx, vy in sc.drift_changes:
            if time <= at:
                break
            updated = np.array([vx, vy])
            pos[:, :2] += (updated-velocity)*(time-at)
            velocity = updated
        if sc.pbe_projection and len(sites):
            pos[:, :2] += self._offsets(tuple(sorted(sites)))
        if vacancy is not None:
            if (sc.loss_image is None or isinstance(vacancy, bool)
                    or not isinstance(vacancy, (int, np.integer))
                    or not 0 <= vacancy < len(pos) or vacancy in sites):
                raise ValueError("An explicit product hypothesis and missing carbon are required")
            owners = [i for i in sites if i in self.lattice.neighbors[vacancy]]
            if not owners:
                raise ValueError("The missing carbon must have a neighboring Si")
            if sc.loss_image == "contracted":
                # Use the reference sites. The intact projection, if enabled,
                # must not shift these same Si columns a second time.
                base = self.translate(time)
                pos[owners] = base[owners] + (base[vacancy]-base[owners])/(1+len(owners))
        return pos

    def pulse_flux(self, positions, focus):
        """At-site electrons/(Å² s) for a pulse at physical xy Å in the scan frame."""
        z = self.box[2]/2
        return sum(share*normal_flux(probe, positions, np.r_[focus, z], self.box, OPEN)
                   for share, probe in self._profile)

    def preservation_limits(self, goal, *, preserve_si=(), protected=(), peak_fluence_e_A2=None):
        """Offline bounds for one moving Si under any adaptive beam policy.

        Keyed by initial mobile site. The other Si must never leave their
        specified sites. The oracle can illuminate each carbon separately
        and stop at every jump. Even then, marks at that carbon compete.
        Ratios are lower bounds on event probability divided by success
        probability, conditional on a positive chance of success. Unsupported
        paths have zero upper bound and undefined ratios. Optionally bound
        the time integral of the maximum instantaneous flux over the field
        (including scans), in electrons/Å². next_site always refers to the
        unlimited exposure relaxation. See docs/stem-preservation.md.
        """
        if peak_fluence_e_A2 is not None and (not np.isfinite(peak_fluence_e_A2)
                                             or peak_fluence_e_A2 < 0):
            raise ValueError("Expected a nonnegative finite peak fluence in electrons/Å²")
        lat = self.lattice
        fixed, blocked = tuple(preserve_si), tuple(protected)
        sites = (goal,) + fixed + blocked
        if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                or i < 0 or i >= len(lat.ids) for i in sites) or len(set(sites)) != len(sites)):
            raise ValueError("Use distinct in-range goal, preserved Si and protected C sites")
        self._channels(tuple(sorted((goal,) + fixed)))  # validate target and scenario
        region = {i for i, row in enumerate(lat.neighbors)
                  if len(row) == 3 and i not in fixed and i not in blocked}
        edges, costs, rates = [], [], []
        for i in sorted(region - {goal}):
            marks, areas, _ = self._channels(tuple(sorted((i,) + fixed)))
            for move, area in zip(marks, areas):
                if move.origin != i or move.site not in region or area <= 0:
                    continue
                rivals = [(m, a) for m, a in zip(marks, areas)
                          if m.site == move.site and m != move]
                risk = np.array([sum(a for _, a in rivals),
                                 sum(a for m, a in rivals if m.origin in fixed),
                                 sum(a for m, a in rivals if m.kind == "knock-on")])
                # Reverse edges so one search covers every possible start.
                edges.append((move.site, i))
                costs.append(np.log1p(risk/area))
                rates.append((area, area + risk[0]))
        result = {i: dict(success_upper=0., next_site=None, departure_per_success=None,
                          knock_on_per_success=None) for i in sorted(region)}
        result[goal].update(success_upper=1., departure_per_success=0., knock_on_per_success=0.)
        if not edges:
            return result
        shape = (len(lat.ids),)*2
        # Keep explicit zero-cost edges, including moves without shared owners.
        graphs = [coo_matrix((w, tuple(zip(*edges))), shape=shape).tocsr() for w in np.array(costs).T]
        total, successor = dijkstra(graphs[0], indices=goal, return_predecessors=True)
        depart, knock = (dijkstra(g, indices=goal) for g in graphs[1:])
        ceiling = np.exp(-total)
        if peak_fluence_e_A2 is not None:
            ceiling = _finite_fluence_bound(edges, rates, goal, peak_fluence_e_A2, ceiling)
        for i in region - {goal}:
            if np.isfinite(total[i]):
                result[i].update(success_upper=float(ceiling[i]), next_site=int(successor[i]),
                                 departure_per_success=float(np.expm1(depart[i])),
                                 knock_on_per_success=float(np.expm1(knock[i])))
        return result

    def open_loop_bound(self, target, live_s):
        """Upper bound on exact target occupancy starting outside the target.

        Applies to any preselected pulse schedule within the given live seconds
        under this hypothesis. It excludes scan exposures, observation-dependent
        stopping or steering, and conditioning on survival. All exits count
        against occupancy. This is a model diagnostic, not a physical guarantee.
        """
        if not np.isfinite(live_s) or live_s < 0:
            raise ValueError("Specify a nonnegative live time")
        target = tuple(sorted(target))
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in target):
            raise ValueError("Expected integer target sites")
        lat = self.lattice
        _, area, ids = self._channels(target)
        leaving = np.bincount(ids, weights=area, minlength=len(lat.ids))
        active = np.flatnonzero(leaving > 0)

        def columns(sites):
            pos = lat.positions[:, :2]
            if self.scenario.pbe_projection:
                pos = pos + projected_offsets(lat, sites)
            return pos

        out = columns(target)[active]
        peak, ratio = 0., np.inf
        # Every possible one-jump predecessor lacks exactly one target site.
        for c in target:
            for origin in lat.neighbors[c]:
                if origin in target or len(lat.neighbors[origin]) != 3:
                    continue
                before = tuple(sorted((set(target)-{c}) | {int(origin)}))
                marks, areas, _ = self._channels(before)
                incoming = sum(a for mark, a in zip(marks, areas)
                               if mark.kind == "exchange" and mark.site == c and mark.origin == origin)
                if incoming > 0:
                    peak = max(peak, incoming)
                    xy = out - columns(before)[c]
                    ratio = min(ratio, _escape_ratio(xy, leaving[active], incoming, self._profile))
        if not peak:
            return dict(probability=0., asymptote=0., max_inflow_per_s=0.)
        peak *= self.pulse_flux(lat.positions[:1], lat.positions[0, :2])[0]
        limit = 1./(1.+ratio)
        return dict(probability=float(-limit*np.expm1(-peak*live_s/limit)),
                    asymptote=limit, max_inflow_per_s=float(peak))

    def _check_pulse(self, focus_A, live_s, *, moving=False):
        if self.scenario.pointing_std_A or (not moving and (
                self.scenario.drift_A_s != (0., 0.) or self.scenario.drift_changes)):
            raise ValueError("Require a static specimen and a known focus")
        if (np.shape(focus_A) != (2,) or not np.isfinite(focus_A).all()
                or not np.isfinite(live_s) or live_s < 0):
            raise ValueError("Expected a finite physical focus and nonnegative live seconds")

    def isolated_endpoint(self, initial_site, focus_A, live_s, *, start_s=None):
        """Single-Si endpoint law for a fixed physical focus and live time.

        This is an offline diagnostic given an independently specified start.
        It includes all hops and keeps knock-on and field exits separate.
        It neither conditions on observations nor simulates an image.
        The default requires a stationary specimen. Supply absolute start_s
        to propagate a known moving specimen in chronological order. The
        forward equation is exact within each frozen midpoint pose of expose().
        """
        lat = self.lattice
        self._check_pulse(focus_A, live_s, moving=start_s is not None)
        if start_s is None:
            start_s = 0.
        if not np.isfinite(start_s) or start_s < 0:
            raise ValueError("Expected nonnegative start time in seconds")
        n = len(lat.ids)
        interior = np.diff(lat.topology.indptr) == 3
        if (isinstance(initial_site, bool) or not isinstance(initial_site, (int, np.integer))
                or not 0 <= initial_site < n or not interior[initial_site]):
            raise ValueError("Specify one interior initial site")
        # Each column is one possible Si site. A jump to a boundary carbon
        # enters the exit sink. The other sink receives all knock-on channels.
        origin, carbon = lat.topology.nonzero()
        inside = interior[origin]
        i, j = origin[inside], carbon[inside]
        rows = np.r_[np.where(interior[j], j, n), np.full(len(i), n+1), i]
        columns = np.tile(i, 3)
        end = np.zeros(n+2)
        end[initial_site] = 1.
        for left, right, mid, _ in self._intervals(start_s, live_s, self._profile[0][1].fwhm_A):
            xy = self.translate(mid)
            if self.scenario.pbe_projection:
                # With one Si each active C receives just the first-shell shift.
                carbon_xy = xy[j]+(xy[j]-xy[i])*(FIRST_SHELL_A/lat.bond)
                flux = self.pulse_flux(carbon_xy, focus_A)
            else:
                flux = self.pulse_flux(xy, focus_A)[j]
            jump, loss = self.sections[:, None]*flux
            generator = coo_matrix((np.r_[jump, loss, -jump-loss], (rows, columns)),
                                   shape=(n+2, n+2)).tocsr()
            end = expm_multiply(generator*(right-left), end)
        return dict(sites=end[:n], edge=float(end[n]), knock_on=float(end[n+1]))

    def pulse_distribution(self, sites, focus_A, live_s, *, preserve_si=(),
                           tolerance=1e-6, max_states=256):
        """Bound final probabilities for one stationary pulse on one to three Si.

        Supply a hypothesized start, physical xy in Å and actual beam-on
        seconds. No access to a Gym episode is needed. The forward equation
        uses the same marks as expose(). Stop a path at its first exit,
        unsupported change or exchange away from a specified spectator.
        Each returned intact occupancy and sink probability is a lower
        bound up to roundoff. Add 'omitted' once to bound any union from
        above. The state cap can leave more than tolerance omitted.
        """
        self._check_pulse(focus_A, live_s)
        if (not np.isfinite(tolerance) or not 0 < tolerance < 1
                or type(max_states) is not int or max_states < 1):
            raise ValueError("Require tolerance in (0, 1) and a positive integer max_states")
        sites, preserve_si = tuple(sites), tuple(preserve_si)
        if (any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                for i in sites + preserve_si)
                or not set(preserve_si).issubset(sites)
                or len(set(preserve_si)) != len(preserve_si)):
            raise ValueError("Use integer sites and distinct initially occupied spectators")
        start = tuple(sorted(map(int, sites)))
        self._channels(start)  # validate even for zero live time
        constant = None
        if not self.scenario.pbe_projection:
            constant = self.pulse_flux(self.translate(0.), focus_A)

        def transitions(state):
            flux = constant
            if flux is None:
                flux = self.pulse_flux(self.translate(0., state), focus_A)
            marks, rates = self.rates(state, flux)
            for mark, rate in zip(marks, rates):
                if not rate:
                    continue
                if mark.kind != "exchange":
                    dest = mark.kind.replace("-", "_")
                elif mark.origin in preserve_si:
                    dest = "departed"
                elif len(self.lattice.neighbors[mark.site]) != 3:
                    dest = "edge"
                else:
                    dest = tuple(sorted((set(state) - {mark.origin}) | {mark.site}))
                yield dest, rate

        # Finite state projection. Track every first crossing of the current
        # boundary in its own absorbing bin. Expand the largest flows and
        # solve again from the original start, allowing returns to the set.
        sinks = ("edge", "knock_on", "damage", "reconstruction", "unresolved", "departed")
        included = {}
        expand = [start]
        while True:
            for state in expand:
                included[state] = list(transitions(state))
            indices = {s: i for i, s in enumerate((*included, *sinks))}
            rows, cols, data = [], [], []
            for i, edges in enumerate(included.values()):
                for dest, rate in edges:
                    rows.append(indices.setdefault(dest, len(indices)))
                    cols.append(i)
                    data.append(rate)
            n = len(indices)
            jump = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsc()
            generator = jump - diags(np.asarray(jump.sum(axis=0)).ravel())
            initial = np.zeros(n)
            initial[0] = 1.
            prob = expm_multiply(generator*live_s, initial)
            frontier = [(float(prob[j]), s) for s, j in indices.items()
                        if j >= len(included) + len(sinks) and prob[j] > 0.]
            omitted = sum(p for p, _ in frontier)
            if omitted <= tolerance or len(included) >= max_states:
                return dict(intact={s: float(prob[indices[s]]) for s in included},
                            omitted=omitted, **{k: float(prob[indices[k]]) for k in sinks})
            expand = []
            remaining = omitted
            for mass, state in sorted(frontier, reverse=True):
                expand.append(state)
                remaining -= mass
                if remaining <= tolerance/2 or len(included)+len(expand) == max_states:
                    break

    def _surround(self, positions, camera):
        """Fill only the detector background with carbon. There are no periodic Si."""
        if not self.scenario.surround:
            return positions
        pad = (2*self._profile[-1][1].fwhm_A if camera is None else
               2*camera.fwhm_A + 2*max(self.box[:2]/camera.pixels[::-1]))
        lengths = self.lattice.box[:2]
        corners = np.array(list(product(*zip([-pad]*2, self.box[:2]+pad))))
        # Find integer translations that overlap this scan even under drift.
        origin = positions[0, :2] - self.lattice.positions[0, :2] @ self._rotation.T
        offsets = np.floor((corners-origin) @ self._rotation / lengths).astype(int)
        blocks = [positions]
        for shift in product(*(range(a, b+1) for a, b in zip(offsets.min(0), offsets.max(0)))):
            if shift == (0, 0):
                continue
            copy = positions + np.r_[(lengths*shift) @ self._rotation.T, 0.]
            inside = (copy[:, :2] >= -pad) & (copy[:, :2] <= self.box[:2]+pad)
            blocks.append(copy[inside.all(axis=1)])
        return np.vstack(blocks)

    def _moving_signal(self, positions, sites, focus, detector, midpoint, vacancy, velocity):
        """Parked ADF counts/s at readout times under continuous specimen drift."""
        weights = np.full(len(positions), detector[0])
        weights[list(sites)] = detector[1]
        if vacancy is not None:
            weights[vacancy] = 0.
        velocity = np.r_[velocity, 0.]

        def rate(times):
            # Limit the working set even for long commands or large fields.
            values = np.empty(times.size)
            block = max(1, 16384 // len(positions))
            for k in range(0, len(values), block):
                dt = times.ravel()[k:k+block] - midpoint
                moved = positions + dt[:, None, None]*velocity
                flux = self.pulse_flux(moved.reshape(-1, 3), focus)
                values[k:k+block] = flux.reshape(len(dt), -1) @ weights
            return values.reshape(times.shape)
        return rate

    def _intervals(self, start, duration, width):
        """Split at velocity changes before applying the spatial error limit."""
        left, count, velocity = 0., 0, self.scenario.drift_A_s
        for at, vx, vy in (*self.scenario.drift_changes, (np.inf, 0., 0.)):
            right = duration if at >= start+duration else at-start
            if right > left:
                span = right-left
                slices = max(1, ceil(np.linalg.norm(velocity)*span/(.1*width)))
                count += slices
                if count > 1024:
                    raise ValueError("Drift exceeds the supported time resolution")
                for i in range(slices):
                    t, end = left+span*i/slices, left+span*(i+1)/slices
                    yield t, end, start+(t+end)/2, velocity
                left = right
            if right >= duration:
                break
            velocity = (vx, vy)

    def sample_raster(self, sites, camera, rng, *, start=0., passes=1, first=None,
                      fluence=None, vacancy=None):
        """Dose-matched raster experiment with optional offline rare-event sampling.

        Split the camera's total dwell into equal forward scans. With first=None
        use ordinary sampling. Use first="none" for no change, or a supported
        first mark kind (e.g. "knock-on", "exchange") for a weighted stratum.
        Mean weight estimates the probability of that stratum. For conditional
        means divide the weighted sum by the sum of weights. Include censored
        draws when estimating probability mass. Subsequent changes are ordinary.

        expected contains Poisson means by pass, or None on loss of support.
        Sample counts separately before presenting images to a controller.
        Sites, event times, marks, weights and means are evaluation data only.
        As with expose(), fluence accumulates the supported exposure and
        vacancy requests an already frozen product. Never stratify the latter.
        """
        if self.scan_order != "raster" or type(passes) is not int or passes < 1:
            raise ValueError("Use raster acquisition with a positive integer number of passes")
        if not np.isfinite(start) or start < 0:
            raise ValueError("Expected nonnegative start time in seconds")
        if first is not None and (not isinstance(first, str) or vacancy is not None):
            raise ValueError("Stratification requires an intact start and a first mark name")
        sites = tuple(sorted(sites))
        marks, areas, indices = self._channels(sites)
        camera = replace(camera, pixel_dwell_s=camera.pixel_dwell_s/passes)
        duration = camera.duration_s
        detector = camera.cross_sections(self.beam_keV, np.array([12., 28.085]), np.array([6, 14]))
        self.image_shape(camera)
        weight, draw = 1., None
        if first is not None:
            selected = np.array([mark.kind == first for mark in marks])
            # Integrate the selected clock along the unchanged specimen.
            # Other channels contribute a survival factor up to the first hit.
            rates = areas if first == "none" else areas*selected
            total = 0.
            for k in range(passes):
                for t, end, mid, _ in self._intervals(start+k*duration, duration, camera.fwhm_A):
                    scan = _Raster(camera, self.translate(mid, sites), self.box)
                    total += rates @ (scan.fluence(end, indices)-scan.fluence(t, indices))
            if first == "none":
                weight = np.exp(-total)

                def draw(scan, t, end):
                    return end-t, None
            else:
                if not total > 0:
                    raise ValueError("No supported first-event mass for this kind and preparation")
                weight = -np.expm1(-total)
                threshold = -np.log1p(-rng.random()*weight)

                def draw(scan, t, end):
                    nonlocal weight, threshold
                    wait, index = scan.hit(rates, indices, t, end, rng, threshold=threshold)
                    stop = end if index is None else t+wait
                    fluence = scan.fluence(stop, indices)-scan.fluence(t, indices)
                    weight *= np.exp(-((areas-rates) @ fluence))
                    threshold = max(0., threshold-rates @ fluence)
                    return wait, index

        frames, events = [], []
        for k in range(passes):
            sites, changes, image, reason = self._expose(
                sites, start+k*duration, duration, rng, camera=camera, detector_areas=detector,
                vacancy=vacancy, fluence=fluence, first_draw=None if events else draw)
            events.extend(changes)
            if reason is not None:
                break
            if changes and changes[-1][1].kind == "knock-on":
                vacancy = changes[-1][1].site
            frames.append(image)
        if first not in (None, "none") and (not events or events[0][1].kind != first):
            raise ArithmeticError("First-event sampling lost numerical precision")
        return dict(weight=float(weight), expected=np.stack(frames) if reason is None else None,
                    events=tuple(events), reason=reason, last_intact=sites)

    def expose(self, sites, start, duration, rng, *, focus=None, camera=None,
               detector_areas=None, max_changes=128, fluence=None, trace=None, vacancy=None):
        """Advance one dwell or scan, optionally monitoring a stationary focus.

        Freeze the lattice pose per drift substep. Conditional on that approximation,
        exponential races include every hop, even reversals. On loss of support
        return the last intact state and censor the remainder, including the image.
        An optional site array accumulates electrons/Å² up to the support boundary.
        A PulseTrace may shorten a pulse only after a completed detector
        reading and blanking delay. Its deadline includes any such delay.
        With loss_image enabled, keep a frozen product for the remainder
        of the exposure and subsequent scans only. The last mark identifies
        the missing C. The returned sites are its pre-loss Si references.
        """
        return self._expose(sites, start, duration, rng, focus=focus, camera=camera,
                            detector_areas=detector_areas, max_changes=max_changes,
                            fluence=fluence, trace=trace, vacancy=vacancy)

    def _expose(self, sites, start, duration, rng, *, focus=None, camera=None,
                detector_areas=None, max_changes=128, fluence=None, trace=None,
                vacancy=None, first_draw=None):
        image = camera is not None
        if image == (focus is not None):
            raise ValueError("Specify exactly one focus or camera")
        if vacancy is not None and not image:
            raise ValueError("No further pulse dynamics are available after carbon loss")
        if trace is not None and (image or trace.deadline != duration):
            raise ValueError("Use a matching monitor only for a parked pulse")
        if not np.isfinite([start, duration]).all() or duration <= 0 or start < 0:
            raise ValueError("Expected nonnegative start and positive duration in seconds")
        if image and (duration != camera.duration_s or np.shape(detector_areas) != (2,)):
            raise ValueError("Use the full scan time and detector areas for C and Si")
        if not image and (np.shape(focus) != (2,) or not np.isfinite(focus).all()):
            raise ValueError("Expected a finite xy focus in Å")
        lat, sc = self.lattice, self.scenario
        width = camera.fwhm_A if image else self._profile[0][1].fwhm_A
        # Only the image sees the additional spread and background. Scan
        # reactions and fluences always use the incident camera probe.
        readout = camera
        if image and sc.scan_blur_A:
            readout = replace(camera, fwhm_A=np.hypot(width, sc.scan_blur_A))
        profiles = ((1., readout),)
        if image and sc.scan_halo:
            share, halo = sc.scan_halo
            profiles = ((1-share, readout), (share, replace(camera, fwhm_A=halo)))
        expected = np.zeros(self.image_shape(camera)) if image else None
        if image and sc.scan_background_Hz:
            expected.fill(sc.scan_background_Hz * duration / expected.size)
        history = []
        current = tuple(sorted(sites))
        for t, end, pose_time, velocity in self._intervals(start, duration, width):
            if trace is not None and t >= trace.deadline:
                break
            x = self.translate(pose_time)
            columns = self._surround(x, profiles[-1][1]) if image else None
            if trace is not None:
                # Extend the detector texture only. The specimen outside
                # the modeled field contributes no new reaction channels.
                outside = self._surround(x, None)[len(x):]
                moving = velocity != (0., 0.)
                if not moving:
                    extra = self.pulse_flux(outside, focus).sum() if len(outside) else 0.
            refresh = True
            raster = None
            while t < end:
                if refresh:
                    if sc.pbe_projection or vacancy is not None:
                        x = self.translate(pose_time, current, vacancy=vacancy)
                        if image:
                            columns[:len(x)] = x
                    if image and self.scan_order == "raster":
                        raster = _Raster(camera, x, self.box)
                    elif image:
                        flux = camera.raster_flux(x, self.box, OPEN)
                    else:
                        flux = self.pulse_flux(x, focus)
                    if vacancy is not None and raster is None:
                        flux[vacancy] = 0.
                    refresh = sc.pbe_projection
                if raster is None:
                    if vacancy is None:
                        marks, rates = self.rates(current, flux)
                        wait, index = next_hit(rates, end - t, rng)
                    else:
                        wait, index = end - t, None
                    if trace is not None:
                        if moving:
                            rate = self._moving_signal(np.vstack([x, outside]), current, focus,
                                                       trace.detector, pose_time-start, vacancy, velocity)
                        else:
                            carbon, silicon = trace.detector
                            rate = carbon*(flux.sum()+extra) + (silicon-carbon)*flux[list(current)].sum()
                        trace.integrate(t, end if index is None else t+wait, rate)
                        if trace.trigger_s is not None and t + wait >= trace.deadline:
                            wait, index = trace.deadline - t, None
                    if fluence is not None:
                        fluence += flux*wait
                else:
                    if vacancy is None:
                        marks, areas, indices = self._channels(current)
                        if first_draw is not None and not history:
                            wait, index = first_draw(raster, t, end)
                        else:
                            wait, index = raster.hit(areas, indices, t, end, rng)
                    else:
                        wait, index = end - t, None
                    if fluence is not None:
                        dose = raster.fluence(t+wait) - raster.fluence(t)
                        if vacancy is not None:
                            dose[vacancy] = 0.
                        fluence += dose
                if image:
                    weights = np.full(len(columns), detector_areas[0])
                    weights[list(current)] = detector_areas[1]
                    if vacancy is not None:
                        weights[vacancy] = 0.
                    if sc.scan_fraction != 1.:
                        weights = weights * sc.scan_fraction
                    for share, profile in profiles:
                        signal = weights if share == 1 else weights*share
                        if self.raster_bin is not None:
                            scan = raster if profile is camera else _Raster(profile, x, self.box)
                            scan.accumulate(expected, columns, signal, t, t+wait)
                        else:
                            # Retain the original sampled projection for legacy observations.
                            fraction = wait/duration if raster is None else raster.fractions(t, t+wait)
                            expected += profile.project(columns, signal, self.box, np.array(OPEN)) * (
                                camera.electron_rate * camera.pixel_dwell_s * fraction)
                if index is None:
                    break
                t += wait
                mark = marks[index]
                if mark.kind == "exchange":
                    current = tuple(sorted((set(current) - {mark.origin}) | {mark.site}))
                history.append((start + t, mark))
                if mark.kind == "knock-on" and sc.loss_image is not None:
                    vacancy = mark.site
                    refresh = True
                    continue
                if mark.kind != "exchange":
                    return current, history, None, mark.kind
                if len(lat.neighbors[mark.site]) != 3:
                    return current, history, None, "edge"
                if len(history) >= max_changes:
                    return current, history, None, "event limit"
        return current, history, expected, None
