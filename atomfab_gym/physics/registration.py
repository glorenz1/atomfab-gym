"""Estimate graphene scale and pose from the first diffraction shell of a raster.

The ideal 1.42 Å bond is a reference ruler. Strain, calibration and projection
can all change this apparent scale. No simulator state or dopant labels enter it.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from .geometry import rotation


def _contrast(image, field):
    pixels = np.asarray(image, float)
    field = np.asarray(field, float)
    if (pixels.ndim != 2 or min(pixels.shape) < 8 or field.shape != (2,)
            or not np.isfinite(pixels).all() or not np.isfinite(field).all() or min(field) <= 0):
        raise ValueError("Supply a finite raster and positive nominal xy field dimensions")
    pitch = field[::-1]/pixels.shape
    # Keep the carbon texture while limiting the contribution of bright columns.
    high = pixels - gaussian_filter(pixels, 1.42/pitch)
    limit = np.quantile(abs(high), .98)
    return np.clip(high, -limit, limit), pitch


def _coefficients(contrast, field, center, vectors, mask=None):
    """Complex Fourier coefficients relative to a position in instrument coordinates."""
    y, x = [(np.arange(n)+.5)*size/n-c for n, size, c in
            zip(contrast.shape, field[::-1], center[::-1])]
    if mask is not None:
        r = np.hypot(x[None, :], y[:, None])
        contrast = contrast*mask(r)
    a = np.exp(2j*np.pi*np.outer(vectors[:, 1], y))
    b = np.exp(2j*np.pi*np.outer(vectors[:, 0], x))
    return ((a @ contrast)*b).sum(axis=1)


@dataclass(frozen=True)
class GrapheneFrame:
    """Apparent physical Å per nominal Å, angle modulo 60°, and fit diagnostics."""
    field_scale: float
    angle_deg: float
    order: float
    distortion: float
    wavevectors: tuple

    def sublattice(self, image, field_A, center_A):
        """Return the unit third harmonic of the three bond directions or None.

        The projected graphene basis adds 1 + exp(4πi/3) at its first reciprocal
        vectors. Its imaginary part changes sign when the origin switches sites.
        Suppress the central defect and compare the surrounding lattice only.
        """
        if np.shape(center_A) != (2,) or not np.isfinite(center_A).all():
            raise ValueError("Expected a finite nominal xy center")
        if self.order <= .4 or self.distortion >= .04:
            return None
        contrast, _ = _contrast(image, field_A)
        vectors = np.array(self.wavevectors)
        c = _coefficients(contrast, field_A, center_A, vectors,
                          lambda r: np.clip((r-3)/1.5, 0, 1)*np.clip((10-r)/1.5, 0, 1))
        if abs(c.imag.sum()) <= .5*np.abs(c).sum():
            return None
        axis = np.deg2rad(self.angle_deg+90.)
        return -np.sign(c.imag.sum())*np.exp(3j*axis)

    def sites(self, image, field_A, nominal_xy, *, offset_hint_A=(0., 0.), max_offset_A=1.):
        """Map an ideal, centered drawing to nominal scan coordinates.

        Assumes the first site is an A site with a bond along +y. The phase gives
        translation only modulo lattice vectors. Select the branch near the
        supplied specimen-frame displacement in Å. A wrong hint can give an
        indistinguishable wrong site. Reject ambiguous or distant lifts.
        """
        if self.order <= .4 or self.distortion >= .04:
            return None
        field = np.asarray(field_A, float)
        contrast, _ = _contrast(image, field)
        points = np.asarray(nominal_xy, float)
        if (np.shape(offset_hint_A) != (2,) or not np.isfinite(offset_hint_A).all()
                or points.ndim != 2 or points.shape[1] != 2 or not len(points)
                or not np.isfinite(points).all() or not np.isfinite(max_offset_A)
                or not 0 < max_offset_A < np.sqrt(3)*1.42/2):
            raise ValueError("Supply xy sites and a translation bound below half a repeat")
        center = field/2
        h, w = contrast.shape
        c = _coefficients(contrast*np.outer(np.hanning(h), np.hanning(w)),
                          field, center, np.asarray(self.wavevectors))
        # Use the ideal reciprocal basis for the phase at the nominal origin.
        theta = np.pi/2 + np.arange(3)*2*np.pi/3
        basis = np.column_stack((np.cos(theta), np.sin(theta)))/2.13
        expected = basis @ (points[0]-center+offset_hint_A) - 1/6
        phase = np.angle(c*np.exp(-2j*np.pi*expected))/(2*np.pi)
        lifts = phase + np.array(list(product((-1, 0, 1), repeat=3)))
        shifts = lifts @ np.linalg.pinv(basis).T
        error = np.linalg.norm(shifts @ basis.T-lifts, axis=1)
        keep = (error < .15) & (np.linalg.norm(shifts, axis=1) <= max_offset_A)
        if keep.sum() != 1:
            return None
        offset = shifts[keep][0] + offset_hint_A
        return center + (points-center+offset) @ rotation(self.angle_deg).T/self.field_scale


def graphene_frame(image, field_A, *, prior_deg=0.):
    """Infer the reciprocal triad and select the 60° branch nearest a known pose.

    Uses the 0.35–0.60 cycles per nominal Å band. Returns None for missing peaks.
    The order and distortion diagnostics are heuristic, not calibrated confidence.
    """
    if not np.isfinite(prior_deg):
        raise ValueError("Expected a finite prior angle in degrees")
    contrast, pitch = _contrast(image, field_A)
    h, w = contrast.shape
    if max(pitch) >= .5/.60 or min(field_A) < 10.:
        return None
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fft2(contrast*window, s=(2*h, 2*w), axes=(0, 1)))**2
    fy, fx = np.meshgrid(np.fft.fftfreq(2*h, pitch[0]), np.fft.fftfreq(2*w, pitch[1]),
                         indexing="ij")
    radius = np.hypot(fx, fy)
    ring = (radius > .35) & (radius < .60)
    y, x = np.where(ring & (power == maximum_filter(power, 3, mode="wrap")))
    strength = power[y, x]
    if len(x) < 6 or strength.sum() <= 0:
        return None
    angles = np.arctan2(fy[y, x], fx[y, x])
    sixth = strength @ np.exp(6j*angles)/strength.sum()
    # Choose the reciprocal vectors along the A-site bonds, not their opposites.
    nominal = np.pi/2 + np.deg2rad(prior_deg)
    axis = nominal + np.angle(sixth*np.exp(-6j*nominal))/6
    best = []
    for target in axis + np.arange(3)*2*np.pi/3:
        score = np.where(np.cos(angles-target) > np.cos(np.pi/12), strength, 0.)
        k = score.argmax()
        if score[k] == 0:
            return None
        i, j = y[k], x[k]
        before = np.array([power[i, j-1], power[i-1, j]])
        after = np.array([power[i, (j+1)%(2*w)], power[(i+1)%(2*h), j]])
        # Quadratic interpolation of log power in each dimension.
        if min(*before, *after) <= 0:
            return None
        curvature = 2*np.log(power[i, j]) - np.log(before) - np.log(after)
        if np.any(curvature <= 0):
            return None
        delta = .5*(np.log(after)-np.log(before))/curvature
        best.append(np.array([fx[i, j], fy[i, j]]) + delta/(2*np.asarray(field_A)))
    vectors = np.asarray(best)
    aligned = (vectors[:, 0]+1j*vectors[:, 1])*np.exp(-2j*np.pi*np.arange(3)/3)
    mean = aligned.mean()
    angle = prior_deg + np.rad2deg(np.angle(mean*np.exp(-1j*nominal)))
    return GrapheneFrame(float(2.13*abs(mean)), float(angle), float(abs(sixth)),
                         float(aligned.std()/abs(mean)), tuple(map(tuple, vectors)))


def raster_motion(images, field_A):
    """Estimate rigid xy travel in nominal Å over one stack of equal rasters.

    Fit three reciprocal phases against pass midpoint time. A fixed shear
    changes the reciprocal basis but does not advance the phases. Return
    None for inadequate texture, a poor linear fit or large phase steps.
    Assumes motion of less than half a lattice period per pass. Whole-repeat
    slips are invisible. The thresholds are heuristics for simulated images.
    """
    frames = np.asarray(images, float)
    if frames.ndim != 3 or len(frames) < 3:
        raise ValueError("Expected at least three equal-duration raster passes")
    field = np.asarray(field_A, float)
    frame = graphene_frame(frames.sum(axis=0), field)
    if frame is None or frame.order <= .4 or frame.distortion >= .04:
        return None
    n, h, w = frames.shape
    vectors = np.asarray(frame.wavevectors)
    window = np.outer(np.hanning(h), np.hanning(w))
    z = np.array([_coefficients(window*_contrast(im, field)[0], field, field/2, vectors)
                  for im in frames])
    if np.any(abs(z) == 0):
        return None
    phase = np.unwrap(np.angle(z), axis=0)/(2*np.pi)
    if np.max(abs(np.diff(phase, axis=0))) >= .4:
        return None
    phase -= phase.mean(axis=0)
    t = (np.arange(n)+.5)/n - .5
    travel = np.linalg.lstsq(vectors, (t @ phase)/(t @ t), rcond=None)[0]
    if np.max(abs(phase - np.outer(t, vectors @ travel))) > .075:
        return None
    return travel


def align_rasters(images, field_A, travel_A):
    """Resample equal downward rasters to the middle of the acquisition.

    Use nominal xy Å for the field and total travel. Assume a linear row
    clock and ignore within-line motion. Cubic interpolation can introduce
    negative values and correlations. Never use these as raw detector counts.
    """
    frames = np.asarray(images, float)
    field, travel = np.asarray(field_A, float), np.asarray(travel_A, float)
    if (frames.ndim != 3 or not all(frames.shape) or not np.isfinite(frames).all()
            or field.shape != (2,) or not np.isfinite(field).all() or min(field) <= 0
            or travel.shape != (2,) or not np.isfinite(travel).all()):
        raise ValueError("Supply finite rasters, positive xy field and finite xy travel")
    n, h, w = frames.shape
    delta = travel[::-1]*[h, w]/field[::-1]
    if np.any(abs(delta) >= [n*h, n*w]):
        raise ValueError("Travel per pass must be smaller than the field")
    grid = np.indices((h, w), dtype=float)
    out = np.empty_like(frames)
    for k, im in enumerate(frames):
        # Source row is y + dy*t. Solve for its acquisition time relative
        # to the stack midpoint, accounting for motion along the slow axis.
        dt = ((k + (grid[0]+.5)/h)/n - .5)/(1-delta[0]/(n*h))
        out[k] = map_coordinates(im, grid+delta[:, None, None]*dt, order=3, mode="nearest")
    return out


def shell_phase(directions):
    """Third harmonic of three xy bonds, invariant to their ordering."""
    xy = np.asarray(directions, float)
    if xy.shape != (3, 2):
        return None
    if not np.isfinite(xy).all() or np.any(np.linalg.norm(xy, axis=1) == 0):
        raise ValueError("Supply nonzero finite bond vectors")
    return np.exp(3j*np.arctan2(xy[:, 1], xy[:, 0])).mean()


def sublattice_change(first, last):
    """Compare two phases in a common frame, abstaining beyond 15° mismatch.

    On an intact honeycomb a nearest-neighbor move reverses the phase. A
    reversal cannot identify a destination or distinguish one hop from three.
    """
    if first is None or last is None:
        return None
    cross = first*np.conj(last)
    if not np.isfinite(cross) or abs(cross.real) <= abs(cross)/np.sqrt(2.):
        return None
    return bool(cross.real < 0.)
