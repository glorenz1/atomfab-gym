"""Optional STEM image analysis. Inputs are detector data and supplied geometry."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial.distance import cdist

from .physics.microscope import ADFCamera
from .physics.registration import GrapheneFrame, align_rasters, graphene_frame, raster_motion
from .simulation.stem import projected_offsets

__all__ = [
    "GrapheneFrame", "align_rasters", "graphene_frame", "raster_motion", "registered_sites",
    "locate_peaks", "projected_shell", "column_evidence", "intact_deficit", "raster_scores",
]


def _bright_contrast(image, field_A, count):
    image = np.asarray(image, float)
    if (image.ndim != 2 or min(image.shape) < 3 or not np.isfinite(image).all()
            or np.shape(field_A) != (2,) or not np.isfinite(field_A).all()
            or min(field_A) <= 0 or type(count) is not int or count < 1):
        raise ValueError("Expected a finite raster, positive xy dimensions and peak count")
    pitch = np.asarray(field_A)[::-1] / image.shape
    # Suppress counting noise and slow gain/background variation separately.
    score = gaussian_filter(image, .30/pitch) - gaussian_filter(image, 1.42/pitch)
    return score, pitch


def registered_sites(image, field_A, mapped_A, count):
    """Estimate occupied indices directly on a registered lattice, or return None.

    Merged bright columns need not have distinct local maxima. Rank contrast
    at all visible sites, including non-targets. Require the weakest selection
    to exceed the median by five robust scale estimates. This heuristic
    presumes an intact, correctly registered field and known dopant count.
    """
    score, pitch = _bright_contrast(image, field_A, count)
    xy = np.asarray(mapped_A, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Supply finite registered xy coordinates in Å")
    pixels = (xy[:, ::-1]/pitch - .5).T
    z = map_coordinates(score, pixels, order=1, cval=-np.inf)
    visible = z[np.isfinite(z)]
    if len(visible) <= 2*count:
        return None
    median = np.median(visible)
    noise = 1.4826*np.median(abs(visible-median))
    best = np.argsort(-z)[:count+1]
    if z[best[count-1]] <= max(median+5*noise, z[best[count]]):
        return None
    return np.sort(best[:count])


def locate_peaks(image, field_A, count):
    """Estimate bright column xy positions (Å) from a detector raster alone.

    Pixel centers start half a pixel from the top left. This assumes a known
    number of bright columns. Intensity maxima do not establish atomic species.
    Return fewer peaks if the image cannot support the requested count.
    """
    score, pitch = _bright_contrast(image, field_A, count)
    peaks = (score == maximum_filter(score, 3)) & (score > 0)
    peaks[[0, -1], :] = peaks[:, [0, -1]] = False
    y, x = np.nonzero(peaks)
    centers = []
    for row in np.argsort(-score[y, x]):
        i, j = y[row], x[row]
        a = np.array([score[i-1, j], score[i, j-1]])
        b = np.array([score[i+1, j], score[i, j+1]])
        k = 2*score[i, j] - a - b
        offset = np.divide(.5*(b-a), k, out=np.zeros(2), where=k > 0)
        point = (([i+.5, j+.5] + offset)*pitch)[::-1]
        if not centers or np.min(np.linalg.norm(np.asarray(centers)-point, axis=1)) > 1.:
            centers.append(point)
            if len(centers) == count:
                break
    return np.asarray(centers).reshape(-1, 2)


def projected_shell(image, field_A, center_A):
    """Return 3 or 4 unit xy directions around a bright peak, or abstain.

    Estimate the phase of the angular intensity from the raster itself. This
    diagnostic measures projected symmetry, not coordination or damage.
    """
    image = np.asarray(image, float)
    if (image.ndim != 2 or min(image.shape) < 3 or not np.isfinite(image).all()
            or np.shape(field_A) != (2,) or np.shape(center_A) != (2,)
            or not np.isfinite([field_A, center_A]).all() or min(field_A) <= 0):
        raise ValueError("Supply a finite image, xy field size and peak center in Å")
    pitch = np.asarray(field_A)[::-1]/image.shape
    center = np.asarray(center_A)[::-1]/pitch - .5
    t = np.arange(144)*2*np.pi/144
    radii = np.linspace(1.35, 1.85, 11)
    offsets = np.outer(np.sin(t), radii), np.outer(np.cos(t), radii)
    grid = center[:, None, None] + np.array(offsets)/pitch[:, None, None]
    smooth = gaussian_filter(image, .10/pitch)
    ring = map_coordinates(smooth, grid, order=1, cval=np.nan).mean(axis=1)
    empty = np.empty((0, 2))
    if not np.isfinite(ring).all() or ring.std() == 0:
        return empty
    peak = map_coordinates(smooth, center[:, None], order=1)[0]
    if peak - ring.mean() < 4*ring.std():
        return empty
    coeff = np.exp(1j*np.outer([3, 4], t)) @ (ring - ring.mean())
    score = np.sqrt(2.)*np.abs(coeff)/(len(t)*ring.std())
    best = np.argmax(score)
    if score[best] < .4 or score[best] - score[1-best] < .15:
        return empty
    n = best+3
    angles = (np.angle(coeff[best]) + 2*np.pi*np.arange(n))/n
    return np.column_stack((np.cos(angles), np.sin(angles)))


def column_evidence(image, lattice, mapped_A, peaks_A, field_A, *, fwhm_A=None):
    """Return {neighbor: (inward motion score, relative carbon contrast or None)}.

    Coordinates and field dimensions are in physical scan Å. A score of one
    corresponds to the adjacent bright columns collectively sharing a vacant
    site. If a probe width is supplied, also fit their neighboring carbon
    amplitudes relative to graphene. Empty means unscorable. Neither score
    identifies a product or estimates its probability.
    """
    mapped, peaks = np.asarray(mapped_A), np.asarray(peaks_A)
    if not len(peaks):
        return {}
    sites = cdist(peaks, mapped).argmin(axis=1)
    if len(set(sites)) != len(sites):
        return {}
    neighbors = sorted({c for site in sites for c in lattice.neighbors[site]} - set(sites))
    if not neighbors:
        return {}
    signal = [None] * len(neighbors)
    if fwhm_A is not None:
        pixels = np.asarray(image)
        field = np.asarray(field_A)[:2]
        camera = ADFCamera(pixels=pixels.shape, fwhm_A=fwhm_A)
        xy = (np.indices(pixels.shape).reshape(2, -1)[::-1].T + .5)*field/pixels.shape[::-1]
        # Avoid assigning missing support outside the drawing to a vacancy.
        keep = np.minimum(xy, field-xy).min(axis=1) > lattice.bond

        def profile(x):
            return camera.project(x, np.ones(len(x)), field, np.zeros(2, bool)).ravel()[keep]

        # Fit background, common C amplitude, independent bright columns
        # and signed deviations of individual C neighbors from the common fit.
        bank = [np.ones(keep.sum()), profile(np.delete(mapped, sites, axis=0))]
        bank.extend(profile(p[None]) for p in peaks)
        bank.extend(profile(mapped[[c]]) for c in neighbors)
        fit, _, rank, _ = np.linalg.lstsq(np.stack(bank, axis=1), pixels.ravel()[keep], rcond=None)
        if rank < len(bank) or fit[1] <= 0:
            return {}
        signal = 1 + fit[-len(neighbors):]/fit[1]
    scores = {}
    motion = peaks - mapped[sites]
    for c, contrast in zip(neighbors, signal):
        owners = np.isin(sites, lattice.neighbors[c])
        shift = (mapped[c] - mapped[sites[owners]])/(1 + owners.sum())
        norm = np.square(shift).sum()
        if not norm:
            return {}
        scores[c] = (float((motion[owners]*shift).sum()/norm), contrast)
    return scores


def intact_deficit(image, lattice, mapped_A, sites, field_A, *, fwhm_A=1.42, si_ratio=4.53):
    """Largest neighboring C contrast deficit under a fitted intact image, or None.

    Inputs use physical xy Å. Fit two possible intact geometries, a common
    narrow contrast scale, a broad Si component and a uniform offset. Use
    the better geometry, then test one carbon at a time. The dimensionless
    score is a signed residual in apparent carbon units, not a probability.
    It requires known image resolution, relative Si contrast and pose.
    """
    fit = _intact_fit(image, lattice, mapped_A, sites, field_A, fwhm_A, si_ratio)
    return None if fit is None else fit[0]


def _intact_fit(image, lattice, mapped_A, sites, field_A, fwhm_A, si_ratio):
    """Fit the summed image once, retaining the design for temporal contrasts."""
    image, xy, field = (np.asarray(a, float) for a in (image, mapped_A, field_A))
    sites = np.asarray(sites)
    if (image.ndim != 2 or min(image.shape) < 8 or not np.isfinite(image).all()
            or xy.shape != (len(lattice.ids), 2) or not np.isfinite(xy).all()
            or field.shape != (2,) or not np.isfinite(field).all() or min(field) <= 0
            or sites.ndim != 1 or not 1 <= len(sites) <= 3 or sites.dtype.kind not in "iu"
            or len(set(sites)) != len(sites) or sites.min() < 0 or sites.max() >= len(xy)
            or not np.isfinite([fwhm_A, si_ratio]).all() or fwhm_A <= 0 or si_ratio <= 1):
        raise ValueError("Expected a registered raster, 1–3 distinct sites, positive FWHM and Si:C > 1")
    centers = xy[sites]
    if np.minimum(centers, field-centers).min() < 4.:
        return None
    # Do not interpret the unmodeled exterior of a finite drawing as a loss.
    boundary = [i for i, row in enumerate(lattice.neighbors) if len(row) < 3]
    if boundary and cdist(xy[boundary], centers).min() < 5.:
        return None
    neighbors = sorted({c for i in sites for c in lattice.neighbors[i]} - set(sites))
    pitch = field/image.shape[::-1]
    grid = (np.indices(image.shape)[::-1].reshape(2, -1).T+.5)*pitch
    local = cdist(grid, centers).min(axis=1) <= 3.3
    pixels, data = grid[local], image.ravel()[local]
    if len(data) < 12 or np.ptp(data) == 0:
        return None
    ids = np.flatnonzero(cdist(xy, centers).min(axis=1) < 3.3 + 2.5*fwhm_A)
    if not neighbors or not np.isin(neighbors, ids).all():
        return None
    weights = np.ones(len(ids))
    weights[np.searchsorted(ids, sites)] = si_ratio
    ref = lattice.positions[:, :2]
    pose = np.linalg.lstsq(ref-ref[0], xy-xy[0], rcond=None)[0]
    offsets = projected_offsets(lattice, sites) @ pose

    def profile(points, width):
        # Approximate averaging over a rectangular pixel by matching variance.
        var = width**2/(8*np.log(2)) + pitch**2/12
        r2 = cdist(pixels/np.sqrt(var), points/np.sqrt(var), "sqeuclidean")
        return np.exp(-.5*r2)/(2*np.pi*np.sqrt(var.prod()))

    best, fit = np.inf, None
    for positions in (xy, xy+offsets):
        narrow = profile(positions[ids], fwhm_A)
        broad = profile(positions[sites], 3*fwhm_A).sum(axis=1)
        basis = np.column_stack((np.ones(len(data)), narrow @ weights, broad))
        coef, _, rank, _ = np.linalg.lstsq(basis, data, rcond=None)
        if rank < 3 or coef[1] <= 0:
            continue
        residual = (basis @ coef-data)/coef[1]
        error = residual @ residual
        if error >= best:
            continue
        carbon = narrow[:, np.searchsorted(ids, neighbors)]
        # Remove the contribution that a refit of background and scale can absorb.
        columns = carbon - basis @ np.linalg.lstsq(basis, carbon, rcond=None)[0]
        norm = np.sum(columns**2, axis=0)
        if np.all(norm > 1e-12):
            best = error
            deficit = float(np.max((columns.T @ residual)/norm))
            fit = deficit, local, basis, coef, carbon, positions, neighbors, profile
    return fit


def raster_scores(images, lattice, mapped_A, sites, field_A, *, fwhm_A=1.42, si_ratio=4.53):
    """Compare an intact image with changes before or during a downward raster.

    Supply a count image or an ordered stack of equal-dose passes. Geometry
    is in physical xy Å. The static, forward and time-reversed scores are
    matched residuals in units of local scatter. Deficit retains the original
    carbon-amplitude units. None means no fit. No score is a probability.
    """
    frames = np.asarray(images, float)
    if frames.ndim == 2:
        frames = frames[None]
    if frames.ndim != 3 or not len(frames) or np.any(frames < 0):
        raise ValueError("Supply nonnegative counts in (rows, columns) or (passes, rows, columns)")
    image = frames.sum(axis=0)
    fit = _intact_fit(image, lattice, mapped_A, sites, field_A, fwhm_A, si_ratio)
    if fit is None:
        return None
    deficit, local, basis, coef, carbon, positions, neighbors, profile = fit
    mu = basis @ coef
    if np.any(mu <= 0):
        return None
    # Whiten the residuals, remove the shared nuisance fit and normalize
    # by local scatter. The latter also removes an unknown detector gain.
    n = len(frames)
    q = np.linalg.qr(basis/np.sqrt(mu[:, None]))[0]
    residual = (mu-n*frames.reshape(n, -1)[:, local])/np.sqrt(n*mu)
    residual -= q @ (q.T @ residual.mean(axis=0))
    scatter = np.sqrt(np.mean(residual**2))
    if scatter <= 1e-12:
        return None
    residual /= scatter

    # Test a stationary loss and the optional shared-site contraction
    # for each neighboring carbon. Both use the same inferred Si set.
    xy = np.asarray(mapped_A)
    contracted = carbon.copy()
    for j, c in enumerate(neighbors):
        owners = np.intersect1d(sites, lattice.neighbors[c])
        after = xy[owners] + (xy[c]-xy[owners])/(1+len(owners))
        contracted[:, j] += si_ratio * (
            profile(positions[owners], fwhm_A) - profile(after, fwhm_A)).sum(axis=1)
    full = np.column_stack((carbon, contracted))/np.sqrt(mu[:, None])
    hyp = q.T @ full
    norm = np.sum(full**2, axis=0)
    dots = residual @ full
    static = np.max(dots.sum(axis=0)/np.sqrt(n*np.maximum(norm-np.sum(hyp**2, axis=0), 1e-20)))

    # Search possible crossing rows. Within a binned row approximate the
    # fraction still to be acquired by the remaining fraction of its height.
    pitch = field_A[1]/image.shape[0]
    y = (np.flatnonzero(local)//image.shape[1]+.5)*pitch
    cuts = np.tile(positions[neighbors, 1], 2)[:, None] + fwhm_A*np.linspace(-.6, .6, 7)
    fraction = np.clip((y[:, None, None]-cuts)/pitch+.5, 0., 1.)

    def maximum(frac, reverse):
        # One partial pass plus b complete passes. Project their sum onto
        # the common nuisance basis to avoid building a pass-by-pass bank.
        part = (full[:, :, None]*frac).reshape(len(y), -1)
        partial = (residual @ part).reshape(n, *cuts.shape)
        length = np.sum(part**2, axis=0).reshape(cuts.shape)
        projection = (q.T @ part).reshape(q.shape[1], *cuts.shape)
        score, complete = static, np.zeros_like(norm)
        for b in range(n):
            k = b if reverse else n-1-b
            refit = projection+b*hyp[:, :, None]
            energy = length+b*norm[:, None]-np.sum(refit**2, axis=0)/n
            z = (partial[k]+complete[:, None])/np.sqrt(np.maximum(energy, 1e-20))
            score = max(score, np.max(z))
            complete += dots[k]
        return float(score)

    return dict(deficit=deficit, static=float(static), forward=maximum(fraction, False),
                reverse=maximum(1-fraction, True))
