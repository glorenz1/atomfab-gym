"""Thin-specimen, normal-incidence annular dark-field detector with counting noise."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

from .beam_model import ELEMENTARY_CHARGE_C
from .probe import ElasticCollisions


@dataclass(frozen=True)
class PulseMonitor:
    """Count parked-beam ADF electrons through the camera's annulus.

    The first integration starts at beam-on. The beam stays live between
    readings. A count exceeding the previous cumulative mean by the specified
    fraction requests blanking. Set relative_rise=None to record only.
    These are sensitivity parameters, not a calibrated voltage response.
    """
    integration_s: float = .15
    period_s: float = .22
    relative_rise: float | None = .10
    background_Hz: float = 0.

    def __post_init__(self):
        if (not np.isfinite([self.integration_s, self.period_s, self.background_Hz]).all()
                or not 0 < self.integration_s <= self.period_s or self.background_Hz < 0):
            raise ValueError("Use positive, nonoverlapping integrations and nonnegative background")
        if self.relative_rise is not None and (
                not np.isfinite(self.relative_rise) or self.relative_rise <= 0):
            raise ValueError("Set a positive relative rise or None to record only")

    def sample_times(self, dwell_s):
        """End times of complete integrations, in live seconds after onset."""
        if not np.isfinite(dwell_s) or dwell_s <= 0 or dwell_s/self.period_s > 65536:
            raise ValueError("Specify positive dwell with at most 65536 monitor periods")
        ends = np.arange(int(dwell_s/self.period_s)+1)*self.period_s + self.integration_s
        return np.minimum(dwell_s, ends[ends <= np.nextafter(float(dwell_s), np.inf)])

    def trigger_index(self, counts):
        """First zero-based trigger using only completed counts, or None."""
        if self.relative_rise is None or len(counts) < 2:
            return None
        y = np.asarray(counts, float)
        total = np.cumsum(y[:-1])
        above = y[1:]*np.arange(1, len(y)) > (1+self.relative_rise)*total
        hits = np.flatnonzero((total > 0) & above)
        return int(hits[0])+1 if hits.size else None


@dataclass(frozen=True)
class ADFCamera:
    pixels: tuple = (48, 48)  # rows, columns
    aim_grid: tuple = (12, 12)
    current_pA: float = 35.
    pixel_dwell_s: float = 1e-6
    fwhm_A: float = 1.1
    inner_mrad: float = 70.
    outer_mrad: float = 200.
    efficiency: float = 1.

    def __post_init__(self):
        for shape in (self.pixels, self.aim_grid):
            if len(shape) != 2 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in shape):
                raise ValueError("Provide positive integer raster dimensions")
        if (not np.isfinite([self.current_pA, self.pixel_dwell_s, self.fwhm_A, self.inner_mrad,
                             self.outer_mrad, self.efficiency]).all() or self.current_pA < 0
                or min(self.pixel_dwell_s, self.fwhm_A) <= 0 or not 0 < self.efficiency <= 1
                or not 0 < self.inner_mrad < self.outer_mrad < np.pi * 1000):
            raise ValueError("Invalid detector angles, spot, dwell, current or efficiency")

    @property
    def duration_s(self):
        return int(np.prod(self.pixels)) * self.pixel_dwell_s

    @property
    def electron_rate(self):
        return self.current_pA * 1e-12 / ELEMENTARY_CHARGE_C

    def aim_points(self, box, z):
        rows, cols = self.aim_grid
        y, x = np.indices((rows, cols))
        return np.column_stack(((x.ravel()+.5)*box[0]/cols, (y.ravel()+.5)*box[1]/rows,
                                np.full(rows*cols, z)))

    def raster_flux(self, positions, box, pbc):
        # Time average over a uniformly interleaved full-field scan, convolved with the spot.
        flux = np.full(len(positions), self.electron_rate / np.prod(box[:2]))
        sigma = self.fwhm_A / np.sqrt(8*np.log(2))
        for k in (0, 1):
            if not pbc[k]:
                flux *= ndtr((box[k]-positions[:,k])/sigma) - ndtr(-positions[:,k]/sigma)
        return flux

    def cross_sections(self, keV, mass, numbers):
        kernel = ElasticCollisions(keV, np.array([0.,0.,1.]), mass, numbers, np.zeros((len(mass), 3)))
        bounds = np.sin(np.array([self.inner_mrad, self.outer_mrad])/2000)**2
        return self.efficiency * (kernel.cross_section(bounds[0]) - kernel.cross_section(bounds[1]))

    def project(self, positions, weights, box, pbc):
        """Deposit atoms on detector pixels, then convolve with the instrumental spot."""
        dims = np.asarray(self.pixels)
        lengths = box[[1, 0]]
        pitch = lengths/dims
        sigma = self.fwhm_A / (np.sqrt(8*np.log(2))*pitch)
        periodic = pbc[[1,0]]
        pad = np.where(periodic, 0, np.ceil(4*sigma).astype(int)+1)
        image = np.zeros(dims+2*pad)
        xy = positions[:,[1,0]]/pitch - .5
        base = np.floor(xy).astype(int)
        frac = xy-base
        for off in ((0,0),(0,1),(1,0),(1,1)):
            index = base + off
            index = np.where(periodic, index % dims, index + pad)
            keep = ((index >= 0) & (index < image.shape)).all(axis=1)
            fraction = np.where(off, frac, 1-frac).prod(axis=1)
            np.add.at(image, tuple(index[keep].T), (weights*fraction)[keep])
        blurred = gaussian_filter(image, sigma, mode=tuple(np.where(periodic, "wrap", "constant")))
        return blurred[pad[0]:pad[0]+dims[0],pad[1]:pad[1]+dims[1]] / np.prod(pitch)
