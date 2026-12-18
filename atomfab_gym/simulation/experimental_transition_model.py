"""Four competing endpoint probabilities. Inference is conditional on a retained image pair."""

from dataclasses import dataclass
import numpy as np
from atomfab_gym.physics.beam_model import incident_electrons
from .first_events import competing as _competing


def electrons(current_pA, seconds):
    if not np.isfinite([current_pA, seconds]).all() or min(current_pA, seconds) < 0:
        raise ValueError("Invalid exposure")
    return float(incident_electrons(current_pA, seconds))


def competing(rates, seconds):
    if np.shape(rates)[-1:] != (3,):
        raise ValueError("Invalid rates or dwell")
    return _competing(rates, seconds)


def descriptors(beam, neighbors, width):
    x = np.asarray(beam, float)
    n = np.asarray(neighbors, float)
    if (
        n.shape[-2:] != (3, 2)
        or x.shape[-1] != 2
        or not np.isfinite(x).all()
        or not np.isfinite(n).all()
    ):
        raise ValueError("Finite projected geometries required")
    dist2 = np.sum((x[..., None, :] - n) ** 2, axis=-1)
    radial = np.broadcast_to(np.exp(-np.sum(x * x, -1)[..., None] / 2), dist2.shape)
    return np.stack(
        (np.ones_like(dist2), np.exp(-dist2 / (2 * width**2)), radial), axis=-1
    )


@dataclass(frozen=True)
class EndpointModel:
    coefficient: tuple
    width_A: float

    def predict(self, beam, neighbors, seconds):
        f = descriptors(beam, neighbors, self.width_A)
        return competing(np.exp(np.clip(f @ self.coefficient, -30, 15)), seconds)
