"""Optional image-only reference controller for the simulated STEM command interface."""

import numpy as np
from scipy.spatial.distance import cdist

from atomfab_gym.environments.lattice import Lattice, matching_distance
from atomfab_gym.environments.stem import STEMEnv
from atomfab_gym.perception import (
    align_rasters, column_evidence, graphene_frame, intact_deficit, locate_peaks,
    projected_shell, raster_motion, raster_scores, registered_sites,
)
from atomfab_gym.physics.geometry import rotation
from atomfab_gym.simulation.stem import OPEN

# Keep the original detector helper imports available to existing studies.
__all__ = [
    "image_controller", "column_evidence", "intact_deficit", "locate_peaks",
    "projected_shell", "raster_scores", "registered_sites",
]


def _reference_offset(image, frame, field, drawing, reference_si):
    """Resolve a lattice translation using an independently identified Si motif."""
    center, scale = field/2, frame.field_scale
    peak = locate_peaks(image, field*scale, 1)
    if not len(peak):
        return None
    # A merged peak can lie between sites. Try each possible correspondence
    # and require agreement of the *entire* set, without using the goal.
    measured = (peak[0]-center*scale) @ rotation(frame.angle_deg)
    solutions = []
    for site in reference_si:
        proposal = measured - (drawing[site]-center)
        xy = frame.sites(image, field, drawing, offset_hint_A=proposal)
        if xy is None:
            continue
        ids = registered_sites(image, field*scale, xy*scale, len(reference_si))
        if ids is not None and tuple(ids) == reference_si:
            solutions.append(xy)
    if not solutions or any(not np.allclose(solutions[0], xy) for xy in solutions[1:]):
        return None
    return solutions[0]


def image_controller(design, *, dwell_s=3., register=True, anchor_A=None, review=None, fwhm_A=1.1,
                     aim_fn=None, reference_si=None, raster_limit=4.,
                     scan_duration_s=None, lead_fraction=0.):
    """Reimage after each command. Aim at a distance-reducing carbon.

    Set register="lattice" to estimate the scan scale, orientation and translation
    from graphene before assigning bright peaks. The default uses peak offsets.
    With register="sites" use the same registration and score the lattice
    directly. This mode assumes intact sites and the correct orientation.
    If the translation branch is unknown, reference_si can supply the
    independently established Si pattern on the drawing. Require a match
    on the first paid scan, then follow the lattice without re-anchoring.
    Do not obtain this prior from a hidden reset or an evaluation audit.
    For a relative task, anchor_A is the point on the drawing assigned to
    the centroid of bright columns in the first usable scan. Carry that
    registration forward. This requires a separate controller per environment.
    No persistent atom IDs, hidden clocks or event feedback are used.
    Optional lattice review requests another paid image after suspicious
    inward motion ("geometry"). "contrast" also flags weak C signal.
    Both abort on a repeated warning at the same site. "bond" uses the
    contrast rule but matches undirected bonds instead of site addresses.
    Sites registration can instead request review="intact" with fwhm_A
    set to the observed core width. A deficit of half a carbon or more
    requests another image. A second consecutive warning aborts.
    Use review="raster" only on top-to-bottom rasters. It checks for
    changes during acquisition using raster_scores and raster_limit.
    With register="sites", supply the known total scan_duration_s to track
    the lattice across at least three equal downward rasters per command.
    Estimate displacement over an elapsed gap from the average of the
    velocities measured before and after it. Aim at the scan endpoint
    by default. A positive lead_fraction extrapolates into that fraction
    of the requested dwell, assuming persistent motion.
    Feed every observation in order, including reset and after pulses.
    A failed motion fit or lost translation branch causes withdrawal.
    These are stress tests.
    To replace greedy aiming, pass aim_fn(estimated_sites, mapped_xy_A, obs).
    It receives inferred addresses, registered nominal coordinates and the
    public observation. Return nominal xy in Å or None to withdraw.
    """
    if review in ("intact", "raster"):
        if register != "sites":
            raise ValueError("Use sites registration for intact or raster review")
        if review == "raster" and not (np.isfinite(raster_limit) and raster_limit > 0):
            raise ValueError("Supply a positive finite raster review threshold")
    elif review not in (None, "geometry", "contrast", "bond") or (review and register != "lattice"):
        raise ValueError("Use lattice registration for geometry, contrast or bond review")
    use_signal = review in ("contrast", "bond")
    if (use_signal or review in ("intact", "raster")) and not (np.isfinite(fwhm_A) and fwhm_A > 0):
        raise ValueError("Contrast review needs a positive imaging FWHM in angstroms")
    if register not in (True, False, "lattice", "sites"):
        raise ValueError("Use True, False, 'lattice' or 'sites' registration")
    tracking = scan_duration_s is not None
    if tracking and (register != "sites" or not np.isfinite(scan_duration_s) or scan_duration_s <= 0):
        raise ValueError("Tracking requires sites registration and positive total scan duration in s")
    if not 0 <= lead_fraction <= 1 or (not tracking and lead_fraction != 0.):
        raise ValueError("Use a lead fraction in [0, 1] with scan_duration_s")
    if anchor_A is not None and (register != "lattice" or np.shape(anchor_A) != (2,)
                                 or not np.isfinite(anchor_A).all()):
        raise ValueError("Relative tasks need lattice registration and a finite xy drawing anchor")
    if not np.isfinite(dwell_s) or dwell_s <= 0:
        raise ValueError("Expected positive dwell in seconds")
    lat = Lattice(design.nx, design.ny, pbc=OPEN, bond=1.42)
    region = tuple(i for i, row in enumerate(lat.neighbors)
                   if len(row) == 3 and i not in design.protected)
    if reference_si is not None:
        ids = np.asarray(reference_si)
        if (register != "sites" or ids.shape != (design.dopant_count,)
                or ids.dtype.kind not in "iu" or not set(ids).issubset(region)
                or len(set(ids)) != len(ids)):
            raise ValueError("A reference needs sites registration and one distinct interior site per Si")
        reference_si = tuple(sorted(map(int, ids)))
    costs = lat.target_distances(region, design.target)
    reference = lat.positions[:, :2]
    finish = STEMEnv.command(STEMEnv.FINISH)
    hint = None
    pending = set()
    last_budget = None
    gap = 0.
    velocity = np.zeros(2)
    tracked_budget = None
    prediction = None

    def policy(obs):
        nonlocal hint, pending, last_budget, gap, velocity, tracked_budget, prediction
        abort = STEMEnv.command(STEMEnv.ABORT)
        scan = (STEMEnv.command(STEMEnv.SCAN) if obs["operation_mask"][STEMEnv.SCAN]
                and obs["budget"][0] >= 2 else abort)
        if not obs["image_valid"]:
            hint = None
            pending = set()
            tracked_budget = last_budget = None
            gap = 0.
            return scan
        if obs["image_age_s"] > 0:
            pending = set()
            gap = float(obs["image_age_s"])
            return scan
        image = obs["image"]
        frames = obs.get("scan_frames", image)
        if tracking:
            travel = raster_motion(frames, lat.box[:2])
            if travel is None:
                return abort
            # Interpolation can undershoot zero. Only the review images
            # are clipped, leaving the actual observation and dose intact.
            frames = np.maximum(0., align_rasters(frames, lat.box[:2], travel))
            image = frames.sum(axis=0)
        mapped, scale = reference, 1.
        if register in ("lattice", "sites"):
            frame = graphene_frame(image, lat.box[:2])
            if frame is None:
                return abort if tracking or (reference_si is not None and hint is None) else scan
            scale = frame.field_scale
        if register != "sites":
            points = locate_peaks(obs["image"], lat.box[:2]*scale, design.dopant_count)/scale
            if len(points) != design.dopant_count:
                return scan
        if register in ("lattice", "sites"):
            center = lat.box[:2]/2
            proposal = (0., 0.)
            if anchor_A is not None:
                if hint is None:
                    measured = (points.mean(0)-center) @ rotation(frame.angle_deg)*scale
                    proposal = measured - (np.asarray(anchor_A)-center)
                else:
                    proposal = hint
            if tracking:
                displacement = travel @ rotation(frame.angle_deg)*scale
                if tracked_budget != obs["budget"][0]:
                    # Keep hints in specimen Å. The pose fit refers to mid-scan.
                    if hint is None:
                        prediction = displacement/2 if reference_si is None else None
                    else:
                        # Both images have been paid for. Use the bracketing
                        # velocities to lift the new phase across the blind gap.
                        average = (velocity + displacement/scan_duration_s)/2
                        prediction = hint + gap*average + displacement/2
                    tracked_budget = obs["budget"][0]
                proposal = prediction
            elif reference_si is not None:
                proposal = hint
            if proposal is None:
                mapped = _reference_offset(image, frame, lat.box[:2], reference, reference_si)
                if mapped is None:
                    return abort
            else:
                mapped = frame.sites(image, lat.box[:2], reference, offset_hint_A=proposal)
            if mapped is None:
                return abort if tracking else scan
            if tracking:
                hint = (mapped[0]-center) @ rotation(frame.angle_deg)*scale - (reference[0]-center)
                hint += displacement/2
                velocity = displacement/scan_duration_s
                gap = 0.
        if register == "sites":
            sites = registered_sites(image, lat.box[:2]*scale, mapped*scale, design.dopant_count)
            if sites is None:
                return scan
        else:
            sites = cdist(points, mapped).argmin(axis=1)
            residuals = points - mapped[sites]
        if len(set(sites)) < len(sites) or not set(sites).issubset(region):
            return scan
        if reference_si is not None and not tracking:
            hint = (mapped[0]-center) @ rotation(frame.angle_deg)*scale - (reference[0]-center)
        if review == "raster":
            scores = raster_scores(frames, lat, mapped*scale,
                                   sites, lat.box[:2]*scale, fwhm_A=fwhm_A)
            if scores is None:
                return scan
            warnings = {"change"} if scores["forward"] >= raster_limit else set()
        elif review == "intact":
            score = intact_deficit(image, lat, mapped*scale, sites,
                                   lat.box[:2]*scale, fwhm_A=fwhm_A)
            if score is None:
                return scan
            warnings = {"deficit"} if score >= .5 else set()
        elif review:
            scores = column_evidence(obs["image"], lat, mapped*scale, points*scale,
                                     lat.box[:2]*scale, fwhm_A=fwhm_A if use_signal else None)
            if not scores:
                return scan
            warnings = {c for c, (motion, signal) in scores.items()
                        if motion >= .5 or (signal is not None and signal < .25)}
            if review == "bond":
                # The assigned bright endpoint can flip at a bridge.
                warnings = {frozenset((s, c)) for c in warnings for s in sites
                            if s in lat.neighbors[c]}
        if review:
            if warnings & pending and last_budget != obs["budget"][0]:
                return abort
            pending, last_budget = warnings, obs["budget"][0]
            if warnings:
                return scan
        if register != "sites" and scale*np.max(np.linalg.norm(residuals, axis=1)) >= lat.bond/2:
            return scan
        if anchor_A is not None:
            hint = (mapped[0]-center) @ rotation(frame.angle_deg)*scale - (reference[0]-center)
        if tuple(sorted(sites)) == design.target:
            return finish
        if obs["max_pulse_s"] < dwell_s or obs["budget"][0] < 3:
            return abort
        translation = np.median(residuals, axis=0) if register is True else 0.
        if tracking:
            translation = travel*(.5 + lead_fraction*dwell_s/scan_duration_s)
        if aim_fn is not None:
            aim = aim_fn(tuple(sorted(map(int, sites))), mapped + translation, obs)
            if aim is None:
                return abort
            aim = np.asarray(aim, float)
            if aim.shape != (2,) or not np.isfinite(aim).all():
                raise ValueError("Expected a finite nominal xy focus or None")
            if np.any((aim < 0.) | (aim > lat.box[:2])):
                return scan
            return STEMEnv.command(STEMEnv.PULSE, aim, dwell_s)
        try:
            distance = matching_distance(costs, sites)
        except ValueError:  # apparent sites in the wrong connected component
            return scan
        for i, origin in enumerate(sites):
            for c in lat.neighbors[origin]:
                if c not in region or c in sites:
                    continue
                proposed = sites.copy()
                proposed[i] = c
                if matching_distance(costs, proposed) < distance:
                    aim = mapped[c] + translation
                    if np.all((aim >= 0.) & (aim <= lat.box[:2])):
                        return STEMEnv.command(STEMEnv.PULSE, aim, dwell_s)
        return scan
    return policy
