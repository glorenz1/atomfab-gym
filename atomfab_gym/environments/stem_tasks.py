"""Versioned STEM research protocol. No policy, endpoint inference or image processing."""

from math import sqrt

from atomfab_gym.physics.microscope import ADFCamera, PulseMonitor
from atomfab_gym.simulation.stem import STEMScenario
from .design import StructureDesign

STEM_PROTOCOL = "stem-2026.1"
STEM_TASKS = ("single", "pair", "triple", "preserve")
STEM_SPLITS = ("train", "validation", "test", "stress")

# Targets on the same open 12 × 7 drawing. Preserve holds the first pair site.
_TARGETS = {
    "train": ((124,), (125, 126), (124, 125, 126)),
    "validation": ((208,), (208, 210), (182, 208, 210)),
    "test": ((185,), (184, 187), (184, 185, 187)),
    "stress": ((180,), (179, 181), (151, 179, 181)),
}

# angle (degrees), magnification, offset (Å), initial velocity (Å/s), turns,
# detector response, pulse profile, interaction envelope, shared-carbon branch.
# Every row is an explicitly selected sensitivity case, never a prevalence.
_CASES = {
    "train": (
        (22, 1.14, (.24, -.12), (.006, .003), (), "wide", "fit", "nominal", "exchange"),
        (-15, 1.16, (-.2, .18), (.03, -.02), (), "thin", "halo", "favorable", "exchange"),
        (0, 1.12, (0., 0.), (0., 0.), (), "wide", "halo", "conservative", "return"),
        (12, 1.17, (-.1, -.2), (-.1, .08), ((7., .03, .04),), "wide", "fit", "nominal", "exchange"),
    ),
    "validation": (
        (-17, 1.13, (-.15, .11), (.012, -.02), (), "wide", "fit", "nominal", "exchange"),
        (8, 1.15, (.2, .15), (.08, .09), (), "thin", "halo", "conservative", "exchange"),
        (-5, 1.16, (-.17, -.09), (.02, -.01), (), "wide", "halo", "favorable", "return"),
        (24, 1.18, (.1, -.21), (-.09, .04), ((6., .04, .09),), "wide", "fit", "nominal", "exchange"),
    ),
    "test": (
        (-24, 1.15, (.13, .07), (-.008, .006), (), "wide", "fit", "nominal", "exchange"),
        (18, 1.11, (-.16, .2), (.12, -.08), (), "broad", "halo", "conservative", "exchange"),
        (5, 1.18, (.2, -.15), (.04, -.06), ((5., -.04, .06),), "thin", "halo", "nominal", "return"),
        (-12, 1.16, (-.13, -.25), (-.1, -.1), ((9., .1, -.1),), "wide", "fit", "favorable", "exchange"),
    ),
    "stress": (
        (0, 1.15, (0., 0.), (.1, .1), ((6., -.1, .1),), "broad", "halo", "conservative", "unresolved"),
        (20, 1.17, (.3, .2), (.02, .04), (), "wide", "fit", "nominal", "reconstruction"),
        (-8, 1.16, (-.15, .22), (-.12, .08), (), "thin", "halo", "conservative", "damage"),
        # A whole repeat during the first settling interval. No chemical cue.
        (0, 1.12, (0., 0.), (0., 0.), ((4.19, sqrt(3)*14.2, 0.), (4.29, 0., 0.)),
         "wide", "fit", "nominal", "exchange"),
    ),
}


def _scenario(row, multi):
    angle, scale, offset, velocity, turns, detector, pulse, regime, shared = row
    halo = pulse == "halo"
    width, fraction, broad = {
        "wide": (1.42, 1., 4.26), "thin": (1.42, .1, None), "broad": (1.57, .84, 5.2)
    }[detector]
    return STEMScenario(
        rotation_deg=angle, field_scale=scale, offset_A=offset, drift_A_s=velocity, drift_changes=turns,
        surround=True, pointing_std_A=.15, settle_s=.15, blank_delay_s=.05, pbe_projection=True,
        scan_blur_A=sqrt(width**2-1.1**2), scan_fraction=fraction,
        scan_halo=(.5, broad) if broad else None, scan_background_Hz=320000. if broad else 0.,
        core_halo_A=(1.1, 3*STEMScenario().fwhm_A) if halo else None,
        exchange_reference="parked_timing" if halo else None,
        interaction=regime if multi else None, shared=shared if multi else "exchange",
        loss_image="contracted" if broad else "vacancy",
    )


def stem_config(task="single", *, split="train", preview=False):
    """Return fresh keyword arguments for STEMEnv or gym.make('atomfab_gym/STEM-v0').

    Pass a built-in task name or a StructureDesign. Splits choose distinct
    scenario panels. Custom targets remain as given. Resets randomize the
    preparation unless the custom design includes an explicit initial state.
    Preview uses interleaved exposure with one approximate image. The default
    preserves the ordering and total dose of four successive rasters.
    """
    if split not in STEM_SPLITS or type(preview) is not bool:
        raise ValueError(f"Choose a split from {STEM_SPLITS} and a boolean preview flag")
    preserve = ()
    if isinstance(task, StructureDesign):
        design = task
    else:
        if task not in STEM_TASKS:
            raise ValueError(f"Supply a StructureDesign or one of {STEM_TASKS}")
        target = _TARGETS[split][1 if task == "preserve" else STEM_TASKS.index(task)]
        design = StructureDesign(task, 12, 7, target)
        if task == "preserve":
            preserve = target[:1]
    cases = tuple(_scenario(row, design.dopant_count > 1) for row in _CASES[split])
    pixels = 64 if preview else 512
    camera = ADFCamera(pixels=(pixels, pixels), pixel_dwell_s=15.9166666666667e-6*(512//pixels)**2,
                       current_pA=85.37, fwhm_A=1.1)
    return dict(design=design, manual=design.initial is not None, preserve_si=preserve,
                scenarios=cases, beam_keV=60., current_pA=35., camera=camera, monitor=PulseMonitor(),
                scan_order="interleaved" if preview else "raster", raster_bin=None if preview else 8,
                scan_passes=1 if preview else 4, electron_budget=16.e9, max_steps=16, max_dwell_s=10.)
