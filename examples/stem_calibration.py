"""Check apparent scale and translation-invariant endpoint signatures on archived MAADF data."""
import argparse
from collections import Counter
from importlib import resources
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from atomfab_gym import STEMScenario
from atomfab_gym.perception import locate_peaks, projected_shell
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.physics.registration import graphene_frame, shell_phase, sublattice_change
from atomfab_gym.simulation.stem import OPEN, STEMResponse, projected_offsets
if __package__:
    from .stem_images import recordings, read_stack, reference_shell
else:
    from stem_images import recordings, read_stack, reference_shell


FIELD = (30., 30.)
SCREENS = ("joint", "lattice", "raw")


def check_geometry():
    """Evaluate projected site locations in separate archived relaxed specimens."""
    lat = Lattice(4, 3, bond=1.42)
    with np.load(resources.files("atomfab_gym.data").joinpath("stem_preparations.npz"), allow_pickle=False) as data:
        for name in ("iso", "ring", "shared", "tri"):
            sites = data[name+"_sites"]
            adjacent = lat.adj[sites].any(0)
            adjacent[sites] = False
            observed = data[name+"_xy"] - lat.positions[:, :2]
            observed -= np.rint(observed/lat.box[:2])*lat.box[:2]
            observed -= np.median(observed, axis=0)
            pred = projected_offsets(lat, sites)
            errors = [np.linalg.norm(observed-shift, axis=1) for shift in (0., pred)]
            print(name, "adjacent carbon MAE Å", [round(float(e[adjacent].mean()), 4) for e in errors],
                  "C32 error Å", [round(float(e[32]), 4) for e in errors])


def measure(image, label):
    # Extract from the detector before reading any coordinates or beam actions.
    small = image.astype(float).reshape(128, 4, 128, 4).mean((1, 3)).astype(np.float32)
    frame = graphene_frame(small, FIELD)
    peaks = locate_peaks(image, FIELD, 1)
    if frame is None or len(peaks) != 1:
        raise ValueError("Expected the archived single-column recordings")
    center = peaks[0]
    shell = projected_shell(image, FIELD, center)
    phase = shell_phase(shell)
    background = frame.sublattice(small, FIELD, center)
    agrees = sublattice_change(phase, background) is False

    if float(label["All parameters"]["image_parameters"][0]) != 3.:
        raise ValueError("Unexpected field of view")
    coords = label["Classified coordinates"]
    (point,) = coords["dopants"]
    xy = np.asarray(point[:2])[::-1]*30/666
    carbon = np.asarray(coords["graphene"])[:, 1::-1]*30/666
    spacing = np.median(cKDTree(carbon).query(carbon, 4)[0][:, 1:])
    reference = reference_shell(label, xy)
    expected = shell_phase(reference-xy)
    joint = sublattice_change(phase, expected) is False and np.linalg.norm(center-xy) < .71
    return dict(scale=frame.field_scale, spacing=spacing, distortion=frame.distortion,
                center=center, xy=xy, directions=shell, neighbors=reference, expected=expected,
                joint=phase if joint else None, lattice=phase if agrees else None, raw=phase)


def load(source):
    frames, pairs = [], []
    for split, name, files in recordings(source):
        images = np.load(BytesIO(read_stack(*files["ADF"], "data.npy")), allow_pickle=False)
        labels = json.loads(read_stack(*files["Label"], "metadata.json"))["metadata"]
        previous = None
        for j in sorted(int(i) for i in labels if i.isdigit()):
            label = labels[str(j)]
            current = dict(measure(images[j], label), group=name, split=split, index=j)
            # Keep raw metadata separate from all image-derived quantities.
            # Used only for retrospective registration sensitivity checks.
            current["drift"] = label.get("Drift")
            current["shift"] = label.get("Beam shift xy (nm)")
            frames.append(current)
            if previous is not None:
                # The command based on the earlier image is stored with the later one.
                if j != previous["index"]+1 or float(label["Dwell time s"]) != 5.:
                    raise ValueError("Expected consecutive frames with five-second commands")
                beam = np.asarray(label["Beam position"])[::-1]*30
                pairs.append((previous, current, beam))
            previous = current
    return frames, pairs


def check_spacing(frames):
    # The first Si shell can differ from the undisturbed carbon lattice.
    distances = [r["scale"]*np.linalg.norm(r["neighbors"]-r["xy"], axis=1)
                 for r in frames if r["split"] == "train" and r["joint"] is not None]
    radius = float(np.median(distances))
    print("training median projected Si shell Å", radius)
    for split in ("train", "validation", "test", "all"):
        rows = [r for r in frames if split == "all" or r["split"] == split]
        metrics, worst = [], []
        for r in rows:
            scale, d = r["scale"], r["spacing"]
            metrics.append([scale, d, scale*d, r["distortion"]])
            if r["joint"] is None:
                continue
            err = []
            for length in (1.42, 1.42/scale, radius/scale):
                aims = r["center"] + length*r["directions"]
                cost = cdist(aims, r["neighbors"])
                err.append(cost[linear_sum_assignment(cost)].max()*scale)
            worst.append(err)
        print(split, len(rows), "scale, spacing, corrected, distortion (2.5,50,97.5 percentiles)")
        print(np.quantile(metrics, [.025, .5, .975], axis=0).round(4))
        print("joint triples", len(worst), "median worst aim error Å", np.median(worst, 0).round(4))
        print("lattice calls by reference shell", Counter(len(r["neighbors"]) for r in rows
                                                         if r["lattice"] is not None))


def forecast(pairs, screen):
    lat = Lattice(8, 5, pbc=OPEN, bond=1.42)
    initial = 90
    center = lat.positions[initial, :2]
    arms = lat.positions[lat.neighbors[initial], :2]-center
    phase = shell_phase(arms)
    odd = lat.hops[initial] % 2 == 1
    w = STEMScenario().fwhm_A
    profiles = dict(default=STEMScenario(), narrow=STEMScenario(fwhm_A=1.1),
                    wide=STEMScenario(fwhm_A=5.328), dft=STEMScenario(thresholds="dft"))
    for factor in (1.5, 2, 3):
        profiles[f"core{factor}"] = STEMScenario(core_halo_A=(1.1, factor*w))
    profiles["projected"] = STEMScenario(pbe_projection=True)
    profiles["projected-core3"] = STEMScenario(pbe_projection=True, core_halo_A=(1.1, 3*w))
    models = {k: STEMResponse(lat, v, 60., 90.) for k, v in profiles.items()}
    for first, last, beam in pairs:
        flip = sublattice_change(first[screen], last[screen])
        if first[screen] is None:
            continue
        start = dict(group=first["group"], split=first["split"], frame=first["index"], flip=flip)
        if flip is None:
            yield start
            continue
        if screen == "joint":
            origin, direction = first["xy"], first["expected"]
        else:
            origin, direction = first["center"], first[screen]
        # Rotations by 120 degrees permute ideal equivalent neighbors.
        point = complex(*(beam-origin))*np.exp(1j*np.angle(phase/direction)/3)
        xy = np.array([point.real, point.imag])
        scaled = xy*first["scale"]
        gap = np.linalg.norm(arms-scaled, axis=1).min()
        predicted = {}
        for key, model in (("nominal", models["default"]), *models.items()):
            action = xy if key == "nominal" else scaled
            result = model.isolated_endpoint(initial, center+action, 5.)
            sites = result["sites"]
            predicted[key] = float(sites[odd].sum()/sites.sum())
        yield dict(start, gap=float(gap), forecast=predicted)


def summarize(rows):
    keys = list(next(row["forecast"] for row in rows if row["flip"] is not None))
    print("models", keys)
    for split in ("train", "validation", "test", "all"):
        sub = [r for r in rows if split == "all" or r["split"] == split]
        known = [r for r in sub if r["flip"] is not None]
        y = np.array([r["flip"] for r in known])
        p = np.array([list(r["forecast"].values()) for r in known])
        score = -np.log(np.where(y[:, None], p, 1-p))
        print(split, "starts, resolved, flips", len(sub), len(y), y.sum(),
              "recordings", len({r["group"] for r in known}), "loss", score.mean(0).round(4))
        if split != "all":
            continue
        gap = np.array([r["gap"] for r in known])
        for low, high in ((0., .5), (.5, 1.), (1., np.inf)):
            keep = (gap >= low) & (gap < high)
            if keep.any():
                print("offset ≥", low, "events", y[keep].sum(), "/", keep.sum(),
                      "predicted", p[keep].mean(0).round(4))
        # Resample entire recordings with replacement, retaining the event denominator.
        blocks = sorted({r["group"] for r in known})
        b = np.array([[sum(r["flip"] for r in known if r["group"] == group),
                       sum(1 for r in known if r["group"] == group)] for group in blocks])
        rg = np.random.default_rng(82051)
        samples = b[rg.integers(len(b), size=(10000, len(b)))].sum(1)
        print("95% recording bootstrap", np.quantile(samples[:, 0]/samples[:, 1], [.025, .975]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Directory of original MAADF ZIPs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check_geometry()
    if args.source is None:
        parser.exit()
    frames, pairs = load(args.source)
    print(len(frames), "frames", len(pairs), "pairs")
    check_spacing(frames)
    estimates = {}
    for name in SCREENS:
        print(name)
        estimates[name] = list(forecast(pairs, name))
        summarize(estimates[name])
    if args.output:
        args.output.write_text(json.dumps(estimates, indent=2, allow_nan=False))
