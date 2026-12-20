"""Localize one bright column in uncropped frames from doi:10.5281/zenodo.10626248.

Use the five original ZIPs in a directory. No annotations, crop centers or frame
history enter either estimator. Compare to archived detections after prediction.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from atomfab_gym.agents.stem import locate_peaks, projected_shell


ARCHIVES = {
    "greedyratesv3": "7fadc94f611c616950abf85f5e630b9637e5500bfbe4eabb790394aad6894edd",
    "greedyratesv5": "38ad1dac89b7ad498bf92bf782cef3e4bf8296166e766cc4ae57cb61d3717e01",
    "greedyhorizontal": "9c9358e4bdfd1d3a325b0ab85c4854d57db218fc07fb642b4638326341e001e3",
    "on Si": "6f64f6cb7859ea816d404ed5bc1fa5434aa81ece70f5085f290d60579434eee4",
    "greedyshort": "41e0eceef8783a0a09e2d21348314290407a733cd259f28d46c64a37aa26c15e",
}


def recordings(source):
    members = {}
    for stem, checksum in ARCHIVES.items():
        path = source / (stem + ".zip")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise ValueError(f"Unexpected archive {path}")
        with ZipFile(path) as z:
            for name in z.namelist():
                match = re.fullmatch(r"Exp-([0-9]{3})-(Label|ADF)-stack\.ndata1", name)
                if match:
                    members.setdefault("Exp"+match[1], {})[match[2]] = path, name
    # Reuse the original recording-level split, including unpaired recordings
    # when assigning groups. Exclude those lacking raw data only at scoring.
    order = sorted(members, key=lambda g: hashlib.sha256(("stem-pilot-1/"+g).encode()).digest())
    k = round(.2*len(order))
    for index, group in enumerate(order):
        if len(members[group]) == 2:
            split = "test" if index < k else "validation" if index < 2*k else "train"
            yield split, group, members[group]


def read_stack(path, member, filename):
    with ZipFile(path) as z, ZipFile(BytesIO(z.read(member))) as data:
        return data.read(filename)


def reference_shell(label, center):
    """Prior geometry screen on annotation positions, without any intensity scores."""
    xy = np.asarray(label["Classified coordinates"]["graphene"])[:, 1::-1]*30/666
    distances = np.linalg.norm(xy-center, axis=1)
    inner = xy[distances < 2.]
    if (len(inner) not in (3, 4) or distances.min() < 1.1
            or distances[distances >= 2.].min() - distances[distances < 2.].max() < .15):
        return np.empty((0, 2))
    x, y = (inner-center).T
    angles = np.sort(np.arctan2(y, x))
    gaps = np.diff(angles, append=angles[0]+2*np.pi)
    return inner if max(abs(gaps-2*np.pi/len(inner))) <= np.pi/6 else np.empty((0, 2))


def score(files):
    frames = np.load(BytesIO(read_stack(*files["ADF"], "data.npy")), allow_pickle=False)
    labels = json.loads(read_stack(*files["Label"], "metadata.json"))["metadata"]
    errors = []
    for j in sorted(int(i) for i in labels if i.isdigit()):
        image = frames[j]
        peaks = locate_peaks(image, (30., 30.), 1)
        shell = projected_shell(image, (30., 30.), peaks[0]) if len(peaks) else []
        pixel = np.array(np.unravel_index(np.argmax(image), image.shape))[::-1]
        raw = (pixel+.5)*30/np.array(image.shape)[::-1]
        label = labels[str(j)]
        if float(label["All parameters"]["image_parameters"][0]) != 3.:
            raise ValueError("Expected a 3 nm field")
        (point,) = label["Classified coordinates"]["dopants"]
        xy = np.array(point[:2])[::-1]*30/666  # archived 666 × 666 label grid
        neighbors = reference_shell(label, xy)
        worst = np.inf
        if len(neighbors) == len(shell) == 3:
            distances = cdist(neighbors, peaks[0] + 1.42*shell)
            worst = distances[linear_sum_assignment(distances)].max()
        errors.append([np.linalg.norm(peaks[0]-xy) if len(peaks) else np.inf,
                       np.linalg.norm(raw-xy), len(neighbors), len(shell), worst])
    return np.array(errors)


def report(groups):
    # Resample whole recordings, preserving pairing and the frame-weighted estimand.
    errors = np.vstack(groups)
    rg = np.random.default_rng(62713)
    totals = np.array([[*(e[:, :2] < .71).sum(0), len(e)] for e in groups])
    sums = totals[rg.integers(len(groups), size=(5000, len(groups)))].sum(1)
    rates = sums[:, :2]/sums[:, 2:]
    for i, name in enumerate(("filtered", "brightest")):
        print(name, (errors[:, i] < .71).sum(), "/", len(errors),
              "median Å", np.median(errors[:, i]),
              "95% block interval", np.quantile(rates[:, i], [.025, .975]))
    print("paired difference interval", np.quantile(rates[:, 0]-rates[:, 1], [.025, .975]))
    ref, pred, worst = errors[:, 2:].T
    print("Rows archived geometry, columns raw estimate (unresolved, three, four)")
    for k in (0, 3, 4):
        print([int(sum((ref == k) & (pred == m))) for m in (0, 3, 4)])
    print("three aims within 0.71 Å", sum(worst < .71), "of", sum(ref == 3),
          "reference triples and", sum(pred == 3), "proposed triples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    data = {key: {} for key in ("train", "validation", "test")}
    for split, name, files in recordings(parser.parse_args().source):
        data[split][name] = score(files)
    for split, entries in data.items():
        print(split, len(entries), "recordings")
        report([entries[name] for name in sorted(entries)])
