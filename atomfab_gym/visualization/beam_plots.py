"""Notebook figures for measured single-exposure outcomes (optional Matplotlib dependency)."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle


def geometry(env, pair, offset_A, *, anchor_id=None):
    """Plot the reset slab and commanded focus in the image centered on the pair's carbon."""
    si, c = pair
    x = env.lattice.delta(env.initial["positions"] - env.initial["positions"][c])
    anchor = c if anchor_id is None else anchor_id
    focus = env.lattice.delta(x[anchor] + np.r_[offset_A, 0.])[:2]
    fig, ax = plt.subplots(figsize=(6, 4.4), layout="constrained")
    a, b = np.where(np.triu(env.structure.graph, 1))
    inside = np.all(np.isclose(env.lattice.delta(x[b]-x[a]), x[b]-x[a]), axis=1)
    ax.add_collection(LineCollection(np.stack((x[a[inside], :2], x[b[inside], :2]), axis=1),
                                     colors="0.76", linewidths=1, zorder=1))
    for z, label, color in ((6, "C", "0.42"), (14, "Si", "#247ab4")):
        sites = x[env.species == z]
        ax.scatter(sites[:, 0], sites[:, 1], s=36, color=color, label=label)
    ax.plot(*x[[si, c], :2].T, color="black", linewidth=1.6, label="Scan bond")
    if anchor not in pair:
        ax.scatter(*x[anchor, :2], s=85, facecolors="none", edgecolors="crimson", label="Beam anchor")
    for atom in dict.fromkeys((*pair, anchor)):
        ax.annotate(str(atom), x[atom, :2], xytext=(4, 5), textcoords="offset points")
    ax.scatter(*focus, marker="+", s=90, color="crimson", label="Focus (+z)")
    ax.add_patch(Circle(focus, env.config.probe.fwhm_A/2, fill=False, color="crimson",
                        linestyle="--", label="Probe FWHM at waist"))
    ax.set(xlabel="x relative to C (Å)", ylabel="y relative to C (Å)", aspect="equal", title="Initial specimen and beam focus")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    return fig


def alignment_curve(points, distances, *, xlabel="Distance along Si → C (Å)"):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True, sharey=True, layout="constrained")
    extent = np.min(distances), np.max(distances)
    margin = (extent[1] - extent[0]) * .06 or .05
    for ax, key, title in zip(axes, ("exchange", "damage"), ("Verified pair exchange", "Persistent damage")):
        rates = [p[key] for p in points]
        y = np.asarray([r["probability"] for r in rates], dtype=float)
        bounds = np.asarray([r["wilson95"] for r in rates], dtype=float)
        ax.plot(distances, y, "o-", color="#216889")
        ax.vlines(distances, bounds[:, 0], bounds[:, 1], color="#216889", lw=2)
        ax.set(title=title, xlabel=xlabel, ylim=(-.05, 1.08),
               xlim=(extent[0]-margin, extent[1]+margin))
        for x, r in zip(distances, rates):
            if not r["classified"]:
                ax.text(x, .5, "n/a", ha="center")
    axes[0].set_ylabel("Probability per classifiable dwell")
    return fig


def alignment_map(points, xs, ys, *, atoms=None):
    """One cell per sampled focus. With atomic overlays, include spill and progress."""
    metrics = [("exchange", "Verified pair exchange"), ("damage", "Persistent damage")]
    if atoms is not None:
        metrics += [("unintended", "Unintended exchange"), ("progress", "Expected distance reduction")]
    rows = len(metrics) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(10, 4.5 * rows), layout="constrained")
    lookup = {tuple(p["setting"]["offset_A"]): p for p in points}
    for ax, (key, title) in zip(axes.flat, metrics):
        progress = key == "progress"
        field = "mean" if progress else "probability"
        values = np.array([[lookup[x, y][key][field] for x in xs] for y in ys], dtype=float)
        limit = max(1., np.nanmax(np.abs(values), initial=0)) if progress else 1.
        cmap = plt.get_cmap("RdBu" if progress else "Blues").with_extremes(bad="0.82")
        mesh = ax.pcolormesh(xs, ys, values, shading="nearest", cmap=cmap, edgecolors="0.8",
                             vmin=-limit if progress else 0, vmax=limit)
        if atoms is not None:
            xy, species = atoms
            ax.autoscale(False)
            for z, color in [(6, "0.42"), (14, "#247ab4")]:
                ax.scatter(*xy[species == z].T, s=40, c=color, edgecolors="white")
            ax.scatter(0, 0, s=90, facecolors="none", edgecolors="#159466", lw=2)
        if atoms is None or max(len(xs), len(ys)) <= 7:
            for (j, i), value in np.ndenumerate(values):
                r = lookup[xs[i], ys[j]][key]
                label = f"n={r['classified']}" if progress else f"{r['events']}/{r['classified']}"
                ax.annotate(label if r["classified"] else "n/a", (xs[i], ys[j]), ha="center", va="center",
                            xytext=(0, -11 if atoms is not None else 0), textcoords="offset points",
                            fontsize=8, color="white" if value > .55 else "black")
        ax.set(xlabel="x offset from C (Å)", ylabel="y offset from C (Å)", title=title, aspect="equal")
        fig.colorbar(mesh, ax=ax, shrink=.8, label="Hops" if progress else "Probability per classifiable dwell")
    return fig


def recoil_distribution(points):
    fig, ax = plt.subplots(figsize=(6.5, 3), layout="constrained")
    energies = [hit["energy_eV"] for point in points for trial in point["trials"] for hit in trial["recoils"]]
    if energies:
        ax.hist(energies, bins="auto", color="#377b9d", edgecolor="white")
    else:
        ax.text(.5, .5, "No sampled recoils", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Nuclear kinetic-energy change per collision (eV)", ylabel="Recorded collisions",
           title=f"Si–C line scan · {len(energies)} sampled recoils")
    return fig


def path_figure(env, chosen, label):
    # Keep each nucleus in its original periodic image throughout the trajectory.
    frames = env.frames
    c = chosen[1]
    start = env.lattice.delta(frames[0]["unwrapped"] - frames[0]["unwrapped"][c])
    dr = np.stack([f["displacement"] for f in frames])
    path = start + dr
    time = [f["time_fs"] for f in frames]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, index, title in zip(axes[:2], [0, -1], ["Initial", "Last recorded · paths in grey"]):
        for z, color in [(6, "0.42"), (14, "#247ab4")]:
            ax.scatter(*path[index, env.species == z, :2].T, s=26, color=color)
        for atom in chosen:
            ax.annotate(str(atom), path[index, atom, :2], xytext=(4, 4), textcoords="offset points")
        ax.set(title=title, aspect="equal", xlabel="x from initial C (Å)", ylabel="y (Å)")
    axes[1].plot(path[:, :, 0], path[:, :, 1], lw=.7, color="0.65", zorder=0)
    for atom, color in zip(chosen, ("#247ab4", "0.42")):
        axes[2].plot(time, np.linalg.norm(dr[:, atom], axis=1), label=f"Atom {atom}", color=color)
    axes[2].axvline(env.config.motion.dt_fs * env.config.motion.impact_steps,
                    color="crimson", ls=":", label="Hold begins")
    axes[2].set(xlabel="MD time (fs)", ylabel="3D displacement (Å)")
    axes[2].legend()
    fig.suptitle(label)
    plt.show()
