"""Collision sampling and endpoint checks for user-provided atomistic responses."""
from functools import lru_cache, partial
from weakref import proxy

import numpy as np
from atomfab_gym.physics.units import FS, KB
from atomfab_gym.evaluation.structural_analysis import analyze, changes, defect_atoms, sheet_translation

AXIS = np.array([0.0, 0.0, 1.0])
INVALID = "invalid or unstable structure"


def local_cache(method, size):
    """Bound a collision cache to its owner without keeping the owner alive."""
    # A cached bound method would form a cycle until the next full collection.
    return lru_cache(maxsize=size)(partial(method.__func__, proxy(method.__self__)))


def temperature(velocities, masses):
    v = velocities - np.average(velocities, axis=0, weights=masses)
    return float(np.sum(masses[:, None] * (v * FS) ** 2) / ((3 * len(masses) - 3) * KB))


def endpoint(
    lattice, species, initial, frame, registration_origin=None, *, audit_lab=False, basin_offsets=None
):
    start, before = initial
    x = frame["unwrapped"]
    shift = (
        None
        if registration_origin is None
        else sheet_translation(lattice, x, registration_origin, species)
    )
    centers = shift if basin_offsets is None else basin_offsets + (0 if shift is None else shift)
    final = analyze(lattice, x, species, site_shift=centers)
    fields = dict(
        registration=("relaxed basins" if basin_offsets is not None else
                      "laboratory" if shift is None else "carbon scaffold"),
        sheet_translation_xy_A=None if shift is None else shift[:2].tolist(),
        coordination_defect_ids=np.flatnonzero(
            final.coordination != lattice.adj.sum(1)
        ).tolist(),
    )
    if audit_lab:
        lab = analyze(lattice, x, species) if shift is not None else final
        fields["lab_invalid_assignment_ids"] = np.flatnonzero(lab.site < 0).tolist()
        fields["lab_intact"] = lab.intact
    diff = changes(before, final, species, start["unwrapped"], x, lattice)
    defects = defect_atoms(lattice, final, before.site, before.graph)
    # Exclude bonds that the new, assigned site pair should lose in a valid
    # rearrangement. For an unassigned pair the last observed graph is the reference.
    unexpected = []
    for i, j in diff["bonds_lost"]:
        a, b = final.site[[i, j]]
        if min(a, b) < 0 or lattice.adj[a, b]:
            unexpected.append([i, j])
    fields["unexpected_lost_bonds"] = unexpected
    height = x[:, 2] - np.median(x[:, 2])
    vz = frame["velocities"][:, 2] - np.median(frame["velocities"][:, 2])
    escaping = [
        i for i in final.detached if abs(height[i]) > 5 and height[i] * vz[i] > 0
    ]
    silicon_ids = np.flatnonzero(species == 14)
    # Keep scalar diagnostics for existing single-dopant recordings.
    def silicon_values(a):
        values = a[silicon_ids]
        return values.item() if len(values) == 1 else values.tolist()
    return dict(
        **diff,
        **fields,
        ejecting_ids=escaping,
        defect_ids=sorted(defects),
        intact=final.intact,
        collision=final.collision,
        invalid_assignment_ids=np.flatnonzero(final.site < 0).tolist(),
        site_ids=final.site.tolist(),
        si_coordination=silicon_values(final.coordination),
        si_height_A=silicon_values(final.height),
        site_Si=silicon_values(final.site),
    )


def hold_evidence(hold):
    """Report independent geometry criteria throughout the sampled force-free hold."""

    def shared(key):
        return sorted(set.intersection(*(set(r[key]) for r in hold)))

    def edges(key):
        sets = [set(map(tuple, r[key])) for r in hold]
        return [list(pair) for pair in sorted(set.intersection(*sets))]

    lost, formed = edges("bonds_lost"), edges("bonds_formed")
    defects = shared("defect_ids")
    unexpected = (
        edges("unexpected_lost_bonds") if "unexpected_lost_bonds" in hold[0] else lost
    )
    return dict(
        persistent_unexpected_lost_bonds=unexpected,
        persistent_lost_bonds=lost,
        persistent_formed_bonds=formed,
        coordination_defect_ids=shared("coordination_defect_ids"),
        relative_unassigned_ids=shared("invalid_assignment_ids"),
        ever_unassigned_ids=sorted(
            set().union(*(r["invalid_assignment_ids"] for r in hold))
        ),
        ever_coordination_defect_ids=sorted(
            set().union(*(r["coordination_defect_ids"] for r in hold))
        ),
        failed_topology_readouts=sum(not r["intact"] for r in hold),
        ejecting_ids=shared("ejecting_ids"),
        bond_damage=bool(
            defects and any(i in defects or j in defects for i, j in unexpected)
        ),
        topology_intact_throughout=all(r["intact"] for r in hold),
    )


def classify(hold, *, complete, initial_sites=None):
    """Conservative force-free hold. A single reciprocal-looking frame cannot score."""
    last = hold[-1]
    if not complete or len(hold) < 2 or any(r["collision"] for r in hold):
        return INVALID

    def persistent(key):
        return set.intersection(*(set(r[key]) for r in hold))

    if persistent("ejecting_ids"):
        return "atom ejection"
    if persistent("defect_ids"):
        if "coordination_defect_ids" in last:
            evidence = hold_evidence(hold)
            if not evidence["bond_damage"]:
                return (
                    "coordination defect"
                    if evidence["coordination_defect_ids"]
                    else "other rearrangement"
                )
        return "bond damage"
    if not all(r["intact"] for r in hold):
        return INVALID
    if last["exchanges"] and all(r["exchanges"] == last["exchanges"] for r in hold):
        if initial_sites is not None:
            expected = np.array(initial_sites, copy=True)
            for a, b in last["exchanges"]:
                expected[[a, b]] = expected[[b, a]]
            if any(not np.array_equal(r["site_ids"], expected) for r in hold):
                return "other rearrangement"
        return "verified Si–C exchange"
    if persistent("buckling_inversions"):
        return "buckling inversion"
    if any(r["bonds_lost"] or r["bonds_formed"] or r["exchanges"] for r in hold):
        return "other rearrangement"
    if initial_sites is not None and any(
        not np.array_equal(r["site_ids"], initial_sites) for r in hold
    ):
        return "other rearrangement"
    return "no change"


def next_hit(rates, remaining_s, rng):
    rates = np.asarray(rates, float)
    if (
        rates.ndim != 1
        or np.any(rates < 0)
        or not np.all(np.isfinite(rates))
        or not np.isfinite(remaining_s)
        or remaining_s < 0
    ):
        raise ValueError("Expected finite nonnegative rates and dwell")
    total = rates.sum()
    if total:
        wait = rng.exponential(1 / total)
        if wait < remaining_s:
            return wait, int(rng.choice(len(rates), p=rates / total))
    return remaining_s, None


def can_verify_intact(label):
    """Can this complete hold still yield a verified non-damage outcome?

    Use only with a verifier that requires agreement with this label.
    A false result does not establish damage. A skipped continuation must
    stay unresolved and count towards the total number of trials.
    """
    return label in ("verified Si–C exchange", "no change", "buckling inversion")


def can_verify_product(label):
    """Can this hold classification ever yield a resolved product?"""
    return can_verify_intact(label) or label in ("atom ejection", "bond damage")


def verify_product(lat, z, positions, structure, hold, label, record, minimum):
    """Check the actual held product against relaxation with the same force provider."""
    evidence = hold_evidence(hold)
    record.update(classification=label, ejected_ids=tuple(evidence["ejecting_ids"]),
                  broken_bonds=tuple(map(tuple, evidence["persistent_unexpected_lost_bonds"])),
                  defect_ids=tuple(evidence["coordination_defect_ids"]))
    if label == "atom ejection":
        return dict(record, outcome="damage", damage=True)
    if not can_verify_product(label):
        return dict(record, reason=label)

    # Relax the actual post-impact coordinates. Never exchange or delete atoms here.
    final = record["positions_A"]
    final = final - sheet_translation(lat, final, positions, z)
    product, st, fmax = minimum(final)
    record.update(positions_A=product, max_force_eV_A=fmax)
    if label == "bond damage":
        if any(not st.graph[a, b] and (st.coordination[a] < 3 or st.coordination[b] < 3)
               for a, b in record["broken_bonds"]):
            return dict(record, outcome="damage", damage=True)
        return dict(record, reason="bond loss did not survive relaxation")
    if not st.intact or any(not np.array_equal(r["site_ids"], st.site) for r in hold):
        return dict(record, reason="hold and relaxed product disagree")
    pairs = tuple(map(tuple, hold[-1]["exchanges"]))
    inverted = (structure.height * st.height < 0) & (z == 14)
    if pairs:
        return dict(record, outcome="exchange", exchanges=pairs, damage=False)
    if inverted.any() or label == "buckling inversion":
        held = set.intersection(*(set(f["buckling_inversions"]) for f in hold))
        if not held or held != set(np.flatnonzero(inverted)):
            return dict(record, reason="unverified buckling change")
        return dict(record, outcome="buckling inversion", damage=False)
    return dict(record, outcome="no change", damage=False)
