"""Joint site commands shared by fabrication and irradiation."""
import gymnasium as gym
import numpy as np


def fabrication_spaces(n, slots, settings, **extra):
    """Common site observations and Si × neighbor × exposure commands."""
    spaces = gym.spaces
    actions = spaces.Discrete(9 * slots)
    return actions, spaces.Dict(dict(
        si_at_site=spaces.MultiBinary(n), target_si=spaces.MultiBinary((1, n)),
        protected=spaces.MultiBinary(n), atom_at_site=spaces.Box(0, n-1, (n,), np.int32),
        neighbors=spaces.Box(0, n-1, (n, 3), np.int32),
        budget=spaces.Box(0, max(settings.actions, settings.exposure), (2,), np.int32),
        action_mask=spaces.MultiBinary(int(actions.n)), **extra,
    ))


def site_observation(lattice, current, target, protected, atoms, **fields):
    """Keep the common site fields first, followed by each backend's original key order."""
    return dict(si_at_site=current.astype(np.int8), target_si=target[None].astype(np.int8),
                protected=protected.astype(np.int8), atom_at_site=atoms.astype(np.int32, copy=True),
                neighbors=lattice.neighbors.astype(np.int32), **fields)


def site_action_mask(moves, slots, remaining, done):
    """Expand legal neighbor moves in Si × neighbor × exposure order."""
    mask = np.zeros((slots, 3, 3), dtype=bool)
    if not done:
        mask[:len(moves)] = moves[..., None] & (np.arange(1, 4) <= remaining)
    return mask.ravel()


def encode_action(silicon_slot, neighbor_slot, exposure):
    """Pack zero-based Si and neighbor slots and 1–3 backend-specific exposure units."""
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
           for x in (silicon_slot, neighbor_slot, exposure)):
        raise ValueError("Beam commands require integer slots and exposure")
    if silicon_slot < 0 or not 0 <= neighbor_slot < 3 or not 1 <= exposure <= 3:
        raise ValueError("Choose a nonnegative Si slot, neighbor 0–2 and exposure 1–3")
    return 9 * int(silicon_slot) + 3 * int(neighbor_slot) + int(exposure) - 1


def decode_action(action):
    """Unpack an action into (silicon_slot, neighbor_slot, exposure in units)."""
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or action < 0:
        raise ValueError("Expected a nonnegative integer beam command")
    slot, pair = divmod(int(action), 9)
    neighbor, level = divmod(pair, 3)
    return slot, neighbor, level + 1


def legal_actions(observation):
    """Return the affordable joint commands at a public observation, including detours."""
    return np.flatnonzero(observation["action_mask"])


def silicon_sites(observation):
    """Return occupied site IDs in persistent Si slot order for a FabricationEnv observation."""
    sites = np.flatnonzero(observation["si_at_site"])
    return tuple(map(int, sites[np.argsort(observation["atom_at_site"][sites])]))
