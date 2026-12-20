"""Control a simulated STEM from detector images or build structures on a site graph."""
from gymnasium.envs.registration import register as _register, registry as _registry

from .environments.actions import decode_action, encode_action, legal_actions, silicon_sites
from .evaluation.structure_rewards import RewardTransition, StructureRewards
from .environments.design import RunSettings, StructureDesign
from .environments.fabrication import FabricationEnv
from .environments.irradiation import IrradiationEnv
from .environments.stem import STEMBoxActions, STEMEnv, STEMScenario
from .environments.stem_tasks import stem_config
from .physics.microscope import PulseMonitor

__all__ = [
    "STEMEnv", "stem_config", "STEMBoxActions", "STEMScenario", "PulseMonitor",
    "FabricationEnv", "StructureDesign", "RunSettings", "RewardTransition", "StructureRewards",
    "encode_action", "decode_action", "legal_actions", "silicon_sites", "IrradiationEnv",
]

for _env_id, _entry_point in {
    "atomfab_gym/STEM-v0": "atomfab_gym.environments.stem:STEMEnv",
    "atomfab_gym/Fabrication-v0": "atomfab_gym.environments.fabrication:FabricationEnv",
    "atomfab_gym/Irradiation-v0": "atomfab_gym.environments.irradiation:IrradiationEnv",
}.items():
    if _env_id not in _registry:
        _register(id=_env_id, entry_point=_entry_point)
