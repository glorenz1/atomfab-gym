"""Train agents to construct custom silicon patterns on a graphene site graph."""
from gymnasium.envs.registration import register as _register, registry as _registry

from .environments.actions import decode_action, encode_action, legal_actions, silicon_sites
from .evaluation.structure_rewards import RewardTransition, StructureRewards
from .environments.design import RunSettings, StructureDesign
from .environments.fabrication import FabricationEnv
from .environments.irradiation import IrradiationEnv
from .environments.stem import STEMBoxActions, STEMEnv, STEMScenario
from .environments.stem_tasks import stem_config
from .physics.microscope import PulseMonitor

__all__ = ["FabricationEnv", "IrradiationEnv", "StructureDesign", "RunSettings", "StructureRewards",
           "RewardTransition", "STEMEnv", "STEMBoxActions", "STEMScenario", "PulseMonitor", "stem_config",
           "encode_action", "decode_action", "legal_actions", "silicon_sites"]

for _env_id, _entry_point in {
    "atomfab_gym/Fabrication-v0": "atomfab_gym.environments.fabrication:make_fabrication",
    "atomfab_gym/Irradiation-v0": "atomfab_gym.environments.irradiation:IrradiationEnv",
    "atomfab_gym/STEM-v0": "atomfab_gym.environments.stem:STEMEnv",
    "atomfab_gym/AtomicFabrication-v0": "atomfab_gym.environments.atomistic:AtomicFabricationEnv",
    "atomfab_gym/ContinuousControl-v0": "atomfab_gym.environments.continuous_control:ContinuousControlEnv",
}.items():
    if _env_id not in _registry:
        _register(id=_env_id, entry_point=_entry_point)
