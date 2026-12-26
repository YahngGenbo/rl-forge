"""Agent interfaces, algorithm implementations and a small factory registry."""

from pathlib import Path
from typing import Any

from gymnasium import spaces

from rl_lab.agents._utils import load_torch_payload
from rl_lab.agents.base import Action, Agent
from rl_lab.agents.ddpg import DDPG
from rl_lab.agents.dqn import DQN
from rl_lab.agents.ppo import PPO
from rl_lab.agents.sac import SAC
from rl_lab.agents.td3 import TD3

_ALGORITHMS: dict[str, type[Agent]] = {
    "dqn": DQN,
    "ppo": PPO,
    "ddpg": DDPG,
    "td3": TD3,
    "sac": SAC,
}


def algorithm_names() -> tuple[str, ...]:
    """Return the algorithm identifiers accepted by :func:`make_agent`."""
    return tuple(_ALGORITHMS)


def make_agent(
    algorithm: str,
    observation_space: spaces.Space[Any],
    action_space: spaces.Space[Any],
    *,
    device: str = "auto",
    seed: int = 0,
    **kwargs: Any,
) -> Agent:
    """Instantiate an algorithm by name with its hyperparameters."""
    key = algorithm.lower()
    if key not in _ALGORITHMS:
        supported = ", ".join(_ALGORITHMS)
        raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of ({supported})")
    return _ALGORITHMS[key](observation_space, action_space, device=device, seed=seed, **kwargs)


def load_agent(path: str | Path, *, device: str = "cpu", algorithm: str | None = None) -> Agent:
    """Load an agent checkpoint, detecting the algorithm from the payload."""
    key = algorithm
    if key is None:
        payload = load_torch_payload(path, device=device)
        key = payload.get("algorithm")
        if not isinstance(key, str):
            raise ValueError(f"Checkpoint {path} does not record its algorithm")
    key = key.lower()
    if key not in _ALGORITHMS:
        supported = ", ".join(_ALGORITHMS)
        raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of ({supported})")
    loader = _ALGORITHMS[key].load
    return loader(path, device=device)


__all__ = [
    "DDPG",
    "DQN",
    "PPO",
    "SAC",
    "TD3",
    "Action",
    "Agent",
    "algorithm_names",
    "load_agent",
    "make_agent",
]
