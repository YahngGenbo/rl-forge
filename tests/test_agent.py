import numpy as np
import pytest

from rl_lab import Agent


def test_agent_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        Agent()  # type: ignore[abstract]


def test_partial_agent_is_still_abstract():
    class PartialAgent(Agent):
        def act(self, observation, *, deterministic=False):
            return 0

    with pytest.raises(TypeError):
        PartialAgent()  # type: ignore[abstract]


def test_minimal_agent_satisfies_interface():
    class ConstantAgent(Agent):
        def __init__(self) -> None:
            self.saved = False

        def act(self, observation, *, deterministic=False):
            return 0

        def update(self, *args, **kwargs):
            return {"loss": 0.0}

        def save(self, path):
            self.saved = True

        @classmethod
        def load(cls, path, **kwargs):
            return cls()

    agent = ConstantAgent()
    assert agent.act(np.zeros(2, dtype=np.float32)) == 0
    assert agent.update() == {"loss": 0.0}
    agent.save("unused")
    assert agent.saved
    assert isinstance(ConstantAgent.load("unused"), ConstantAgent)
