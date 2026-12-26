import pytest
import torch
from torch import nn

from rl_lab.networks import get_activation, make_mlp


def test_make_mlp_builds_expected_architecture():
    network = make_mlp(4, [8, 6], 2, hidden_activation="tanh", output_activation="relu")
    modules = list(network)
    assert [type(module) for module in modules] == [
        nn.Linear,
        nn.Tanh,
        nn.Linear,
        nn.Tanh,
        nn.Linear,
        nn.ReLU,
    ]
    assert modules[0].in_features == 4 and modules[0].out_features == 8
    assert modules[2].in_features == 8 and modules[2].out_features == 6
    assert modules[4].in_features == 6 and modules[4].out_features == 2
    assert network(torch.zeros(3, 4)).shape == (3, 2)


def test_make_mlp_identity_output_has_no_extra_activation_module():
    network = make_mlp(3, [], 2)
    assert len(network) == 1
    assert isinstance(network[0], nn.Linear)
    output = network(torch.ones(5, 3))
    assert output.shape == (5, 2)


def test_make_mlp_orthogonal_initialisation_zeros_biases():
    network = make_mlp(
        4,
        [4, 4],
        2,
        hidden_activation="relu",
        orthogonal_init=True,
        output_gain=0.01,
    )
    hidden_weight = network[0].weight.detach()
    torch.testing.assert_close(
        hidden_weight.T @ hidden_weight, 2.0 * torch.eye(4), atol=1e-5, rtol=1e-5
    )
    for module in network:
        if isinstance(module, nn.Linear):
            torch.testing.assert_close(module.bias, torch.zeros_like(module.bias))
    output_weight = network[-1].weight.detach()
    assert output_weight.shape == (2, 4)
    torch.testing.assert_close(
        output_weight @ output_weight.T, 1e-4 * torch.eye(2), atol=1e-6, rtol=1e-4
    )


def test_make_mlp_output_is_bounded_by_tanh():
    network = make_mlp(2, [4], 3, hidden_activation="relu", output_activation="tanh")
    output = network(torch.randn(10, 2) * 100.0)
    assert torch.all(output >= -1.0) and torch.all(output <= 1.0)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"input_dim": 0}, ValueError),
        ({"output_dim": 0}, ValueError),
        ({"hidden_sizes": [8, 0]}, ValueError),
        ({"hidden_sizes": [-4]}, ValueError),
        ({"hidden_sizes": [True]}, ValueError),
        ({"hidden_activation": "gelu"}, ValueError),
        ({"output_activation": "sigmoid"}, ValueError),
    ],
)
def test_make_mlp_rejects_invalid_arguments(kwargs, error):
    arguments = {"input_dim": 3, "hidden_sizes": [8], "output_dim": 2}
    arguments.update(kwargs)
    with pytest.raises(error):
        make_mlp(**arguments)


def test_get_activation_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unsupported activation"):
        get_activation("swish")
