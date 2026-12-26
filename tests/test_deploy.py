import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from gymnasium import spaces

from rl_lab.agents import DQN, SAC
from rl_lab.deploy import (
    LinearLayer,
    export_checkpoint,
    export_policy,
    export_policy_header,
    policy_to_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def tiny_layers() -> list[LinearLayer]:
    return [
        LinearLayer(
            weight=np.array([[1.0, -2.0], [0.5, 3.0]], dtype=np.float32),
            bias=np.array([0.25, -0.5], dtype=np.float32),
            activation="tanh",
        ),
        LinearLayer(
            weight=np.array([[2.0, -1.0]], dtype=np.float32),
            bias=np.array([0.1], dtype=np.float32),
            activation="identity",
        ),
    ]


def numpy_forward(layers: list[LinearLayer], observation: list[float]) -> np.ndarray:
    x = np.asarray(observation, dtype=np.float32)
    for layer in layers:
        weight = np.asarray(layer.weight, dtype=np.float32)
        bias = np.asarray(layer.bias, dtype=np.float32)
        x = (weight @ x + bias).astype(np.float32)
        if layer.activation == "relu":
            x = np.maximum(x, np.float32(0.0))
        elif layer.activation == "tanh":
            x = np.tanh(x).astype(np.float32)
    return x


def find_infer_binary() -> Path | None:
    override = os.environ.get("RL_DEPLOY_INFER")
    candidates = [Path(override)] if override else []
    for bin_dir in (REPO_ROOT / "build/cpp/bin", REPO_ROOT / "build/bin"):
        candidates.extend([bin_dir / "rl_deploy_infer", bin_dir / "rl_deploy_infer.exe"])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def test_export_policy_writes_expected_rlp1_layout(tmp_path: Path):
    layers = tiny_layers()
    path = export_policy(tmp_path / "nested" / "tiny.rlp", layers)

    raw = path.read_bytes()
    magic, version, input_dim, output_dim, num_layers = struct.unpack_from("<4sIIII", raw, 0)
    assert magic == b"RLP1"
    assert (version, input_dim, output_dim, num_layers) == (1, 2, 1, 2)

    offset = 20
    for layer, activation_id in zip(layers, [2, 0], strict=True):
        in_dim, out_dim, activation = struct.unpack_from("<III", raw, offset)
        offset += 12
        assert (in_dim, out_dim, activation) == (
            layer.weight.shape[1],
            layer.weight.shape[0],
            activation_id,
        )
        float_count = layer.weight.size + layer.bias.size
        values = struct.unpack_from(f"<{float_count}f", raw, offset)
        offset += 4 * float_count
        expected = np.concatenate(
            [layer.weight.astype("<f4").ravel(), layer.bias.astype("<f4").ravel()]
        )
        np.testing.assert_array_equal(np.asarray(values, dtype=np.float32), expected)

    assert offset == len(raw)
    assert policy_to_bytes(layers) == raw


def test_export_policy_accepts_numpy_scalars_and_converts_to_float32(tmp_path: Path):
    layers = [
        LinearLayer(
            weight=np.array([[1.5, -0.25]], dtype=np.float64),
            bias=np.array([0.125], dtype=np.float64),
            activation="relu",
        )
    ]
    raw = policy_to_bytes(layers)
    _, _, input_dim, output_dim, num_layers = struct.unpack_from("<4sIIII", raw, 0)
    assert (input_dim, output_dim, num_layers) == (2, 1, 1)
    floats = struct.unpack_from("<3f", raw, 32)
    assert floats == pytest.approx((1.5, -0.25, 0.125))


def make_invalid_layers() -> list[tuple[object, type[Exception]]]:
    valid_weight = np.ones((2, 2), dtype=np.float32)
    valid_bias = np.zeros(2, dtype=np.float32)
    return [
        ([], ValueError),
        ("not a layer list", TypeError),
        ([object()], TypeError),
        ([LinearLayer(np.ones(2, dtype=np.float32), valid_bias)], ValueError),
        ([LinearLayer(valid_weight, np.zeros(3, dtype=np.float32))], ValueError),
        (
            [LinearLayer(np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32))],
            ValueError,
        ),
        ([LinearLayer(valid_weight, valid_bias, activation="sigmoid")], ValueError),
        ([LinearLayer(valid_weight, valid_bias, activation="Tanh")], ValueError),
        ([LinearLayer(valid_weight, valid_bias, activation=None)], ValueError),
        (
            [LinearLayer(np.array([[np.nan, 0.0], [0.0, 1.0]], dtype=np.float32), valid_bias)],
            ValueError,
        ),
        (
            [LinearLayer(np.array([[np.inf, 0.0], [0.0, 1.0]], dtype=np.float32), valid_bias)],
            ValueError,
        ),
        ([LinearLayer(valid_weight, np.array([0.0, np.nan], dtype=np.float32))], ValueError),
        (
            [
                LinearLayer(np.ones((2, 3), dtype=np.float32), valid_bias),
                LinearLayer(np.ones((1, 4), dtype=np.float32), np.zeros(1, dtype=np.float32)),
            ],
            ValueError,
        ),
        (
            [LinearLayer(valid_weight, valid_bias)] * 65,
            ValueError,
        ),
    ]


@pytest.mark.parametrize(("layers", "error"), make_invalid_layers())
def test_export_rejects_invalid_layers_without_writing_file(tmp_path: Path, layers, error):
    output = tmp_path / "bad.rlp"
    with pytest.raises(error):
        export_policy(output, layers)  # type: ignore[arg-type]
    assert not output.exists()


def test_export_policy_header_embeds_identical_blob(tmp_path: Path):
    layers = tiny_layers()
    binary = export_policy(tmp_path / "tiny.rlp", layers)
    header = export_policy_header(
        tmp_path / "include" / "tiny_policy.h", layers, prefix="demo_policy"
    )

    text = header.read_text(encoding="utf-8")
    assert "Auto-generated by rl_lab.deploy.export_policy_header" in text
    assert "#ifndef RL_DEPLOY_DEMO_POLICY_DATA_H" in text
    assert "static const unsigned char demo_policy_data[] = {" in text
    assert "static const size_t demo_policy_data_len = sizeof(demo_policy_data);" in text

    blob = bytes(int(hex_byte, 16) for hex_byte in re.findall(r"0x([0-9a-fA-F]{2})", text))
    assert blob == binary.read_bytes()


@pytest.mark.parametrize("prefix", ["", "1policy", "bad-name", "has space", "a.b", "名字"])
def test_export_policy_header_rejects_invalid_prefix(tmp_path: Path, prefix: str):
    output = tmp_path / "bad.h"
    with pytest.raises(ValueError, match="prefix"):
        export_policy_header(output, tiny_layers(), prefix=prefix)
    assert not output.exists()


@pytest.mark.parametrize(
    ("observation", "expected"),
    [
        ([0.5, -1.5], [3.0976390838623047]),
        ([1.0, 2.0], [-2.883707284927368]),
        ([0.0, 0.0], [1.0519545078277588]),
    ],
)
def test_cpp_inference_matches_numpy_reference(
    tmp_path: Path, observation: list[float], expected: list[float]
):
    infer_binary = find_infer_binary()
    if infer_binary is None:
        pytest.skip("C++ inference binary not built; see cpp/README.md")

    layers = tiny_layers()
    policy_path = export_policy(tmp_path / "tiny.rlp", layers)
    command = [str(infer_binary), str(policy_path), *(repr(value) for value in observation)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    actual = np.array([float(token) for token in result.stdout.split()], dtype=np.float64)
    reference = numpy_forward(layers, observation).astype(np.float64)
    np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_cpp_inference_reports_dimension_mismatch(tmp_path: Path):
    infer_binary = find_infer_binary()
    if infer_binary is None:
        pytest.skip("C++ inference binary not built; see cpp/README.md")

    policy_path = export_policy(tmp_path / "tiny.rlp", tiny_layers())
    result = subprocess.run(
        [str(infer_binary), str(policy_path), "0.5"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "dimension mismatch" in result.stderr


def test_export_dqn_dueling_checkpoint_matches_torch_and_cpp(tmp_path: Path):
    observation_space = spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32)
    action_space = spaces.Discrete(2)
    agent = DQN(
        observation_space,
        action_space,
        hidden_sizes=(16, 16),
        double=True,
        dueling=True,
        epsilon_start=0.0,
        epsilon_end=0.0,
        seed=0,
    )
    checkpoint = tmp_path / "dqn.pt"
    agent.save(checkpoint)
    info = export_checkpoint(
        checkpoint,
        tmp_path / "export" / "dqn.rlp",
        header_path=tmp_path / "export" / "dqn.h",
        prefix="trained_dqn",
    )
    assert info["algorithm"] == "dqn"
    assert (info["input_dim"], info["output_dim"], info["num_layers"]) == (4, 2, 4)
    assert Path(info["binary"]).is_file() and Path(info["header"]).is_file()

    observation = np.array([0.05, -0.02, 0.03, -0.04], dtype=np.float32)
    layers = agent.export_layers()
    exported = numpy_forward(layers, observation.tolist())
    with torch.no_grad():
        reference = (
            agent.q_network(torch.as_tensor(observation).unsqueeze(0)).numpy()[0].astype(np.float64)
        )
    np.testing.assert_allclose(exported, reference, rtol=1e-5, atol=1e-5)

    infer_binary = find_infer_binary()
    if infer_binary is not None:
        result = subprocess.run(
            [str(infer_binary), info["binary"], *(repr(float(value)) for value in observation)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        actual = np.array([float(token) for token in result.stdout.split()], dtype=np.float64)
        np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5)


def test_export_sac_actor_folds_tanh_scaling_and_matches_cpp(tmp_path: Path):
    observation_space = spaces.Box(-5.0, 5.0, shape=(2,), dtype=np.float32)
    action_space = spaces.Box(
        low=np.array([-2.0, -0.5], dtype=np.float32),
        high=np.array([2.0, 1.5], dtype=np.float32),
        dtype=np.float32,
    )
    agent = SAC(
        observation_space,
        action_space,
        hidden_sizes=(12, 12),
        automatic_entropy_tuning=False,
        alpha=0.2,
        seed=0,
    )
    checkpoint = tmp_path / "sac.pt"
    agent.save(checkpoint)
    info = export_checkpoint(checkpoint, tmp_path / "sac.rlp", algorithm="sac")
    # Two hidden ReLU layers + tanh mean layer + appended diagonal action-scaling layer.
    assert (info["input_dim"], info["output_dim"], info["num_layers"]) == (2, 2, 4)

    observation = np.array([0.4, -0.7], dtype=np.float32)
    deterministic = agent.act(observation, deterministic=True)
    exported = numpy_forward(agent.export_layers(), observation.tolist())
    np.testing.assert_allclose(exported, deterministic, rtol=1e-5, atol=1e-5)
    assert np.all(deterministic >= action_space.low - 1e-6)
    assert np.all(deterministic <= action_space.high + 1e-6)

    infer_binary = find_infer_binary()
    if infer_binary is not None:
        result = subprocess.run(
            [
                str(infer_binary),
                info["binary"],
                repr(float(observation[0])),
                repr(float(observation[1])),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        actual = np.array([float(token) for token in result.stdout.split()], dtype=np.float64)
        np.testing.assert_allclose(actual, deterministic, rtol=1e-5, atol=1e-5)
