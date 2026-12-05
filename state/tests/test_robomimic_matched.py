"""Dataset/protocol checks without requiring a simulator installation."""

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest

from envs.robomimic_observations import SINGLE_ARM_OBSERVATION_KEYS
from experiments.robomimic_matched import command

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def robo(monkeypatch):
    # Only simulator imports are stubbed; exercise the real HDF5 loader/wiring.
    for name in (
        "robomimic", "robomimic.utils", "robomimic.utils.env_utils",
        "robomimic.utils.file_utils", "robomimic.utils.obs_utils", "mujoco",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["mujoco"].MjData = SimpleNamespace(qM=None)
    sys.modules["robomimic.utils.obs_utils"].initialize_obs_modality_mapping_from_dict = Mock()
    spec = importlib.util.spec_from_file_location("robo_test", ROOT / "envs/robomimic_utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_numeric_first_demos_preserve_all_transition_fields(tmp_path, monkeypatch, robo):
    path = tmp_path / "low_dim_v15.hdf5"
    with h5py.File(path, "w") as handle:
        for index in (10, 2, 1):
            demo = handle.create_group(f"data/demo_{index}")
            demo["actions"] = np.full((2, 2), index)
            demo["rewards"] = [0, 1]
            demo["dones"] = [0, 1]
            for key in SINGLE_ARM_OBSERVATION_KEYS:
                demo[f"obs/{key}"] = np.full((2, 1), index)
                demo[f"next_obs/{key}"] = np.full((2, 1), index + 0.5)
    monkeypatch.setattr(robo, "_check_dataset_exists", lambda name: str(path))
    env = SimpleNamespace(action_space=SimpleNamespace(sample=lambda: np.zeros(2)))
    data = robo.get_dataset(env, "can-ph-low_dim", num_demos=2)
    np.testing.assert_array_equal(data["actions"][:, 0], [1, 1, 2, 2])
    np.testing.assert_array_equal(data["observations"][:, 0], [1, 1, 2, 2])
    np.testing.assert_array_equal(data["next_observations"][:, 0], [1.5, 1.5, 2.5, 2.5])
    np.testing.assert_array_equal(data["rewards"], [0, 1, 0, 1])
    np.testing.assert_array_equal(data["terminals"], [0, 1, 0, 1])
    np.testing.assert_array_equal(data["masks"], [1, 0, 1, 0])
    assert robo.get_dataset(env, "can-ph-low_dim").size == 6
    monkeypatch.setattr(robo, "_check_dataset_exists", Mock(side_effect=AssertionError("metadata path used")))
    selected = robo.get_dataset(env, "can-ph-low_dim", num_demos=2, dataset_path=str(path))
    for key in data:
        np.testing.assert_array_equal(selected[key], data[key])


@pytest.mark.parametrize("task,horizon,native", [("can", 400, 300), ("square", 400, 400), ("tool_hang", 700, 1000), ("lift", 400, 300)])
def test_episode_horizon_reaches_wrapper_and_all_benchmark_envs(monkeypatch, robo, task, horizon, native):
    monkeypatch.setattr(robo, "_check_dataset_exists", lambda name: "dataset.hdf5")
    monkeypatch.setattr(robo.FileUtils, "get_env_metadata_from_dataset", Mock(), raising=False)
    monkeypatch.setattr(robo.EnvUtils, "create_env_from_metadata", Mock(), raising=False)
    wrapper = Mock(return_value=SimpleNamespace(seed=Mock()))
    monkeypatch.setattr(robo, "RobomimicLowdimWrapper", wrapper)
    name = f"{task}-ph-low_dim"
    robo.make_env(name)
    assert wrapper.call_args.kwargs["max_episode_length"] == native
    robo.make_env(name, episode_horizon=horizon)
    assert wrapper.call_args.kwargs["max_episode_length"] == horizon
    robo.make_env(name, dataset_path="original.hdf5")
    robo.FileUtils.get_env_metadata_from_dataset.assert_called_with("original.hdf5")

    env_calls = []
    monkeypatch.setattr(robo, "make_eval_env", lambda *a, **kw: env_calls.append((a, kw)) or object())
    loader = Mock(return_value=None)
    monkeypatch.setattr(robo, "get_dataset", loader)
    options = SimpleNamespace(
        env_name=name, frame_stack=None, render_videos=False, video_episodes=0,
        truncate_dataset_at_first_success=False, robomimic_num_demos=50,
        robomimic_episode_horizon=horizon, robomimic_dataset_path="original.hdf5",
    )
    benchmark = robo.make_training_benchmark(options, 1e-5)
    benchmark.make_eval_env()
    assert len(env_calls) == 3
    assert env_calls[0][1]["episode_horizon"] == horizon
    assert env_calls[1][0][-2] == horizon
    assert env_calls[1][0][-1] == "original.hdf5"
    assert env_calls[2][1]["episode_horizon"] == horizon
    assert env_calls[2][1]["dataset_path"] == "original.hdf5"
    assert env_calls[0][1]["dataset_path"] == "original.hdf5"
    assert loader.call_args.kwargs["num_demos"] == 50
    assert loader.call_args.kwargs["dataset_path"] == "original.hdf5"


@pytest.mark.parametrize("task,demos,horizon,alpha", [("can", 50, 400, 0.1), ("square", 100, 400, 3), ("tool_hang", 0, 700, 1), ("lift", 5, 400, 0.1)])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_matched_command_preserves_official_task_defaults(task, demos, horizon, alpha, seed):
    cmd = command(task, seed, "/tmp/runs", "test-group", "/tmp/original.hdf5", "gs://bucket/checkpoints")
    flags = dict(arg[2:].split("=", 1) for arg in cmd[2:])
    recipe = json.loads(Path(flags["agent"].split(":", 1)[1]).read_text())
    assert recipe["agent"]["lr"] == recipe["base_policy"]["bc_lr"] == 3e-4
    assert recipe["agent"]["bc_loss_weight"] == alpha
    assert recipe["agent"]["actor_hidden_dims"] == [512] * 4
    assert recipe["base_policy"]["denoise_steps"] == 16
    assert "agent.lr" not in flags and "base_policy.bc_lr" not in flags
    expected = dict(
        env_name=f"{task}-ph-low_dim", seed=seed, robomimic_num_demos=demos,
        robomimic_episode_horizon=horizon, bc_steps=0, offline_steps=0, online_steps=300000,
        horizon_length=1, n_step=1, utd=20, online_start_training=5000, prefill_episodes=0,
        balanced_sampling="true", update_flow="true", bootstrap_on_truncation="true",
        online_eval_interval=25000, eval_episodes=100,
    )
    for key, value in expected.items():
        assert flags[key] == str(value)
    assert flags["robomimic_dataset_path"] == "/tmp/original.hdf5"
    assert not any("restore_base_policy" in key for key in flags)
