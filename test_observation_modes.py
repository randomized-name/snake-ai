import numpy as np
import pytest
from snake_env import SnakeEnv


def test_default_observation_mode():
    env = SnakeEnv()

    assert env.observation_mode == "board"


def test_invalid_observation_mode():
    with pytest.raises(ValueError):
        SnakeEnv(observation_mode="invalid")


def test_board_mode_reset():
    env = SnakeEnv(observation_mode="board")
    obs, _ = env.reset()

    assert isinstance(obs, dict)
    assert obs["board"].shape == (20, 20)
    assert obs["direction"].shape == (2,)
    assert env.observation_space.contains(obs)


def test_features_mode_reset():
    env = SnakeEnv(observation_mode="features")
    obs, _ = env.reset()

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (11,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize("mode", ["board", "features", "spatial"])
def test_step_observation(mode):
    env = SnakeEnv(observation_mode=mode)
    env.reset()

    obs, reward, terminated, truncated, info = env.step(0)

    assert env.observation_space.contains(obs)


def test_features_mode_custom_dimensions():
    env = SnakeEnv(10, 15, observation_mode="features")
    obs, _ = env.reset()

    assert obs.shape == (11,)
    assert env.observation_space.contains(obs)

def test_spatial_mode_reset():
    env = SnakeEnv(observation_mode="spatial")
    obs, _ = env.reset()

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (14,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


def test_spatial_mode_custom_dimensions():
    env = SnakeEnv(10, 15, observation_mode="spatial")
    obs, _ = env.reset()

    assert obs.shape == (14,)
    assert env.observation_space.contains(obs)