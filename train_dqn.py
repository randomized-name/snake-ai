from collections import deque
import random
import numpy as np

from gymnasium.wrappers import TimeLimit
import torch

from dqn import QNetwork, flatten_observation, select_action
from snake_env import SnakeEnv

env = TimeLimit(SnakeEnv(width=6, height=4), max_episode_steps=200)
observation, _ = env.reset()
model = QNetwork(input_size=26)
replay_buffer = deque(maxlen=10_000)

for _ in range(100):
    action = select_action(model, observation, env.action_space, epsilon=1.0)
    next_observation, reward, terminated, truncated, blank = env.step(action)
    replay_buffer.append((flatten_observation(observation), action, reward, flatten_observation(next_observation), terminated))
    if terminated or truncated:
        observation, _ = env.reset()
    else:
        observation = next_observation

batch = random.sample(list(replay_buffer), k=4)
observations, actions, rewards, next_observations, terminated_flags = zip(*batch)
observations = np.stack(observations)
next_observations = np.stack(next_observations)

observation_tensor = torch.from_numpy(observations)
action_indices = torch.tensor(actions, dtype=torch.long).unsqueeze(1)

all_q_values = model(observation_tensor)
selected_values = all_q_values.gather(dim=1, index=action_indices)





print(actions)
print(all_q_values)
print(selected_values)
