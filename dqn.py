import numpy as np
from torch import nn
import random
import torch

def flatten_observation(observation):
    if isinstance(observation, dict):
        board = observation["board"].ravel()
        combined = np.concatenate((board, observation["direction"]))
        return combined.astype(np.float32)
    elif isinstance(observation, np.ndarray):
        return observation.ravel().astype(np.float32, copy=False)
    raise TypeError("observation was neither dictionary nor array")

class QNetwork(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64,3)
        )

    def forward(self, inputs):
        return self.layers(inputs)

def select_action(model, observation, action_space, epsilon):
    if random.random() < epsilon:
        return action_space.sample()

    device = next(model.parameters()).device
    features = flatten_observation(observation)
    inputs = torch.from_numpy(features).unsqueeze(0).to(device)

    with torch.no_grad():
        q_values = model(inputs)
        return q_values.argmax(dim=1).item()

def compute_loss(model, target_model, transitions, gamma):
    states, actions, rewards, next_states, dones = zip(*transitions)

    device = next(
        model.parameters(),
        next(model.buffers(), torch.empty(0))
    ).device
    states = torch.from_numpy(np.stack(states)).to(device)
    next_states = torch.from_numpy(np.stack(next_states)).to(device)
    actions = torch.tensor(actions, dtype=torch.int64).to(device)
    rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
    dones = torch.tensor(dones, dtype=torch.bool).to(device)

    q_values = model(states)
    actions = actions.unsqueeze(1)
    current_q_values = q_values.gather(dim=1, index=actions).squeeze(1)
    
    with torch.no_grad():
        future_q_values = target_model(next_states)
        future_q_values = future_q_values.max(dim=1).values

    targets = rewards + gamma*(~dones)*future_q_values

    loss_func = nn.SmoothL1Loss()
    loss = loss_func(current_q_values, targets)
    return loss

def optimize_model(model, target_model, optimizer,
                   replay_buffer, batch_size, gamma):
    if len(replay_buffer)<batch_size:
        return None

    transitions = replay_buffer.sample(batch_size)
    optimizer.zero_grad()
    loss = compute_loss(model, target_model, transitions, gamma)
    loss.backward()
    optimizer.step()
    return loss.item()