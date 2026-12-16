import numpy as np
from torch import nn
import random
import torch

def flatten_observation(observation):
    board = observation["board"].ravel()
    combined = np.concatenate((board, observation["direction"]))
    return combined.astype(np.float32)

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
    features = flatten_observation(observation)
    inputs = torch.from_numpy(features).unsqueeze(0)

    with torch.no_grad():
        q_values = model(inputs)
        return q_values.argmax(dim=1).item()