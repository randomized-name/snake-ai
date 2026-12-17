import numpy as np
import pytest
import torch
from torch import nn
from dqn import QNetwork, compute_loss


def test_loss_is_scalar():
    model = QNetwork(4)
    target_model = QNetwork(4)

    state = np.zeros(4, dtype=np.float32)
    next_state = np.ones(4, dtype=np.float32)

    transitions = [(state, 0, 1.0, next_state, False)]

    loss = compute_loss(model, target_model, transitions, 0.99)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.requires_grad


class ConstantNetwork(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer(
            "values", torch.tensor(values, dtype=torch.float32)
        )

    def forward(self, states):
        return self.values.unsqueeze(0).expand(states.shape[0], -1)


def test_terminal_transition():
    model = ConstantNetwork([0.0, 0.0, 0.0])
    target_model = ConstantNetwork([10.0, 10.0, 10.0])

    state = np.zeros(4, dtype=np.float32)
    transitions = [(state, 0, -1.0, state, True)]

    loss = compute_loss(model, target_model, transitions, 0.99)

    assert loss.item() == pytest.approx(0.5)


def test_nonterminal_transition():
    model = ConstantNetwork([0.0, 0.2, 0.0])
    target_model = ConstantNetwork([0.5, 0.8, -0.4])

    state = np.zeros(4, dtype=np.float32)
    transitions = [(state, 1, -0.01, state, False)]

    loss = compute_loss(model, target_model, transitions, 0.99)

    expected_target = -0.01 + 0.99 * 0.8
    expected_loss = 0.5 * (expected_target - 0.2) ** 2

    assert loss.item() == pytest.approx(expected_loss)


def test_gradient_flow():
    model = QNetwork(4)
    target_model = QNetwork(4)

    state = np.ones(4, dtype=np.float32)
    transitions = [(state, 1, 1.0, state, False)]

    loss = compute_loss(model, target_model, transitions, 0.99)
    loss.backward()

    assert all(p.grad is not None for p in model.parameters())
    assert all(p.grad is None for p in target_model.parameters())