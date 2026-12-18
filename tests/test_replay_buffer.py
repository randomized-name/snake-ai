import pytest
from replay_buffer import ReplayBuffer


def test_empty_buffer():
    buffer = ReplayBuffer(10)
    assert len(buffer) == 0


def test_push_transition():
    buffer = ReplayBuffer(10)
    transition = (0, 1, 1.0, 2, False)
    buffer.push(*transition)

    assert len(buffer) == 1
    assert buffer.sample(1)[0] == transition


def test_capacity():
    buffer = ReplayBuffer(3)

    for i in range(4):
        buffer.push(i, 0, 0.0, i + 1, False)

    assert len(buffer) == 3
    assert {t[0] for t in buffer.sample(3)} == {1, 2, 3}


def test_sample_size():
    buffer = ReplayBuffer(10)

    for i in range(10):
        buffer.push(i, 0, 0.0, i + 1, False)

    assert len(buffer.sample(5)) == 5


def test_sample_without_replacement():
    buffer = ReplayBuffer(10)

    for i in range(10):
        buffer.push(i, 0, 0.0, i + 1, False)

    samples = buffer.sample(8)
    assert len(set(samples)) == 8


def test_insufficient_transitions():
    buffer = ReplayBuffer(10)

    with pytest.raises(ValueError):
        buffer.sample(1)