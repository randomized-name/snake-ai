from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        if batch_size > len(self.buffer):
            raise ValueError("Batch size exceeds number of elements in buffer")
        return random.sample(self.buffer, batch_size) #make sure to implement checks that len(buffer) > a set amount when calling this function

    def __len__(self):
        return len(self.buffer)