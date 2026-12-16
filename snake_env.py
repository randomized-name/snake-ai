import numpy as np
import gymnasium as gym
from gymnasium import spaces
from game import SnakeGame

def encode_board(game):
        rows, cols = game.height, game.width
        board = [[0 for _ in range(cols)] for _ in range(rows)]
        x, y = game.snake[0]
        board[y][x] = 1
        for i, j in game.snake[1:]:
            board[j][i] = 2
        if isinstance(game.food, tuple):
            a, b = game.food
            board[b][a] = 3
        return board

def encode_observation(game):
    return dict(board = np.asarray(encode_board(game), dtype=np.int8), direction = np.asarray(game.direction, dtype=np.int8))

def action_to_direction(direction, action):
    x, y = direction
    if action == 0:
        return direction
    elif action == 1:
        return y, -x
    return -y, x


class SnakeEnv(gym.Env):
     def __init__(self, width = 20, height = 20):
          self.game = SnakeGame(width, height)
          self.observation_space = spaces.Dict({
               "board": spaces.Box(low=0, high = 3, shape=(height, width), dtype=np.int8),
               "direction": spaces.Box(low = -1, high = 1, shape=(2,), dtype=np.int8)
          })
          self.action_space = spaces.Discrete(3)

     def reset(self, *, seed=None, options=None):
          super().reset(seed=seed)
          self.game.reset()
          return encode_observation(self.game), {}

     def step(self, action):
        score = self.game.score
        dx, dy = action_to_direction(self.game.direction, action)
        self.game.move(dx,dy)
        terminated = self.game.game_over
        if self.game.score > score:
             reward = 1
        elif terminated:
             reward = -1
        else:
             reward = -0.01
        return encode_observation(self.game), reward, terminated, False, {}
        