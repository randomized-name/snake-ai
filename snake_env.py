import numpy as np
import gymnasium as gym
from gymnasium import spaces
from game import SnakeGame
from actions import action_to_direction
from features import encode_features, encode_spatial_features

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




class SnakeEnv(gym.Env):
     def __init__(self, width = 20, height = 20, observation_mode = "board"):
          if observation_mode not in ("board", "features", "spatial"):
               raise ValueError("observation type must be board or features")
          self.game = SnakeGame(width, height)

          self.observation_mode = observation_mode
          if self.observation_mode == "board":
               self.observation_space = spaces.Dict({
                    "board": spaces.Box(low=0, high = 3, shape=(height, width), dtype=np.int8),
                    "direction": spaces.Box(low = -1, high = 1, shape=(2,), dtype=np.int8)
               })
          elif self.observation_mode == "features":
               self.observation_space = spaces.Box(low=0, high=1, shape=(11,),dtype=np.float32)
          elif self.observation_mode == "spatial":
               self.observation_space = spaces.Box(
                    low=0,
                    high=1,
                    shape=(14,),
                    dtype=np.float32
               )
          self.action_space = spaces.Discrete(3)

     def reset(self, *, seed=None, options=None):
          super().reset(seed=seed)
          self.game.reset()
          return self._get_observation(), {}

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
        return self._get_observation(), reward, terminated, False, {}

     def _get_observation(self):
          if self.observation_mode == "board":
               return encode_observation(self.game)
          elif self.observation_mode == "features":
               return encode_features(self.game)
          return encode_spatial_features(self.game)
    
        