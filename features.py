import numpy as np
from actions import action_to_direction
from collections import deque

def encode_features(game):
    straight = action_to_direction(game.direction, 0)
    left = action_to_direction(game.direction, 1)
    right = action_to_direction(game.direction, 2)

    danger_straight = is_danger(game, straight)
    danger_left = is_danger(game, left)
    danger_right = is_danger(game, right)

    facing_up = game.direction == (0, -1)
    facing_down = game.direction == (0, 1)
    facing_left = game.direction == (-1, 0)
    facing_right = game.direction == (1, 0)

    food_up = False
    food_down = False
    food_left = False
    food_right = False

    if game.food is not None:
        food_x, food_y = game.food
        head_x, head_y = game.snake[0]

        food_up = food_y < head_y
        food_down = food_y > head_y
        food_left = food_x < head_x
        food_right = food_x > head_x

    return np.array([danger_straight, danger_left, danger_right, facing_up, 
                     facing_down, facing_left, facing_right, food_up, food_down, 
                     food_left, food_right], dtype=np.float32)

def is_danger(game, direction):
    x, y = game.snake[0]
    dx, dy = direction
    next_head = (x+dx, y+dy)
    nx, ny = next_head

    if not (0 <= nx < game.width and 0 <= ny < game.height):
        return True

    if next_head in game.snake:
        if next_head == game.snake[-1]:
            return False
        return True
    return False

def flood_fill(start, blocked, width, height):
    sx, sy = start
    if not (0 <= sx < width and 0 <= sy < height):
        return 0

    if start in blocked:
        return 0

    queue = deque([start])
    visited = {start}
    directions = [(1,0), (-1,0), (0, -1), (0,1)]

    while queue:
        x, y = queue.popleft()
        for direction in directions:
            dx, dy = direction
            nx = x+dx
            ny = y+dy
            neighbor = (nx, ny)
            if not(0<=nx<width and 0<=ny<height):
                continue
            if neighbor in blocked:
                continue
            if neighbor in visited:
                continue
            visited.add(neighbor)
            queue.append(neighbor)

    return len(visited)

def reachable_space(game, direction):
    if is_danger(game, direction):
        return 0.0

    x, y = game.snake[0]
    dx, dy = direction
    nx = x + dx
    ny = y + dy
    next_head = (nx, ny)

    if next_head == game.food:
        blocked = set(game.snake)
    else:
        blocked = set(game.snake[:-1])

    return flood_fill(next_head, blocked, game.width, game.height) / (game.width * game.height)

def encode_spatial_features(game):
    og_features = encode_features(game)
    straight = action_to_direction(game.direction, 0)
    left = action_to_direction(game.direction, 1)
    right = action_to_direction(game.direction, 2)
    actions = [straight, left, right]
    new_features = []

    for action in actions:
        new_features.append(reachable_space(game, action))

    return np.concatenate((og_features, new_features), dtype=np.float32)


