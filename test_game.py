from game import SnakeGame
import pytest

def test_filling_board_ends_game():
    game = SnakeGame(4,4)
    game.food = (3, 0)
    game.direction = (1, 0)
    game.score = 12
    game.snake = [(2, 0), (1, 0), (0, 0), (0, 1), (1,1), (2,1), (3,1), (3,2), (2,2), (1,2), (0,2), (0,3), (1,3), (2,3), (3,3)]
    game.move(1,0)
    assert len(game.snake)==16
    assert game.score==13
    assert game.food is None
    assert game.game_over

def test_wall_collision_keeps_head_inside_board():
    game = SnakeGame(6,6)
    game.food= (0,0)
    game.move(1,0)
    game.move(1,0)
    assert game.snake[0] == (5,3)
    assert not game.game_over
    game.move(1,0)
    assert game.snake[0] == (5,3)
    assert game.game_over

def test_move_into_vacated_tail_is_allowed():
    game = SnakeGame()
    game.snake = [(3, 3), (3, 4), (2, 4), (2, 3)]
    game.direction = (0,-1)
    game.food= (0,0)
    game.move(-1,0)
    assert game.snake[0] == (2,3)
    assert len(game.snake) == 4
    assert not game.game_over

def test_initial_state():
    game = SnakeGame()
    assert len(game.snake) == 3
    assert game.score == 0
    assert not game.game_over
    assert game.food not in game.snake
    assert game.direction == (1, 0)
    assert game.food is not None
    assert game.snake[0] == (10, 10)

def test_normal_movement():
    game = SnakeGame()
    game.food = (0,0)
    game.move(1,0)
    assert game.snake[0] == (11,10)
    assert len(game.snake) == 3
    assert game.score == 0

def test_eating_food():
    game = SnakeGame()
    game.food = (11,10)
    game.move(1,0)
    assert len(game.snake) == 4
    assert game.score == 1
    assert game.food not in game.snake
    assert game.food is not None
    assert game.snake[0] == (11, 10)

def test_reverse_direction_is_rejected():
    game = SnakeGame()
    game.food = (0,0)
    game.move(-1,0)
    assert not game.game_over
    assert game.direction == (1,0)
    assert game.snake[0] == (11,10)

def test_reset():
    game = SnakeGame()
    game.score = 2
    game.direction = (0,1)
    game.snake = [(0,1), (1,1), (2,1), (3,1), (3,2)]
    game.game_over = True
    game.reset()
    assert game.score == 0
    assert game.direction == (1,0)    
    assert game.snake == [(10,10), (9,10), (8,10)]
    assert not game.game_over
    assert game.food is not None
    assert game.food not in game.snake
    assert game.width == 20
    assert game.height == 20

def test_movement_after_game_over():
    game = SnakeGame()
    game.game_over = True
    game.move(1,0)
    assert game.snake[0] == (10,10)

def test_self_collision():
    game = SnakeGame()
    game.snake = [(3,2), (3,3), (2,3), (2,2), (2,1)]
    game.direction = (0,-1)
    game.food = (0, 0)
    game.move(-1,0)
    assert game.game_over
    assert game.snake[0] == (3,2)

def test_invalid_movement():
    game = SnakeGame()

    with pytest.raises(ValueError):
        game.move(1, 1)
    with pytest.raises(ValueError):
        game.move(0, 0)
    with pytest.raises(ValueError):
        game.move(5, 0)
    with pytest.raises(ValueError):
        game.move(1.0, 1)

    