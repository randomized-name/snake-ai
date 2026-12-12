from game import SnakeGame

def test_filling_board_ends_game():
    game = SnakeGame(4,1)
    game.move(1,0)

    assert len(game.snake)==4
    assert game.score==1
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