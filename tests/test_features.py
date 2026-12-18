from game import SnakeGame
from features import is_danger
import numpy as np
from features import encode_features
from features import flood_fill
from features import reachable_space
from features import encode_spatial_features


def test_wall_danger():
    game = SnakeGame(6, 6)
    game.snake = [(5, 2), (4, 2), (3, 2)]

    assert is_danger(game, (1, 0))


def test_zero_coordinate_is_safe():
    game = SnakeGame(6, 6)
    game.snake = [(1, 2), (2, 2), (3, 2)]

    assert not is_danger(game, (-1, 0))


def test_negative_coordinate_is_dangerous():
    game = SnakeGame(6, 6)
    game.snake = [(0, 2), (1, 2), (2, 2)]

    assert is_danger(game, (-1, 0))


def test_body_collision():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (2, 3), (3, 3), (3, 2), (4, 2)]

    assert is_danger(game, (1, 0))


def test_tail_collision_is_safe():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (2, 3), (3, 3), (3, 2)]

    assert not is_danger(game, (1, 0))


def test_empty_cell_is_safe():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (1, 2), (0, 2)]

    assert not is_danger(game, (1, 0))


def test_danger_check_does_not_modify_snake():
    game = SnakeGame(6, 6)
    original_snake = game.snake.copy()

    is_danger(game, (1, 0))

    assert game.snake == original_snake

def test_feature_shape():
    game = SnakeGame(6, 6)
    features = encode_features(game)

    assert features.shape == (11,)


def test_feature_dtype():
    game = SnakeGame(6, 6)

    assert encode_features(game).dtype == np.float32


def test_features_are_binary():
    game = SnakeGame(6, 6)
    features = encode_features(game)

    assert np.all((features == 0) | (features == 1))


def test_direction_encoding():
    game = SnakeGame(6, 6)

    directions = [
        ((0, -1), [1, 0, 0, 0]),
        ((0, 1), [0, 1, 0, 0]),
        ((-1, 0), [0, 0, 1, 0]),
        ((1, 0), [0, 0, 0, 1])
    ]

    for direction, expected in directions:
        game.direction = direction

        np.testing.assert_array_equal(
            encode_features(game)[3:7],
            expected
        )


def test_food_position_encoding():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (1, 2), (0, 2)]

    food_positions = [
        ((4, 0), [1, 0, 0, 1]),
        ((0, 4), [0, 1, 1, 0]),
        ((2, 0), [1, 0, 0, 0]),
        ((4, 2), [0, 0, 0, 1])
    ]

    for position, expected in food_positions:
        game.food = position

        np.testing.assert_array_equal(
            encode_features(game)[7:11],
            expected
        )


def test_no_food():
    game = SnakeGame(6, 6)
    game.food = None

    np.testing.assert_array_equal(
        encode_features(game)[7:11],
        [0, 0, 0, 0]
    )


def test_complete_feature_vector():
    game = SnakeGame(6, 6)
    game.snake = [(5, 2), (4, 2), (3, 2)]
    game.direction = (1, 0)
    game.food = (3, 0)

    expected = [
        1, 0, 0,     # Danger
        0, 0, 0, 1,  # Direction
        1, 0, 1, 0   # Food
    ]

    np.testing.assert_array_equal(
        encode_features(game),
        expected
    )
def test_flood_fill_empty_board():
    assert flood_fill((2, 2), set(), 6, 6) == 36


def test_flood_fill_full_size_board():
    assert flood_fill((10, 10), set(), 20, 20) == 400


def test_flood_fill_invalid_start():
    assert flood_fill((-1, 0), set(), 6, 6) == 0
    assert flood_fill((6, 0), set(), 6, 6) == 0
    assert flood_fill((0, -1), set(), 6, 6) == 0
    assert flood_fill((0, 6), set(), 6, 6) == 0


def test_flood_fill_blocked_start():
    blocked = {(2, 2)}
    assert flood_fill((2, 2), blocked, 6, 6) == 0


def test_flood_fill_surrounded():
    blocked = {(1, 2), (3, 2), (2, 1), (2, 3)}
    assert flood_fill((2, 2), blocked, 6, 6) == 1


def test_flood_fill_divided_board():
    blocked = {(2, y) for y in range(6)}

    assert flood_fill((0, 0), blocked, 6, 6) == 12
    assert flood_fill((3, 0), blocked, 6, 6) == 18


def test_flood_fill_rectangular_board():
    assert flood_fill((0, 0), set(), 4, 7) == 28


def test_flood_fill_does_not_modify_blocked():
    blocked = {(1, 1), (2, 2)}
    original = blocked.copy()

    flood_fill((0, 0), blocked, 6, 6)

    assert blocked == original

def test_reachable_space_wall_collision():
    game = SnakeGame(6, 6)
    game.snake = [(5, 2), (4, 2), (3, 2)]

    assert reachable_space(game, (1, 0)) == 0.0


def test_reachable_space_body_collision():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (2, 3), (3, 3), (3, 2), (4, 2)]

    assert reachable_space(game, (1, 0)) == 0.0


def test_reachable_space_normal_movement():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (1, 2), (0, 2)]
    game.food = (5, 5)

    assert np.isclose(
        reachable_space(game, (1, 0)),
        34 / 36
    )


def test_reachable_space_eating():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (1, 2), (0, 2)]
    game.food = (3, 2)

    assert np.isclose(
        reachable_space(game, (1, 0)),
        33 / 36
    )


def test_reachable_space_tail_movement():
    game = SnakeGame(6, 6)
    game.snake = [(2, 2), (2, 3), (3, 3), (3, 2)]
    game.food = (5, 5)

    assert np.isclose(
        reachable_space(game, (1, 0)),
        33 / 36
    )


def test_reachable_space_does_not_modify_game():
    game = SnakeGame(6, 6)

    original_snake = game.snake.copy()
    original_food = game.food
    original_direction = game.direction
    original_score = game.score
    original_game_over = game.game_over

    reachable_space(game, game.direction)

    assert game.snake == original_snake
    assert game.food == original_food
    assert game.direction == original_direction
    assert game.score == original_score
    assert game.game_over == original_game_over

def test_spatial_feature_shape():
    game = SnakeGame(6, 6)

    assert encode_spatial_features(game).shape == (14,)


def test_spatial_feature_dtype():
    game = SnakeGame(6, 6)

    assert encode_spatial_features(game).dtype == np.float32


def test_spatial_feature_bounds():
    game = SnakeGame(6, 6)
    features = encode_spatial_features(game)

    assert np.all((features >= 0) & (features <= 1))


def test_spatial_preserves_original_features():
    game = SnakeGame(6, 6)

    np.testing.assert_array_equal(
        encode_spatial_features(game)[:11],
        encode_features(game)
    )


def test_spatial_feature_order():
    game = SnakeGame(6, 6)
    game.snake = [(5, 2), (4, 2), (3, 2)]
    game.direction = (1, 0)
    game.food = (5, 1)

    expected = [
        0.0,       # Straight: wall collision
        33 / 36,   # Left: eats food
        34 / 36    # Right: normal movement
    ]

    np.testing.assert_allclose(
        encode_spatial_features(game)[11:],
        expected
    )


def test_spatial_features_no_food():
    game = SnakeGame(6, 6)
    game.food = None

    features = encode_spatial_features(game)

    assert features.shape == (14,)
    assert np.all(np.isfinite(features))


def test_spatial_encoder_does_not_modify_game():
    game = SnakeGame(6, 6)

    original_snake = game.snake.copy()
    original_direction = game.direction
    original_food = game.food
    original_score = game.score
    original_game_over = game.game_over

    encode_spatial_features(game)

    assert game.snake == original_snake
    assert game.direction == original_direction
    assert game.food == original_food
    assert game.score == original_score
    assert game.game_over == original_game_over