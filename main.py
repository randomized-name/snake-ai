import pygame
from game import SnakeGame
from renderer import SnakeRenderer
from collections import deque

def main():
    game = SnakeGame()
    renderer = SnakeRenderer(game)

    running = True
    desired_direction = game.direction
    direction_map = {
        pygame.K_UP: (0, -1),
        pygame.K_DOWN: (0, 1),
        pygame.K_RIGHT: (1, 0),
        pygame.K_LEFT: (-1,0)
    }

    clock = pygame.time.Clock()
    tick_rate = 10
    movement_interval = 1000/tick_rate
    accumulator = 0
    input_buffer = deque()

    while running:
        dt = clock.tick(60)
        accumulator +=dt
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if game.game_over:
                    if event.key == pygame.K_r:
                        game.reset()
                        accumulator = 0
                        input_buffer.clear()
                else:
                    if event.key in direction_map:
                        new_direction = direction_map[event.key]
                        if input_buffer:
                            last_direction = input_buffer[-1]
                        else:
                            last_direction = game.direction
                        opposite_direction = (-last_direction[0], -last_direction[1])   
                        if new_direction != last_direction and new_direction != opposite_direction:
                            if len(input_buffer) < 2:
                                input_buffer.append(new_direction)
        
        if not running:
                break
        
        while accumulator >= movement_interval and not game.game_over:
            accumulator -= movement_interval
            if input_buffer:
                desired_direction = input_buffer.popleft()
            else:
                desired_direction = game.direction
            game.move(*desired_direction)

        renderer.render()

    pygame.quit()

if __name__ == "__main__":
    main()