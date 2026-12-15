import pygame

class SnakeRenderer:
    def __init__(self, game, cell_size=30):
        self.game = game
        self.cell_size = cell_size

        self.window_width = game.width * self.cell_size
        self.window_height = game.height * self.cell_size
        
        pygame.init()
        self.screen = pygame.display.set_mode((self.window_width, self.window_height))
        self.font = pygame.font.SysFont("Arial", 24)
        pygame.display.set_caption("Snake")

        self.game_over_font = pygame.font.SysFont("Arial", 48)
        self.overlay = pygame.Surface((self.window_width, self.window_height), pygame.SRCALPHA)
        self.overlay.fill((0,0,0,165))

    def draw_snake(self):
        for x,y in self.game.snake:
            pixel_x = x*self.cell_size
            pixel_y = y*self.cell_size
            pygame.draw.rect(self.screen, "green", (pixel_x, pixel_y, self.cell_size, self.cell_size))

    def draw_food(self):
        if self.game.food is None:
            return

        pixel_x = self.game.food[0] * self.cell_size
        pixel_y = self.game.food[1] * self.cell_size
        pygame.draw.rect(self.screen, "red", (pixel_x, pixel_y, self.cell_size, self.cell_size))

    def draw_score(self):
        score = self.game.score
        score_display = f"Score: {score}"
        text_surface = self.font.render(score_display, True, "white")
        self.screen.blit(text_surface, (10,10))

    def draw_game_over(self):
        center_x = self.window_width//2
        center_y = self.window_height//2
        end_text = "GAME OVER"
        end_display = self.game_over_font.render(end_text, True, "white")  
        text_rect = end_display.get_rect(center= (center_x, center_y - 50))
        end_score = self.font.render(f"Score: {self.game.score}", True, "white")
        score_rect = end_score.get_rect(center= (center_x, center_y))
        end_restart = self.font.render("Press R to restart", True, "white")
        restart_rect = end_restart.get_rect(center= (center_x, center_y +50))
        
        self.screen.blit(self.overlay, (0,0))
        self.screen.blit(end_display, text_rect)  
        self.screen.blit(end_score, score_rect) 
        self.screen.blit(end_restart, restart_rect) 
        
  


    
    def render(self):
        self.screen.fill("black")
        self.draw_snake()
        self.draw_food()
        self.draw_score()
        if self.game.game_over:
            self.draw_game_over()
        pygame.display.flip()