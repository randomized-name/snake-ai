
import pygame
from renderer import SnakeRenderer


class AIRenderer(SnakeRenderer):
    BACKGROUND = (16, 21, 28)
    GRID = (26, 33, 42)
    PANEL = (22, 29, 38)
    TEXT = (235, 241, 247)
    MUTED = (145, 163, 181)
    BODY = (67, 142, 104)
    HEAD = (178, 237, 183)
    FOOD = (242, 116, 116)
    BLUE = (100, 142, 200)

    def __init__(self, game, cell_size=30):
        super().__init__(game, cell_size)

        self.board_width = game.width * cell_size
        self.board_height = game.height * cell_size

        self.panel_width = 300
        self.header_height = 48
        self.footer_height = 68

        self.window_width = self.board_width + self.panel_width
        self.window_height = (
            self.board_height
            + self.header_height
            + self.footer_height
        )

        self.screen = pygame.display.set_mode(
            (self.window_width, self.window_height)
        )

        pygame.display.set_caption("Snake AI")

        self.small_font = pygame.font.SysFont("Arial", 15)
        self.font = pygame.font.SysFont("Arial", 20)
        self.title_font = pygame.font.SysFont(
            "Arial", 24, bold=True
        )
        self.score_font = pygame.font.SysFont(
            "Arial", 44, bold=True
        )

    def draw_text(self, text, x, y, font=None, color=None):
        font = font or self.font
        color = color or self.TEXT

        surface = font.render(str(text), True, color)
        self.screen.blit(surface, (x, y))

    def draw_grid(self):
        for y in range(self.game.height):
            for x in range(self.game.width):
                pygame.draw.rect(
                    self.screen,
                    self.GRID,
                    (
                        x * self.cell_size,
                        y * self.cell_size + self.header_height,
                        self.cell_size - 1,
                        self.cell_size - 1
                    ),
                    border_radius=3
                )

    def draw_snake(self):
        for index, (x, y) in enumerate(self.game.snake):
            color = self.HEAD if index == 0 else self.BODY

            pygame.draw.rect(
                self.screen,
                color,
                (
                    x * self.cell_size + 1,
                    y * self.cell_size + self.header_height + 1,
                    self.cell_size - 3,
                    self.cell_size - 3
                ),
                border_radius=5
            )

    def draw_food(self):
        if self.game.food is None:
            return

        x, y = self.game.food

        center = (
            x * self.cell_size + self.cell_size // 2,
            y * self.cell_size
            + self.cell_size // 2
            + self.header_height
        )

        pygame.draw.circle(
            self.screen,
            self.FOOD,
            center,
            self.cell_size // 3
        )

    def draw_q_values(self, q_values, action, x, y):
        self.draw_text(
            "LAST ACTION Q-VALUES",
            x, y,
            self.small_font,
            self.MUTED
        )

        if q_values is None:
            self.draw_text("Waiting for action...", x, y + 30)
            return

        labels = ["Straight", "Left", "Right"]

        minimum = min(0.0, min(q_values))
        maximum = max(0.0, max(q_values))
        value_range = max(maximum - minimum, 1e-8)

        bar_width = self.panel_width - 40
        zero_x = x + int(
            (0 - minimum) / value_range * bar_width
        )

        for i, (label, value) in enumerate(
            zip(labels, q_values)
        ):
            row_y = y + 30 + i * 48
            color = self.HEAD if i == action else self.BLUE

            self.draw_text(
                f"{label}: {value:+.3f}",
                x, row_y,
                self.small_font,
                color
            )

            pygame.draw.rect(
                self.screen,
                self.GRID,
                (x, row_y + 22, bar_width, 8),
                border_radius=3
            )

            value_x = x + int(
                (value - minimum) / value_range * bar_width
            )

            pygame.draw.rect(
                self.screen,
                color,
                (
                    min(zero_x, value_x),
                    row_y + 22,
                    max(1, abs(value_x - zero_x)),
                    8
                ),
                border_radius=3
            )

            pygame.draw.line(
                self.screen,
                self.MUTED,
                (zero_x, row_y + 19),
                (zero_x, row_y + 33)
            )

    def draw_panel(self, stats):
        pygame.draw.rect(
            self.screen,
            self.PANEL,
            (
                self.board_width,
                self.header_height,
                self.panel_width,
                self.board_height
            )
        )

        x = self.board_width + 20
        y = self.header_height + 20

        self.draw_text(
            "CURRENT SCORE", x, y,
            self.small_font, self.MUTED
        )
        self.draw_text(
            self.game.score, x, y + 20, self.score_font
        )

        self.draw_text(
            "SESSION BEST", x, y + 85,
            self.small_font, self.MUTED
        )
        self.draw_text(
            stats["best_score"], x, y + 105,
            self.title_font, self.HEAD
        )

        pygame.draw.line(
            self.screen,
            self.MUTED,
            (x, y + 145),
            (x + self.panel_width - 40, y + 145)
        )

        if stats["show_q_values"]:
            self.draw_q_values(
                stats["q_values"],
                stats["action"],
                x, y + 160
            )
        else:
            self.draw_text(
                "Q-values hidden",
                x, y + 160,
                self.small_font, self.MUTED
            )

        details = [
            f"Episode: {stats['episode']}",
            f"Steps: {stats['steps']:,}",
            f"Speed: {stats['tick_rate']} TPS",
            f"Auto-restart: {'ON' if stats['auto_restart'] else 'OFF'}",
            "Status: " + stats["status"]
        ]

        for i, line in enumerate(details):
            self.draw_text(
                line,
                x, y + 355 + i * 28,
                self.small_font
            )

    def draw_status_overlay(self, title, subtitle):
        overlay = pygame.Surface(
            (self.board_width, self.board_height),
            pygame.SRCALPHA
        )
        overlay.fill((0, 0, 0, 165))

        self.screen.blit(
            overlay,
            (0, self.header_height)
        )

        center = (
            self.board_width // 2,
            self.header_height + self.board_height // 2
        )

        title_surface = self.title_font.render(
            title, True, self.TEXT
        )
        subtitle_surface = self.font.render(
            subtitle, True, self.MUTED
        )

        self.screen.blit(
            title_surface,
            title_surface.get_rect(
                center=(center[0], center[1] - 20)
            )
        )
        self.screen.blit(
            subtitle_surface,
            subtitle_surface.get_rect(
                center=(center[0], center[1] + 20)
            )
        )

    def render(self, stats):
        self.screen.fill(self.BACKGROUND)

        self.draw_text(
            "SNAKE AI", 12, 10, self.title_font
        )

        self.draw_text(
            stats["model_name"],
            self.board_width + 20, 14,
            self.small_font, self.HEAD
        )

        self.draw_grid()
        self.draw_snake()
        self.draw_food()
        self.draw_panel(stats)

        if stats["done"]:
            title = (
                "BOARD COMPLETE"
                if self.game.food is None
                else "GAME OVER"
            )

            subtitle = (
                "Automatic restart..."
                if stats["auto_restart"]
                else "Press R to restart"
            )

            self.draw_status_overlay(title, subtitle)

        elif stats["paused"]:
            self.draw_status_overlay(
                "PAUSED",
                "Press Space to resume"
            )

        footer_y = self.header_height + self.board_height

        self.draw_text(
            "SPACE Pause | R Restart | UP/DOWN Speed | A Auto-restart",
            12, footer_y + 10,
            self.small_font, self.MUTED
        )

        self.draw_text(
            "1/2/3 Select model | Q Toggle Q-values | ESC Exit",
            12, footer_y + 32,
            self.small_font, self.MUTED
        )

        if stats["message"]:
            self.draw_text(
                stats["message"],
                self.board_width + 20,
                footer_y + 10,
                self.small_font,
                self.FOOD
            )

        pygame.display.flip()
