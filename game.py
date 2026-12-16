import random

class SnakeGame:

    VALID_DIRECTIONS = frozenset({(1,0), (-1,0), (0,1), (0,-1)})

    def __init__(self, width: int = 20, height:int = 20) -> None:
        """constructor, establishes game values after validation"""
        if not isinstance(width, int) or not isinstance(height, int):
            raise ValueError("Board dimensions must be integers")
        if width < 4 or height < 4:
            raise ValueError("Board dimensions must be at least 4")
        
        self.height = height
        self.width = width
        self.reset()

    def move(self, dx: int, dy: int) -> None:
        """moves snake given dx and dy"""
        if type(dx) is not int or type(dy) is not int:
            raise ValueError("Direction components must be integers.")
        if (dx, dy) not in self.VALID_DIRECTIONS:
            raise ValueError(f"Invalid movement direction: {(dx,dy)}")
        if(self.game_over):
            return 
        
        head_x, head_y = self.snake[0]
        current_dx, current_dy = self.direction

        if((dx,dy) == (-current_dx, -current_dy)):
            dx, dy = current_dx, current_dy
        else:
            self.direction = (dx, dy)

        new_head_x = head_x + dx
        new_head_y = head_y + dy
        new_head = (new_head_x, new_head_y)
        
        if(not(0<=new_head_x<self.width and 0<=new_head_y<self.height)):
            self.game_over = True
            return

        ate_food = new_head == self.food

        if ate_food:
            collision_body = self.snake
        else:
            collision_body = self.snake[:-1]

        if(new_head in collision_body):
            self.game_over = True
            return

        self.snake.insert(0, new_head)
        if(ate_food):
            self.score +=1
            self.food = self.spawn_food()
            if(self.food is None):
                self.game_over = True
        else:
            self.snake.pop()

    def spawn_food(self) -> tuple[int, int] | None:
        """checks for empty cell and randomizes selection"""
        empty_cells = []
        for y in range(self.height):
            for x in range(self.width):
                if((x,y) not in self.snake):
                    empty_cells.append((x,y))
        if empty_cells:
            return random.choice(empty_cells)
        return None

    def reset(self) -> None:
        """intializes new game"""
        self.direction = (1,0)
        self.snake = [(self.width//2, self.height//2), (self.width//2 -1, self.height//2), (self.width//2 - 2, self.height//2)]
        self.score = 0
        self.food = self.spawn_food()
        self.game_over = False

    

        
        


        
            