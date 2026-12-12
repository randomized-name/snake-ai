import random

class SnakeGame:
    def __init__(self, width = 20, height = 20):
        self.height = height
        self.width = width

        self.direction = (1,0)

        self.snake = [(width//2, height//2), (width//2 -1, height//2), (width//2 - 2, height//2)]
        self.score = 0
        self.food = self.spawn_food()

        self.game_over = False

    def move(self, dx, dy):
        if(self.game_over):
            return 
        
        head_x = self.snake[0][0]
        head_y = self.snake[0][1]

        current_dx = self.direction[0]
        current_dy = self.direction[1]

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

        if(ate_food):
            if(new_head in self.snake):
                self.game_over = True
                return

        if(new_head in self.snake[:-1]):
            self.game_over = True
            return

        self.snake.insert(0, (new_head_x, new_head_y))
        if(ate_food):
            self.score = self.score + 1
            self.food = self.spawn_food()
            if(self.food is None):
                self.game_over = True
        else:
            self.snake.pop()

    def spawn_food(self):
        empty_cells = []
        for y in range(self.height):
            for x in range(self.width):
                if((x,y) not in self.snake):
                    empty_cells.append((x,y))
        if(len(empty_cells) >= 1):
            return random.choice(empty_cells)
        return None


        
            