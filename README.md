# Snake AI

A reinforcement learning project focused on training an AI agent to play Snake. The project is being developed incrementally, starting with a custom game engine and human-playable interface before introducing machine learning.

## Current Features

- Custom Snake game engine written in Python
- Pygame graphical renderer
- Keyboard controls with FIFO input buffering
- Independent rendering and simulation rates
- Collision detection, food generation, and scoring
- Game-over screen and restart functionality
- Automated unit tests using pytest
- Headless game engine suitable for future AI training

## Project Structure

| File | Responsibility |
| --- | --- |
| `game.py` | Core game logic and state management |
| `renderer.py` | Pygame graphical rendering |
| `main.py` | Human-player controls and application loop |
| `test_game.py` | Automated engine tests |
| `requirements.txt` | Python dependencies |

## Installation

Create and activate a Python virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Game

```bash
python main.py
```

### Controls

- Arrow keys: Change direction
- R: Restart after game over
- Close window: Exit the application

## Running Tests

```bash
python -m pytest -v
```

## Development Roadmap

- [x] Development environment and project setup
- [x] Core game engine
- [x] Graphical renderer and human controls
- [x] Input buffering and simulation timing
- [x] Automated engine testing
- [ ] Reinforcement learning environment
- [ ] State representation and reward design
- [ ] AI model implementation
- [ ] Agent training and evaluation
- [ ] Performance analysis

## Project Goals

The purpose of this project is to develop practical experience with software engineering, game development, reinforcement learning, and neural networks before progressing to more complex AI environments.