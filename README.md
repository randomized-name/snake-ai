# Snake AI — Deep Reinforcement Learning

A Snake-playing agent built from scratch in Python using Deep Q-Learning (DQN), PyTorch, Gymnasium and Pygame. This project explores how observation design affects reinforcement learning performance, progressing from raw board inputs to engineered features and BFS-based spatial awareness.

The final agent achieves a **mean score of 54.86 under a 1,000-step evaluation cap**, more than double the previous model's score. In a separate 500-game evaluation with a 5,000-step cap, it averages **90.94 food items**, reaches a maximum score of **126**, and survives an average of **2,480 moves**.

## Gameplay demo

![V3 spatial DQN gameplay](assets/snake_demo.gif)

The interactive dashboard supports switching among three pretrained agents, adjusting speed, pausing, and inspecting the Q-values of the last executed action.

## Quick start

Use Python 3.12 (the development environment used for this project). Run the following commands from the repository root after cloning or downloading the repository.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python play_ai.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead. Pretrained checkpoints are included in `models/`; no training is required to watch the agents play. The default agent is V3.

### Controls

| Key | Action |
| --- | --- |
| `1`, `2`, `3` | Switch to V1, V2 or V3 |
| `Space` | Pause / resume |
| `Up` / `Down` | Adjust requested moves per second |
| `R` | Restart episode |
| `A` | Toggle automatic restart |
| `Q` | Toggle Q-value display |
| `Esc` | Exit |

Play Snake manually with `python main.py`.

## Architecture

The game engine, environment, observation encoders, neural network and visualization are separate modules. All three agents use the same game mechanics, relative action space and DQN training pipeline.

```mermaid
flowchart LR
    A[Snake game] --> B[Gymnasium environment]
    B --> C[Observation encoder]
    C --> D[Q-network]
    D --> E[Epsilon-greedy action]
    E --> B
    B --> F[Replay buffer]
    F --> G[TD loss and Adam]
    G --> D
    D --> H[Target network]
    H --> G
```

### Observation representations

| Model | Observation | Inputs | Trainable parameters |
| --- | --- | ---: | ---: |
| V1 | Flattened 20 × 20 board and direction vector | 402 | 25,987 |
| V2 | Immediate danger, current direction and relative food position | 11 | 963 |
| V3 | V2 features plus reachable space after each possible action | 14 | 1,155 |

Each network uses a fully connected architecture: `Linear(input_size, 64) → ReLU → Linear(64, 3)`. The three outputs estimate discounted returns for moving straight, turning left or turning right. Q-values are not probabilities.

V1 encodes empty cells, head, body and food as integer values. V2 instead uses three binary danger indicators, four direction indicators and four relative food-position indicators. V3 adds three normalized reachable-space values, one per action.

### BFS spatial awareness (V3)

V2 learned to pursue food but frequently trapped itself inside its own body. V3 estimates how much maneuvering space remains after a hypothetical move:

1. Reject an immediately fatal move (return zero).
2. Compute the hypothetical head position.
3. Construct the blocked body cells, retaining the tail if the move would consume food and otherwise removing the old tail.
4. Run breadth-first flood fill from the new head through unoccupied cells.
5. Divide the reachable cell count (including the head) by the board area.

The simulation does not mutate the live game. Each flood fill has expected time and worst-case auxiliary space complexity of O(width × height). The agent learns how to use these features; it is not explicitly commanded to maximize reachable space.

### Deep Q-learning

Experience replay stores transitions `(state, action, reward, next_state, terminated)`. A minibatch is sampled from the buffer, and the online network is optimized toward the one-step Bellman target:

```text
y = r + gamma * (1 - terminated) * max_a Q_target(s', a)
```

Natural termination masks future returns; the artificial episode cap does not. The target network is periodically synchronized with the online network. Smooth L1 (Huber) loss and Adam are used for optimization.

## Training methodology

| Setting | Value |
| --- | --- |
| Board | 20 × 20 |
| Training episodes per model | 5,000 |
| Training step cap | 1,000 per episode |
| Batch size | 64 |
| Replay capacity / warmup | 100,000 / 1,000 transitions |
| Discount factor | 0.99 |
| Adam learning rate | 0.0003 |
| Epsilon | 1.0 initially; decay by 0.995 per episode after warmup; floor 0.05 |
| Target synchronization | Every 1,000 environment steps |
| Rewards | +1 food, −1 collision, −0.01 otherwise |
| Training hardware | CPU on MacBook Air |

### Training results

![Training learning curves](results/learning_curves.png)

| Model | Mean training score | Final 100-episode mean | Best 100-episode mean | Max score | Environment steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 0.1164 | 0.07 | 0.26 | 2 | 1,266,013 |
| V2 | 13.6308 | 13.61 | 17.67 | 56 | 1,037,579 |
| V3 | 16.3318 | 19.22 | 21.27 | 58 | 1,285,843 |

V3's final rolling mean is 41.2% higher than V2's. Unlike the raw-board model, both engineered-feature agents learn effective food-seeking behavior.

## Evaluation results

### Architecture comparison

Each agent was evaluated over 10,000 episodes on a 20 × 20 board with a 1,000-step limit. Trained agents used greedy action selection (epsilon = 0), without further optimization.

![Architecture comparison](results/architecture_comparison.png)

| Metric | Random | V1 | V2 | V3 |
| --- | ---: | ---: | ---: | ---: |
| Average score | 0.1357 | 0.0282 | 26.8863 | **54.8559** |
| Maximum score | 3 | 2 | 61 | **70** |
| Mean episode length | 70.47 | 342.77 | 415.80 | **1,000** |
| Ate at least one food | 12.45% | 2.78% | 100% | 100% |
| Reached step cap | — | 33.12% | 0.09% | 100% |

V3 improves mean score by 104.0% relative to V2 under the same evaluation cap, while using about 95.6% fewer parameters than V1. V1's relatively long episodes but poor scores suggest that survival alone did not translate into effective food seeking.

### Extended V3 evaluation

Because every V3 episode reached the original cap, a separate evaluation was conducted using 500 episodes and a 5,000-step limit.

| Metric | Result |
| --- | ---: |
| Average score | **90.944** |
| Maximum score | **126** |
| Mean episode length | **2,479.604** |
| Ate at least one food | 100% |
| Reached step cap | 0.40% (2/500) |

This experiment provides a less heavily censored estimate of V3's performance. Its scores should not be directly compared with other models evaluated under the shorter horizon.

### Exploration sensitivity

The final V3 checkpoint was evaluated at four fixed epsilon values, using 200 episodes per setting, a 1,000-step cap and a shared seed schedule beginning at 42. No weights were updated.

![Epsilon sensitivity](results/epsilon_sensitivity.png)

| Epsilon | Mean score | Mean steps | Max score | Ate food | Reached cap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 55.185 | 1,000.00 | 64 | 100% | 100% |
| 0.01 | 37.960 | 651.95 | 63 | 100% | 28.5% |
| 0.05 | 18.860 | 298.58 | 53 | 98.5% | 0% |
| 0.10 | 9.910 | 162.67 | 42 | 98.5% | 0% |

Even 1% random action selection reduces average score by 31.2%. At epsilon = 0.05, the frozen agent's mean score of 18.86 is close to the final training mean of 19.22. This supports the hypothesis that exploration explains much of the gap between training and greedy evaluation, but does not establish an optimal training epsilon schedule.

### Computational tradeoff

![Training throughput](results/training_throughput.png)

The spatial encoder requires up to three flood fills per observation. In 100-episode CPU smoke tests, V2 achieved approximately 3,893 environment steps/s and V3 achieved 1,701 steps/s. V3's full training run took 787.12 seconds at 1,633.61 steps/s. The additional observation cost is substantial, but accompanies a substantial improvement in greedy performance. These timings are hardware- and trajectory-dependent, not standardized inference benchmarks.

## Reproduce the experiments

```bash
python -m pytest -q
python plot_results.py
```

The plotting script uses the saved CSVs and reported benchmark values. To train or evaluate a particular model, select the observation mode and checkpoint in the corresponding script's `if __name__ == "__main__":` block. Modes are `board`, `features`, and `spatial`.

```bash
python -u train.py
python -u evaluate.py
python -u experiment_epsilon.py
```

**Note:** Training and the epsilon experiment write versioned checkpoints and results to the repository. Back up the supplied artifacts or use different output filenames before rerunning if you want to preserve the original experiments. Training runs are stochastic and are not expected to reproduce the exact published scores.

## Repository layout

```text
snake-ai/
├── game.py                 # Snake mechanics
├── actions.py              # Relative action mapping
├── snake_env.py            # Gymnasium environment
├── features.py             # V2/V3 encoders and BFS
├── dqn.py                  # Q-network, action selection, TD optimization
├── replay_buffer.py        # Experience replay
├── train.py                # Training pipeline
├── evaluate.py             # Random and trained-agent evaluation
├── experiment_epsilon.py   # Exploration sensitivity experiment
├── renderer.py             # Human gameplay renderer
├── ai_renderer.py          # AI dashboard
├── main.py                 # Human gameplay entry point
├── play_ai.py              # AI gameplay entry point
├── plot_results.py         # Experimental figures
├── tests/                  # Automated tests
├── models/                 # Pretrained checkpoints
├── results/                # Training histories, epsilon results, figures
├── assets/                 # Gameplay media
├── requirements.txt
└── README.md
```

## Limitations and future work

- Only one trained checkpoint per representation was evaluated; training was not repeated over independent seeds. Differences cannot be attributed exclusively to feature design, and training interaction counts differ despite equal episode counts.
- Step limits censor survival and score. The reported timeout statistic counts episodes reaching the cap, including a possible termination on the final step.
- Shared evaluation seeds improve reproducibility but do not guarantee identical food sequences across policies. Aggregate evaluation statistics do not provide enough information to calculate episode-level confidence intervals.
- Flood fill measures static connectivity after one hypothetical move, not future tail movement. V3 can still enter a large enclosed region and collide dozens of moves later.
- The raw-board MLP is a baseline, not evidence that raw observations cannot work with other architectures or training budgets.
- Potential extensions include head-to-tail connectivity, multi-step planning, CNN encoders, repeated-seed experiments and a Hamiltonian-cycle baseline.

## Project motivation

This project was developed as a hands-on introduction to AI engineering and reinforcement learning, with an emphasis on implementing the learning pipeline, designing observations, testing game logic, and using quantitative experiments to diagnose and improve agent behavior. The goal is not to guarantee perfect Snake play, but to understand how a learned policy develops and how classical search algorithms can complement neural networks.

**Author:** Aarush Antil
