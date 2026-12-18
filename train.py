import torch

from snake_env import SnakeEnv
from dqn import QNetwork, flatten_observation
from dqn import select_action, optimize_model
from replay_buffer import ReplayBuffer
from collections import deque
import time
import csv

def train(observation_mode = "board", episodes = 5000, logging_interval=100):
    #timer
    start_time = time.perf_counter()
    #hardware
    if torch.cuda.is_available(): 
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    device = torch.device("cpu") #on mac, cpu is faster
    print(f"Training on: {device}")
    #hyperparameters
    width = 20
    height = 20
    batch_size = 64
    replay_capacity = 100_000
    replay_warmup = 1000
    gamma = 0.99
    learning_rate = 0.0003
    init_epsilon = 1.0
    min_epsilon = 0.05
    epsilon_decay = 0.995
    target_synchronization = 1000
    max_episode_steps = 1000


    #initialize environment
    env = SnakeEnv(width, height, observation_mode=observation_mode)
    observation, _ = env.reset()
    input_size = flatten_observation(observation).size
    model = QNetwork(input_size).to(device)
    target_model = QNetwork(input_size).to(device)
    target_model.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    replay_buffer = ReplayBuffer(replay_capacity)
    epsilon = init_epsilon
    global_step = 0
    recent_scores = deque(maxlen = 100)

    training_history = []

    #version model
    versions = {
        "board": "v1",
        "features": "v2",
        "spatial": "v3"
    }

    version = versions[observation_mode]

    print(f"Observation mode: {observation_mode}")
    print(f"Input size: {input_size}")

    for episode in range(episodes):
        observation, _ = env.reset()
        done = False
        episode_reward = 0.0
        episode_steps = 0
        episode_losses = []

        while not done:
            action = select_action(model, observation, env.action_space, epsilon)
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            state = flatten_observation(observation)
            next_state = flatten_observation(next_observation)
            replay_buffer.push(state, action, reward, next_state, terminated)

            if len(replay_buffer) >= replay_warmup:
                loss = optimize_model(model, target_model, optimizer, replay_buffer, batch_size, gamma)
                if loss is not None:
                    episode_losses.append(loss)
            
            observation = next_observation
            episode_reward += reward
            episode_steps += 1
            global_step += 1

            if global_step % target_synchronization == 0:
                target_model.load_state_dict(model.state_dict())

            if episode_steps >= max_episode_steps:
                break

        if len(replay_buffer) >= replay_warmup:
            epsilon = max(min_epsilon, epsilon * epsilon_decay)

        score = env.game.score
        recent_scores.append(score)

        average_recent_score = sum(recent_scores) / len(recent_scores) if recent_scores else 0
        average_episode_loss = sum(episode_losses) / len(episode_losses) if episode_losses else 0

        if (episode + 1) % logging_interval == 0:
            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Score: {score} | "
                f"Avg Score: {average_recent_score:.2f} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Avg Loss: {average_episode_loss:.4f} | "
                f"Reward: {episode_reward:.2f} | "
                f"Steps: {episode_steps}"
            )

        training_history.append([
            episode + 1,
            score,
            average_recent_score,
            epsilon,
            average_episode_loss,
            episode_reward,
            episode_steps,
            global_step
        ])
    torch.save(
        model.state_dict(),
        f"models/snake_dqn_{version}.pth"
    )
    elapsed = time.perf_counter() - start_time

    with open(
        f"results/training_history_{version}.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "score",
            "average_score",
            "epsilon",
            "average_loss",
            "reward",
            "episode_steps",
            "global_step"
        ])

        writer.writerows(training_history)

    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Total environment steps: {global_step}")
    print(f"Steps per second: {global_step / elapsed:.2f}")

if __name__ == "__main__":
    train(observation_mode="spatial", episodes = 5000, logging_interval = 100)