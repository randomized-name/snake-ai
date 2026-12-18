from snake_env import SnakeEnv
import torch
from dqn import QNetwork, select_action, flatten_observation
import random

def evaluate_random_agent(episodes=1000, width = 20, height = 20):
    if episodes <= 0:
        raise ValueError("Episodes must be positive")
    env = SnakeEnv(width, height)
    episode_step_limit = 1000
    
    episode_lengths = []
    scores = []
    count = 0
    
    for episode in range(episodes):
        env.reset()
        episode_length = 0

        running = True

        while running:
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)

            if terminated or truncated:
                running = False

            episode_length +=1
            if episode_length >= episode_step_limit:
                running = False

        episode_lengths.append(episode_length)
        scores.append(env.game.score)

    average_score = sum(scores) / len(scores) if scores else 0
    max_score = max(scores)
    average_episode_length = sum(episode_lengths) / len(episode_lengths) if episode_lengths else 0

    count = sum(score >= 1 for score in scores)
    percent_ate_food = count / len(scores)

    print(f"Average score: {average_score}")
    print(f"Max score: {max_score}")
    print(f"Average episode length: {average_episode_length}")
    print(f"Percent ate one food: {percent_ate_food:.2%}")

def evaluate_trained_agent(
    model_path="models/snake_dqn_v1.pth",
    episodes=10_000,
    width=20,
    height=20,
    observation_mode="board",
    max_episode_steps = 1000,
    epsilon = 0.0,
    seed=None
):
    if not (0.0 <= epsilon <= 1):
        raise ValueError("Epsilon must be between 0 and 1")
    env = SnakeEnv(width, height, observation_mode=observation_mode)
    observation, _ = env.reset()

    input_size = flatten_observation(observation).size
    model = QNetwork(input_size)
    model.load_state_dict(torch.load(model_path, map_location = "cpu", weights_only = True))
    model.eval()

    if episodes <= 0:
        raise ValueError("Episodes must be positive")
    episode_lengths = []
    scores = []
    count = 0
    logging_interval = 50
    print(f"\nEvaluating with epsilon: {epsilon:.2f}")

    for episode in range(episodes):
        if seed is not None:
            episode_seed = seed + episode

            random.seed(episode_seed)
            env.action_space.seed(episode_seed)
            observation, _ = env.reset(seed=episode_seed)
        else:
            observation, _ = env.reset()
        episode_length = 0
        running = True
    
        while running:
            action = select_action(model, observation, env.action_space, epsilon)
            observation, _, terminated, truncated, _ = env.step(action)
    
            if terminated or truncated:
                running = False
    
            episode_length +=1
            if episode_length >= max_episode_steps:
                running = False
    
        episode_lengths.append(episode_length)
        scores.append(env.game.score)
        if (episode + 1) % logging_interval == 0:
            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Avg Score: {sum(scores) / len(scores):.2f} | "
                f"Avg Length: {sum(episode_lengths) / len(episode_lengths):.2f}",
                flush=True
            )
    
    average_score = sum(scores) / len(scores) if scores else 0
    max_score = max(scores)
    average_episode_length = sum(episode_lengths) / len(episode_lengths) if episode_lengths else 0
    
    count = sum(score >= 1 for score in scores)
    percent_ate_food = count / len(scores)


    timeout_rate = sum(
        length >= max_episode_steps
        for length in episode_lengths
    ) / len(episode_lengths)
    
    print(f"Average score: {average_score}")
    print(f"Max score: {max_score}")
    print(f"Average episode length: {average_episode_length}")
    print(f"Percent ate one food: {percent_ate_food:.2%}")
    print(f"Timeout rate: {timeout_rate:.2%}")

    return {
        "epsilon": epsilon,
        "episodes": episodes,
        "average_score": average_score,
        "max_score": max_score,
        "average_episode_length": average_episode_length,
        "percent_ate_food": percent_ate_food,
        "timeout_rate": timeout_rate
    }


if __name__ == "__main__":
    evaluate_trained_agent(model_path="models/snake_dqn_v3.pth", observation_mode="spatial",episodes=500, max_episode_steps = 5000)