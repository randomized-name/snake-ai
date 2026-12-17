from snake_env import SnakeEnv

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


if __name__ == "__main__":
    evaluate_random_agent(10_000)