from gymnasium.wrappers import TimeLimit
from snake_env import SnakeEnv

game_env = SnakeEnv(width=6, height=4)
env = TimeLimit(game_env, max_episode_steps=200)
observation, info = env.reset()

episodes = 100
scores=[]
for i in range(episodes):
    env.reset()
    running = True
    while running:
        action = env.action_space.sample()
        obs_dict, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            running = False
    scores.append(game_env.game.score)

average = sum(scores)/ len(scores)
print(average)


def update_q(current_q, reward, best_next_q, terminated, alpha=0.2, gamma=0.9):
    if terminated:
        target = reward
    else:
        target = reward + gamma * best_next_q
    gap = target - current_q
    return current_q + alpha * gap

def test_q_table():
    q_table = {
        "two_away": [0.0, 0.0, 0.0],
        "one_away": [0.0, 0.0, 0.0],
    }
    q_table["one_away"][0] = update_q(
        current_q=q_table["one_away"][0],
        reward=1.0,
        best_next_q=0.0,
        terminated=True,
    )
    q_table["two_away"][0] = update_q(
        current_q=q_table["two_away"][0], reward = -0.01,
        best_next_q=max(q_table["one_away"]), terminated = False
    )
