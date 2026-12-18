
import pygame
import torch
from pathlib import Path

from snake_env import SnakeEnv
from ai_renderer import AIRenderer
from dqn import QNetwork, flatten_observation


MODELS = {
    1: {
        "path": "models/snake_dqn_v1.pth",
        "mode": "board",
        "name": "V1 / Raw Board"
    },
    2: {
        "path": "models/snake_dqn_v2.pth",
        "mode": "features",
        "name": "V2 / Engineered Features"
    },
    3: {
        "path": "models/snake_dqn_v3.pth",
        "mode": "spatial",
        "name": "V3 / Spatial DQN"
    }
}


def load_agent(model_path, observation_mode, width, height):
    env = SnakeEnv(
        width, height,
        observation_mode=observation_mode
    )

    observation, _ = env.reset()

    input_size = flatten_observation(observation).size

    model = QNetwork(input_size)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return env, observation, model


def predict_action(model, observation):
    inputs = torch.from_numpy(
        flatten_observation(observation)
    ).unsqueeze(0)

    with torch.inference_mode():
        q_values = model(inputs).squeeze(0)

    action = q_values.argmax().item()

    return action, q_values.tolist()


def play_ai(
    model_path="models/snake_dqn_v3.pth",
    width=20,
    height=20,
    observation_mode="spatial",
    tick_rate=60
):
    if tick_rate <= 0:
        raise ValueError("Tick rate must be positive")

    env, observation, model = load_agent(
        model_path,
        observation_mode,
        width,
        height
    )

    model_name = next(
        (
            config["name"]
            for config in MODELS.values()
            if config["mode"] == observation_mode
        ),
        observation_mode
    )

    renderer = AIRenderer(env.game)
    clock = pygame.time.Clock()

    accumulator = 0
    running = True
    done = False
    paused = False

    auto_restart = True
    show_q_values = True

    episode = 1
    episode_steps = 0
    best_score = 0

    q_values = None
    action = None

    restart_delay = 1500
    death_time = 0

    message = ""
    message_until = 0

    def restart_episode():
        nonlocal observation, accumulator
        nonlocal done, paused, episode
        nonlocal episode_steps, q_values, action

        observation, _ = env.reset()

        accumulator = 0
        done = False
        paused = False

        episode += 1
        episode_steps = 0

        q_values = None
        action = None

    try:
        while running:
            dt = clock.tick(60)
            current_time = pygame.time.get_ticks()

            if not done and not paused:
                accumulator += dt

            if current_time >= message_until:
                message = ""

            # Handle user input
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

                    elif event.key == pygame.K_r:
                        restart_episode()

                    elif event.key == pygame.K_SPACE:
                        if not done:
                            paused = not paused
                            accumulator = 0

                    elif event.key == pygame.K_UP:
                        tick_rate = min(240, tick_rate + 10)
                        accumulator = 0

                    elif event.key == pygame.K_DOWN:
                        tick_rate = max(1, tick_rate - 10)
                        accumulator = 0

                    elif event.key == pygame.K_a:
                        auto_restart = not auto_restart

                        if done and auto_restart:
                            death_time = current_time

                    elif event.key == pygame.K_q:
                        show_q_values = not show_q_values

                    elif event.key in (
                        pygame.K_1,
                        pygame.K_2,
                        pygame.K_3
                    ):
                        number = event.key - pygame.K_0
                        config = MODELS[number]

                        if not Path(config["path"]).is_file():
                            message = f"V{number} weights not found"
                            message_until = current_time + 3000
                            continue

                        try:
                            new_env, new_obs, new_model = load_agent(
                                config["path"],
                                config["mode"],
                                width,
                                height
                            )

                        except (RuntimeError, OSError, ValueError) as error:
                            message = f"V{number} failed to load"
                            message_until = current_time + 3000
                            print(error)
                            continue

                        env = new_env
                        observation = new_obs
                        model = new_model

                        renderer.game = env.game
                        model_name = config["name"]

                        episode = 1
                        episode_steps = 0
                        best_score = 0

                        accumulator = 0
                        paused = False
                        done = False

                        q_values = None
                        action = None

                        message = ""

            if not running:
                break

            # Automatically restart completed episodes
            if (
                done
                and auto_restart
                and current_time - death_time >= restart_delay
            ):
                restart_episode()

            movement_interval = 1000 / tick_rate

            # Execute AI movements
            while (
                accumulator >= movement_interval
                and not done
                and not paused
            ):
                accumulator -= movement_interval

                action, q_values = predict_action(
                    model, observation
                )

                observation, _, terminated, truncated, _ = (
                    env.step(action)
                )

                episode_steps += 1

                best_score = max(
                    best_score,
                    env.game.score
                )

                done = terminated or truncated

                if done:
                    death_time = pygame.time.get_ticks()
                    accumulator = 0

            # Prevent excessive catch-up after slow frames
            accumulator = min(
                accumulator,
                movement_interval * 5
            )

            if done:
                status = "Finished"
            elif paused:
                status = "Paused"
            else:
                status = "Playing"

            # Render the latest state
            renderer.render({
                "model_name": model_name,
                "best_score": best_score,
                "episode": episode,
                "steps": episode_steps,
                "tick_rate": tick_rate,
                "q_values": q_values,
                "action": action,
                "auto_restart": auto_restart,
                "show_q_values": show_q_values,
                "paused": paused,
                "done": done,
                "status": status,
                "message": message
            })

    finally:
        pygame.quit()


if __name__ == "__main__":
    play_ai()
