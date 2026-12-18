import csv
import time
from evaluate import evaluate_trained_agent


def run_epsilon_experiment():
    epsilon_values = [0.0, 0.01, 0.05, 0.10]

    results = []
    start_time = time.perf_counter()

    for epsilon in epsilon_values:
        experiment_start = time.perf_counter()

        result = evaluate_trained_agent(
            model_path="models/snake_dqn_v3.pth",
            observation_mode="spatial",
            episodes=200,
            max_episode_steps=1000,
            epsilon=epsilon,
            seed=42
        )

        result["evaluation_time"] = (
            time.perf_counter() - experiment_start
        )

        results.append(result)

    with open("epsilon_experiment.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    elapsed = time.perf_counter() - start_time

    print("\nEpsilon experiment complete")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Results saved to epsilon_experiment.csv")


if __name__ == "__main__":
    run_epsilon_experiment()