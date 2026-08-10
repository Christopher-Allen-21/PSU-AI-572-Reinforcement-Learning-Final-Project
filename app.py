import importlib.util
import itertools
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


TRAIN_EPISODES = 3000
ROLLING_WINDOW = 100


def load_module(module_name, file_name):
    # Load each algorithm script

    base_dir = Path(__file__).resolve().parent

    file_path = base_dir / file_name

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

q_learning = load_module("q_learning_module", "q-learning.py")
q_actor_critic = load_module("q_actor_critic_module", "q-actor-critic.py")
dyna_q = load_module("dyna_q_module", "dnq.py")


def moving_average(values, window=ROLLING_WINDOW):
    values = np.asarray(values, dtype=float)

    if len(values) < window:
        return values

    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


def tune_q_learning():
    parameter_grid = {
        "alpha": [0.1, 0.3, 0.5],
        "gamma": [0.90, 0.95, 0.99],
        "epsilon_decay": [0.995, 0.999],
    }

    best_score = -np.inf
    best_result = None
    training_time_list = []

    combinations = list(itertools.product(
        parameter_grid["alpha"],
        parameter_grid["gamma"],
        parameter_grid["epsilon_decay"]
    ))

    print("\n================ Q-LEARNING ================\n")

    for i, (alpha, gamma, epsilon_decay) in enumerate(combinations, start=1):

        q_table, history, training_time = q_learning.train_q_learning(
            alpha=alpha,
            gamma=gamma,
            epsilon_start=1.0,
            epsilon_decay=epsilon_decay,
            epsilon_min=0.05
        )

        metrics = q_learning.evaluate_policy(
            lambda state: int(np.argmax(q_table[state]))
        )

        score = metrics["average_cumulative_reward"]
        training_time_list.append(training_time)

        print(
            f"Testing {i}/{len(combinations)}: "
            f"alpha={alpha}, gamma={gamma}, "
            f"epsilon_decay={epsilon_decay}, "
            f"Score: {score:.2f}, "
        )

        if score > best_score:
            best_score = score

            best_result = {
                "algorithm": "Q-Learning",
                "history": history,
                "metrics": metrics,
                "parameters": {
                    "alpha": alpha,
                    "gamma": gamma,
                    "epsilon_decay": epsilon_decay
                }
            }

    best_result["avg_training_time"] = np.mean(training_time_list)

    print(
        f"Best Parameter Results: "
        f"alpha={best_result['parameters']['alpha']}, gamma={best_result['parameters']['gamma']}, "
        f"epsilon_decay={best_result['parameters']['epsilon_decay']}, "
        f"Score: {best_score:.2f}, "
    )

    return best_result


def tune_q_actor_critic():
    parameter_grid = {
        "actor_alpha": [0.01, 0.03],
        "critic_alpha": [0.1, 0.3],
        "gamma": [0.95, 0.99],
        "epsilon_decay": [0.995, 0.999],
    }

    best_score = -np.inf
    best_result = None
    training_time_list = []

    combinations = list(itertools.product(
        parameter_grid["actor_alpha"],
        parameter_grid["critic_alpha"],
        parameter_grid["gamma"],
        parameter_grid["epsilon_decay"]
    ))

    print("\n============= Q ACTOR-CRITIC =============\n")

    for i, (actor_alpha, critic_alpha, gamma, epsilon_decay) in enumerate(combinations, start=1):

        actor, q_values, history, training_time = (
            q_actor_critic.train_q_actor_critic(
                actor_alpha=actor_alpha,
                critic_alpha=critic_alpha,
                gamma=gamma,
                epsilon_start=1.0,
                epsilon_decay=epsilon_decay,
                epsilon_min=0.05
            )
        )

        metrics = q_actor_critic.evaluate_policy(
            lambda state: int(
                np.argmax(q_actor_critic.softmax(actor[state]))
            )
        )

        score = metrics["average_cumulative_reward"]
        training_time_list.append(training_time)

        print(
            f"Testing {i}/{len(combinations)}: "
            f"actor_alpha={actor_alpha}, "
            f"critic_alpha={critic_alpha}, "
            f"gamma={gamma}, "
            f"epsilon_decay={epsilon_decay}, "
            f"Score: {score:.2f}, "
        )

        if score > best_score:
            best_score = score

            best_result = {
                "algorithm": "Q Actor-Critic",
                "history": history,
                "metrics": metrics,
                "parameters": {
                    "actor_alpha": actor_alpha,
                    "critic_alpha": critic_alpha,
                    "gamma": gamma,
                    "epsilon_decay": epsilon_decay
                }
            }

    best_result["avg_training_time"] = np.mean(training_time_list)

    print(
        f"Best Parameter Results: "
        f"actor_alpha={best_result['parameters']['actor_alpha']}, critic_alpha={best_result['parameters']['critic_alpha']}, "
        f"gamma={best_result['parameters']['gamma']}, epsilon_decay={best_result['parameters']['epsilon_decay']}, "
        f"Score: {best_score:.2f}, "
    )

    return best_result


def tune_dyna_q():
    parameter_grid = {
        "alpha": [0.1, 0.3],
        "gamma": [0.95, 0.99],
        "epsilon_decay": [0.995, 0.999],
        "planning_steps": [5, 20],
    }

    best_score = -np.inf
    best_result = None
    training_time_list = []

    combinations = list(itertools.product(
        parameter_grid["alpha"],
        parameter_grid["gamma"],
        parameter_grid["epsilon_decay"],
        parameter_grid["planning_steps"]
    ))

    print("\n================= DYNA-Q =================\n")

    for i, (alpha, gamma, epsilon_decay, planning_steps) in enumerate(combinations, start=1):

        q_table, history, training_time = dyna_q.train_dyna_q(
            alpha=alpha,
            gamma=gamma,
            epsilon_start=1.0,
            epsilon_decay=epsilon_decay,
            epsilon_min=0.05,
            planning_steps=planning_steps
        )

        metrics = dyna_q.evaluate_policy(
            lambda state: int(np.argmax(q_table[state]))
        )

        score = metrics["average_cumulative_reward"]
        training_time_list.append(training_time)

        print(
            f"Testing {i}/{len(combinations)}: "
            f"alpha={alpha}, gamma={gamma}, "
            f"epsilon_decay={epsilon_decay}, "
            f"planning_steps={planning_steps}, "
            f"Score: {score:.2f}, "
        )

        if score > best_score:
            best_score = score

            best_result = {
                "algorithm": "Dyna-Q",
                "history": history,
                "metrics": metrics,
                "parameters": {
                    "alpha": alpha,
                    "gamma": gamma,
                    "epsilon_decay": epsilon_decay,
                    "planning_steps": planning_steps
                }
            }

    best_result["avg_training_time"] = np.mean(training_time_list)

    print(
        f"Best Parameter Results: "
        f"alpha={best_result['parameters']['alpha']}, gamma={best_result['parameters']['gamma']}, "
        f"epsilon_decay={best_result['parameters']['epsilon_decay']}, planning_steps={best_result['parameters']['planning_steps']}, "
        f"Score: {best_score:.2f}, "
    )

    return best_result


def plot_average_cumulative_reward(results):
    plt.figure(figsize=(10, 6))

    for result in results:
        average_reward = moving_average(
            result["history"]["rewards"]
        )

        x = np.arange(
            ROLLING_WINDOW,
            ROLLING_WINDOW + len(average_reward)
        )

        plt.plot(
            x,
            average_reward,
            label=result["algorithm"]
        )

    plt.title("Average Cumulative Reward")
    plt.xlabel("Episode")
    plt.ylabel(
        f"Average Cumulative Reward "
        f"({ROLLING_WINDOW}-Episode Window)"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_learning_curve(results):
    plt.figure(figsize=(10, 6))

    for result in results:
        rewards = result["history"]["rewards"]
        average_reward = moving_average(rewards)

        x = np.arange(
            ROLLING_WINDOW,
            ROLLING_WINDOW + len(average_reward)
        )

        plt.plot(
            x,
            average_reward,
            label=result["algorithm"]
        )

    plt.title("Learning Curve")
    plt.xlabel("Episode")
    plt.ylabel("Average Episode Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_average_steps(results):
    plt.figure(figsize=(10, 6))

    for result in results:
        steps = result["history"]["successful_steps_metric"]
        average_steps = moving_average(steps)

        x = np.arange(
            ROLLING_WINDOW,
            ROLLING_WINDOW + len(average_steps)
        )

        plt.plot(
            x,
            average_steps,
            label=result["algorithm"]
        )

    plt.title("Average Steps per Successful Episode")
    plt.xlabel("Episode")
    plt.ylabel(
        f"Average Steps "
        f"({ROLLING_WINDOW}-Episode Window)"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_success_rate(results):
    plt.figure(figsize=(10, 6))

    for result in results:
        success_rate = (
            moving_average(result["history"]["successes"])
            * 100
        )

        x = np.arange(
            ROLLING_WINDOW,
            ROLLING_WINDOW + len(success_rate)
        )

        plt.plot(
            x,
            success_rate,
            label=result["algorithm"]
        )

    plt.title("Success Rate")
    plt.xlabel("Episode")
    plt.ylabel(
        f"Success Rate % "
        f"({ROLLING_WINDOW}-Episode Window)"
    )
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_illegal_rate(results):
    plt.figure(figsize=(10, 6))

    for result in results:
        illegal_rate = (
            moving_average(result["history"]["illegal_rates"])
            * 100
        )

        x = np.arange(
            ROLLING_WINDOW,
            ROLLING_WINDOW + len(illegal_rate)
        )

        plt.plot(
            x,
            illegal_rate,
            label=result["algorithm"]
        )

    plt.title("Illegal Pickup/Drop Rate")
    plt.xlabel("Episode")
    plt.ylabel(
        f"Illegal Action Rate % "
        f"({ROLLING_WINDOW}-Episode Window)"
    )
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_training_time(results):
    algorithms = [
        result["algorithm"]
        for result in results
    ]

    training_times = [
        result["avg_training_time"]
        for result in results
    ]

    plt.figure(figsize=(8, 6))
    plt.bar(
        algorithms,
        training_times
    )

    plt.title("Avg Training Time")
    plt.xlabel("Algorithm")
    plt.ylabel("Training Time (seconds)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def print_results(results):
    print("\n\n================ BEST RESULTS ================\n")

    for result in results:
        print(result["algorithm"])
        print("-" * len(result["algorithm"]))

        print("Best Hyperparameters:")
        for key, value in result["parameters"].items():
            print(f"  {key}: {value}")

        print("Evaluation Metrics:")
        print(
            f"  Average Cumulative Reward: "
            f"{result['metrics']['average_cumulative_reward']:.2f}"
        )
        print(
            f"  Success Rate: "
            f"{result['metrics']['success_rate']:.2f}%"
        )
        print(
            f"  Average Steps per Successful Episode: "
            f"{result['metrics']['average_steps_success']:.2f}"
        )
        print(
            f"  Illegal Pickup/Drop Rate: "
            f"{result['metrics']['illegal_rate']:.2f}%"
        )
        print(
            f"  Avg Training Time: "
            f"{result['avg_training_time']:.2f} seconds"
        )
        print()


def main():
    q_learning_result = tune_q_learning()
    q_actor_critic_result = tune_q_actor_critic()
    dyna_q_result = tune_dyna_q()

    results = [
        q_learning_result,
        q_actor_critic_result,
        dyna_q_result
    ]

    print_results(results)

    plot_average_cumulative_reward(results)
    plot_learning_curve(results)
    plot_average_steps(results)
    plot_success_rate(results)
    plot_illegal_rate(results)
    plot_training_time(results)


if __name__ == "__main__":
    main()