import time
import itertools
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

ENV_NAME = "Taxi-v4"
TRAIN_EPISODES = 3000 # number of episodes to train the agent
EVAL_EPISODES = 300 # number of episodes to evaluate the agent
MAX_STEPS = 300 # maximum number of steps per episode
ROLLING_WINDOW = 100 # number of episodes to calculate the rolling average for metrics
SEED = 42 # using same seed so that different hyperparameter sets can be compared fairly


def moving_average(values, window=ROLLING_WINDOW):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def evaluate_policy(action_fn, episodes=EVAL_EPISODES):
    env = gym.make(ENV_NAME)
    rewards = []
    successful_steps = []
    successes = 0
    illegal_actions = 0
    total_actions = 0

    for episode in range(episodes):
        state, _ = env.reset(seed=SEED + 10000 + episode)
        episode_reward = 0

        for step in range(1, MAX_STEPS + 1):
            action = action_fn(state)
            next_state, reward, terminated, truncated, _ = env.step(action)

            episode_reward += reward
            total_actions += 1
            if reward == -10:
                illegal_actions += 1

            state = next_state

            if terminated or truncated:
                if terminated and reward == 20:
                    successes += 1
                    successful_steps.append(step)
                break

        rewards.append(episode_reward)

    env.close()

    return {
        "average_cumulative_reward": float(np.mean(rewards)),
        "success_rate": 100.0 * successes / episodes,
        "average_steps_success": float(np.mean(successful_steps)) if successful_steps else float(MAX_STEPS),
        "illegal_rate": 100.0 * illegal_actions / total_actions if total_actions else 0.0,
    }


def plot_results(history, tuning_results, best_label, algorithm_name):
    episodes = np.arange(1, len(history["rewards"]) + 1)
    reward_ma = moving_average(history["rewards"])
    steps_ma = moving_average(history["successful_steps_metric"])
    success_ma = moving_average(history["successes"]) * 100.0
    illegal_ma = moving_average(history["illegal_rates"]) * 100.0

    reward_x = np.arange(len(reward_ma)) + max(1, ROLLING_WINDOW)
    steps_x = np.arange(len(steps_ma)) + max(1, ROLLING_WINDOW)
    success_x = np.arange(len(success_ma)) + max(1, ROLLING_WINDOW)
    illegal_x = np.arange(len(illegal_ma)) + max(1, ROLLING_WINDOW)

    plt.figure(figsize=(9, 5))
    plt.plot(reward_x, reward_ma)
    plt.title(f"{algorithm_name} - Average Cumulative Reward")
    plt.xlabel("Episode")
    plt.ylabel(f"Average Reward ({ROLLING_WINDOW}-Episode Window)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, history["rewards"], alpha=0.25, label="Episode Reward")
    plt.plot(reward_x, reward_ma, linewidth=2, label=f"{ROLLING_WINDOW}-Episode Average")
    plt.title(f"{algorithm_name} - Learning Curve")
    plt.xlabel("Episode")
    plt.ylabel("Cumulative Reward")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(steps_x, steps_ma)
    plt.title(f"{algorithm_name} - Average Steps per Successful Episode")
    plt.xlabel("Episode")
    plt.ylabel(f"Average Steps ({ROLLING_WINDOW}-Episode Window)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(success_x, success_ma)
    plt.title(f"{algorithm_name} - Success Rate")
    plt.xlabel("Episode")
    plt.ylabel(f"Success Rate % ({ROLLING_WINDOW}-Episode Window)")
    plt.ylim(0, 105)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(illegal_x, illegal_ma)
    plt.title(f"{algorithm_name} - Illegal Pickup/Drop Rate")
    plt.xlabel("Episode")
    plt.ylabel(f"Illegal Action Rate % ({ROLLING_WINDOW}-Episode Window)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    labels = [r["label"] for r in tuning_results]
    times = [r["training_time"] for r in tuning_results]
    plt.figure(figsize=(11, 5))
    plt.bar(labels, times)
    plt.title(f"{algorithm_name} - Training Time by Hyperparameter Set")
    plt.xlabel("Hyperparameter Set")
    plt.ylabel("Training Time (seconds)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    print("\nBest Hyperparameters:")
    print(best_label)


def train_dyna_q(alpha, gamma, epsilon_start, epsilon_decay, epsilon_min, planning_steps):
    env = gym.make(ENV_NAME)
    q_table = np.zeros((env.observation_space.n, env.action_space.n))

    model = {}

    rewards = []
    successful_steps_metric = []
    successes = []
    illegal_rates = []
    epsilon = epsilon_start

    start_time = time.perf_counter()

    for episode in range(TRAIN_EPISODES):
        state, _ = env.reset(seed=SEED + episode)
        episode_reward = 0
        illegal_actions = 0
        success = 0
        successful_steps = MAX_STEPS

        for step in range(1, MAX_STEPS + 1):
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, terminated, truncated, _ = env.step(action)

            best_next_q = 0.0 if terminated else np.max(q_table[next_state])
            td_target = reward + gamma * best_next_q
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            model[(state, action)] = (next_state, reward, terminated)

            if model:
                model_keys = list(model.keys())
                for _ in range(planning_steps):
                    simulated_state, simulated_action = model_keys[
                        np.random.randint(len(model_keys))
                    ]
                    simulated_next_state, simulated_reward, simulated_terminated = model[
                        (simulated_state, simulated_action)
                    ]

                    simulated_best_next_q = (
                        0.0
                        if simulated_terminated
                        else np.max(q_table[simulated_next_state])
                    )
                    simulated_target = (
                        simulated_reward + gamma * simulated_best_next_q
                    )
                    q_table[simulated_state, simulated_action] += alpha * (
                        simulated_target - q_table[simulated_state, simulated_action]
                    )

            episode_reward += reward
            if reward == -10:
                illegal_actions += 1

            state = next_state

            if terminated or truncated:
                if terminated and reward == 20:
                    success = 1
                    successful_steps = step
                break

        rewards.append(episode_reward)
        successful_steps_metric.append(successful_steps)
        successes.append(success)
        illegal_rates.append(illegal_actions / max(step, 1))
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    training_time = time.perf_counter() - start_time
    env.close()

    history = {
        "rewards": rewards,
        "successful_steps_metric": successful_steps_metric,
        "successes": successes,
        "illegal_rates": illegal_rates,
    }

    return q_table, history, training_time


def main():
    np.random.seed(SEED)

    parameter_grid = {
        "alpha": [0.1, 0.3], # learning rate
        "gamma": [0.95, 0.99], # discount factor
        "epsilon_decay": [0.995, 0.999], # epsilon decay rate
        "planning_steps": [5, 20], # number of learning updates that occur after each real environment interaction
    }

    tuning_results = []
    best_score = -np.inf
    best_q_table = None
    best_history = None
    best_params = None

    combinations = list(itertools.product(
        parameter_grid["alpha"],
        parameter_grid["gamma"],
        parameter_grid["epsilon_decay"],
        parameter_grid["planning_steps"],
    ))

    for i, (alpha, gamma, epsilon_decay, planning_steps) in enumerate(combinations, start=1):
        print(f"Testing Dyna-Q set {i}/{len(combinations)}: "
              f"alpha={alpha}, gamma={gamma}, epsilon_decay={epsilon_decay}, "
              f"planning_steps={planning_steps}")

        q_table, history, training_time = train_dyna_q(
            alpha=alpha,
            gamma=gamma,
            epsilon_start=1.0,
            epsilon_decay=epsilon_decay,
            epsilon_min=0.05,
            planning_steps=planning_steps,
        )

        metrics = evaluate_policy(lambda state: int(np.argmax(q_table[state])))
        score = metrics["average_cumulative_reward"]

        label = f"a={alpha}, g={gamma}, ed={epsilon_decay}, p={planning_steps}"
        tuning_results.append({
            "label": label,
            "training_time": training_time,
            **metrics,
            "score": score,
        })

        print(
            f"  Reward={metrics['average_cumulative_reward']:.2f}, "
            f"Success={metrics['success_rate']:.1f}%, "
            f"Steps={metrics['average_steps_success']:.2f}, "
            f"Illegal={metrics['illegal_rate']:.2f}%, "
            f"Time={training_time:.2f}s"
        )

        if score > best_score:
            best_score = score
            best_q_table = q_table.copy()
            best_history = history
            best_params = {
                "alpha": alpha,
                "gamma": gamma,
                "epsilon_start": 1.0,
                "epsilon_decay": epsilon_decay,
                "epsilon_min": 0.05,
                "planning_steps": planning_steps,
            }

    best_label = ", ".join(f"{k}={v}" for k, v in best_params.items())
    best_metrics = evaluate_policy(lambda state: int(np.argmax(best_q_table[state])))

    print("\nBest Dyna-Q Evaluation:")
    for key, value in best_metrics.items():
        print(f"{key}: {value:.2f}")

    plot_results(best_history, tuning_results, best_label, "Dyna-Q")


if __name__ == "__main__":
    main()