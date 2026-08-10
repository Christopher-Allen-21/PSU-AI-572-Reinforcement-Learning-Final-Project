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


def softmax(preferences):
    shifted = preferences - np.max(preferences)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)


def train_q_actor_critic(actor_alpha, critic_alpha, gamma, epsilon_start, epsilon_decay, epsilon_min):
    env = gym.make(ENV_NAME)

    actor_preferences = np.zeros((env.observation_space.n, env.action_space.n))
    q_values = np.zeros((env.observation_space.n, env.action_space.n))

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
            probabilities = softmax(actor_preferences[state])

            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.random.choice(env.action_space.n, p=probabilities))

            next_state, reward, terminated, truncated, _ = env.step(action)

            if terminated:
                next_q = 0.0
            else:
                next_probabilities = softmax(actor_preferences[next_state])
                next_q = float(np.dot(next_probabilities, q_values[next_state]))

            td_target = reward + gamma * next_q
            td_error = td_target - q_values[state, action]

            q_values[state, action] += critic_alpha * td_error

            policy = softmax(actor_preferences[state])
            for a in range(env.action_space.n):
                gradient = (1.0 if a == action else 0.0) - policy[a]
                actor_preferences[state, a] += actor_alpha * td_error * gradient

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

    return actor_preferences, q_values, history, training_time


def main():
    np.random.seed(SEED)

    parameter_grid = {
        "actor_alpha": [0.01, 0.03], # actor learning rate
        "critic_alpha": [0.1, 0.3], # critic learning rate
        "gamma": [0.95, 0.99], # discount factor
        "epsilon_decay": [0.995, 0.999], # epsilon decay rate
    }

    tuning_results = []
    best_score = -np.inf
    best_actor = None
    best_history = None
    best_params = None

    combinations = list(itertools.product(
        parameter_grid["actor_alpha"],
        parameter_grid["critic_alpha"],
        parameter_grid["gamma"],
        parameter_grid["epsilon_decay"],
    ))

    for i, (actor_alpha, critic_alpha, gamma, epsilon_decay) in enumerate(combinations, start=1):
        print(f"Testing Q Actor-Critic set {i}/{len(combinations)}: "
              f"actor_alpha={actor_alpha}, critic_alpha={critic_alpha}, "
              f"gamma={gamma}, epsilon_decay={epsilon_decay}")

        actor, q_values, history, training_time = train_q_actor_critic(
            actor_alpha=actor_alpha,
            critic_alpha=critic_alpha,
            gamma=gamma,
            epsilon_start=1.0,
            epsilon_decay=epsilon_decay,
            epsilon_min=0.05,
        )

        metrics = evaluate_policy(
            lambda state: int(np.argmax(softmax(actor[state])))
        )

        score = metrics["average_cumulative_reward"]

        label = f"aa={actor_alpha}, ca={critic_alpha}, g={gamma}, ed={epsilon_decay}"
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
            best_actor = actor.copy()
            best_history = history
            best_params = {
                "actor_alpha": actor_alpha,
                "critic_alpha": critic_alpha,
                "gamma": gamma,
                "epsilon_start": 1.0,
                "epsilon_decay": epsilon_decay,
                "epsilon_min": 0.05,
            }

    best_label = ", ".join(f"{k}={v}" for k, v in best_params.items())
    best_metrics = evaluate_policy(
        lambda state: int(np.argmax(softmax(best_actor[state])))
    )

    print("\nBest Q Actor-Critic Evaluation:")
    for key, value in best_metrics.items():
        print(f"{key}: {value:.2f}")

    plot_results(best_history, tuning_results, best_label, "Q Actor-Critic")


if __name__ == "__main__":
    main()