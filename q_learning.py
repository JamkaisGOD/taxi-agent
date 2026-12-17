"""7 хоног 2: Q-learning (off-policy).

Q(s,a) <- Q(s,a) + α [ r + γ max_a' Q(s',a') - Q(s,a) ]
"""
import os

import numpy as np

from common import (ALPHA, EPISODES, EPSILON, GAMMA, MAX_STEPS, RESULTS, episodes_to_positive,
                    eps_greedy, make_env, plot_curve, save_json, test_policy)


def train(seed=0, env_fn=None, episodes=None):
    """env_fn, episodes-ийг өгөхгүй бол үндсэн Taxi, 5000 episode."""
    env = (env_fn or make_env)()
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    rewards, steps = [], []
    for ep in range(episodes or EPISODES):
        s, _ = env.reset(seed=seed * 10_000 + ep)
        total, t = 0, 0
        for t in range(1, MAX_STEPS + 1):
            a = eps_greedy(Q, s, rng)
            s2, r, term, trunc, _ = env.step(a)
            # off-policy: дараагийн төлөвийн хамгийн сайн утгыг авна
            target = r + GAMMA * np.max(Q[s2]) * (not term)
            Q[s, a] += ALPHA * (target - Q[s, a])
            total += r
            s = s2
            if term or trunc:
                break
        rewards.append(total)
        steps.append(t)
    env.close()
    return Q, np.array(rewards), np.array(steps)


if __name__ == "__main__":
    Q, rewards, steps = train(seed=0)
    np.save(os.path.join(RESULTS, "q_table_qlearning.npy"), Q)
    test = test_policy(lambda e, s: int(np.argmax(Q[s])))
    result = {
        "alpha": ALPHA, "gamma": GAMMA, "epsilon": EPSILON, "episodes": EPISODES, "seed": 0,
        "first_reward": float(rewards[:50].mean()),
        "last100_reward": float(rewards[-100:].mean()),
        "last100_steps": float(steps[-100:].mean()),
        "episodes_to_positive": episodes_to_positive(rewards),
        "test": test,
        "rewards": rewards.tolist(),
    }
    save_json("q_learning.json", result)
    plot_curve(rewards, "Q-learning: episode тутмын нийт шагнал", "q_learning_curve.png", "tab:green")
    print({k: v for k, v in result.items() if k != "rewards"})
