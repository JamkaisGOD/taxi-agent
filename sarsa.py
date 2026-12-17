"""7 хоног 3: SARSA (on-policy).

Q(s,a) <- Q(s,a) + α [ r + γ Q(s',a') - Q(s,a) ],  a' нь ε-greedy-гээр бодитоор сонгосон үйлдэл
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
        a = eps_greedy(Q, s, rng)
        total, t = 0, 0
        for t in range(1, MAX_STEPS + 1):
            s2, r, term, trunc, _ = env.step(a)
            a2 = eps_greedy(Q, s2, rng)
            # on-policy: дараа нь бодитоор хийх a' үйлдлийн утгыг авна
            target = r + GAMMA * Q[s2, a2] * (not term)
            Q[s, a] += ALPHA * (target - Q[s, a])
            total += r
            s, a = s2, a2
            if term or trunc:
                break
        rewards.append(total)
        steps.append(t)
    env.close()
    return Q, np.array(rewards), np.array(steps)


if __name__ == "__main__":
    Q, rewards, steps = train(seed=0)
    np.save(os.path.join(RESULTS, "q_table_sarsa.npy"), Q)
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
    save_json("sarsa.json", result)
    plot_curve(rewards, "SARSA: episode тутмын нийт шагнал", "sarsa_curve.png", "tab:purple")
    print({k: v for k, v in result.items() if k != "rewards"})
