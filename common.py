"""Төслийн бүх файлд хэрэглэгдэх нийтлэг тохиргоо, туслах функцууд.

Gymnasium 1.x хувилбарт Taxi-v3 нь Taxi-v4 болж нэрлэгдсэн. Динамик нь ижил:
5x5 сүлжээ, 500 төлөв, 6 үйлдэл, +20 / -1 / -10 шагнал.
"""
import json
import os
import warnings

import gymnasium as gym
import numpy as np

warnings.filterwarnings("ignore")

ENV_ID = "Taxi-v4" if "Taxi-v4" in gym.registry else "Taxi-v3"

# Санал дээр төлөвлөсөн hyperparameter-ууд
ALPHA = 0.1         # суралцах хурд
GAMMA = 0.99        # хөнгөлөлтийн коэффициент
EPSILON = 0.1       # судлах магадлал (ε-greedy)
EPISODES = 5000     # сургалтын episode
MAX_STEPS = 200     # нэг episode-ийн дээд алхам
TEST_EPISODES = 100 # тестийн episode (бүх аргад ижил эхлэл)
TEST_SEED = 999_000 # тестийн эхлэлүүдийн seed

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)


def make_env():
    return gym.make(ENV_ID)


def eps_greedy(Q, s, rng, epsilon=EPSILON):
    """ε магадлалаар санамсаргүй, бусад үед хамгийн сайн үйлдэл."""
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return int(np.argmax(Q[s]))


def test_policy(choose_action, env_fn=None, n=TEST_EPISODES, max_steps=MAX_STEPS):
    """Ижил эхлэлүүд дээр бодлогыг шалгана. choose_action(env, s) -> үйлдэл."""
    env = (env_fn or make_env)()
    rewards, steps, success = [], [], 0
    for i in range(n):
        s, _ = env.reset(seed=TEST_SEED + i)
        total, t = 0, 0
        for t in range(1, max_steps + 1):
            s, r, term, trunc, _ = env.step(choose_action(env, s))
            total += r
            if term or trunc:
                break
        success += int(term)
        rewards.append(total)
        steps.append(t)
    env.close()
    return {"avg_reward": float(np.mean(rewards)), "avg_steps": float(np.mean(steps)),
            "success_rate": success / n}


def moving_average(x, w=50):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def episodes_to_positive(rewards, w=50):
    """50-ийн гулсах дундаж анх удаа 0-ээс давсан episode."""
    ma = moving_average(rewards, w)
    idx = int(np.argmax(ma >= 0))
    return idx + w if ma[idx] >= 0 else None


def save_json(name, data):
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def plot_curve(rewards, title, fname, color):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ma = moving_average(rewards)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rewards, color=color, alpha=0.15, lw=0.6, label="episode бүр")
    ax.plot(np.arange(len(ma)) + 50, ma, color=color, lw=2, label="50-ийн гулсах дундаж")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_ylim(-400, 30)
    ax.set_xlabel("episode")
    ax.set_ylabel("нийт шагнал")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, fname), dpi=130)
    plt.close(fig)
