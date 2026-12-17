"""Өргөтгөл 2: Стохастик орчин.

  rainy      - бороотой 5x5: такси 80% магадлалаар хүссэн чиглэлдээ, 20% нь хажуу тийш гулсана
  fickle     - 5x5, зорчигч суусныхаа дараа 30% магадлалаар очих газраа өөрчилнө
  rainy_6x6  - бороотой 6x6

A*-ийг хоёр янзаар шалгана:
  нэг удаа төлөвлөх  - эхэнд замаа төлөвлөөд, юу ч болсон тэр дагуу явна
  дахин төлөвлөх     - алхам бүрийн өмнө одоогийн төлөвөөс замаа шинээр төлөвлөнө

Ажиллуулах: python stochastic.py              # бүх хувилбар
            python stochastic.py rainy_6x6    # зөвхөн нэг хувилбар (бусдын үр дүн хадгалагдана)
"""
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np

import q_learning
import sarsa
from astar import astar
from common import ENV_ID, RESULTS, TEST_EPISODES, TEST_SEED, episodes_to_positive, save_json, test_policy
from taxi_big import make_big

SEEDS = [0, 1, 2, 3, 4]
# (орчин үүсгэх функц, сургалтын episode): бороотой орчинд 5000 хангалтгүй байсан
SCENARIOS = {
    "rainy": (lambda: gym.make(ENV_ID, is_rainy=True), 20000),
    "fickle": (lambda: gym.make(ENV_ID, fickle_passenger=True), 20000),
    "rainy_6x6": (lambda: make_big(is_rainy=True), 40000),
}


def astar_open_loop(env_fn):
    """Эхэнд нэг удаа төлөвлөөд, төлөвлөгөөгөө сохроор гүйцэтгэнэ."""
    env = env_fn()
    success, steps = 0, []
    for i in range(TEST_EPISODES):
        s, _ = env.reset(seed=TEST_SEED + i)
        plan, _ = astar(env, s)
        term = False
        for t, a in enumerate(plan, 1):
            s, r, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        success += int(term)
        if term:
            steps.append(t)
    env.close()
    return {"success_rate": success / TEST_EPISODES,
            "avg_steps_when_success": float(np.mean(steps)) if steps else None}


def summarize(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("avg_steps", "avg_reward", "success_rate")}


if __name__ == "__main__":
    path = os.path.join(RESULTS, "stochastic.json")
    out = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    out["seeds"] = SEEDS
    for name in sys.argv[1:] or SCENARIOS:
        env_fn, episodes = SCENARIOS[name]
        res = {"episodes": episodes, "astar_open_loop": astar_open_loop(env_fn),
               "astar_replan": test_policy(lambda e, s: astar(e, s)[0][0], env_fn=env_fn)}
        for mname, module in (("Q-learning", q_learning), ("SARSA", sarsa)):
            rows = []
            for seed in SEEDS:
                t0 = time.perf_counter()
                Q, rewards, _ = module.train(seed=seed, env_fn=env_fn, episodes=episodes)
                test = test_policy(lambda e, s: int(np.argmax(Q[s])), env_fn=env_fn)
                rows.append({"seed": seed, "episodes_to_positive": episodes_to_positive(rewards),
                             "train_sec": time.perf_counter() - t0, **test})
            res[mname] = {"summary": summarize(rows), "per_seed": rows}
        out[name] = res
        print(f"\n== {name} ({episodes} ep) ==")
        print("  A* нэг удаа төлөвлөх:", res["astar_open_loop"])
        print("  A* дахин төлөвлөх  :", res["astar_replan"])
        for m in ("Q-learning", "SARSA"):
            print(f"  {m:<11}:", res[m]["summary"])
        save_json("stochastic.json", out)
