"""Өргөтгөл 1: Том орчин (6x6) дээр гурван аргыг харьцуулах.

5x5 (500 төлөв) -> 6x6 (720 төлөв) болоход RL хэдэн дахин их сургалт шаардах вэ,
A* яаж өөрчлөгдөх вэ гэдгийг 5 seed-ээр шалгана.
"""
import json
import os
import time

import numpy as np

import q_learning
import sarsa
from astar import astar
from common import RESULTS, TEST_EPISODES, TEST_SEED, episodes_to_positive, moving_average, save_json, test_policy
from taxi_big import make_big

SEEDS = [0, 1, 2, 3, 4]
EPISODE_BUDGETS = [5000, 10000]


def run_astar(env_fn):
    env = env_fn()
    steps, nodes, success = [], [], 0
    for i in range(TEST_EPISODES):
        s, _ = env.reset(seed=TEST_SEED + i)
        plan, expanded = astar(env, s)
        for a in plan:
            s, r, term, trunc, _ = env.step(a)
        success += int(term)
        steps.append(len(plan))
        nodes.append(expanded)
    env.close()
    return {"avg_steps": float(np.mean(steps)), "success_rate": success / TEST_EPISODES,
            "avg_nodes_expanded": float(np.mean(nodes))}


if __name__ == "__main__":
    out = {"states": 720, "seeds": SEEDS, "astar": run_astar(make_big), "rl": {}}
    print("A* 6x6:", out["astar"])
    curves = {}
    for name, module in (("Q-learning", q_learning), ("SARSA", sarsa)):
        for n in EPISODE_BUDGETS:
            rows = []
            for seed in SEEDS:
                t0 = time.perf_counter()
                Q, rewards, _ = module.train(seed=seed, env_fn=make_big, episodes=n)
                test = test_policy(lambda e, s: int(np.argmax(Q[s])), env_fn=make_big)
                rows.append({"seed": seed, "episodes_to_positive": episodes_to_positive(rewards),
                             "train_sec": time.perf_counter() - t0, **test})
                if n == max(EPISODE_BUDGETS):
                    curves.setdefault(name, []).append(rewards)
            summ = {k: float(np.mean([r[k] for r in rows])) for k in ("avg_steps", "success_rate", "train_sec")}
            summ["episodes_to_positive"] = float(np.mean([r["episodes_to_positive"] for r in rows]))
            summ["optimal_seeds"] = int(sum(abs(r["avg_steps"] - out["astar"]["avg_steps"]) < 1e-9 for r in rows))
            out["rl"][f"{name}@{n}"] = {"summary": summ, "per_seed": rows}
            print(f"{name} {n} ep:", summ)

    # 5x5-ийн үр дүнтэй харьцуулах (evaluate.py-ийн comparison.json)
    with open(os.path.join(RESULTS, "comparison.json"), encoding="utf-8") as f:
        small = json.load(f)
    out["compare_5x5"] = {n: small["summary"][n]["episodes_to_positive"]["mean"] for n in ("Q-learning", "SARSA")}
    out["compare_5x5"]["astar_steps"] = small["astar"]["avg_steps"]
    save_json("big_env.json", out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, c in (("Q-learning", "tab:green"), ("SARSA", "tab:purple")):
        ma = np.array([moving_average(r) for r in curves[name]]).mean(0)
        ax.plot(np.arange(len(ma)) + 50, ma, color=c, lw=2, label=f"{name} (6x6)")
    ax.axvline(5000, color="gray", ls=":", lw=1)
    ax.text(5100, -60, "5000 ep (5x5-д хангалттай байсан)", color="gray")
    ax.set_ylim(-400, 30)
    ax.set_xlabel("episode")
    ax.set_ylabel("нийт шагнал (50-ийн гулсах дундаж)")
    ax.set_title("6x6 орчин: суралцах муруй, 5 seed-ийн дундаж")
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "big_env_curves.png"), dpi=130)
    print("5x5 эерэг шагналд хүрсэн episode:", out["compare_5x5"])
