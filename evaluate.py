"""7 хоног 5: Гурван аргыг 5 seed-ээр харьцуулах.

Хэмжүүрүүд:
  M1 - episode тутмын нийт шагнал (суралцах муруй, 5 seed-ийн дундаж)
  M2 - 100 тестийн episode дээрх дундаж алхам (бас дундаж шагнал, амжилтын хувь)
  M3 - суралцах хурд: 50-ийн гулсах дундаж анх 0-ээс давсан episode
"""
import os
import time

import numpy as np

import q_learning
import sarsa
from astar import astar
from common import (EPISODES, RESULTS, TEST_EPISODES, TEST_SEED, episodes_to_positive, make_env,
                    moving_average, save_json, test_policy)

SEEDS = [0, 1, 2, 3, 4]


def run_rl(name, module):
    curves, per_seed = [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        Q, rewards, steps = module.train(seed=seed)
        train_sec = time.perf_counter() - t0
        test = test_policy(lambda e, s: int(np.argmax(Q[s])))
        per_seed.append({"seed": seed, "episodes_to_positive": episodes_to_positive(rewards),
                         "last100_reward": float(rewards[-100:].mean()), "train_sec": train_sec, **test})
        curves.append(rewards)
        print(f"  {name} seed={seed}: {per_seed[-1]}")
    return np.array(curves), per_seed


def run_astar():
    env = make_env()
    steps, rewards, nodes, success = [], [], [], 0
    for i in range(TEST_EPISODES):
        s, _ = env.reset(seed=TEST_SEED + i)
        plan, expanded = astar(env, s)
        total = 0
        for a in plan:
            s, r, term, trunc, _ = env.step(a)
            total += r
        success += int(term)
        steps.append(len(plan))
        rewards.append(total)
        nodes.append(expanded)
    env.close()
    return {"avg_steps": float(np.mean(steps)), "avg_reward": float(np.mean(rewards)),
            "success_rate": success / TEST_EPISODES, "avg_nodes_expanded": float(np.mean(nodes))}


def summary(per_seed):
    out = {}
    for key in ("episodes_to_positive", "avg_steps", "avg_reward", "success_rate", "last100_reward", "train_sec"):
        vals = np.array([p[key] for p in per_seed], float)
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out


def plot_all(curves, summ, astar_res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Q-learning": "tab:green", "SARSA": "tab:purple"}

    # M1: суралцах муруй (5 seed-ийн дундаж ± std)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, c in curves.items():
        ma = np.array([moving_average(r) for r in c])
        x = np.arange(ma.shape[1]) + 50
        m, sd = ma.mean(0), ma.std(0)
        ax.plot(x, m, color=colors[name], lw=2, label=name)
        ax.fill_between(x, m - sd, m + sd, color=colors[name], alpha=0.15)
    ax.axhline(astar_res["avg_reward"], color="tab:cyan", ls="--", lw=1.5, label="A* (оновчтой, тест)")
    ax.set_ylim(-400, 30)
    ax.set_xlabel("episode")
    ax.set_ylabel("нийт шагнал (50-ийн гулсах дундаж)")
    ax.set_title("M1: суралцах муруй, 5 seed-ийн дундаж ± std")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "compare_learning_curves.png"), dpi=130)
    plt.close(fig)

    # M2 ба M3: дундаж алхам, суралцах хурд
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    names = ["Q-learning", "SARSA", "A*"]
    steps_m = [summ["Q-learning"]["avg_steps"]["mean"], summ["SARSA"]["avg_steps"]["mean"], astar_res["avg_steps"]]
    steps_s = [summ["Q-learning"]["avg_steps"]["std"], summ["SARSA"]["avg_steps"]["std"], 0]
    bars = a1.bar(names, steps_m, yerr=steps_s, capsize=5, color=["tab:green", "tab:purple", "tab:cyan"])
    a1.bar_label(bars, fmt="%.2f", padding=12)
    a1.set_ylim(0, 16)
    a1.set_title("M2: тестийн дундаж алхам (бага нь сайн)")
    etp = [summ[n]["episodes_to_positive"] for n in ("Q-learning", "SARSA")]
    bars = a2.bar(["Q-learning", "SARSA"], [e["mean"] for e in etp], yerr=[e["std"] for e in etp], capsize=5,
                  color=["tab:green", "tab:purple"])
    a2.bar_label(bars, fmt="%.0f", padding=12)
    a2.set_ylim(0, 1900)
    a2.set_title("M3: эерэг шагналд хүрсэн episode")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "compare_metrics.png"), dpi=130)
    plt.close(fig)


def write_table(summ, astar_res):
    def ms(d, fmt):
        return f"{d['mean']:{fmt}} ± {d['std']:{fmt}}"
    rows = ["| Арга | M2 дундаж алхам | Дундаж шагнал | Амжилт | M3 эерэг шагналд хүрсэн episode | Орчны загвар |",
            "|---|---|---|---|---|---|"]
    for n in ("Q-learning", "SARSA"):
        s = summ[n]
        rows.append(f"| {n} | {ms(s['avg_steps'], '.2f')} | {ms(s['avg_reward'], '.2f')} | "
                    f"{s['success_rate']['mean'] * 100:.1f}% | {ms(s['episodes_to_positive'], '.0f')} | шаардахгүй |")
    rows.append(f"| A* | {astar_res['avg_steps']:.2f} | {astar_res['avg_reward']:.2f} | "
                f"{astar_res['success_rate'] * 100:.1f}% | сургалтгүй ({astar_res['avg_nodes_expanded']:.1f} зангилаа) | бүрэн шаардана |")
    text = "\n".join(rows) + "\n"
    with open(os.path.join(RESULTS, "comparison_table.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


if __name__ == "__main__":
    print(f"5 seed x {EPISODES} episode сургалт эхэлж байна...")
    curves, per_seed = {}, {}
    curves["Q-learning"], per_seed["Q-learning"] = run_rl("Q-learning", q_learning)
    curves["SARSA"], per_seed["SARSA"] = run_rl("SARSA", sarsa)
    astar_res = run_astar()
    summ = {n: summary(p) for n, p in per_seed.items()}

    # Таамаглалуудыг шалгах
    q_etp = [p["episodes_to_positive"] for p in per_seed["Q-learning"]]
    s_etp = [p["episodes_to_positive"] for p in per_seed["SARSA"]]
    hyp = {
        "H1_qlearning_faster": {
            "q_mean": summ["Q-learning"]["episodes_to_positive"]["mean"],
            "sarsa_mean": summ["SARSA"]["episodes_to_positive"]["mean"],
            "q_faster_in_seeds": int(sum(a < b for a, b in zip(q_etp, s_etp))),
            "sarsa_higher_train_reward": summ["SARSA"]["last100_reward"]["mean"] > summ["Q-learning"]["last100_reward"]["mean"],
        },
        "H2_astar_optimal": {"astar_steps": astar_res["avg_steps"], "no_training": True},
        "H3_rl_close_to_astar": {
            "q_gap_steps": summ["Q-learning"]["avg_steps"]["mean"] - astar_res["avg_steps"],
            "sarsa_gap_steps": summ["SARSA"]["avg_steps"]["mean"] - astar_res["avg_steps"],
        },
    }
    save_json("comparison.json", {"seeds": SEEDS, "episodes": EPISODES, "per_seed": per_seed, "summary": summ,
                                  "astar": astar_res, "hypotheses": hyp,
                                  "mean_curves": {n: moving_average(c.mean(0)).tolist()[::25] for n, c in curves.items()}})
    plot_all(curves, summ, astar_res)
    print(write_table(summ, astar_res))
    print(hyp)
