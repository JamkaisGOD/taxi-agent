"""Өргөтгөл 4: 6x6 дээр сурсан агентуудыг нэмэлт сургалтгүйгээр 10x10, 20x20 хотод тавих.

10x10, 20x20 хотыг 6x6 газрын зургийг ижил харьцаагаар томсгож үүсгэнэ (taxi_big.scaled_map).
Q хүснэгт зөвхөн 6x6-ийн 720 төлөвийг мэддэг тул том хотын байрлалыг 6x6 руу буулгаж харна:
  (мөр, багана) -> (мөр * 6 // n, багана * 6 // n), зорчигч ба зорилго хэвээр.
A* сургалт шаарддаггүй, том хотын газрын зураг дээр шууд төлөвлөнө.
"""
import os

import numpy as np

from astar import astar
from common import RESULTS, TEST_EPISODES, TEST_SEED, save_json
from taxi_big import BigTaxiEnv, make_big, scaled_map

SMALL = BigTaxiEnv()  # 6x6, кодчилол хөрвүүлэхэд
SIZES = {10: 300, 20: 600}  # хот -> нэг episode-ийн дээд алхам
Q6 = {"Q-learning": "q_table_qlearning_6x6.npy", "SARSA": "q_table_sarsa_6x6.npy"}


def make_city(n, **kw):
    return make_big(map_rows=scaled_map(n), max_episode_steps=SIZES.get(n, 200), **kw)


def transfer_policy(Q, n):
    """Том хотын төлөвийг 6x6 руу буулгаж, 6x6-ийн Q хүснэгтээр үйлдэл сонгоно."""
    k = SMALL.n_rows

    def act(env, s):
        r, c, p, d = env.unwrapped.decode(s)
        return int(np.argmax(Q[SMALL.encode(r * k // n, c * k // n, p, d)]))
    return act


def astar_policy():
    plan = []

    def act(env, s):
        if not plan:
            plan.extend(astar(env, s)[0])
        return plan.pop(0)
    act.reset = plan.clear
    return act


def run(env_fn, make_policy, episodes=TEST_EPISODES):
    env = env_fn()
    steps, rewards, success, picked = [], [], 0, 0
    for i in range(episodes):
        policy = make_policy()
        s, _ = env.reset(seed=TEST_SEED + i)
        total, t, term, got = 0, 0, False, False
        for t in range(1, 10_000):
            s, r, term, trunc, _ = env.step(policy(env, s))
            total += r
            got = got or env.unwrapped.decode(s)[2] == 4  # зорчигчийг авч чадсан эсэх
            if term or trunc:
                break
        success += int(term)
        picked += int(got or term)
        rewards.append(total)
        if term:
            steps.append(t)
    env.close()
    return {"success_rate": success / episodes, "pickup_rate": picked / episodes, "avg_reward": float(np.mean(rewards)),
            "avg_steps_when_success": float(np.mean(steps)) if steps else None}


if __name__ == "__main__":
    tables = {name: np.load(os.path.join(RESULTS, f)) for name, f in Q6.items()}
    out = {}
    for n in (6, 10, 20):
        env_fn = (lambda n=n: make_city(n))
        res = {"A*": run(env_fn, astar_policy)}
        for name, Q in tables.items():
            res[name] = run(env_fn, lambda Q=Q, n=n: transfer_policy(Q, n))
        rng = np.random.default_rng(0)
        res["Санамсаргүй"] = run(env_fn, lambda: (lambda env, s: int(rng.integers(6))))
        out[f"{n}x{n}"] = {"states": n * n * 20, "max_steps": SIZES.get(n, 200), **res}
        print(f"\n== {n}x{n} ({n * n * 20} төлөв, дээд тал нь {SIZES.get(n, 200)} алхам) ==")
        for k, v in res.items():
            print(f"  {k:<12} амжилт {v['success_rate'] * 100:5.1f}%  зорчигч авсан {v['pickup_rate'] * 100:5.1f}%  шагнал {v['avg_reward']:8.2f}  "
                  f"алхам (амжилттай үед) {v['avg_steps_when_success']}")
    # Харьцуулах: 10x10 дээр шинээр сургавал хэдэн episode хэрэгтэй вэ (seed 0)
    import q_learning
    from common import test_policy
    out["retrain_10x10"] = {}
    for episodes in (10000, 20000):
        Q, _, _ = q_learning.train(seed=0, env_fn=lambda: make_city(10), episodes=episodes)
        res = test_policy(lambda e, s: int(np.argmax(Q[s])), env_fn=lambda: make_city(10), max_steps=SIZES[10])
        out["retrain_10x10"][episodes] = res
        print(f"10x10 дээр шинээр {episodes} episode сургавал:", res)
    save_json("transfer.json", out)
