"""Demo-д зориулж 6x6 орчинд агентуудыг сургаж, Q хүснэгтийг хадгална.

  q_table_qlearning_6x6.npy        - Q-learning, 6x6, 10000 episode
  q_table_sarsa_6x6.npy            - SARSA, 6x6, 10000 episode
  q_table_qlearning_6x6_rainy.npy  - Q-learning, бороотой 6x6, 40000 episode
"""
import os

import numpy as np

import q_learning
import sarsa
from common import RESULTS, test_policy
from taxi_big import make_big

JOBS = [
    ("q_table_qlearning_6x6.npy", q_learning, make_big, 10000),
    ("q_table_sarsa_6x6.npy", sarsa, make_big, 10000),
    ("q_table_qlearning_6x6_rainy.npy", q_learning, lambda: make_big(is_rainy=True), 40000),
]

if __name__ == "__main__":
    for fname, module, env_fn, episodes in JOBS:
        Q, _, _ = module.train(seed=0, env_fn=env_fn, episodes=episodes)
        np.save(os.path.join(RESULTS, fname), Q)
        print(fname, episodes, "ep ->", test_policy(lambda e, s: int(np.argmax(Q[s])), env_fn=env_fn))
