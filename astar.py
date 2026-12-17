"""7 хоног 4: A* хайлт (газрын зураг мэдэгдэж байх үед).

f(n) = g(n) + h(n), h нь Манхэттэн зай (ханыг тооцохгүй тул хэтрүүлэхгүй).
Орчны шилжилтийн загварыг (env.P) ашиглан бүтэн төлөв (мөр, багана, зорчигч, зорилго) дээр хайна.
"""
import heapq
import time

import numpy as np

from common import TEST_EPISODES, TEST_SEED, make_env, save_json


def heuristic(base, s):
    row, col, p, d = base.decode(s)
    dr, dc = base.locs[d]
    if p == 4:  # зорчигч таксинд байна: буудал хүртэл + буулгах
        return abs(row - dr) + abs(col - dc) + 1
    pr, pc = base.locs[p]  # зорчигч руу + авах + буудал руу + буулгах
    return abs(row - pr) + abs(col - pc) + 1 + abs(pr - dr) + abs(pc - dc) + 1


def astar(env, start):
    """Хамгийн богино үйлдлийн дараалал, задалсан зангилааны тоог буцаана."""
    base = env.unwrapped
    frontier = [(heuristic(base, start), 0, start)]
    g = {start: 0}
    parent = {start: None}
    expanded = 0
    while frontier:
        _, cost, s = heapq.heappop(frontier)
        if cost > g[s]:
            continue
        expanded += 1
        for a in range(6):
            _, s2, r, term = base.P[s][a][0]
            if term:  # зорчигчийг зөв буулгалаа
                plan = [a]
                while parent[s] is not None:
                    s, a_prev = parent[s]
                    plan.append(a_prev)
                return plan[::-1], expanded
            if r == -10 or s2 == s:  # буруу авах/буулгах эсвэл хана мөргөх
                continue
            if cost + 1 < g.get(s2, float("inf")):
                g[s2] = cost + 1
                parent[s2] = (s, a)
                heapq.heappush(frontier, (cost + 1 + heuristic(base, s2), cost + 1, s2))
    return None, expanded


if __name__ == "__main__":
    env = make_env()
    rewards, steps, nodes, times, success = [], [], [], [], 0
    for i in range(TEST_EPISODES):
        s, _ = env.reset(seed=TEST_SEED + i)
        t0 = time.perf_counter()
        plan, expanded = astar(env, s)
        times.append((time.perf_counter() - t0) * 1000)
        # төлөвлөгөөг орчинд бодитоор гүйцэтгэж шалгах
        total = 0
        for a in plan:
            s, r, term, trunc, _ = env.step(a)
            total += r
        success += int(term)
        rewards.append(total)
        steps.append(len(plan))
        nodes.append(expanded)
    env.close()
    result = {
        "test": {"avg_reward": float(np.mean(rewards)), "avg_steps": float(np.mean(steps)),
                 "success_rate": success / TEST_EPISODES},
        "avg_nodes_expanded": float(np.mean(nodes)),
        "max_nodes_expanded": int(np.max(nodes)),
        "avg_time_ms": float(np.mean(times)),
        "training_episodes": 0,
    }
    save_json("astar.json", result)
    print(result)
