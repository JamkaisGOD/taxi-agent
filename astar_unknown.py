"""Өргөтгөл 3: Газрын зураггүй A* (хананд мөргөхөөрөө дахин төлөвлөдөг).

Агент мэддэг зүйл: хотын хэмжээ, 4 буудлын байрлал, өөрийн төлөв (env.step-ээс).
Мэдэхгүй зүйл: хана хаана байгаа (env.P-г огт ашиглахгүй).
"Хана байхгүй" гэж үзээд төлөвлөнө. Хөдлөөд байрандаа үлдвэл тэнд хана байна гэж тэмдэглэж,
дахин төлөвлөнө (D* Lite-ийн санаатай ижил, энгийн хувилбар).

Хоёр горим:
  санах ойгүй  - episode бүр ханын мэдлэгээ мартана
  санах ойтой  - олсон ханаа дараагийн episode-д ашиглана (газрын зургаа аажмаар сурна)
"""
import heapq

import gymnasium as gym
import numpy as np

from common import ENV_ID, MAX_STEPS, TEST_EPISODES, TEST_SEED, save_json
from taxi_big import make_big

MOVES = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}
OPPOSITE = {0: 1, 1: 0, 2: 3, 3: 2}


def plan(start, walls, locs, n_rows, n_cols):
    """Мэдэгдэж буй ханатай загвар дээрх A*. Үйлдлийн дарааллыг буцаана."""
    def h(st):
        r, c, p, d = st
        dr, dc = locs[d]
        if p == 4:
            return abs(r - dr) + abs(c - dc) + 1
        pr, pc = locs[p]
        return abs(r - pr) + abs(c - pc) + 1 + abs(pr - dr) + abs(pc - dc) + 1

    frontier = [(h(start), 0, start)]
    g, parent = {start: 0}, {start: None}
    while frontier:
        _, cost, st = heapq.heappop(frontier)
        if cost > g[st]:
            continue
        r, c, p, d = st
        if p == 4 and (r, c) == locs[d]:  # буулгах үйлдлээр дуусна
            actions = [5]
            while parent[st] is not None:
                st, a = parent[st]
                actions.append(a)
            return actions[::-1]
        nexts = []
        for a, (dr, dc) in MOVES.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_rows and 0 <= nc < n_cols and (r, c, a) not in walls:
                nexts.append((a, (nr, nc, p, d)))
        if p < 4 and (r, c) == locs[p]:
            nexts.append((4, (r, c, 4, d)))
        for a, nst in nexts:
            if cost + 1 < g.get(nst, float("inf")):
                g[nst] = cost + 1
                parent[nst] = (st, a)
                heapq.heappush(frontier, (cost + 1 + h(nst), cost + 1, nst))
    return None


def run(env_fn, n_rows, n_cols, memory):
    env = env_fn()
    base = env.unwrapped
    walls = set()
    per_episode = []
    for i in range(TEST_EPISODES):
        if not memory:
            walls = set()
        s, _ = env.reset(seed=TEST_SEED + i)
        bumps, total, term = 0, 0, False
        for t in range(1, MAX_STEPS + 1):
            st = tuple(int(x) for x in base.decode(s))
            a = plan(st, walls, base.locs, n_rows, n_cols)[0]
            s, rew, term, trunc, _ = env.step(a)
            total += rew
            r2, c2, *_ = base.decode(s)
            if a in MOVES and (r2, c2) == st[:2]:  # хөдлөөд байрандаа үлдлээ = хана
                walls.add((st[0], st[1], a))
                dr, dc = MOVES[a]
                walls.add((st[0] + dr, st[1] + dc, OPPOSITE[a]))
                bumps += 1
            if term or trunc:
                break
        per_episode.append({"steps": t, "reward": total, "success": bool(term), "bumps": bumps})
    env.close()
    steps = [e["steps"] for e in per_episode]
    return {"avg_steps": float(np.mean(steps)), "success_rate": float(np.mean([e["success"] for e in per_episode])),
            "total_bumps": int(sum(e["bumps"] for e in per_episode)),
            "avg_steps_first10": float(np.mean(steps[:10])), "avg_steps_last50": float(np.mean(steps[50:])),
            "episodes_with_bumps": int(sum(e["bumps"] > 0 for e in per_episode)),
            "last_episode_with_bump": max([i + 1 for i, e in enumerate(per_episode) if e["bumps"] > 0], default=0),
            "known_walls_at_end": len(walls) // 2}


if __name__ == "__main__":
    out = {}
    for name, env_fn, n in (("5x5", lambda: gym.make(ENV_ID), 5), ("6x6", make_big, 6)):
        out[name] = {"no_memory": run(env_fn, n, n, memory=False), "memory": run(env_fn, n, n, memory=True)}
        print(f"\n== {name} ==")
        print("  санах ойгүй:", out[name]["no_memory"])
        print("  санах ойтой:", out[name]["memory"])
    save_json("astar_unknown.json", out)
