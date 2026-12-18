"""Ангид үзүүлэх demo: сурсан агент таксиг цонхонд жолоодож харуулна.

Цонхны дээд мөрөнд яг одоо аль агент явж байгаа, алхам, шагнал гарна.

Жишээ:
  python demo.py                 # 6x6: санамсаргүй -> Q-learning -> SARSA -> A*
  python demo.py q -n 3          # зөвхөн Q-learning, 3 episode
  python demo.py rainy           # бороотой 6x6: A* нэг удаа төлөвлөх -> A* дахин төлөвлөх -> Q-learning
  python demo.py 10x10           # 6x6-д сурсан агентуудыг сургалтгүйгээр 10x10 хотод
  python demo.py 20x20           # мөн адил 20x20 хотод
  python demo.py all --fps 2     # удаан (секундэд 2 алхам)
  python demo.py all --text      # цонхгүй, терминал дээр текстээр

Q хүснэгтүүд results/ дотор байх ёстой (python train_6x6.py).
Энэ хавтас дахь .bat файлуудыг давхар дарж шууд ажиллуулж болно.
"""
import argparse
import os
import sys
import time

import numpy as np

# astar.py, common.py, taxi_big.py нь нэг шат дээрх Taxi Agent хавтаст байгаа
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from astar import astar
from common import RESULTS
from taxi_big import BigTaxiEnv, make_big
from transfer import make_city, transfer_policy

ACTIONS = ["урагш ↓", "хойш ↑", "баруун →", "зүүн ←", "АВАХ", "БУУЛГАХ"]
NAMES = {"random": "Санамсаргүй агент", "q": "Q-learning", "sarsa": "SARSA", "astar": "A* хайлт",
         "astar_once": "A* (нэг удаа төлөвлөх)", "astar_replan": "A* (алхам бүрт дахин төлөвлөх)",
         "q_rainy": "Q-learning (бороонд сурсан)",
         "q_transfer": "Q-learning (6x6-ийн мэдлэгтэй)", "sarsa_transfer": "SARSA (6x6-ийн мэдлэгтэй)"}
COLORS = {"random": (185, 181, 175), "q": (108, 192, 74), "sarsa": (244, 197, 66), "astar": (142, 197, 255),
          "astar_once": (224, 99, 79), "astar_replan": (142, 197, 255), "q_rainy": (108, 192, 74),
          "q_transfer": (108, 192, 74), "sarsa_transfer": (244, 197, 66)}
TABLES = {"q": "q_table_qlearning_6x6.npy", "sarsa": "q_table_sarsa_6x6.npy", "q_rainy": "q_table_qlearning_6x6_rainy.npy",
          "q_transfer": "q_table_qlearning_6x6.npy", "sarsa_transfer": "q_table_sarsa_6x6.npy"}
DRY = BigTaxiEnv()  # бороогүй 6x6 загвар: бороонд "гулсав" эсэхийг шалгахад


def load_q(method):
    path = os.path.join(RESULTS, TABLES[method])
    if not os.path.exists(path):
        raise SystemExit(f"{path} олдсонгүй. Эхлээд Taxi Agent хавтаст python train_6x6.py ажиллуулна уу.")
    return np.load(path)


def load_policy(method, city=6):
    if method == "random":
        rng = np.random.default_rng()
        return lambda env, s: int(rng.integers(6))
    if method in ("astar", "astar_once"):
        plan = []

        def once(env, s):
            if not plan:  # episode-ийн эхэнд бүтэн замыг нэг удаа төлөвлөнө
                plan.extend(astar(env, s)[0])
                plan.append(None)  # төлөвлөгөө дуусвал зогсоно
            return plan.pop(0)
        return once
    if method == "astar_replan":
        return lambda env, s: astar(env, s)[0][0]  # алхам бүрт одоогийн төлөвөөс дахин төлөвлөнө
    Q = load_q(method)
    if method.endswith("_transfer"):
        return transfer_policy(Q, city)  # том хотын байрлалыг 6x6 руу буулгаж харна
    return lambda env, s: int(np.argmax(Q[s]))


def show(env, method, sub):
    """Цонхны дээд мөрөнд агентын нэр, төлөвийг гаргана."""
    u = env.unwrapped
    u.overlay_text, u.overlay_color, u.overlay_sub = NAMES[method], COLORS[method], sub


def run(method, env, seed, max_steps, delay, city=6, rainy=False):
    policy = load_policy(method, city)
    show(env, method, f"{city}x{city} хот  ·  эхэлж байна...")
    s, _ = env.reset(seed=seed)
    row, col, p, d = env.unwrapped.decode(s)
    print(f"\n=== {NAMES[method]} | {city}x{city} | seed={seed} | такси=({row},{col}), "
          f"зорчигч={'RGYB'[p] if p < 4 else 'таксинд'}, зорилго={'RGYB'[d]} ===")
    if env.render_mode == "ansi":
        print(env.render())
    total, success, t = 0, False, 0
    for t in range(1, max_steps + 1):
        a = policy(env, s)
        if a is None:
            print("  ! төлөвлөгөө дууссан ч зорчигч хүргэгдээгүй (бороонд гулсаж замаасаа гарсан)")
            t -= 1
            break
        intended = DRY.P[s][a][0][1] if rainy else None
        show(env, method, f"{city}x{city} хот  ·  алхам {t}  ·  {ACTIONS[a]}  ·  нийт шагнал {total + 0:+d}")
        s, r, term, trunc, _ = env.step(a)
        total += r
        slip = "   <- гулсав!" if rainy and a < 4 and s != intended else ""
        u = env.unwrapped
        if env.render_mode == "human" and u._event == "pickup" and u._event_left > 0:
            for _ in range(u._event_left):  # зорчигч суух мөчид түр зогсоно
                env.render()
        print(f"  алхам {t:3d}: {ACTIONS[a]:<10} шагнал {r:+d}   нийт {total:+d}{slip}")
        if env.render_mode == "ansi":
            print(env.render())
            time.sleep(delay)
        if term or trunc:
            success = term
            break
    status = "АМЖИЛТТАЙ ХҮРГЭЛЭЭ" if success else "хүргэж чадсангүй"
    print(f"--> {NAMES[method]}: {t} алхам, нийт шагнал {total:+d}, {status}")
    if env.render_mode == "human":
        show(env, method, f"{city}x{city} хот  ·  {t} алхам  ·  шагнал {total:+d}  ·  "
                          f"{'✓ хүргэлээ' if success else '✗ хүргэж чадсангүй'}")
        for _ in range(8):  # үр дүнг 2 секунд харуулна (хүргэвэл "ХҮРГЭЛЭЭ! +20")
            env.render()
    return t, total, success


def compare(methods, env, seed, delay, limits=None, city=6, rainy=False):
    results = []
    for m in methods:
        results.append((m, *run(m, env, seed, (limits or {}).get(m, 200), delay, city, rainy)))
    print("\n" + "=" * 60)
    for m, t, total, ok in results:
        print(f"{NAMES[m]:<32} {t:4d} алхам  {total:+6d} шагнал  {'✓' if ok else '✗'}")


def main():
    ap = argparse.ArgumentParser(description="Такси агентын demo")
    ap.add_argument("method", nargs="?", default="all",
                    choices=["all", "rainy", "10x10", "20x20", "random", "q", "sarsa", "astar"])
    ap.add_argument("-n", "--episodes", type=int, default=3, help="нэг аргад хэдэн episode үзүүлэх")
    ap.add_argument("--seed", type=int, default=None, help="эхлэлийн seed")
    ap.add_argument("--fps", type=float, default=4, help="секундэд хэдэн алхам (цонхны хурд)")
    ap.add_argument("--text", action="store_true", help="цонхгүй, терминалд текстээр харуулах")
    args = ap.parse_args()

    mode = "ansi" if args.text else "human"
    rainy = args.method == "rainy"
    if args.method in ("10x10", "20x20"):
        city = int(args.method.split("x")[0])
        env = make_city(city, render_mode=mode)
    else:
        city = 6
        env = make_big(render_mode=mode, is_rainy=rainy)
    env.unwrapped.metadata["render_fps"] = args.fps
    delay = 1 / args.fps

    if args.method == "all":
        # ижил эхлэл дээр 4 аргыг дараалан: санамсаргүй агентыг 30 алхмаар хязгаарлана
        compare(["random", "q", "sarsa", "astar"], env, 3 if args.seed is None else args.seed, delay, {"random": 30})
    elif rainy:
        compare(["astar_once", "astar_replan", "q_rainy"], env, 1 if args.seed is None else args.seed, delay, rainy=True)
    elif city > 6:
        # 6x6-д сурсан Q хүснэгт том хотыг мэдэхгүй: demo-д 40 алхмаар хязгаарлана, A* бүрэн явна
        print(f"6x6 дээр сурсан агентууд {city}x{city} хотод, нэмэлт сургалтгүйгээр")
        compare(["q_transfer", "sarsa_transfer", "astar"], env, 0 if args.seed is None else args.seed, delay,
                {"q_transfer": 40, "sarsa_transfer": 40, "astar": 600}, city=city)
    else:
        seed = 3 if args.seed is None else args.seed
        for i in range(args.episodes):
            run(args.method, env, seed + i, 200, delay)
            time.sleep(1.0 if env.render_mode == "human" else 0)
    env.close()


if __name__ == "__main__":
    main()
