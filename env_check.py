"""7 хоног 1: Taxi орчныг судлах.

Төлөв, үйлдлийн тоо, шагналын систем, газрын зургийг шалгаж,
санамсаргүй агентын суурь (baseline) үр дүнг гаргана.
"""
import numpy as np

from common import ENV_ID, MAX_STEPS, make_env, save_json, test_policy

env = make_env()
base = env.unwrapped
print("Орчин:", ENV_ID)
print("Төлөвийн тоо:", env.observation_space.n)
print("Үйлдлийн тоо:", env.action_space.n, "(0 урагш, 1 хойш, 2 баруун, 3 зүүн, 4 авах, 5 буулгах)")

# Газрын зураг: ':' нь нээлттэй, '|' нь хана
desc = "\n".join(row.tobytes().decode() for row in base.desc)
print(desc)
print("Буудлууд (R, G, Y, B):", base.locs)

# Төлөвийн кодчилол: (мөр, багана, зорчигч, зорилго) -> 0..499
s, _ = env.reset(seed=0)
print("Эхний төлөв:", s, "->", tuple(base.decode(s)))
assert base.encode(*base.decode(s)) == s

# Шагналын систем: шилжилтийн хүснэгт (env.P)-ээс бүх боломжит шагналыг цуглуулах
rewards_seen = sorted({int(r) for st in base.P.values() for a in st.values() for (_, _, r, _) in a})
print("Бүх боломжит шагнал:", rewards_seen)  # -10 буруу авах/буулгах, -1 алхам, +20 амжилт

# Санамсаргүй агент (суурь үр дүн)
rng = np.random.default_rng(0)
random_result = test_policy(lambda e, s: int(rng.integers(6)))
print("Санамсаргүй агент:", random_result)

save_json("env_check.json", {
    "env": ENV_ID, "states": int(env.observation_space.n), "actions": int(env.action_space.n),
    "rewards": rewards_seen, "map": desc, "stations": [list(map(int, l)) for l in base.locs],
    "max_steps": MAX_STEPS, "random_agent": random_result,
})
env.close()
