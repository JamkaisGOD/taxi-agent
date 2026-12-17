"""Өргөтгөл: дурын хэмжээтэй Taxi орчин (жишээ нь 6x6).

Gymnasium-ийн TaxiEnv нь 5x5 газрын зургийг хатуу бичсэн тул түүнээс удамшуулж,
газрын зураг, буудлын байрлал, төлөвийн кодчиллыг ерөнхий болгосон.
Шилжилт, шагналын дүрэм (-1 / -10 / +20) нь Gymnasium-ийнхтэй яг ижил.
5x5 газрын зураг өгөхөд env.P нь Gymnasium Taxi-тай бүрэн таарч байгааг verify() шалгана.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.toy_text.taxi import MAP as MAP5
from gymnasium.envs.toy_text.taxi import TaxiEnv

# 6x6 хот: R, G, Y, B буудал, '|' нь хана
MAP6 = [
    "+-----------+",
    "|R: | : : :G|",
    "| : | : : : |",
    "| : : : | : |",
    "| : : : | : |",
    "| | : : : : |",
    "|Y| : |B: : |",
    "+-----------+",
]


class BigTaxiEnv(TaxiEnv):
    def __init__(self, map_rows=MAP6, render_mode=None, is_rainy=False, fickle_passenger=False,
                 rainy_probability=0.8, fickle_probability=0.3):
        self.desc = np.asarray(map_rows, dtype="c")
        self.n_rows = len(map_rows) - 2
        self.n_cols = (len(map_rows[0]) - 1) // 2
        self.locs = []
        for letter in "RGYB":  # Gymnasium-ийн дараалал: 0=R, 1=G, 2=Y, 3=B
            for r, line in enumerate(map_rows[1:-1]):
                c = line.find(letter)
                if c > 0:
                    self.locs.append((r, (c - 1) // 2))
        assert len(self.locs) == 4, "газрын зурагт R, G, Y, B 4 буудал байх ёстой"
        self.locs_colors = [(255, 0, 0), (0, 255, 0), (255, 255, 0), (0, 0, 255)]
        self.rainy_probability = rainy_probability
        self._rainy_lateral_probability = (1.0 - rainy_probability) / 2.0
        self.fickle_probability = fickle_probability
        self.max_row, self.max_col = self.n_rows - 1, self.n_cols - 1

        num_states = self.n_rows * self.n_cols * 5 * 4
        self.initial_state_distrib = np.zeros(num_states)
        self.P = {s: {a: [] for a in range(6)} for s in range(num_states)}
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                for pass_idx in range(5):
                    for dest_idx in range(4):
                        state = self.encode(row, col, pass_idx, dest_idx)
                        if pass_idx < 4 and pass_idx != dest_idx:
                            self.initial_state_distrib[state] += 1
                        for action in range(6):
                            build = self._build_rainy_transitions if is_rainy else self._build_dry_transitions
                            build(row, col, pass_idx, dest_idx, action)
        self.initial_state_distrib /= self.initial_state_distrib.sum()
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Discrete(num_states)

        self.render_mode = render_mode
        self.fickle_passenger = fickle_passenger
        self.fickle_step = False
        self.lastaction = None
        self.window = self.clock = None
        self.taxi_orientation = 0

    def encode(self, taxi_row, taxi_col, pass_loc, dest_idx):
        return ((taxi_row * self.n_cols + taxi_col) * 5 + pass_loc) * 4 + dest_idx

    def decode(self, i):
        dest = i % 4
        i //= 4
        pass_loc = i % 5
        i //= 5
        return (i // self.n_cols, i % self.n_cols, pass_loc, dest)

    def action_mask(self, state):
        mask = np.zeros(6, dtype=np.int8)
        row, col, pass_loc, dest = self.decode(state)
        mask[0] = row < self.max_row
        mask[1] = row > 0
        mask[2] = col < self.max_col and self.desc[row + 1, 2 * col + 2] == b":"
        mask[3] = col > 0 and self.desc[row + 1, 2 * col] == b":"
        mask[4] = pass_loc < 4 and (row, col) == self.locs[pass_loc]
        mask[5] = pass_loc == 4 and (row, col) in self.locs
        return mask

    def render(self):
        if self.render_mode == "ansi":
            return self._render_text()
        return self._render_big(self.render_mode)

    def _render_big(self, mode):
        """Gymnasium Taxi-ийн пиксел зургуудаар дурын хэмжээтэй хотыг зурна.

        Цонхны дээд хэсэгт overlay_text (жишээ нь аль агент явж байгаа) ба overlay_sub-г харуулна.
        Том хот (10x10, 20x20) дэлгэцэнд багтахаар жижигрүүлж зурна.
        """
        import os
        import pygame
        from gymnasium.envs.toy_text import taxi as gt

        cw, ch = gt.CELL_SIZE
        ox, oy = 48, 48  # фон зураг дээрх сүлжээний эхлэл
        bg_w, bg_h = ox * 2 + self.n_cols * cw, oy * 2 + self.n_rows * ch
        size = (bg_w, bg_h + 80)
        scale = min(1.0, 1100 / size[0], 800 / size[1])
        view = (int(size[0] * scale), int(size[1] * scale))
        bar_h = 64
        img_dir = os.path.join(os.path.dirname(gt.__file__), "img", "taxi")

        def load(name):
            return pygame.image.load(os.path.join(img_dir, f"{name}.png"))

        if self.window is None:
            pygame.display.init()
            pygame.font.init()
            pygame.display.set_caption(f"Taxi {self.n_rows}x{self.n_cols}")
            win_size = (max(view[0], 640), view[1] + bar_h)
            self.window = pygame.display.set_mode(win_size) if mode == "human" else pygame.Surface(win_size)
            self._canvas = pygame.Surface(size)
            self._font = pygame.font.SysFont("consolas", 24, bold=True)
            self._font_small = pygame.font.SysFont("consolas", 17)
            self.clock = pygame.time.Clock()
            src = load("background")
            dark = (56, 58, 70)
            bg = pygame.Surface((bg_w, bg_h))
            bg.fill(gt.CANVAS_COLOR)
            plain = src.subsurface((224, 160, cw, ch)).copy()  # хана, буудалгүй энгийн нүд
            for r in range(self.n_rows):
                for c in range(self.n_cols):
                    bg.blit(plain, (ox + c * cw, oy + r * ch))
            src_station = [(48, 48), (400, 48), (48, 272), (312, 272)]  # R, G, Y, B
            for (sx, sy), (r, c) in zip(src_station, self.locs):
                bg.blit(src.subsurface((sx + 4, sy + 4, cw - 8, ch - 8)), (ox + c * cw + 4, oy + r * ch + 4))
            for r in range(self.n_rows):  # дотоод хана: '|' тэмдэгт
                for c in range(self.n_cols - 1):
                    if self.desc[r + 1, 2 * c + 2] == b"|":
                        pygame.draw.rect(bg, dark, (ox + (c + 1) * cw - 4, oy + r * ch, 8, ch))
            pygame.draw.rect(bg, dark, (ox - 12, oy - 12, self.n_cols * cw + 20, self.n_rows * ch + 20), 8)
            self._bg = bg
            self.taxi_imgs = [pygame.transform.flip(load("taxi_v"), False, True), load("taxi_v"), load("taxi_h"),
                              pygame.transform.flip(load("taxi_h"), True, False)]
            self.taxi_full_imgs = [pygame.transform.flip(load("taxi_v_full"), False, True), load("taxi_v_full"),
                                   load("taxi_h_full"), pygame.transform.flip(load("taxi_h_full"), True, False)]
            self.passenger_img, self.destination_img, self.house_img = load("passenger"), load(
                "marker_destination"), load("house")

        def loc(rc):
            return ox + rc[1] * cw, 80 + oy + rc[0] * ch

        cv = self._canvas
        cv.fill(gt.CANVAS_COLOR)
        cv.blit(self._bg, (0, 80))
        g_row, g_col = self.locs[1]
        cv.blit(self.house_img, (ox + g_col * cw + 3, 36))
        row, col, pass_idx, dest_idx = self.decode(self.s)
        cv.blit(self.destination_img, loc(self.locs[dest_idx]))
        if pass_idx < 4:
            x, y = loc(self.locs[pass_idx])
            cv.blit(self.passenger_img, (x + gt.PASSENGER_OFFSET[0], y + gt.PASSENGER_OFFSET[1]))
        if self.lastaction in (0, 1, 2, 3):
            self.taxi_orientation = self.lastaction
        img = (self.taxi_full_imgs if pass_idx == 4 else self.taxi_imgs)[self.taxi_orientation]
        dx, dy = gt.TAXI_V_OFFSET if self.taxi_orientation < 2 else gt.TAXI_H_OFFSET
        x, y = loc((row, col))
        cv.blit(img, (x + dx, y + dy))

        # дээд мөр: аль агент явж байгаа, алхам, шагнал
        self.window.fill((43, 42, 41))
        title = getattr(self, "overlay_text", "") or f"Taxi {self.n_rows}x{self.n_cols}"
        color = getattr(self, "overlay_color", (108, 192, 74))
        pygame.draw.rect(self.window, color, (0, 0, 10, bar_h))
        self.window.blit(self._font.render(title, True, color), (22, 6))
        sub = getattr(self, "overlay_sub", "")
        if sub:
            self.window.blit(self._font_small.render(sub, True, (230, 228, 222)), (22, 36))
        frame = pygame.transform.smoothscale(cv, view) if scale < 1 else cv
        self.window.blit(frame, ((self.window.get_width() - view[0]) // 2, bar_h))
        if mode == "human":
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(np.array(pygame.surfarray.pixels3d(self.window)), axes=(1, 0, 2))


def scaled_map(n, base=MAP6):
    """6x6 газрын зургийг n x n болгож томсгоно: хана, буудлыг ижил харьцаагаар байрлуулна."""
    k = len(base) - 2  # 6
    walls = {(r, c) for r, line in enumerate(base[1:-1]) for c in range(1, k) if line[2 * c] == "|"}
    big_walls = set()
    for R in range(n):
        for c in range(1, k):  # жижиг газрын зургийн c-р хил -> том газрын зургийн хил
            if (R * k // n, c) in walls:
                big_walls.add((R, round(c * n / k)))
    stations = {"R": (0, 0), "G": (0, n - 1), "Y": (n - 1, 0), "B": (n - 1, round(3 * n / k))}
    rows = ["+" + "-" * (2 * n - 1) + "+"]
    for R in range(n):
        line = "|"
        for C in range(n):
            cell = next((ch for ch, pos in stations.items() if pos == (R, C)), " ")
            line += cell
            if C < n - 1:
                line += "|" if (R, C + 1) in big_walls else ":"
        rows.append(line + "|")
    rows.append(rows[0])
    return rows


gym.register("TaxiBig-v0", entry_point=BigTaxiEnv, max_episode_steps=200)


def make_big(**kwargs):
    return gym.make("TaxiBig-v0", **kwargs)


def verify():
    """5x5 газрын зураг өгөхөд Gymnasium Taxi-тай ижил P, кодчилол гарах ёстой."""
    ours = BigTaxiEnv(map_rows=[r.decode() if isinstance(r, bytes) else r for r in MAP5])
    ref = TaxiEnv()
    assert ours.locs == ref.locs, (ours.locs, ref.locs)
    for s in range(500):
        assert ours.decode(s) == tuple(int(x) for x in ref.decode(s))
        for a in range(6):
            assert ours.P[s][a] == ref.P[s][a], (s, a, ours.P[s][a], ref.P[s][a])
    assert np.allclose(ours.initial_state_distrib, ref.initial_state_distrib)
    return True


if __name__ == "__main__":
    print("5x5 дээр Gymnasium Taxi-тай таарч байна:", verify())
    env = BigTaxiEnv(render_mode="ansi")
    print("6x6 төлөвийн тоо:", env.observation_space.n, "| буудлууд:", env.locs)
    env.reset(seed=0)
    print(env.render())
