"""Draw the hardest rooms_mv_8_hard maps to PNG: python research_notes/rooms/render_hard.py

The whole map and close-ups of the rooms where every network gets stuck, with each
mover's path drawn over the game frame."""
import os
import sys

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
sys.path.insert(0, '.')
import pygame

from game import Game
from rendering import PygameRenderer, ViewConfig, ViewMode
from rendering.palette import ENEMY, LIFT_TOP
from rl.ladder import level_for

OUT = 'research_notes/rooms/hard'
T = 8
PRESET = 'rooms_mv_8_hard'
# seed -> (furthest room reached by most networks, 1-based; short note)
MAPS = {70000023: 2, 70000014: 4, 70000082: 4, 70000009: 7}


def frame(level, step=0):
    game = Game(level, max_steps=None)
    game.reset()
    game.player.x, game.player.y = -100.0, -100.0       # hide: show the map, not a player
    st = game.save_state()
    from dataclasses import replace
    game.load_state(replace(st, step_count=step))
    view = ViewConfig(mode=ViewMode.FULL, canvas_size=None)
    return PygameRenderer(headless=True, view=view).draw(game).copy()


def overlay(level, surf, s, font, stuck=None):
    """Scale ``surf`` by ``s`` and draw mover paths, room outlines and numbers."""
    big = pygame.transform.scale_by(surf, s)
    layer = pygame.Surface(big.get_size(), pygame.SRCALPHA)
    for m in level.movers:
        col = ENEMY if m.kind == 'enemy' else LIFT_TOP
        a = ((m.x0 + m.w / 2) * s, (m.y0 + m.h / 2) * s)
        b = ((m.x1 + m.w / 2) * s, (m.y1 + m.h / 2) * s)
        pygame.draw.line(layer, (*col, 200), a, b, max(1, s))
        for x, y in ((m.x0, m.y0), (m.x1, m.y1)):
            pygame.draw.rect(layer, (*col, 230), (x * s, y * s, m.w * s, m.h * s), max(1, s // 2))
    big.blit(layer, (0, 0))
    for i, room in enumerate(level.metadata['rooms']):
        c0, r0, w, h = room['box']
        hot = stuck is not None and i == stuck - 1
        col = (255, 90, 90) if hot else (200, 205, 220)
        pygame.draw.rect(big, col, (c0 * T * s, r0 * T * s, w * T * s, h * T * s), 3 if hot else 1)
        tag = font.render(f' {i + 1} ', True, (20, 20, 30), col)
        big.blit(tag, (c0 * T * s + 4, r0 * T * s + 4))
    return big


def crop(level, big, room, s, pad=2):
    c0, r0, w, h = level.metadata['rooms'][room]['box']
    x, y = max(0, (c0 - pad) * T * s), max(0, (r0 - pad) * T * s)
    W = min(big.get_width() - x, (w + 2 * pad) * T * s)
    H = min(big.get_height() - y, (h + 2 * pad) * T * s)
    return big.subsurface((x, y, W, H)).copy()


def main():
    pygame.init()
    os.makedirs(OUT, exist_ok=True)
    font = pygame.font.Font(None, 28)
    for seed, stuck in MAPS.items():
        level = level_for(PRESET, seed)
        st = level.metadata['stats']
        print(seed, 'stuck room', stuck, st, 'movers', len(level.movers), level.width, level.height)
        pygame.image.save(overlay(level, frame(level), 1, font, stuck), f'{OUT}/{seed}_map.png')
        s = 4
        big = overlay(level, frame(level), s, pygame.font.Font(None, 48), stuck)
        for room in sorted({stuck - 1, max(0, stuck - 2)}):
            pygame.image.save(crop(level, big, room, s), f'{OUT}/{seed}_room{room + 1}.png')


if __name__ == '__main__':
    main()
