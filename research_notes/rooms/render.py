"""Draw room-chain example levels to PNG (pygame): python research_notes/rooms/render.py"""
import os
import sys

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
sys.path.insert(0, '.')
import pygame

from pcg.rooms import RoomsConfig

COL = {'#': (70, 74, 86), '.': (232, 236, 242), '^': (214, 64, 64),
       'P': (40, 120, 220), 'G': (40, 180, 90), 'D': (150, 90, 30)}


def draw(level, path, s=4):
    rows = level.to_dict()['tiles']
    surf = pygame.Surface((len(rows[0]) * s, len(rows) * s))
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            surf.fill(COL['.'] if ch in 'PGD' else COL.get(ch, COL['.']), (c * s, r * s, s, s))
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch in 'PGD':
                surf.fill(COL[ch], (c * s - s // 2, r * s - s, 2 * s, 2 * s))
    for room in level.metadata['rooms']:
        c0, r0, w, h = room['box']
        pygame.draw.rect(surf, (150, 160, 180), (c0 * s, r0 * s, w * s, h * s), 1)
    pygame.image.save(surf, path)


if __name__ == '__main__':
    pygame.init()
    for name, kw in (('easy', dict(rooms=8, hazards=0.0, difficulty=0.3)),
                     ('normal', dict(rooms=8)),
                     ('hard', dict(rooms=8, hazards=0.7, difficulty=0.8))):
        level = RoomsConfig(**kw).generate(5)
        draw(level, f'research_notes/rooms/example_{name}.png')
        print(name, level.metadata['stats'], level.max_steps)
