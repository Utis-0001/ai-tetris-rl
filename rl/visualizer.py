"""Optional accelerated Pygame viewer for AI Tetris experiments.

Pygame is imported *only when* Visualizer is instantiated. The viewer never
advances Game/Env, reads or writes Q-values, or changes simulation frame_dt.
Closing the window disables rendering and leaves experiments running headless.
"""
from __future__ import annotations

import math
from typing import Any


def visual_timing(speed: float, frame_dt: float) -> tuple[int, int]:
    """Return (simulation steps per rendered frame, target frames per second).

    A speed of 8 at frame_dt=.1 targets ~80 simulated steps per real second.
    Skip render frames, NOT environment steps, when playback exceeds 60 FPS.
    """
    if type(speed) not in (int, float) or not math.isfinite(speed) or not .5 <= speed <= 64:
        raise ValueError('visual speed must be a finite number in [0.5,64]')
    if type(frame_dt) not in (int, float) or not math.isfinite(frame_dt) or not 0 < frame_dt <= .25:
        raise ValueError('frame_dt must be a finite number in (0,.25]')
    steps_per_frame = max(1, math.ceil(speed / (frame_dt * 60.)))
    target_fps = max(1, min(60, round(speed / (frame_dt * steps_per_frame))))
    return steps_per_frame, target_fps


class Visualizer:
    """Read-only viewer. Space pause, +/- double/halve playback, Esc close.

    Each ``show`` call corresponds to a *completed* env.step() call. Rendering
    is paced by a clock, but the AI loop itself never receives timing changes.
    """

    def __init__(self, *, speed: float = 8., frame_dt: float = .1) -> None:
        visual_timing(speed, frame_dt)
        try:
            import pygame
            from renderer import Renderer, BG, MUTED, PANEL, TEXT
            from config import WIDTH, HEIGHT
        except ImportError as exc:
            raise RuntimeError('Visualization requires pygame-ce. Install requirements.txt in your .venv') from exc
        self.pg = pygame
        self.width, self.height = WIDTH, HEIGHT
        self.bg, self.muted, self.panel, self.text_color = BG, MUTED, PANEL, TEXT
        self.frame_dt = float(frame_dt)
        self.speed = float(speed)
        self.enabled = True
        self.paused = False
        self.step_counter = 0
        pygame.init()
        try:
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption('AI Tetris — accelerated viewer')
            self.renderer = Renderer(self.screen)
            self.clock = pygame.time.Clock()
        except BaseException:
            pygame.quit()
            raise

    def _events(self) -> None:
        pg = self.pg
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.close()
                return
            if event.type != pg.KEYDOWN:
                continue
            if event.key == pg.K_ESCAPE:
                self.close()
                return
            if event.key == pg.K_SPACE:
                self.paused = not self.paused
            elif event.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                self.speed = min(64., self.speed * 2)
            elif event.key in (pg.K_MINUS, pg.K_KP_MINUS):
                self.speed = max(.5, self.speed / 2)

    def show(self, game: Any, *, policy: str, phase: str,
             episode: int, action: str, epsilon: float = 0.) -> bool:
        """Draw read-only Game snapshot. False means user closed the viewer."""
        if not self.enabled:
            return False
        self._events()
        while self.paused and self.enabled:
            self.pg.time.wait(20)
            self._events()
        if not self.enabled:
            return False
        self.step_counter += 1
        every, fps = visual_timing(self.speed, self.frame_dt)
        if self.step_counter % every and not game.game_over:
            return True
        # The regular renderer supplies the exact board, ghost, hold and next
        # pieces; override its manual-control text for the AI-only view.
        self.renderer.draw(game, 'play')
        pg = self.pg
        pg.draw.rect(self.screen, self.panel, (523, 270, 223, 340), border_radius=7)
        details = (
            f'{phase.upper()}  {policy}',
            f'EPISODE {episode}',
            f'ACTION {action}',
            f'PLAYBACK {self.speed:g}x',
            f'SIM TIME / STEP {self.frame_dt:g}s',
            f'EXPLORE EPS {epsilon:.3f}',
            f'SCORE {game.score}',
            f'LINES {game.lines}',
            f'PIECES {game.pieces}',
        )
        for index, item in enumerate(details):
            self.renderer.text(item, 533, 282 + index * 29,
                               self.text_color if index in (0, 3) else self.muted,
                               self.renderer.small)
        pg.draw.rect(self.screen, self.bg, (19, 618, 198, 40))
        self.renderer.text('Space: pause  +/-: speed', 22, 624,
                           self.muted, self.renderer.small)
        self.renderer.text('Esc: close, continue headless', 22, 644,
                           self.muted, self.renderer.small)
        self.pg.display.flip()
        self.clock.tick(fps)
        return True

    def close(self) -> None:
        if self.enabled:
            self.enabled = False
            self.pg.quit()
