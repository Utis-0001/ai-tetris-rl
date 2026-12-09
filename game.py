"""Deterministic game logic; no pygame, no wall-clock calls."""
import random
from config import COLS, NEXT_COUNT, LOCK_DELAY, MAX_LOCK_RESETS
from pieces import SHAPES, ROTATIONS
from board import Board
from piece_randomizer import PieceRandomizer, DEFAULT_RANDOMIZER

class Game:
    def __init__(self, seed=None, *, piece_randomizer=DEFAULT_RANDOMIZER):
        self.piece_randomizer = piece_randomizer
        self.reset(seed)

    def reset(self, seed=None):
        self.rng = random.Random(seed)
        self.piece_generator = PieceRandomizer(self.rng, version=self.piece_randomizer)
        self.board = Board()
        self.queue = []
        self.score = self.lines = self.pieces = 0
        self.level = 1
        self.hold = None
        self.hold_used = False
        self.game_over = False
        self.gravity_elapsed = self.lock_elapsed = 0.0
        self.lock_resets = 0
        self.last_clear = 0
        self._fill_queue()
        self._spawn()

    def _fill_queue(self):
        while len(self.queue) < NEXT_COUNT + 1:
            # Weighted, seeded, with replacement: neither 7-bag nor hard bans.
            self.queue.append(self.piece_generator.draw())

    def _spawn(self, kind=None):
        if kind is None:
            kind = self.queue.pop(0)
            self._fill_queue()
        self.kind = kind
        self.rotation = 0
        self.x = (COLS-len(SHAPES[kind]))//2
        self.y = 0
        self.gravity_elapsed = self.lock_elapsed = 0.0
        self.lock_resets = 0
        if not self.board.fits(self.cells()):
            self.game_over = True

    def cells(self, x=None, y=None, rotation=None):
        x = self.x if x is None else x
        y = self.y if y is None else y
        rotation = self.rotation if rotation is None else rotation
        return tuple((x+dx,y+dy) for dx,dy in ROTATIONS[self.kind][rotation])

    def grounded(self):
        return not self.board.fits(self.cells(y=self.y+1))

    def _adjust_lock(self, was_grounded):
        if was_grounded and self.lock_resets < MAX_LOCK_RESETS:
            self.lock_elapsed = 0.0
            self.lock_resets += 1

    def move(self, dx):
        if self.game_over or not self.board.fits(self.cells(x=self.x+dx)):
            return False
        was = self.grounded()
        self.x += dx
        self._adjust_lock(was)
        return True

    def rotate(self, direction=1):
        if self.game_over or self.kind == 'O':
            return False
        target = (self.rotation+direction)%4
        was = self.grounded()
        # Simplified wall/floor kicks, not official SRS.
        for dx,dy in ((0,0),(-1,0),(1,0),(-2,0),(2,0),(0,-1),(-1,-1),(1,-1),(0,-2)):
            if self.board.fits(self.cells(self.x+dx,self.y+dy,target)):
                self.x += dx
                self.y += dy
                self.rotation = target
                self._adjust_lock(was)
                return True
        return False

    def down(self, manual=False):
        if self.game_over or self.grounded():
            return False
        self.y += 1
        if manual:
            self.score += 1
        return True

    def ghost_y(self):
        y = self.y
        while self.board.fits(self.cells(y=y+1)):
            y += 1
        return y

    def hard_drop(self):
        if self.game_over:
            return 0
        target = self.ghost_y()
        self.score += 2*(target-self.y)
        self.y = target
        return self._lock()

    def hold_piece(self):
        if self.game_over or self.hold_used:
            return False
        old = self.hold
        self.hold = self.kind
        self._spawn(old)
        self.hold_used = True
        return True

    def _lock(self):
        if not self.board.lock(self.cells(), self.kind):
            self.game_over = True
            return 0
        self.pieces += 1
        n = self.board.clear_lines()
        self.last_clear = n
        self.score += (0,100,300,500,800)[n] * self.level
        self.lines += n
        self.level = 1+self.lines//10
        self.hold_used = False
        self._spawn()
        return n

    def act(self, action):
        """Shared input entry point for a human or future agent."""
        actions = {'left':lambda:self.move(-1),'right':lambda:self.move(1),
                   'cw':lambda:self.rotate(1),'ccw':lambda:self.rotate(-1),
                   'down':lambda:self.down(True),'drop':self.hard_drop,'hold':self.hold_piece,
                   'noop':lambda:None}
        return actions[action]()

    def update(self, dt):
        if self.game_over:
            return
        dt = max(0.0, min(dt, 0.25))
        self.gravity_elapsed += dt
        interval = max(0.065, 0.75*(0.82**(self.level-1)))
        while self.gravity_elapsed >= interval:
            self.gravity_elapsed -= interval
            if not self.down():
                break
        if self.grounded():
            self.lock_elapsed += dt
            if self.lock_elapsed >= LOCK_DELAY:
                self._lock()
        elif self.lock_resets < MAX_LOCK_RESETS:
            self.lock_elapsed = 0.0

    def legal_actions(self):
        if self.game_over:
            return ()

        def rotatable(delta: int) -> bool:
            if self.kind == 'O':
                return False
            target = (self.rotation + delta) % 4
            return any(self.board.fits(self.cells(self.x + dx, self.y + dy, target))
                       for dx, dy in ((0,0),(-1,0),(1,0),(-2,0),(2,0),(0,-1),(-1,-1),(1,-1),(0,-2)))

        possible = {
            'noop': True,
            'left': self.board.fits(self.cells(x=self.x - 1)),
            'right': self.board.fits(self.cells(x=self.x + 1)),
            'cw': rotatable(1),
            'ccw': rotatable(-1),
            'down': not self.grounded(),
            'drop': True,
            'hold': not self.hold_used,
        }
        return tuple(action for action in possible if possible[action])

    def observation(self):
        """Raw state copy for future RL wrapper; no reward here."""
        return {'board': [row[:] for row in self.board.grid], 'piece': self.kind,
                'x': self.x, 'y': self.y, 'rotation': self.rotation,
                'next': self.queue[:NEXT_COUNT], 'hold': self.hold,
                'hold_used': self.hold_used, 'score': self.score, 'lines': self.lines,
                'level': self.level, 'game_over': self.game_over,
                'gravity_elapsed': self.gravity_elapsed, 'lock_elapsed': self.lock_elapsed,
                'lock_resets': self.lock_resets, 'grounded': self.grounded(),
                'gravity_interval': max(0.065, 0.75*(0.82**(self.level-1))),
                'legal_actions': self.legal_actions(), **self.board.features()}
