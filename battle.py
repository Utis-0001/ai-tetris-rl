"""Simplified local versus: same seed, line attacks, pending garbage cancellation."""
import random
from game import Game
from config import COLS

ATTACK = (0,0,1,2,4)

class BattleGame(Game):
    def reset(self, seed=None):
        self.pending=0
        self.outgoing=0
        self.garbage_rng=random.Random(seed)
        super().reset(seed)

    def _lock(self):
        n=super()._lock()
        if self.game_over: return n
        attack=ATTACK[n]
        cancel=min(attack,self.pending)
        self.pending-=cancel
        self.outgoing+=attack-cancel
        # Incoming attacks are delayed until a subsequent non-clearing lock.
        if n==0 and self.pending:
            count=min(8,self.pending)
            self.pending-=count
            hole=self.garbage_rng.randrange(COLS)
            for _ in range(count):
                if any(self.board.grid[0]): self.game_over=True
                self.board.grid.pop(0)
                self.board.grid.append(['G' if x!=hole else None for x in range(COLS)])
            if not self.board.fits(self.cells()): self.game_over=True
        return n

class Battle:
    def __init__(self,seed=None):
        seed=random.SystemRandom().randrange(2**32) if seed is None else seed
        self.games=[BattleGame(seed),BattleGame(seed)]
        self.result=None

    def resolve(self):
        a,b=self.games
        cancel=min(a.outgoing,b.outgoing)
        b.pending+=a.outgoing-cancel
        a.pending+=b.outgoing-cancel
        a.outgoing=b.outgoing=0
        if a.game_over and b.game_over: self.result='DRAW'
        elif a.game_over: self.result='PLAYER 2 WINS'
        elif b.game_over: self.result='PLAYER 1 WINS'
