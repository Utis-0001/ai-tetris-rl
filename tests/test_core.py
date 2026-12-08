import unittest
from game import Game
from board import Board
from pieces import ROTATIONS, SHAPES
from config import ROWS, COLS, NEXT_COUNT

class CoreTests(unittest.TestCase):
    def test_shapes(self):
        for variants in ROTATIONS.values():
            for cells in variants:
                self.assertEqual(len(set(cells)),4)
    def test_random_sequence_and_seed(self):
        a, b = Game(12), Game(12)
        for _ in range(100):
            self.assertEqual(a.observation(), b.observation())
            self.assertEqual(a.piece_generator.history, b.piece_generator.history)
            a._spawn()
            b._spawn()
        a.reset(12)
        b.reset(12)
        self.assertEqual(a.observation(), b.observation())
    def test_random_repeats_and_missing_types(self):
        g=Game(12)
        seq=[]
        for _ in range(100):
            seq.append(g.kind);g._spawn()
        self.assertTrue(all(k in SHAPES for k in seq))
        self.assertTrue(any(a==b for a,b in zip(seq,seq[1:])))
        self.assertTrue(any(len(set(seq[i:i+7]))<7 for i in range(0,98,7)))
    def test_next_preview(self):
        g=Game(17)
        self.assertEqual(NEXT_COUNT,2)
        for _ in range(12):
            self.assertEqual(len(g.observation()['next']),2)
            self.assertEqual(g.observation()['next'],g.queue[:2])
            expected=g.queue[0]
            g._spawn()
            self.assertEqual(g.kind,expected)
        g.reset(17)
        self.assertEqual(len(g.observation()['next']),2)
    def test_move_boundary(self):
        g=Game(1)
        for _ in range(20):g.move(-1)
        self.assertFalse(g.move(-1)); self.assertTrue(g.board.fits(g.cells()))
    def test_hold(self):
        g=Game(1); kind=g.kind; next_kind=g.queue[0]
        self.assertTrue(g.hold_piece()); self.assertEqual(g.hold,kind); self.assertEqual(g.kind,next_kind)
        self.assertFalse(g.hold_piece()); g.hard_drop(); self.assertFalse(g.hold_used)
    def test_drop(self):
        g=Game(2); g.hard_drop(); self.assertEqual(g.pieces,1)
        self.assertEqual(sum(c is not None for r in g.board.grid for c in r),4)
    def test_clear_and_score(self):
        g=Game(2); g.kind='I';g.rotation=0;g.x=0;g.y=0
        g.board.grid[-1]=[None]*4+['J']*6
        self.assertEqual(g.hard_drop(),1); self.assertEqual(g.lines,1); self.assertGreaterEqual(g.score,100)
        self.assertTrue(all(c is None for r in g.board.grid for c in r))
    def test_features(self):
        b=Board();b.grid[-2][0]='T'
        self.assertEqual(b.features(),{'holes':1,'aggregate_height':2,'max_height':2,'bumpiness':2})
    def test_topout(self):
        g=Game(3); g.board.grid[0]=['I']*COLS;g.board.grid[1]=['I']*COLS;g._spawn('T');self.assertTrue(g.game_over)
    def test_lock_delay(self):
        g=Game(3);g.y=g.ghost_y();g.update(.2);self.assertEqual(g.pieces,0);g.update(.2);g.update(.11);self.assertEqual(g.pieces,1)
    def test_random_actions(self):
        import random
        rng=random.Random(13)
        for seed in range(20):
            g=Game(seed)
            for _ in range(600):
                if g.game_over:break
                g.act(rng.choice(['left','right','cw','ccw','hold','drop','down']))
                g.update(.1)
                self.assertEqual(len(g.board.grid),ROWS)
                self.assertTrue(all(len(r)==COLS for r in g.board.grid))
                if not g.game_over:self.assertTrue(g.board.fits(g.cells()))
if __name__=='__main__':unittest.main()
