import tempfile
import unittest
from storage import Store, defaults, validate_bindings
from battle import Battle, BattleGame
from config import COLS

class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.s=Store(self.temp.name)
    def test_defaults_and_persistence(self):
        b=defaults();b['p1']['left']='j';self.s.save_settings(b)
        self.assertEqual(Store(self.temp.name).settings(),b)
    def test_conflict(self):
        b=defaults();b['p1']['left']='a'
        with self.assertRaises(ValueError):validate_bindings(b)
        b['p1']['left']='escape'
        with self.assertRaises(ValueError):validate_bindings(b)
    def test_top_ten(self):
        for i in range(12):self.s.record(f'P{i}',i*100,i,20)
        self.assertEqual([r['score'] for r in self.s.scores()],list(range(1100,199,-100)))
        self.assertFalse(self.s.qualifies(100))
    def test_same_name_best_and_ties(self):
        self.assertTrue(self.s.record('玩家甲',100,1,5))
        self.assertFalse(self.s.record('玩家甲',90,2,5))
        self.assertTrue(self.s.record('玩家甲',100,2,5))
        self.assertEqual(len(self.s.scores()),1)
        self.s.record('Other',100,1,6)
        self.assertEqual(self.s.scores()[0]['name'],'玩家甲')
    def test_ai_metadata(self):
        m={'algorithm':'DQN','reward':{'line':10},'hyperparameters':{'gamma':.99},'episodes':3,'timesteps':100}
        self.s.record('A1',200,2,5,kind='ai',model=m)
        self.s.record('A1',100,1,5)
        self.assertEqual(self.s.scores()[0]['model'],m)
        self.assertEqual(len(self.s.scores()),2)
        with self.assertRaises(ValueError):self.s.record('B4',300,3,5,kind='ai')
    def test_name_limit(self):
        self.s.record('x'*20,100,1,2)
        self.assertEqual(len(self.s.scores()[0]['name']),16)

class BattleTests(unittest.TestCase):
    def test_seed(self):
        b=Battle(4)
        a,c=b.games
        for _ in range(50):
            self.assertEqual(a.observation(),c.observation())
            a._spawn();c._spawn()
    def test_cancel_simultaneous(self):
        b=Battle(4);a,c=b.games;a.outgoing=4;c.outgoing=2;b.resolve()
        self.assertEqual((a.pending,c.pending),(0,2))
        self.assertEqual((a.outgoing,c.outgoing),(0,0))
    def test_attack_clear_and_cancel(self):
        g=BattleGame(4);g.kind='I';g.rotation=1;g.x=0;g.y=0
        col=g.cells()[0][0]
        for r in range(16,20):g.board.grid[r]=['J' if x!=col else None for x in range(COLS)]
        g.pending=2;self.assertEqual(g.hard_drop(),4)
        self.assertEqual((g.pending,g.outgoing),(0,2))
    def test_garbage_on_nonclear(self):
        g=BattleGame(4);g.pending=2;g.hard_drop();self.assertEqual(g.pending,0)
        self.assertEqual([r.count('G') for r in g.board.grid[-2:]],[9,9])
    def test_winner(self):
        b=Battle(4);b.games[0].game_over=True;b.resolve();self.assertEqual(b.result,'PLAYER 2 WINS')

if __name__=='__main__':unittest.main()
