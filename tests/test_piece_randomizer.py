"""Piece randomizer: weighted, reproducible, non-bag, legacy-compatible."""
import random
import unittest

from game import Game
from pieces import SHAPES
from piece_randomizer import (
    DEFAULT_RANDOMIZER, LEGACY_RANDOMIZER, PieceRandomizer,
    SUPPORTED_RANDOMIZERS, version_for_saved_run,
)
from rl.env import TetrisEnv
from rl.experiment_metadata import training_provenance


class PieceRandomizerTests(unittest.TestCase):
    def test_legacy_matches_original_uniform_seed_exactly(self):
        rng = random.Random(12)
        game = Game(12, piece_randomizer=LEGACY_RANDOMIZER)
        for _ in range(200):
            self.assertEqual(game.kind, rng.choice(tuple(SHAPES)))
            game._spawn()

    def test_new_is_seeded_across_game_and_rl_environment(self):
        first, second = Game(42), Game(42)
        self.assertEqual(first.piece_randomizer, DEFAULT_RANDOMIZER)
        for _ in range(200):
            self.assertEqual(first.kind, second.kind)
            self.assertEqual(first.queue, second.queue)
            first._spawn()
            second._spawn()
        env = TetrisEnv(seed=42)
        self.assertEqual(env.game.kind, Game(42).kind)
        self.assertEqual(env.game.queue, Game(42).queue)
        env.reset(seed=42)
        self.assertEqual(env.game.kind, Game(42).kind)

    def test_battle_and_preview_share_seeded_queue(self):
        from battle import Battle
        battle = Battle(seed=102)
        left, right = battle.games
        for _ in range(200):
            self.assertEqual(left.kind, right.kind)
            self.assertEqual(left.queue[:2], right.queue[:2])
            left._spawn()
            right._spawn()

    def test_repeats_missing_pieces_and_no_seven_bag(self):
        game = Game(seed=17)
        sequence = []
        for _ in range(2000):
            sequence.append(game.kind)
            game._spawn()
        self.assertTrue(any(a == b for a, b in zip(sequence, sequence[1:])))
        self.assertTrue(any(len(set(sequence[i:i + 7])) < 7 for i in range(0, 1993, 7)))
        self.assertEqual(set(sequence), set(SHAPES))

    def test_streak_and_cycle_probabilities_reduced_not_zero(self):
        def sequence(mode):
            generator = PieceRandomizer(random.Random(42), version=mode)
            return [generator.draw() for _ in range(10_000)]

        legacy = sequence(LEGACY_RANDOMIZER)
        weighted = sequence(DEFAULT_RANDOMIZER)
        count_repeat = lambda seq: sum(a == b for a, b in zip(seq, seq[1:]))
        count_three = lambda seq: sum(seq[i] == seq[i - 1] == seq[i - 2]
                                       for i in range(2, len(seq)))
        self.assertLess(count_repeat(weighted), count_repeat(legacy) * .5)
        self.assertLess(count_three(weighted), count_three(legacy) * .5)
        # A soft penalty, not a ban: every option retains positive weight.
        class RecordingRng:
            def __init__(self):
                self.weights = None
            def choices(self, population, *, weights, k):
                self.weights = dict(zip(population, weights))
                return [population[0]]
        for history in (['T', 'T', 'T'], ['I', 'O', 'I', 'O'],
                        ['I', 'T', 'O', 'I', 'T', 'O']):
            recorder = RecordingRng()
            gen = PieceRandomizer(recorder)
            gen.history[:] = history
            gen.draw()
            self.assertEqual(set(recorder.weights), set(SHAPES))
            self.assertTrue(all(weight > 0 for weight in recorder.weights.values()))
        recorder = RecordingRng()
        gen = PieceRandomizer(recorder)
        gen.history[:] = ['I', 'O', 'I', 'O']
        gen.draw()
        self.assertLess(recorder.weights['I'], recorder.weights['J'])

    def test_old_and_new_model_replay_selection(self):
        self.assertEqual(version_for_saved_run({}), LEGACY_RANDOMIZER)
        self.assertEqual(version_for_saved_run({'runtime': {'python_version': '3.14'}}),
                         LEGACY_RANDOMIZER)
        self.assertEqual(version_for_saved_run({'runtime': {
            'piece_randomizer': DEFAULT_RANDOMIZER}}), DEFAULT_RANDOMIZER)
        with self.assertRaises(ValueError):
            version_for_saved_run({'runtime': {'piece_randomizer': 'untrusted'}})

    def test_version_validation_and_provenance(self):
        self.assertEqual(SUPPORTED_RANDOMIZERS, (LEGACY_RANDOMIZER, DEFAULT_RANDOMIZER))
        with self.assertRaises(ValueError):
            Game(1, piece_randomizer='invalid')
        with self.assertRaises(ValueError):
            TetrisEnv(seed=1, piece_randomizer='invalid')
        info = training_provenance(algorithm='q_learning', encoder='tetris-tabular-v2')
        self.assertEqual(info['piece_randomizer'], DEFAULT_RANDOMIZER)


if __name__ == '__main__':
    unittest.main()
