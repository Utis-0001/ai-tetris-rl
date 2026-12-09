"""Regression tests for Stage 5.6.2 Q-Table matrix scale/render crash."""
import unittest
from pathlib import Path
from types import SimpleNamespace

from rl.qtable_inspector import heatmap_scale, state_slices
from rl.state_encoder import ENCODER_VERSION


class QTableHeatmapCrashTests(unittest.TestCase):
    def test_scale_traverses_all_eight_action_values(self):
        state0 = (2, 0, 1, 0, 0, 1, 0, 0, 0, 0, 2, 0)
        state4 = (2, 4, 1, 0, 0, 1, 0, 0, 0, 0, 2, 0)
        rows = [
            (state0, (0., -0.2, 0., -0.05, 0., -3.5, 0., 0.)),
            (state4, (0., 0., 0., 0., 0., 0., 2.0, 0.)),
        ]
        slices = state_slices(rows, piece=2, sort='state')
        self.assertEqual(len(slices), 1)
        xrows = slices[0][1]
        self.assertEqual(heatmap_scale(xrows), 3.5)
        self.assertEqual(set(xrows), {0, 4})
        self.assertEqual(rows[0][1][5], -3.5)

    def test_scale_handles_single_row_and_all_zero_q_values(self):
        state = (0,) * 9
        self.assertEqual(heatmap_scale({0: (state, (0.,) * 8)}), 0.)
        self.assertEqual(heatmap_scale({}), 1.)
        self.assertEqual(heatmap_scale({3: (state, (0., 0., 0., 0., 0., 0., 0., -0.001))}), .001)

    def test_ui_calls_data_shape_aware_scale_helper(self):
        source = (Path(__file__).resolve().parents[1] / 'training_analytics_views.py').read_text(encoding='utf-8')
        self.assertIn('scale = heatmap_scale(xrows)', source)
        self.assertNotIn('for v in row[1]', source)

    def test_qtable_pygame_view_renders_real_matrix(self):
        # This exercises the actual draw function with a saved eight-action row.
        # On server-side headless environments without pygame, the pure tests
        # above still catch the matrix-shape regression.
        try:
            import pygame
            from training_analytics_views import TrainingAnalyticsViews
        except ImportError:
            self.skipTest('pygame unavailable on test host')

        state0 = (2, 0, 1, 0, 0, 1, 0, 0, 0, 0, 2, 0)
        state4 = (2, 4, 1, 0, 0, 1, 0, 0, 0, 0, 2, 0)
        values0 = (0., -0.2, 0., -0.05, 0., -3.5, 0., 0.)
        values4 = (0., 0., 0., 0., 0., 0., 2., 0.)
        rows = [(state0, values0), (state4, values4)]
        stats = {'positive': 1, 'negative': 3, 'values': 16, 'nonzero': 4}
        report = SimpleNamespace(rows=rows, states=2, updates=10,
                                 statistics=stats, encoder=ENCODER_VERSION)

        class Viewer(TrainingAnalyticsViews):
            def __init__(self):
                self.app = SimpleNamespace(screen=pygame.Surface((1000, 760)))
                self.summary = {'variants': ['B0']}
                self.analytics_cache = {('qtable', 'B0'): (report, None)}
                self.analytics_variant = 'B0'
                self.analytics_piece_filter = None
                self.analytics_sort = 'state'
                self.analytics_nonzero_only = False
                self.analytics_page = 0
                self.analytics_selected = 0
                self.analytics_action_group = 0
            def _text(self, *args, **kwargs): pass
            def _button(self, *args, **kwargs): pass
            def _analytics_change_variant(self, *args): pass
            def _analytics_set_piece_filter(self, *args): pass
            def _analytics_toggle_sort(self, *args): pass
            def _analytics_toggle_nonzero(self, *args): pass
            def _analytics_select_x(self, *args): pass
            def _analytics_turn_page(self, *args): pass

        viewer = Viewer()
        viewer._draw_analytics_qtable()
        self.assertEqual(viewer.analytics_selected, 0)


if __name__ == '__main__':
    unittest.main()
