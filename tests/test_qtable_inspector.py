"""Stage 5.6.1: human-readable and safe, non-mutating Q-Table inspector."""
import unittest

from rl.qtable_inspector import (readable_state, choose_rows, best_actions,
                                 state_statistics, q_text, sort_label)
from rl.state_encoder import V2_ENCODER_VERSION as ENCODER_VERSION, LEGACY_ENCODER_VERSION
from rl.env import ACTIONS

class QTableInspectorTests(unittest.TestCase):
    def test_v1_and_v2_position_band_labels(self):
        v1 = readable_state((2,2,1,1,1,2,1,1,0), LEGACY_ENCODER_VERSION)
        v2 = readable_state((2,2,1,1,1,2,1,1,0), ENCODER_VERSION)
        self.assertEqual((v1['x'],v1['y']),('3-4','7-13'))
        self.assertEqual((v2['x'],v2['y']),('4-5','4-7'))
        self.assertEqual(v2['rotation'], '90 deg')
        self.assertEqual(v2['hold'],'Ready')

    def test_all_nine_fields_decoded(self):
        state=(0,4,4,3,2,3,2,2,1)
        result=readable_state(state,ENCODER_VERSION)
        self.assertEqual(result['holes'],'4+')
        self.assertEqual(result['height'],'80+')
        self.assertEqual(result['maximum'],'15+')
        self.assertEqual(result['bumpiness'],'16+')
        self.assertEqual(result['hold'],'Used')
        self.assertEqual(result['rotation'],'270 deg')

    def test_filter_nonzero_and_sort_without_mutation(self):
        q0=(0.,)*8
        q1=(-1.,0.,0.,0.,0.,0.,0.,0.)
        q2=(0.,0.,0.,.4,0.,0.,0.,0.)
        a=(0,0,0,0,0,0,0,0,0)
        b=(1,0,0,0,0,0,0,0,0)
        c=(1,1,0,0,0,0,0,0,0)
        rows=[(a,q0),(b,q1),(c,q2)]
        self.assertEqual(choose_rows(rows,piece=1,sort='magnitude',nonzero_only=True), [(b,q1),(c,q2)])
        self.assertEqual(choose_rows(rows,piece=None,sort='best',nonzero_only=True)[0][0], c)
        self.assertEqual(rows[0],(a,q0))
        self.assertEqual(state_statistics(rows), {'nonzero_states': 2, 'all_zero_states': 1})

    def test_best_action_ties_preserved(self):
        self.assertEqual(best_actions((0.,)*8),tuple(ACTIONS))
        self.assertEqual(best_actions((0.,.3,0.,0.,0.,0.,0.,0.)),('left',))

    def test_small_values_not_rounded_to_false_zero(self):
        self.assertEqual(q_text(0),'0')
        self.assertIn('e-',q_text(-0.00000014))
        self.assertEqual(q_text(.12345),'+0.1235')
        self.assertEqual(sort_label('best'),'Highest best Q')

    def test_bad_encoder_rejected(self):
        with self.assertRaises(ValueError):
            readable_state((0,0,0,0,0,0,0,0,0),'unknown')

if __name__ == '__main__':
    unittest.main()
