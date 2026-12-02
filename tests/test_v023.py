"""V0.2.3: input-layout and migration tests; no pygame needed."""
import json
import tempfile
import unittest
from pathlib import Path
from storage import ACTIONS, DEFAULTS, Store, defaults, validate_bindings
from i18n import translate


class TwoPlayerDefaultsTests(unittest.TestCase):
    def test_separated_layout_has_unique_keys(self):
        bindings = defaults()
        self.assertEqual(validate_bindings(bindings), bindings)
        self.assertEqual(set(bindings['p1']), set(ACTIONS))
        self.assertEqual(set(bindings['p2']), set(ACTIONS))
        self.assertTrue({'[1]', '[2]', '[3]', '[4]', '[5]'}.issubset(set(bindings['p1'].values())))
        self.assertEqual((bindings['p1']['left'], bindings['p1']['right']), ('left','right'))
        self.assertEqual((bindings['p2']['left'], bindings['p2']['right']), ('a','d'))
        self.assertEqual((bindings['p2']['down'], bindings['p2']['drop']), ('s','f'))

    def test_legacy_custom_keys_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as path:
            store = Store(path)
            saved = defaults()
            saved['p2']['cw'] = 'g'
            saved['p2']['ccw'] = 'h'
            saved['p2']['drop'] = 'space'
            store.save_settings(saved)
            self.assertEqual(store.settings(), saved)
            self.assertEqual(json.loads((Path(path)/'settings.json').read_text('utf-8')), saved)

    def test_persistence_and_restore_new_defaults(self):
        with tempfile.TemporaryDirectory() as path:
            store = Store(path)
            changed = defaults()
            changed['p1']['cw'] = 'i'
            store.save_settings(changed)
            self.assertEqual(store.settings()['p1']['cw'], 'i')
            store.save_settings(defaults())
            self.assertEqual(store.settings(), DEFAULTS)

    def test_legacy_leaderboard_survives_language_and_controls(self):
        with tempfile.TemporaryDirectory() as path:
            store = Store(path)
            store.record('123',12886,35,113,seconds=230)
            store.save_language('zh-TW')
            store.save_settings(defaults())
            row = store.scores()[0]
            self.assertEqual((row['name'],row['score'],row['lines'],row['seconds']), ('123',12886,35,230))

    def test_new_hint_translated(self):
        self.assertIn('Num Lock', translate('en','key_layout_hint'))
        self.assertIn('數字鍵盤', translate('zh-TW','key_layout_hint'))


if __name__ == '__main__':
    unittest.main()
