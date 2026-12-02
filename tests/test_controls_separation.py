"""V0.3.0: independent single/multiplayer inputs and safe legacy migration."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
from storage import Store, control_defaults, defaults, normalize_controls, validate_single
from data_manager import export_data, verify_export


class ControlsSeparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(self.temp.name)
        self.root = Path(self.temp.name)

    def test_fresh_defaults_are_separate_and_do_not_create_save(self):
        controls = self.store.controls()
        self.assertEqual(controls['version'], 2)
        self.assertEqual(controls['single']['cw'], 'up')
        self.assertEqual(controls['single']['drop'], 'space')
        self.assertEqual(controls['multi']['p1']['cw'], '[4]')
        self.assertEqual(controls['multi']['p2']['left'], 'a')
        self.assertFalse(self.store.settings_path.exists())
        self.assertEqual(self.store.settings(), defaults())

    def test_single_change_does_not_change_multiplayer(self):
        controls = self.store.controls()
        old_multi = deepcopy(controls['multi'])
        controls['single']['cw'] = 'i'
        self.store.save_controls(controls)
        reread = Store(self.root).controls()
        self.assertEqual(reread['single']['cw'], 'i')
        self.assertEqual(reread['multi'], old_multi)
        self.assertEqual(json.loads(self.store.settings_path.read_text('utf-8'))['version'], 2)

    def test_multiplayer_change_does_not_change_single(self):
        controls = self.store.controls()
        old_single = deepcopy(controls['single'])
        controls['multi']['p2']['cw'] = 'g'
        self.store.save_controls(controls)
        reread = Store(self.root).controls()
        self.assertEqual(reread['multi']['p2']['cw'], 'g')
        self.assertEqual(reread['single'], old_single)

    def test_same_key_allowed_in_different_modes(self):
        controls = self.store.controls()
        # Player 1 has 'left' in multiplayer; this is also okay in single.
        controls['single']['cw'] = 'a'  # same key as multiplayer P2 left
        self.store.save_controls(controls)
        self.assertEqual(self.store.controls()['single']['cw'], 'a')

    def test_duplicate_within_single_or_across_multi_is_rejected(self):
        controls = control_defaults()
        controls['single']['cw'] = controls['single']['left']
        with self.assertRaises(ValueError): self.store.save_controls(controls)
        controls = control_defaults()
        controls['multi']['p2']['cw'] = controls['multi']['p1']['left']
        with self.assertRaises(ValueError): self.store.save_controls(controls)
        self.assertFalse(self.store.settings_path.exists())

    def test_restore_one_mode_does_not_reset_other(self):
        controls = control_defaults()
        controls['single']['cw'] = 'i'
        controls['multi']['p2']['cw'] = 'g'
        self.store.save_controls(controls)
        edited = self.store.controls()
        edited['single'] = control_defaults()['single']
        self.store.save_controls(edited)
        self.assertEqual(self.store.controls()['single'], control_defaults()['single'])
        self.assertEqual(self.store.controls()['multi']['p2']['cw'], 'g')

    def test_old_format_is_loaded_without_overwriting_file(self):
        legacy = defaults()
        legacy['p2']['cw'] = 'g'
        legacy['p2']['ccw'] = 'h'
        legacy['p2']['drop'] = 'space'
        self.store.save_settings(legacy)
        before = self.store.settings_path.read_bytes()
        migrated = self.store.controls()
        self.assertEqual(migrated['single'], legacy['p1'])
        self.assertEqual(migrated['multi'], legacy)
        self.assertEqual(self.store.settings_path.read_bytes(), before)
        migrated['single']['cw'] = 'i'
        self.store.save_controls(migrated)
        self.assertEqual(self.store.controls()['single']['cw'], 'i')
        self.assertEqual(self.store.controls()['multi'], legacy)
        self.assertTrue((self.root / 'backups' / 'settings').exists())

    def test_legacy_settings_api_preserves_new_single_keys(self):
        modern = control_defaults()
        modern['single']['cw'] = 'i'
        self.store.save_controls(modern)
        multi = self.store.settings()
        multi['p2']['cw'] = 'g'
        self.store.save_settings(multi)
        self.assertEqual(self.store.controls()['single']['cw'], 'i')
        self.assertEqual(self.store.controls()['multi']['p2']['cw'], 'g')

    def test_backup_export_contains_new_schema(self):
        self.store.save_controls(control_defaults())
        self.store.save_language('zh-TW')
        self.store.record('123', 12886, 35, 113, seconds=230)
        archive = export_data(self.root)
        manifest = verify_export(archive)
        self.assertEqual(set(manifest['files']), {'settings.json', 'language.json', 'leaderboard.json'})
        with ZipFile(archive) as saved:
            settings = json.loads(saved.read('files/settings.json'))
        self.assertEqual(settings['version'], 2)
        self.assertIn('single', settings)
        self.assertIn('multi', settings)
        self.assertEqual(self.store.scores()[0]['score'], 12886)

    def test_invalid_schema_or_reserved_key_fails_without_writing(self):
        bad = control_defaults()
        bad['single']['drop'] = 'escape'
        with self.assertRaises(ValueError): self.store.save_controls(bad)
        bad = control_defaults()
        bad['version'] = 999
        with self.assertRaises(ValueError): normalize_controls(bad)
        self.assertFalse(self.store.settings_path.exists())


if __name__ == '__main__':
    unittest.main()
