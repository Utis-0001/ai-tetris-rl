"""V0.3.0: crash-safe saves, snapshot throttling, export integrity and audit."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

from storage import Store, defaults
from data_manager import audit_data, export_data, preview_cleanup, safe_write_json, verify_export


class DataManagementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'data'
        self.store = Store(self.root)

    def test_new_save_is_atomic_and_temp_files_disappear(self):
        self.store.save_language('zh-TW')
        self.assertEqual(self.store.language(), 'zh-TW')
        self.assertEqual(list(self.root.glob('*.tmp')), [])
        self.assertEqual(list(self.root.glob('.*.tmp')), [])

    def test_previous_content_saved_before_overwrite(self):
        self.store.record('first', 100, 1, 10)
        original = self.store.scores_path.read_bytes()
        self.store.record('second', 200, 2, 20)
        backup_files = list((self.root / 'backups' / 'leaderboard').glob('*.json'))
        self.assertEqual(len(backup_files), 1)
        self.assertEqual(backup_files[0].read_bytes(), original)
        self.assertEqual(self.store.scores()[0]['name'], 'second')

    def test_repeated_updates_do_not_make_unbounded_instant_snapshots(self):
        self.store.save_language('en')
        for language in ('zh-TW', 'en', 'zh-TW', 'en', 'zh-TW'):
            self.store.save_language(language)
        self.assertEqual(len(list((self.root / 'backups' / 'language').glob('*.json'))), 1)
        self.assertEqual(self.store.language(), 'zh-TW')

    def test_identical_write_does_not_generate_backup(self):
        self.store.save_settings(defaults())
        content = self.store.settings_path.read_bytes()
        self.store.save_settings(defaults())
        self.assertEqual(self.store.settings_path.read_bytes(), content)
        self.assertEqual(list((self.root / 'backups').rglob('*.json')) if (self.root / 'backups').exists() else [], [])

    def test_disk_replace_failure_keeps_live_file_and_backup(self):
        self.store.save_language('en')
        original = self.store.language_path.read_bytes()
        real_replace = os.replace
        def fail_only_live(src, dest):
            if Path(dest) == self.store.language_path:
                raise OSError('Simulated interrupted write')
            return real_replace(src, dest)
        with patch('data_manager.os.replace', side_effect=fail_only_live):
            with self.assertRaises(OSError):
                self.store.save_language('zh-TW')
        self.assertEqual(self.store.language_path.read_bytes(), original)
        self.assertEqual(len(list((self.root / 'backups' / 'language').glob('*.json'))), 1)
        self.assertEqual(list(self.root.glob('.*.tmp')), [])

    def test_export_is_verified_and_keeps_current_records(self):
        self.store.record('123', 12886, 35, 113, seconds=230)
        self.store.save_settings(defaults())
        self.store.save_language('zh-TW')
        archive = export_data(self.root)
        manifest = verify_export(archive)
        self.assertEqual(set(manifest['files']), {'settings.json','language.json','leaderboard.json'})
        with ZipFile(archive) as zip_file:
            row = json.loads(zip_file.read('files/leaderboard.json'))[0]
            self.assertEqual((row['score'],row['lines'],row['pieces'],row['seconds']), (12886,35,113,230))
        # Export creates no modifications to active saves.
        self.assertEqual(self.store.scores()[0]['score'],12886)
        self.assertEqual(self.store.language(),'zh-TW')

    def test_verification_rejects_corruption_and_unknown_entries(self):
        self.store.save_language('en')
        export = export_data(self.root)
        with ZipFile(export) as z:
            manifest = z.read('manifest.json')
        bad = self.root / 'broken.zip'
        with ZipFile(bad, 'w', compression=ZIP_DEFLATED) as z:
            z.writestr('manifest.json', manifest)
            z.writestr('files/language.json', b'{"language":"zh-TW"}')
        with self.assertRaises(ValueError):verify_export(bad)

    def test_audit_reports_corrupt_data_but_never_overwrites(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.store.scores_path.write_bytes(b'{broken')
        audit = audit_data(self.root)
        self.assertTrue(any('validation failed' in warning for warning in audit['warnings']))
        self.assertEqual(self.store.scores_path.read_bytes(), b'{broken')

    def test_preview_cleanup_does_not_change_files(self):
        self.store.save_language('en')
        first = export_data(self.root)
        second = export_data(self.root)
        before = [f.read_bytes() for f in (first, second)]
        candidates = preview_cleanup(self.root, keep_exports=1)
        self.assertEqual(len(candidates),1)
        self.assertTrue(candidates[0]['file'].startswith('exports/'))
        self.assertEqual([f.read_bytes() for f in (first, second)], before)

    def test_oversized_save_rejected_without_destroying_prior_data(self):
        self.store.save_language('en')
        original = self.store.language_path.read_bytes()
        with self.assertRaises(ValueError):
            safe_write_json(self.store.language_path, {'language': 'x' * 10000})
        self.assertEqual(self.store.language_path.read_bytes(), original)

    def test_export_does_not_include_backups(self):
        self.store.save_language('en')
        self.store.save_language('zh-TW')
        export = export_data(self.root)
        with ZipFile(export) as z:
            self.assertEqual(set(z.namelist()), {'manifest.json','files/language.json'})
        self.assertTrue((self.root / 'backups').exists())


if __name__ == '__main__':
    unittest.main()
