"""Stage 4D: model exchange, ZIP safety and no-overwrite regression tests."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rl import training_lab_worker as worker
from rl.lab_archives import (MAX_TOTAL_UNPACKED, export_lab_zip,
                             import_lab_zip, read_verified_archive)
from rl.training_lab_core import LabSettings, completed_lab_runs


class LabArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'outputs'
        self.root.mkdir()
        self.exports = Path(self.temp.name) / 'exports'
        with patch.object(worker, 'OUTPUT_ROOT', self.root), redirect_stdout(io.StringIO()):
            self.run = worker.run(LabSettings(model_name='q01', episodes=2, eval_episodes=1,
                                              seed=42, eval_seed=400_000,
                                              visualize=False), 'lab_original')
        self.archive = self.run / 'lab_original.zip'
        self.assertTrue(self.archive.is_file())

    def zip_rewrite(self, *, replace=None, additional=None, remove=()):
        dest = Path(self.temp.name) / 'changed.zip'
        with zipfile.ZipFile(self.archive) as source:
            parts = {name: source.read(name) for name in source.namelist()}
        for key in remove:
            del parts[key]
        if replace:
            parts.update(replace)
        if additional:
            parts.update(additional)
        with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as target:
            for name, content in parts.items():
                target.writestr(name, content)
        return dest

    def test_genuine_zip_import_export_and_model_replay_contract(self):
        payload, original_summary = read_verified_archive(self.archive)
        self.assertIn('model_B0.json', payload)
        self.assertEqual(original_summary['lab_config']['model_name'], 'q01')
        imported = import_lab_zip(self.archive, root=self.root)
        self.assertEqual(imported.parent, self.root)
        self.assertTrue(imported.name.startswith('lab_import_'))
        self.assertEqual((imported / 'summary.json').read_bytes(), payload['summary.json'])
        self.assertTrue((imported / (imported.name + '.zip')).is_file())
        self.assertEqual(len(completed_lab_runs(self.root)), 2)
        self.assertEqual(json.loads((imported / 'import_receipt.json').read_text())['source_filename'], 'lab_original.zip')
        before = hashlib.sha256(self.archive.read_bytes()).digest()
        exported = export_lab_zip(imported, root=self.root, export_root=self.exports)
        self.assertEqual(exported.read_bytes(), self.archive.read_bytes())
        self.assertEqual(hashlib.sha256(self.archive.read_bytes()).digest(), before)

    def test_legacy_q_learning_zip_import_keeps_v1_encoder(self):
        from rl.q_learning import QLearningAgent
        from rl.state_encoder import LEGACY_ENCODER_VERSION
        with zipfile.ZipFile(self.archive) as archive:
            parts = {name: archive.read(name) for name in archive.namelist()}
        model = json.loads(parts['model_B0.json'])
        model['encoder'] = LEGACY_ENCODER_VERSION
        from rl.state_encoder import fields_for_encoder
        model['state_fields'] = list(fields_for_encoder(LEGACY_ENCODER_VERSION))
        # This isolated test checks old-format import, not an actual retrain.
        model['q_table'] = []
        parts['model_B0.json'] = json.dumps(model).encode('utf-8')
        summary = json.loads(parts['summary.json'])
        summary['encoder'] = LEGACY_ENCODER_VERSION
        parts['summary.json'] = json.dumps(summary).encode('utf-8')
        manifest = json.loads(parts['manifest.json'])
        manifest['sha256'] = {name: hashlib.sha256(data).hexdigest()
                              for name, data in parts.items() if name != 'manifest.json'}
        parts['manifest.json'] = json.dumps(manifest).encode('utf-8')
        archive = self.zip_rewrite(replace=parts)
        imported = import_lab_zip(archive, root=self.root)
        loaded, _ = QLearningAgent.load(imported / 'model_B0.json')
        self.assertEqual(loaded.encoder_version, LEGACY_ENCODER_VERSION)
        self.assertEqual(json.loads((imported / 'summary.json').read_text())['encoder'],
                         LEGACY_ENCODER_VERSION)

    def test_duplicate_import_and_export_never_overwrite(self):
        first = import_lab_zip(self.archive, root=self.root)
        second = import_lab_zip(self.archive, root=self.root)
        self.assertNotEqual(first, second)
        a = export_lab_zip(self.run, root=self.root, export_root=self.exports)
        b = export_lab_zip(self.run, root=self.root, export_root=self.exports)
        self.assertNotEqual(a, b)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())

    def test_corrupted_csv_checksum_rejected_and_no_imported_model(self):
        tampered = self.zip_rewrite(replace={'train_episodes_B0.csv': b'not the recorded CSV'})
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
            import_lab_zip(tampered, root=self.root)
        self.assertEqual(len(completed_lab_runs(self.root)), 1)

    def test_archive_traversal_and_extra_files_rejected(self):
        for name in ('../data/leaderboard.json', 'models/one.json', 'run.py', 'nested.zip',
                     'fake\\model.json', '/tmp/evil.txt'):
            with self.subTest(name=name):
                path = self.zip_rewrite(additional={name: b'hi'})
                with self.assertRaises(ValueError):
                    import_lab_zip(path, root=self.root)

    def test_outer_rezipped_folder_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            outer = Path(tmp) / 'lab_folder.zip'
            with zipfile.ZipFile(outer, 'w') as zf:
                zf.write(self.archive, arcname='lab_original/lab_original.zip')
            with self.assertRaises(ValueError):
                import_lab_zip(outer, root=self.root)

    def test_missing_model_rejected(self):
        with self.assertRaises(ValueError):
            read_verified_archive(self.zip_rewrite(remove=['model_B0.json']))

    def test_manifest_missing_or_wrong_schema_rejected(self):
        with self.assertRaises(ValueError):
            read_verified_archive(self.zip_rewrite(remove=['manifest.json']))
        manifest = {'schema':'different', 'sha256':{}}
        with self.assertRaises(ValueError):
            read_verified_archive(self.zip_rewrite(replace={'manifest.json':json.dumps(manifest).encode()}))

    def test_checksum_accurate_but_incompatible_model_rejected(self):
        with zipfile.ZipFile(self.archive) as zf:
            manifest = json.loads(zf.read('manifest.json'))
        bad_model = b'{"schema":"evil-python-pickle"}'
        manifest['sha256']['model_B0.json'] = hashlib.sha256(bad_model).hexdigest()
        modified = self.zip_rewrite(replace={'model_B0.json':bad_model,
                                                  'manifest.json':json.dumps(manifest).encode()})
        with self.assertRaisesRegex(ValueError,'Incompatible Q-Learning model'):
            import_lab_zip(modified, root=self.root)
        self.assertEqual(len(completed_lab_runs(self.root)), 1)
        self.assertFalse(list(self.root.glob('.pending_*')))

    def test_oversized_declared_entry_rejected_before_decompression(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bomb.zip'
            with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr('evaluation_episodes.csv', b'A' * (16*1024*1024+1))
            with self.assertRaises(ValueError):
                read_verified_archive(path)

    def test_export_rejects_path_outside_training_root(self):
        with self.assertRaises(ValueError):
            export_lab_zip(Path(self.temp.name), root=self.root, export_root=self.exports)
        with self.assertRaises(ValueError):
            export_lab_zip(self.root / 'not_an_existing_run', root=self.root, export_root=self.exports)

    def test_export_rejects_tampered_archive(self):
        self.archive.write_bytes(b'bad zip')
        with self.assertRaises(ValueError):
            export_lab_zip(self.run, root=self.root, export_root=self.exports)
        self.assertFalse(self.exports.exists() and any(self.exports.iterdir()))

    def test_screen_has_import_export_and_pagination(self):
        root = Path(__file__).resolve().parents[1]
        ui = ((root / 'training_lab_ui.py').read_text(encoding='utf-8')
              + (root / 'training_lab_views.py').read_text(encoding='utf-8'))
        self.assertIn('Import ZIP', ui)
        self.assertIn('Export ZIP', ui)
        self.assertIn('Open Import Folder', ui)
        self.assertIn('Browse ZIP', ui)
        self.assertIn('self.catalog_page', ui)
        self.assertNotIn('display.set_mode', ui)
        self.assertNotIn('os.remove(', ui)


if __name__ == '__main__':
    unittest.main()
