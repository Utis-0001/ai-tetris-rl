"""Only completed, managed models may be archived and restored."""
from __future__ import annotations
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rl.model_archive import archive_model, archived_models, restore_model
from rl.training_lab_core import LabSettings, completed_lab_runs
from rl import training_lab_worker


class ModelArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'training_outputs'
        self.root.mkdir()
        self.addCleanup(patch.object(training_lab_worker, 'OUTPUT_ROOT', self.root).stop)
        patch.object(training_lab_worker, 'OUTPUT_ROOT', self.root).start()

    def _new(self):
        with redirect_stdout(io.StringIO()):
            return training_lab_worker.run(LabSettings(model_name='test',episodes=1,eval_episodes=1,visualize=False), 'lab_test_archive')

    def test_archive_and_restore_does_not_delete_or_overwrite(self):
        model=self._new()
        old_zip=(model/'lab_test_archive.zip').read_bytes()
        baseline=self.root/'stage3_ql_A1'
        baseline.mkdir()
        (baseline/'keep').write_text('research',encoding='utf-8')
        archived=archive_model(model,root=self.root)
        self.assertFalse(model.exists())
        self.assertEqual((archived/'lab_test_archive.zip').read_bytes(), old_zip)
        self.assertEqual(completed_lab_runs(self.root),[])
        self.assertEqual(archived_models(root=self.root)[0]['model_name'],'test')
        restored=restore_model(archived,root=self.root)
        self.assertTrue(restored.name.startswith('lab_restored_'))
        self.assertEqual((restored/'lab_test_archive.zip').read_bytes(),old_zip)
        self.assertEqual(len(completed_lab_runs(self.root)),1)
        self.assertEqual((baseline/'keep').read_text(), 'research')
        self.assertEqual(archived_models(root=self.root), [])

    def test_refuses_arbitrary_directories_and_double_archive(self):
        model=self._new()
        foreign=self.root/'not_a_model'
        foreign.mkdir()
        with self.assertRaises(ValueError):
            archive_model(foreign,root=self.root)
        archived=archive_model(model,root=self.root)
        with self.assertRaises(ValueError):
            archive_model(model,root=self.root)
        with self.assertRaises(ValueError):
            restore_model(model,root=self.root)
        with self.assertRaises(ValueError):
            archive_model(archived,root=self.root)

    def test_does_not_follow_symlinks(self):
        model=self._new()
        target=self.root/'stage3_ql_A1'
        target.mkdir()
        (target/'private.txt').write_text('keep',encoding='utf-8')
        try:
            (model/'bad_link').symlink_to(target, target_is_directory=True)
        except (NotImplementedError,OSError):
            self.skipTest('symlink unavailable on this host')
        with self.assertRaisesRegex(ValueError,'symbolic links'):
            archive_model(model,root=self.root)
        self.assertEqual((target/'private.txt').read_text(), 'keep')
        self.assertTrue(model.exists())

    def test_no_operation_on_imported_source_zip(self):
        model=self._new()
        external=Path(self.temp.name)/'teammate.zip'
        external.write_bytes(b'unrelated')
        archive_model(model,root=self.root)
        self.assertEqual(external.read_bytes(),b'unrelated')


if __name__=='__main__':
    unittest.main()
