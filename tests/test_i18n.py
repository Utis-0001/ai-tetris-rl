"""English-only UI and compatibility tests for legacy user saves."""
import tempfile
import unittest
from pathlib import Path

from i18n import STRINGS, translate
from storage import Store, defaults
from data_manager import audit_data, export_data, verify_export


class EnglishUiTests(unittest.TestCase):
    def test_catalog_contains_only_english_ui(self):
        self.assertEqual(translate('settings'), 'Settings')
        self.assertEqual(translate('incoming', count=3), 'Incoming: 3')
        self.assertNotIn('language', STRINGS)
        self.assertNotIn('language_saved', STRINGS)
        self.assertFalse(any('繁體中文' in value for value in STRINGS.values()))

    def test_invalid_key_rejected(self):
        with self.assertRaises(KeyError):
            translate('not_a_real_key')

    def test_main_does_not_offer_language_switching(self):
        source = (Path(__file__).resolve().parents[1] / 'main.py').read_text(encoding='utf-8')
        self.assertNotIn('change_language', source)
        self.assertNotIn('set_language(', source)
        self.assertNotIn("self.store.language()", source)
        self.assertNotIn('繁體中文', source)

    def test_renderer_has_no_language_switch(self):
        source = (Path(__file__).resolve().parents[1] / 'renderer.py').read_text(encoding='utf-8')
        self.assertNotIn('def set_language(', source)

    def test_language_setting_api_removed(self):
        self.assertFalse(hasattr(Store, 'language'))
        self.assertFalse(hasattr(Store, 'save_language'))

    def test_legacy_chinese_language_file_is_not_changed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'language.json'
            content = b'{"language":"zh-TW"}'
            path.write_bytes(content)
            store = Store(root)
            store.save_settings(defaults())
            store.record('Player', 120, 1, 4)
            self.assertEqual(path.read_bytes(), content)
            audit = audit_data(root)
            self.assertFalse(audit['warnings'])
            archive = export_data(root)
            manifest = verify_export(archive)
            self.assertIn('language.json', manifest['files'])
            self.assertEqual(path.read_bytes(), content)

    def test_no_language_file_created_for_fresh_install(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(folder)
            store.save_settings(defaults())
            self.assertFalse((Path(folder) / 'language.json').exists())


if __name__ == '__main__':
    unittest.main()
