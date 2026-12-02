"""Localization must remain independent from game mechanics and existing key binds."""
import json
import tempfile
import unittest
from pathlib import Path
from i18n import DEFAULT_LANGUAGE, LANGUAGES, STRINGS, translate
from storage import Store, defaults


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(self.temp.name)

    def test_default_is_english_and_creates_no_file(self):
        self.assertEqual(self.store.language(), DEFAULT_LANGUAGE)
        self.assertEqual(self.store.language(), 'en')
        self.assertFalse((Path(self.temp.name) / 'language.json').exists())

    def test_language_is_persistent(self):
        self.store.save_language('zh-TW')
        self.assertEqual(Store(self.temp.name).language(), 'zh-TW')
        self.store.save_language('en')
        self.assertEqual(Store(self.temp.name).language(), 'en')

    def test_invalid_language_rejected(self):
        with self.assertRaises(ValueError):self.store.save_language('zh-CN')
        with self.assertRaises(ValueError):self.store.save_language('invalid')
        self.store.language_path.write_text('{"language": "invalid"}', encoding='utf-8')
        with self.assertRaises(ValueError):self.store.language()

    def test_language_does_not_touch_key_bindings_or_leaderboard(self):
        b=defaults()
        b['p1']['left']='j'
        self.store.save_settings(b)
        self.store.record('玩家甲',100,1,5)
        before_settings=self.store.settings_path.read_bytes()
        before_scores=self.store.scores_path.read_bytes()
        self.store.save_language('zh-TW')
        self.assertEqual(self.store.settings_path.read_bytes(),before_settings)
        self.assertEqual(self.store.scores_path.read_bytes(),before_scores)
        self.assertEqual(self.store.settings(),b)
        self.assertEqual(self.store.scores()[0]['name'],'玩家甲')

    def test_english_and_chinese_translation_keys_are_complete(self):
        self.assertEqual(set(STRINGS), set(LANGUAGES))
        self.assertEqual(set(STRINGS['en']),set(STRINGS['zh-TW']))
        self.assertEqual(translate('en','settings'),'Settings')
        self.assertEqual(translate('zh-TW','settings'),'設定')
        self.assertEqual(translate('zh-TW','incoming',count=3),'待接收垃圾行：3')
        with self.assertRaises(ValueError):translate('other','settings')


if __name__ == '__main__':unittest.main()
