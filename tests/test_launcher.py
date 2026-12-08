"""Launcher setup choices must be explicit; checks never install packages."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

import launcher


class LauncherTests(unittest.TestCase):
    def test_check_missing_environment_does_not_create_or_install(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / 'no_python.exe'
            with patch.object(launcher, 'PY', missing), \
                 patch.object(launcher, 'ProjectEnv') as env, \
                 patch.object(launcher, 'run') as run:
                self.assertEqual(launcher.main(['--check']), 1)
                env.assert_not_called()
                run.assert_not_called()

    def test_check_reports_optional_dqn_missing_without_install(self):
        with tempfile.TemporaryDirectory() as folder:
            py = Path(folder) / 'python.exe'
            py.touch()
            with patch.object(launcher, 'PY', py), \
                 patch.object(launcher, 'distribution', side_effect=lambda x: x=='pygame-ce'), \
                 patch.object(launcher, 'consent') as consent, \
                 patch.object(launcher, 'run') as run:
                self.assertEqual(launcher.main(['--check']), 0)
                consent.assert_not_called()
                run.assert_not_called()

    def test_normal_launch_never_installs_dqn_without_explicit_option(self):
        with tempfile.TemporaryDirectory() as folder:
            py = Path(folder) / 'python.exe'
            py.touch()
            calls=[]
            with patch.object(launcher, 'PY', py), \
                 patch.object(launcher, 'distribution', side_effect=lambda x: x=='pygame-ce'), \
                 patch.object(launcher, 'consent') as consent, \
                 patch.object(launcher, 'run', side_effect=lambda args: calls.append(args)):
                self.assertEqual(launcher.main([]), 0)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[-1], [str(launcher.ROOT / 'main.py')])
                consent.assert_not_called()

    def test_opt_in_dqn_installs_only_with_confirmation(self):
        with tempfile.TemporaryDirectory() as folder:
            py = Path(folder) / 'python.exe'
            py.touch()
            calls=[]
            with patch.object(launcher, 'PY', py), \
                 patch.object(launcher, 'distribution', side_effect=lambda x: x=='pygame-ce'), \
                 patch.object(launcher, 'consent', return_value=True) as consent, \
                 patch.object(launcher, 'run', side_effect=lambda args: calls.append(args)):
                self.assertEqual(launcher.main(['--install-dqn']), 0)
                consent.assert_called_once()
                self.assertTrue(any('requirements-dqn.txt' in ' '.join(args) for args in calls))
                self.assertEqual(calls[-1], [str(launcher.ROOT / 'main.py')])

    def test_refusing_optional_install_stops_without_pip_or_game(self):
        with tempfile.TemporaryDirectory() as folder:
            py = Path(folder) / 'python.exe'
            py.touch()
            calls=[]
            with patch.object(launcher, 'PY', py), \
                 patch.object(launcher, 'distribution', side_effect=lambda x: x=='pygame-ce'), \
                 patch.object(launcher, 'consent', return_value=False), \
                 patch.object(launcher, 'run', side_effect=lambda args: calls.append(args)):
                self.assertEqual(launcher.main(['--install-dqn']), 0)
                self.assertFalse(any('pip' in args for args in calls))
                self.assertNotIn([str(launcher.ROOT / 'main.py')], calls)

    def test_no_shell_for_metadata_probe(self):
        with patch.object(launcher, 'subprocess') as process:
            process.run.return_value = SimpleNamespace(returncode=3)
            self.assertFalse(launcher.distribution('torch'))
            _, kwargs = process.run.call_args
            self.assertNotIn('shell', kwargs)
