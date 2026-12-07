"""Optional, project-local setup and launcher.

No administrator rights, shell invocation, system-policy changes, implicit
DQN/PyTorch installation or changes outside the project's .venv.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / '.venv'
PY = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


class ProjectEnv(venv.EnvBuilder):
    def setup_scripts(self, context):
        # Always invoke the environment's interpreter directly.
        pass


def consent(prompt):
    return input(prompt + ' [y/N] ').strip().lower() in ('y', 'yes')


def run(args):
    subprocess.run([str(PY), *args], cwd=ROOT, check=True)


def distribution(name: str) -> bool:
    """Return installed distribution status; do not treat broken metadata as missing."""
    probe = subprocess.run(
        [str(PY), '-B', '-c',
         'from importlib.metadata import version, PackageNotFoundError\n'
         f'try: print(version({name!r}))\n'
         'except PackageNotFoundError: raise SystemExit(3)'],
        cwd=ROOT,
    )
    if probe.returncode == 3:
        return False
    if probe.returncode != 0:
        raise subprocess.CalledProcessError(probe.returncode, probe.args)
    return True


def check() -> int:
    """Read-only presence check: no env creation, installs, or imports."""
    if not PY.is_file():
        print('Project .venv is missing. Run launcher.py to set up the game.')
        return 1
    print('Project Python:', PY)
    status = {name: distribution(name) for name in ('pygame-ce', 'numpy', 'torch')}
    for name, installed in status.items():
        print(f'{name}: {"installed" if installed else "missing"}')
    if not status['pygame-ce']:
        print('Pygame is required. Run launcher.py to request installation.')
        return 1
    if not (status['numpy'] and status['torch']):
        print('DQN is optional. Run launcher.py --install-dqn to request its dependencies.')
    print('This checks package metadata only; start the game to verify runtime imports.')
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='AI Tetris safe project-local launcher')
    parser.add_argument('--check', action='store_true',
                        help='Check local package presence without changing files')
    parser.add_argument('--install-dqn', action='store_true',
                        help='Offer optional PyTorch and NumPy installation')
    options = parser.parse_args(argv)
    if options.check:
        return check()

    if not PY.is_file():
        if not consent('Create a local .venv in this project? No administrator rights needed.'):
            return 0
        ProjectEnv(with_pip=True).create(ENV)

    if not distribution('pygame-ce'):
        if not consent('pygame-ce missing. Install requirements.txt into this project .venv? Network may be used.'):
            return 0
        run(['-m', 'pip', 'install', '-r', str(ROOT / 'requirements.txt')])
    run(['-B', '-c',
         'from importlib.metadata import version; import pygame; '
         'print("pygame-ce:", version("pygame-ce"))'])

    has_dqn = distribution('torch') and distribution('numpy')
    if options.install_dqn:
        if not has_dqn:
            print('DQN downloads can be large. CUDA builds need a separate official setup.')
            if not consent('Install optional requirements-dqn.txt into this project .venv?'):
                return 0
            run(['-m', 'pip', 'install', '-r', str(ROOT / 'requirements-dqn.txt')])
        run(['-B', '-c',
             'import numpy, torch; '
             'print("NumPy:", numpy.__version__, "PyTorch:", torch.__version__)'])
    elif not has_dqn:
        print('DQN dependencies are optional and not yet installed. '
              'To enable DQN, run: python launcher.py --install-dqn')

    run([str(ROOT / 'main.py')])
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError, EOFError) as exc:
        print(f'Setup or launch stopped: {exc}', file=sys.stderr)
        print('Do not disable security controls. You can run main.py directly '
              'if dependencies are already installed.', file=sys.stderr)
        sys.exit(1)
