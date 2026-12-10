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
    """Project-only venv with standard activation scripts (no shell calls)."""


def consent(prompt):
    return input(prompt + ' [y/N] ').strip().lower() in ('y', 'yes')


def run(args):
    subprocess.run([str(PY), *args], cwd=ROOT, check=True)


def install_dqn() -> None:
    """Install only after consent; keep the Windows CPU pin isolated from PyPI."""
    run(['-m', 'pip', 'install', '-r', str(ROOT / 'requirements-dqn.txt')])
    if sys.platform == 'win32':
        run(['-m', 'pip', 'install', '-r', str(ROOT / 'requirements-dqn-windows.txt')])


def distribution(name: str) -> bool:
    """Return installed distribution status; do not treat broken metadata as missing."""
    probe = subprocess.run(
        [str(PY), '-B', '-c',
         'from importlib.metadata import version, PackageNotFoundError\n'
         f'try: version({name!r})\n'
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


def verify_runtime(*, need_dqn: bool) -> None:
    """Import dependencies with local Python; never install or write files."""
    args = ['-B', '-c',
            'import pygame; print("pygame runtime: OK")']
    run(args)
    if need_dqn:
        run(['-B', '-c',
             'import numpy, torch; print("DQN runtime: OK (NumPy",'
             ' numpy.__version__, "PyTorch", torch.__version__, " )")'])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='AI Tetris safe project-local launcher')
    parser.add_argument('--check', action='store_true',
                        help='Check local package presence without changing files')
    parser.add_argument('--install-dqn', action='store_true',
                        help='Offer optional PyTorch and NumPy installation')
    parser.add_argument('--setup-only', action='store_true',
                        help='Prepare the local .venv without starting the game')
    parser.add_argument('--verify', action='store_true',
                        help='Read-only runtime import check (requires existing .venv)')
    options = parser.parse_args(argv)
    if options.check and options.verify:
        parser.error('--check and --verify cannot be used together')
    if options.check:
        return check()
    if options.verify:
        if check() != 0:
            return 1
        has_dqn = distribution('torch') and distribution('numpy')
        verify_runtime(need_dqn=has_dqn)
        return 0

    fresh_setup = not PY.is_file()
    if fresh_setup:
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
    # First-run welcome: the extra prompt is only offered for a new environment.
    # No downloads occur without explicit user consent.
    ask_dqn = options.install_dqn or (fresh_setup and not has_dqn)
    if ask_dqn and not has_dqn:
        print('DQN supports PyTorch and NumPy; the download may be large.')
        if sys.platform == 'win32':
            print('Windows default: PyTorch 2.10.0+cpu from the official CPU index.')
        print('A CUDA-enabled build needs separate configuration from PyTorch.')
        if consent('Also install optional DQN dependencies in this project .venv?'):
            install_dqn()
            has_dqn = True
        elif options.install_dqn:
            print('DQN installation cancelled; nothing was installed for DQN.')
            return 0
    elif not has_dqn:
        print('DQN is optional. Install later with: python launcher.py --install-dqn')

    if has_dqn and (options.install_dqn or fresh_setup):
        run(['-B', '-c',
             'import numpy, torch; '
             'print("NumPy:", numpy.__version__, "PyTorch:", torch.__version__)'])
    if options.setup_only:
        print('Setup complete. Start the game later with: python launcher.py')
        return 0
    run([str(ROOT / 'main.py')])
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError, EOFError) as exc:
        print(f'Setup or launch stopped: {exc}', file=sys.stderr)
        print('Check your Python installation, package download access and the project folder.',
              file=sys.stderr)
        print('Try: python launcher.py --check (read-only package status).', file=sys.stderr)
        print('Do not disable security controls or change system policies.', file=sys.stderr)
        sys.exit(1)
