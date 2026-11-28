"""Optional project-local installer. No shell, admin rights, or policy changes."""
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT=Path(__file__).resolve().parent
ENV=ROOT/'.venv'
PY=ENV/('Scripts/python.exe' if os.name=='nt' else 'bin/python')

class ProjectEnv(venv.EnvBuilder):
    def setup_scripts(self, context):
        # No activation scripts are required: invoke the interpreter directly.
        pass

def consent(prompt):
    return input(prompt+' [y/N] ').strip().lower() in ('y','yes')

def run(args):
    subprocess.run([str(PY), *args],cwd=ROOT,check=True)

def main():
    if not PY.exists():
        if not consent('Create a local .venv in this project? No administrator rights needed.'):
            return
        ProjectEnv(with_pip=True).create(ENV)
    # Check distribution metadata separately. A blocked/broken import is not
    # treated as a missing package, and never triggers an automatic reinstall.
    probe = subprocess.run([str(PY), '-c',
        'from importlib.metadata import version, PackageNotFoundError\n'
        'try: print(version("pygame-ce"))\n'
        'except PackageNotFoundError: raise SystemExit(3)'], cwd=ROOT)
    if probe.returncode == 3:
        if not consent('pygame-ce is missing. Allow pip to install requirements.txt in .venv? Network may be used.'):
            return
        run(['-m','pip','install','-r',str(ROOT/'requirements.txt')])
    elif probe.returncode != 0:
        raise subprocess.CalledProcessError(probe.returncode, probe.args)
    run(['-c','from importlib.metadata import version; import pygame; print("pygame-ce:",version("pygame-ce"))'])
    run([str(ROOT/'main.py')])

if __name__=='__main__':
    try:
        main()
    except (OSError, subprocess.CalledProcessError, EOFError) as exc:
        print(f'Setup or launch stopped: {exc}',file=sys.stderr)
        print('Do not disable security controls. If your existing Python already has pygame-ce, you can run main.py directly.',file=sys.stderr)
        sys.exit(1)
