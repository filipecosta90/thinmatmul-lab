#!/usr/bin/env python3
"""Install or check the Apple Silicon MLX environment for this checkout."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
PROBE = """
from importlib.metadata import version
import sys
if sys.prefix == sys.base_prefix:
    sys.exit("Expected a virtual environment.")
for package in ('mlx', 'mlx-metal'):
    if version(package) != '0.32.5':
        sys.exit("Unexpected MLX version. Rerun the installer.")
import mlx.core as mx
if not mx.metal.is_available():
    sys.exit("Metal unavailable. Retry --check in a Metal-enabled session.")
mx.set_default_device(mx.gpu)
stream = mx.new_stream(mx.gpu)
with mx.stream(stream):
    a = mx.ones((8, 8), dtype=mx.float32)
    result = a @ a
    mx.eval(result)
    mx.synchronize(stream)
    if result.tolist() != [[8.0] * 8 for _ in range(8)]:
        sys.exit("Incorrect Metal matrix product.")
print("MLX 0.32.5 and MLX Metal 0.32.5 passed an 8x8 GPU matrix multiply.")
if len(sys.argv) > 1:
    if version('mlx-lm') != '0.32.2':
        sys.exit("Unexpected mlx-lm version.")
    import mlx_lm
    print("mlx-lm 0.32.2 imported offline.")
"""


def prepare(directory, check_only):
    marker = directory / '.thinmatmul-mlx'
    if directory.is_symlink():
        sys.exit('Refusing a symlinked environment.')
    if directory.exists():
        if (not directory.is_dir() or directory.stat().st_uid != os.getuid()
                or directory.stat().st_mode & 0o022 or marker.is_symlink()
                or not marker.is_file() or marker.read_text() != 'thinmatmul-mlx-v1\n'):
            sys.exit('Refusing an existing unmanaged or shared environment.')
        for name in ('bin', 'lib', 'pyvenv.cfg'):
            if (directory / name).is_symlink():
                sys.exit('Refusing a redirected environment component.')
    elif check_only:
        sys.exit('Environment missing. Run without --check first.')
    else:
        directory.mkdir(mode=0o700)
        with marker.open('x') as out:
            out.write('thinmatmul-mlx-v1\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-lm', action='store_true',
                        help='use a separate environment with the optional mlx-lm package')
    parser.add_argument('--check', action='store_true',
                        help='check the existing environment offline without installing')
    args = parser.parse_args()
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        sys.exit('Use a native arm64 Python on an Apple Silicon Mac.')
    if (platform.python_implementation() != 'CPython' or not (3, 11) <= sys.version_info[:2] <= (3, 14)
            or sysconfig.get_config_var('Py_GIL_DISABLED')):
        sys.exit('Use standard CPython 3.11 through 3.14.')
    if os.getuid() == 0:
        sys.exit('Run as your regular user without sudo.')
    os.umask(0o077)
    directory = ROOT / ('.venv-mlx-lm' if args.with_lm else '.venv-mlx')
    python = directory / 'bin/python'
    prepare(directory, args.check)
    env = {k: os.environ[k] for k in ('HOME', 'PATH', 'TMPDIR', 'LANG') if k in os.environ}
    env.update(PIP_CONFIG_FILE=os.devnull, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1')

    def run(command, timeout):
        subprocess.run(command, cwd=ROOT, env=env, check=True, timeout=timeout)

    if not args.check and not (directory / 'pyvenv.cfg').exists():
        run([sys.executable, '-I', '-m', 'venv', directory], 120)
    if not python.is_file() or not python.samefile(sys.executable):
        sys.exit('Use the Python interpreter that created this environment.')
    run([python, '-I', '-B', '-c',
         'import sys; sys.exit(sys.prefix == sys.base_prefix or sys.prefix != sys.argv[1])',
         directory], 20)
    pip = [python, '-I', '-B', '-m', 'pip', '--isolated', '--disable-pip-version-check', '--no-input']
    if not args.check:
        locks = ['mlx.txt'] + (['mlx-lm.txt'] if args.with_lm else [])
        install = [*pip, 'install', '--index-url', 'https://pypi.org/simple',
                   '--only-binary=:all:', '--require-hashes', '--no-cache-dir',
                   '--no-deps', '--progress-bar', 'off', '--quiet']
        for lock in locks:
            install.extend(['-r', ROOT / 'requirements' / lock])
        print('Installing pinned wheels in ' + directory.name, flush=True)
        run(install, 600)
    run([*pip, 'check'], 60)
    run([python, '-I', '-B', '-c', PROBE, *(['lm'] if args.with_lm else [])], 120)
    print(f'Benchmark interpreter: {directory.name}/bin/python')


if __name__ == '__main__':
    try:
        main()
    except subprocess.TimeoutExpired:
        sys.exit('Setup timed out. Check network and Metal access before retrying.')
    except (OSError, subprocess.CalledProcessError):
        sys.exit('Setup failed. Check Python venv support, package availability and Metal access.')
