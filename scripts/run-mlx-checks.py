#!/usr/bin/env python3
"""CPU-only phase-3 verification with incremental command/source evidence.

Usage: python3 scripts/run-mlx-checks.py NEW_DEST
No GPU simulation, package installs or network. Numerical paper2 failures stay
reported by make test; this runner checks hard failures and unchanged C sources.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if len(sys.argv)!=2:
    sys.exit(__doc__)
dest = Path(sys.argv[1]).absolute()
dest.mkdir(mode=0o700, parents=True, exist_ok=False)
(dest/'sources').mkdir()
manifest=dict(phase=3,scope='CPU infrastructure validation only; no MLX GPU execution',
              started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              source_sha256={},commands=[],failures=[])
for name in ['bench/mlx_baseline.py','bench/mlx_oracle.c','tests/test_mlx_baseline.py',
             'scripts/run-mlx-checks.py','Makefile','src/thinmatmul.c','include/thinmatmul.h','tests/test.c']:
    data=Path(name).read_bytes()
    manifest['source_sha256'][name]=hashlib.sha256(data).hexdigest()
    (dest/'sources'/name.replace('/','__')).write_bytes(data)

def save():
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

def run(name,cmd,env=None):
    rec=dict(name=name,command=cmd,environment_overrides=env or {},status='running')
    manifest['commands'].append(rec);save()
    with (dest/(name+'.stdout')).open('w') as out,(dest/(name+'.stderr')).open('w') as err:
        result=subprocess.run(cmd,stdout=out,stderr=err,env={**os.environ,**(env or {})})
    rec.update(status='finished',exit_code=result.returncode)
    if result.returncode:
        manifest['failures'].append(name)
    save();print(name,result.returncode,flush=True)
    return result.returncode

save()
run('revision',['git','rev-parse','HEAD'])
run('python-compile',[sys.executable,'-m','py_compile','bench/mlx_baseline.py','tests/test_mlx_baseline.py'])
run('python-tests',[sys.executable,'-W','error','-m','unittest','discover','-s','tests','-p','test_mlx_baseline.py','-v'])
cc=shlex.split(os.environ.get('CC','cc'))
base=['-std=c11','-Wall','-Wextra','-Wpedantic','-Werror','-fno-fast-math','-ffp-contract=off']
variants=[('O3',['-O3'],{}),('O2',['-O2'],{}),('Os',['-Os'],{}),
          ('asan',['-O1','-g','-fsanitize=address','-fno-omit-frame-pointer'],{'ASAN_OPTIONS':'halt_on_error=1:exitcode=86'}),
          ('ubsan',['-O1','-g','-fsanitize=undefined','-fno-sanitize-recover=all'],{'UBSAN_OPTIONS':'halt_on_error=1:exitcode=86:print_stacktrace=1'})]
for name,flags,env in variants:
    binary=dest.resolve()/('oracle-'+name)
    if not run(name+'-oracle-build',cc+base+flags+['-DMLX_ORACLE_SELFTEST','bench/mlx_oracle.c','-lm','-o',str(binary)]):
        run(name+'-oracle-test',[str(binary)],env)
    if name in ('O3','O2','Os'):
        run(name+'-oracle-assembly',cc+base+flags+['-S','bench/mlx_oracle.c','-o',str(dest/(name+'-oracle.s'))])
    # Existing public C suite retained and separately sanitizer-checked; not timed.
    binary=dest.resolve()/('lab-'+name)
    flags=base+flags+['-Iinclude']
    libraries=['-lm']
    if platform.system()=='Darwin':
        flags+=['-DACCELERATE_NEW_LAPACK'];libraries+=['-framework','Accelerate']
    if not run(name+'-lab-build',cc+flags+['src/thinmatmul.c','tests/test.c']+libraries+['-o',str(binary)]):
        run(name+'-lab-test',[str(binary)],env)
run('final-make-test',['make','-B','test'])
if not run('final-make-all',['make','-B','all']):
    run('final-smoke',['./build/bench','768','2','31'])
manifest['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
manifest['sources_unchanged']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest['source_sha256'].items())
if not manifest['sources_unchanged']:
    manifest['failures'].append('sources-changed-during-validation')
save()
sys.exit(bool(manifest['failures']))
