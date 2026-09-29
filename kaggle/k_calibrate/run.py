import glob, os, subprocess, sys, shutil
root = os.path.dirname(os.path.dirname(glob.glob('/kaggle/input/**/niftyvol/models.py', recursive=True)[0]))
shutil.copytree(root, '/kaggle/working/code', dirs_exist_ok=True)
COMMON = '--steps 200'
jobs = [f'--models MRSJ --device cuda:0 --tag _MRSJ {COMMON}',
        f'--models NJZB --device cuda:1 --tag _NJZB {COMMON}']
procs = []
for i, args in enumerate(jobs):
    cmd = f"{sys.executable} -u /kaggle/working/code/scripts/run_calibration.py {args}"
    print(cmd, flush=True)
    procs.append(subprocess.Popen(cmd, shell=True, stdout=open(f'/kaggle/working/log_{i}.txt', 'w'),
                                  stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
for i in range(len(jobs)):
    print(f'===== job {i} exit {codes[i]}')
    print(open(f'/kaggle/working/log_{i}.txt').read()[-20000:])
shutil.rmtree('/kaggle/working/code', ignore_errors=True)
