import glob, os, subprocess, sys, shutil
root = os.path.dirname(os.path.dirname(glob.glob('/kaggle/input/**/niftyvol/models.py', recursive=True)[0]))
shutil.copytree(root, '/kaggle/working/code', dirs_exist_ok=True)
QUICK = ''
S = f"{sys.executable} -u /kaggle/working/code/scripts/run_risk.py {QUICK}"
# condition-noise scales were selected on the validation window in the previous run (risk_sigma.json)
procs = [subprocess.Popen(f"{S} --part {i} --nparts 2 --device cuda:{i}", shell=True,
                          stdout=open(f'/kaggle/working/risk_log_{i}.txt', 'w'), stderr=subprocess.STDOUT) for i in range(2)]
codes = [p.wait() for p in procs]
for i in range(2):
    print(f'===== part {i} exit {codes[i]}'); print(open(f'/kaggle/working/risk_log_{i}.txt').read()[-6000:], flush=True)
print('merge', subprocess.run(f"{S} --merge", shell=True).returncode, flush=True)
shutil.rmtree('/kaggle/working/code', ignore_errors=True)
