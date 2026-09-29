import glob, os, subprocess, sys, shutil
cands = [p for p in glob.glob('/kaggle/input/**/niftyvol/models.py', recursive=True)]
print(cands)
root = os.path.dirname(os.path.dirname(cands[0]))
shutil.copytree(root, '/kaggle/working/code', dirs_exist_ok=True)
subprocess.run('nvidia-smi', shell=True)
r = subprocess.run([sys.executable, '/kaggle/working/code/tests/adversarial_calendar.py'], capture_output=True, text=True)
print(r.stdout); print(r.stderr[-5000:])
