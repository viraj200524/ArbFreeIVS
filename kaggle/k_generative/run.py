import glob, os, subprocess, sys, shutil
root = os.path.dirname(os.path.dirname(glob.glob('/kaggle/input/**/niftyvol/models.py', recursive=True)[0]))
shutil.copytree(root, '/kaggle/working/code', dirs_exist_ok=True)
print(glob.glob('/kaggle/input/**/calib_*.npz', recursive=True), flush=True)
r = subprocess.run(f"{sys.executable} -u /kaggle/working/code/scripts/run_generative.py", shell=True)
print('exit', r.returncode, flush=True)
shutil.rmtree('/kaggle/working/code', ignore_errors=True)
