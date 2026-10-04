"""Generic Kaggle GPU job for this repository.

The private dataset `niftyvol-repo` (scripts/stage_kaggle_repo.py) mirrors the workspace. This kernel
copies it to /kaggle/working, runs the command chains in JOBS (chain i on GPU i % 2, chains in parallel,
commands inside a chain sequentially, all from the FYP root), and keeps only the files that the jobs
created or changed under FYP/results as kernel output (/kaggle/working/results_out).
Edit JOBS, then:  kaggle kernels push -p kaggle/k_job
"""
import glob
import os
import shutil
import subprocess
import sys
import time

STAGE = "20261004-195756"  # id written by scripts/stage_kaggle_repo.py; the run aborts if the mounted dataset differs
JOBS = [
    [
        "python -u scripts/run_exact_lfm.py --market spy --anchor 0 --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --calib results/spy/calib_SPY_ESSVI_g3e-05.npz --mix 1 --latent 6 --tag SPY_ExactLFM_ESSVI_z6_fm512",
        "python -u scripts/run_exact_lfm.py --market spy --anchor 0 --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --calib results/spy/calib_SPY_ESSVIx3_g3e-05.npz --mix 3 --latent 4 --tag SPY_ExactLFM_ESSVIx3_z4_fm512",
        "python -u scripts/run_exact_lfm.py --market spy --anchor 0 --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --calib results/spy/calib_SPY_ESSVIx3_g3e-05.npz --mix 3 --latent 8 --tag SPY_ExactLFM_ESSVIx3_z8_fm512",
    ],
    [
        "python -u scripts/run_exact_lfm.py --market nifty --complete_only --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --calib results/calibration/calib_NIFTY_ESSVI_g3e-05.npz --mix 1 --latent 6 --tag ExactLFM_ESSVI_z6_complete_fm512",
        "python -u scripts/run_exact_lfm.py --market nifty --complete_only --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --calib results/calibration/calib_NIFTY_ESSVIx3_g3e-05.npz --mix 3 --latent 4 --tag ExactLFM_ESSVIx3_z4_complete_fm512",
        "python -u scripts/run_exact_lfm.py --market nifty --complete_only --fm_hidden 512 --fm_depth 6 --fm_steps 40000 --fm_lr 3e-4 --calib results/calibration/calib_NIFTY_ESSVIx3_g3e-05.npz --mix 3 --latent 8 --tag ExactLFM_ESSVIx3_z8_complete_fm512",
    ],
]

src = glob.glob("/kaggle/input/**/FYP/niftyvol/models.py", recursive=True)[0]
fyp_src = os.path.dirname(os.path.dirname(src))
found = open(os.path.join(fyp_src, "stage_id.txt")).read().strip() if os.path.exists(os.path.join(fyp_src, "stage_id.txt")) else "none"
if STAGE and found != STAGE:
    raise SystemExit(f"stale dataset: mounted stage {found}, expected {STAGE}")
print("dataset stage", found, flush=True)
work = "/kaggle/working"
shutil.copytree(fyp_src, f"{work}/FYP", dirs_exist_ok=True)
shutil.copytree(os.path.join(os.path.dirname(fyp_src), "baselines_src"), f"{work}/baselines_src", dirs_exist_ok=True)
before = {p: os.path.getmtime(p) for p in glob.glob(f"{work}/FYP/results/**/*", recursive=True) if os.path.isfile(p)}
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)

procs = []
for i, chain in enumerate(JOBS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % 2), PYTHONIOENCODING="utf-8")
    cmd = " && ".join(c.replace("python ", f"{sys.executable} ", 1) for c in chain)
    log = open(f"{work}/job_{i}.txt", "w")
    print(f"[job {i}] {cmd}", flush=True)
    procs.append(subprocess.Popen(cmd, shell=True, cwd=f"{work}/FYP", env=env, stdout=log, stderr=subprocess.STDOUT))
t0 = time.time()
codes = [p.wait() for p in procs]
for i in range(len(JOBS)):
    print(f"===== job {i} exit {codes[i]} ({(time.time()-t0)/60:.1f} min)")
    print(open(f"{work}/job_{i}.txt", encoding="utf-8", errors="replace").read()[-15000:], flush=True)

out = f"{work}/results_out"
for p in glob.glob(f"{work}/FYP/results/**/*", recursive=True):
    if os.path.isfile(p) and (p not in before or os.path.getmtime(p) > before[p]):
        dst = os.path.join(out, os.path.relpath(p, f"{work}/FYP/results"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
for i in range(len(JOBS)):
    shutil.copy2(f"{work}/job_{i}.txt", os.path.join(out, f"job_{i}_log.txt")) if os.path.isdir(out) else None
shutil.rmtree(f"{work}/FYP", ignore_errors=True)
shutil.rmtree(f"{work}/baselines_src", ignore_errors=True)
print("outputs:", sorted(os.listdir(out)) if os.path.isdir(out) else "none")
