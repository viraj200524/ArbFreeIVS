"""Write the Kaggle notebooks of the base-paper comparison (kaggle/notebooks/basepaper/<name>/<name>.ipynb).

Each notebook mounts the private dataset `niftyvol-repo` (scripts/stage_kaggle_repo.py), checks its stage
id, runs two command chains in parallel (chain i on T4 number i), prints each chain's log and the key
result tables, and copies every new or changed file under FYP/results to /kaggle/working/results_out.
The executed notebooks (cells + outputs) are downloaded back into the same folders. Push with
    kaggle kernels push -p kaggle/notebooks/basepaper/<name>

    python scripts/make_bp_notebooks.py --stage <id from kaggle/.stage_id>
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default=(ROOT / "kaggle" / ".stage_id").read_text().strip()
                if (ROOT / "kaggle" / ".stage_id").exists() else "")
ap.add_argument("--only", default=None, help="comma list of notebook names to (re)write")
a = ap.parse_args()

CAL = "python -u scripts/run_calibration.py"
LFM = ("python -u scripts/run_exact_lfm.py --market spy --anchor 0 --epochs 1200 --fm_hidden 512 --fm_depth 6 "
       "--fm_steps 40000 --fm_lr 3e-4 --latent 6 --train_end 2022-01-01 --out_dir results/basepaper/spy/exact_lfm")
BP = "python -u scripts/run_basepaper_protocol.py"

NOTEBOOKS = {
    "bp-calibrate": dict(
        title="Base-paper comparison 1/3: calibrate every SDE family (NIFTY + SPY)",
        intro=("Panel calibration of the base paper's projection families (Ning et al. 2023, Table 2): CTMC "
               "(our re-implementation NJZB), double-exponential JD, Gaussian-mixture JD and CGMY/KoBoL additive "
               "processes, plus our MRS-J, with one shared objective. NIFTY NJZB/MRS-J fits already exist "
               "(Phase 1) and the NIFTY Levy fits run in notebook 2/3; here: SPY for all five families, with "
               "separate train (< 2022-01-01) and test panels. Fitted parameters are saved before evaluation."),
        jobs=[[f"{CAL} --market spy --models NJZB --steps 200"],
              [f"{CAL} --market spy --models MRSJ --steps 200",
               f"{CAL} --market spy --models DEJD,GMJD,CGMY --steps 400"]],
        summary="calib"),
    "bp-gen-nifty": dict(
        title="Base-paper comparison 2/3: every generator of the base paper vs ours on NIFTY (+ SPY Exact LFM retraining)",
        intro=("GPU 0: calibrates the three Levy families of the base paper on NIFTY, then trains Ning et al.'s full grid "
               "(beta in {0.01, 0.1, 1, 10} x latent in {3, 5, 10, 15}) of beta-VAEs over CTMC, DE-JD, GM-JD and CGMY "
               "parameters, the India-VIX-conditioned CTMC-CVAE, IV-VAE, MRS-J + CFM and the VIX-conditioned latent flows "
               "of Exact LFM; stage 2 scores every model with the base paper's metric (exact multivariate 1-Wasserstein to "
               "the held-out test surfaces, vol points = their x1e-2 scale; 5 generated sets per model; validity; "
               "bootstrap CIs). GPU 1 (in parallel): retrains Exact LFM on the SPY training half (2020-2021), three "
               "training seeds of eSSVIx3 and one of eSSVIx2, with the published hyper-parameters, for notebook 3/3."),
        stages=[[[f"{CAL} --market nifty --models DEJD,GMJD,CGMY --steps 400",
                  f"{BP} --market nifty --stage train --families DEJD,GMJD,CGMY --skip_common",
                  f"{BP} --market nifty --stage train --families NJZB"],
                 [f"{LFM} --calib results/spy/calib_SPY_ESSVIx3_g3e-05.npz --mix 3 --train_seed 0 --tag SPYtrain_ExactLFM_ESSVIx3_z6_ts0",
                  f"{LFM} --calib results/spy/calib_SPY_ESSVIx3_g3e-05.npz --mix 3 --train_seed 1 --tag SPYtrain_ExactLFM_ESSVIx3_z6_ts1",
                  f"{LFM} --calib results/spy/calib_SPY_ESSVIx3_g3e-05.npz --mix 3 --train_seed 2 --tag SPYtrain_ExactLFM_ESSVIx3_z6_ts2",
                  f"{LFM} --calib results/spy/calib_SPY_ESSVIx2_g3e-05.npz --mix 2 --train_seed 0 --tag SPYtrain_ExactLFM_ESSVIx2_z6_ts0"]],
                [[f"{BP} --market nifty --stage eval"]]],
        summary="bp"),
    "bp-gen-spy": dict(
        title="Base-paper comparison 3/3: every generator of the base paper vs ours on SPY",
        intro=("The same grid on SPY (train 2020-2021, test 2022-2023, the base paper's 50/50 chronological split), "
               "conditioning on the CBOE VIX close. Uses the SPY calibrations of notebook 1/4 and the train-half Exact "
               "LFM checkpoints of notebook 2/3. Stage 1 trains (two GPUs), stage 2 evaluates (posterior sampling)."),
        stages=[[[f"{BP} --market spy --stage train --families NJZB"],
                 [f"{BP} --market spy --stage train --families DEJD,GMJD,CGMY --skip_common"]],
                [[f"{BP} --market spy --stage eval --no_prior --chunk 64"]]],
        summary="bp"),
    "bp-latex": dict(
        title="Build the research paper (Springer Nature and two-column) and the project report (blackbook) with TeX Live",
        intro=("CPU notebook. Installs TeX Live from the Ubuntu archive, compiles the Springer Nature manuscript "
               "paper/springer_nature/sn-article.tex (sn-jnl class, pdflatex + bibtex + two passes), the two-column "
               "paper/research_paper/main.tex (two passes) and then paper/blackbook/main.tex (three passes; its Appendix A "
               "embeds the two-column paper), and keeps the PDFs, their logs and low-resolution page previews as outputs."),
        gpu=False,
        # the Ubuntu mirrors occasionally return 5xx: retry downloads and the whole install a few times
        stages=[[["for t in 1 2 3 4; do apt-get -qq -o Acquire::Retries=5 update > /dev/null; "
                  "DEBIAN_FRONTEND=noninteractive apt-get -qq -o Acquire::Retries=5 install -y --fix-missing "
                  "texlive-latex-extra texlive-fonts-recommended texlive-fonts-extra texlive-pictures texlive-science "
                  "texlive-plain-generic lmodern poppler-utils > /dev/null && break; echo apt attempt $t failed; sleep 60; done; "
                  "pdflatex --version | head -1",
                  "(cd paper/springer_nature && (pdflatex -interaction=nonstopmode sn-article.tex > /dev/null; "
                  "bibtex sn-article; pdflatex -interaction=nonstopmode sn-article.tex > /dev/null; "
                  "pdflatex -interaction=nonstopmode sn-article.tex > /dev/null; true) && mkdir -p ../../results/springer_nature && "
                  "cp sn-article.pdf sn-article.log ../../results/springer_nature/ && "
                  "pdftoppm -r 50 -png sn-article.pdf ../../results/springer_nature/page)",
                  "(cd paper/research_paper && (pdflatex -interaction=nonstopmode main.tex > /dev/null; "
                  "pdflatex -interaction=nonstopmode main.tex > /dev/null; true) && mkdir -p ../../results/paper && "
                  "cp main.pdf main.log ../../results/paper/ && pdftoppm -r 60 -png main.pdf ../../results/paper/page)",
                  "(cd paper/blackbook && (for i in 1 2 3; do pdflatex -interaction=nonstopmode main.tex > /dev/null; done; true) "
                  "&& mkdir -p ../../results/blackbook && cp main.pdf main.log ../../results/blackbook/ && "
                  "pdftoppm -r 40 -png main.pdf ../../results/blackbook/page)"]]],
        summary="latex"),
}

SETUP = '''import glob, os, shutil, subprocess, sys, time, json
STAGE = "{stage}"   # written by scripts/stage_kaggle_repo.py; abort on a stale dataset version
src = glob.glob("/kaggle/input/**/FYP/niftyvol/models.py", recursive=True)[0]
fyp_src = os.path.dirname(os.path.dirname(src))
found = open(os.path.join(fyp_src, "stage_id.txt")).read().strip()
assert found == STAGE, f"stale dataset: mounted stage {{found}}, expected {{STAGE}}"
work = "/kaggle/working"
shutil.copytree(fyp_src, f"{{work}}/FYP", dirs_exist_ok=True)
before = {{p: os.path.getmtime(p) for p in glob.glob(f"{{work}}/FYP/results/**/*", recursive=True) if os.path.isfile(p)}}
print("dataset stage", found)
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
import torch; print("torch", torch.__version__, "GPUs", torch.cuda.device_count())'''

RUN = """STAGES = {stages}
JOBS = []          # every chain of every stage, for the log and collect cells
for st, chains in enumerate(STAGES):
    procs = []
    for i, chain in enumerate(chains):
        tag = f"s{{st}}_c{{i}}"
        JOBS.append(tag)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % 2), PYTHONIOENCODING="utf-8")
        cmd = " && ".join(c.replace("python ", f"{{sys.executable}} ", 1) for c in chain)
        print(f"[stage {{st}} chain {{i}}]", cmd, flush=True)
        procs.append(subprocess.Popen(cmd, shell=True, cwd=f"{{work}}/FYP", env=env,
                                      stdout=open(f"{{work}}/chain_{{tag}}.txt", "w"), stderr=subprocess.STDOUT))
    t0 = time.time()
    codes = [p.wait() for p in procs]
    for i, c in enumerate(codes):
        print(f"===== stage {{st}} chain {{i}}: exit code {{c}} after {{(time.time()-t0)/60:.1f}} min", flush=True)"""

LOGS = r"""for i in range(len(JOBS)):
    lines = open(f"{work}/chain_{JOBS[i]}.txt", encoding="utf-8", errors="replace").read().splitlines()
    keep = [l for l in lines if l and not l.startswith((" ", "{", "}", "\t"))
            and not (("] step " in l) and not any(f"step {s:5d}" in l for s in (0, 100, 199, 200, 300, 399)))]
    print(f"===================== chain {JOBS[i]}: {len(lines)} log lines, {len(keep)} shown")
    print("\n".join(keep[-500:]))"""

SUMMARY = {
    "calib": '''res = f"{work}/FYP/results"
rows = []
for f in sorted(glob.glob(f"{res}/calibration/calib_summary_*.json") + glob.glob(f"{res}/spy/calib_summary_SPY_*.json")):
    for tag, s in json.load(open(f)).items():
        if isinstance(s, dict) and "family" in s:
            rows.append((s["market"], s["family"], s["dim"], s["rmse_all"], s["rmse_train"], s["rmse_test"], s["day_rmse_median"],
                         100 * s["fitted_grid_battery"]["all"], 100 * s["continuum_calendar_violation_rate"]))
print(f"{'market':6s} {'family':6s} {'dim':>4s} {'RMSE':>6s} {'train':>6s} {'test':>6s} {'p50day':>7s} {'valid%':>7s} {'cal-viol%':>9s}")
for r in rows:
    print(f"{r[0]:6s} {r[1]:6s} {r[2]:4d} {r[3]:6.2f} {r[4]:6.2f} {r[5]:6.2f} {r[6]:7.2f} {r[7]:7.1f} {r[8]:9.2f}")''',
    "lfm": '''res = json.load(open(f"{work}/FYP/results/basepaper/spy/exact_lfm/gen_results_v2.json"))
for tag, v in res.items():
    print(tag, {k: round(v[k][0], 3) for k in ("W1", "SWD", "MMD", "pass_all") if k in v}, "recon", round(v["recon_rmse_volpts"], 3), "min", round(v["minutes"], 1))''',
    "bp": '''for mk in ("nifty", "spy"):
    f = f"{work}/FYP/results/basepaper/{mk}/basepaper_results.json"
    if not os.path.exists(f):
        print(mk, "missing"); continue
    R = json.load(open(f))
    print(f"==== {mk}: n_test {R['_meta']['n_test']}, real test valid {R['_real_test']['valid_all']:.1f}%")
    best = {}
    for n, r in R.items():
        if n.startswith("_"): continue
        key = (r["model"], r.get("sampling"))
        if key not in best or r["W1_ning"][0] < R[best[key]]["W1_ning"][0]: best[key] = n
    for key, n in sorted(best.items(), key=lambda kv: R[kv[1]]["W1_ning"][0]):
        r = R[n]
        print(f"{r['model']:28s} {str(r.get('sampling')):10s} best {n:42s} W1 {r['W1_ning'][0]:7.3f}+-{r['W1_ning'][1]:.3f} "
              f"SWD {r['SWD'][0]:6.3f} valid {r['valid_all'][0]:5.1f}% calendar {r['valid_calendar'][0]:5.1f}%")
    for k, v in R["_bootstrap"].items():
        print(f"  {k}: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")''',
    "latex": '''import re
for doc, stem in (("springer_nature", "sn-article"), ("paper", "main"), ("blackbook", "main")):
    log = f"{work}/FYP/results/{doc}/{stem}.log"
    if not os.path.exists(log):
        print(doc, "NOT BUILT"); continue
    t = open(log, encoding="latin-1").read()
    pages = re.findall(r"Output written on \\S+\\.pdf \\((\\d+) pages", t)
    print(f"{doc}: {pages[-1] if pages else '?'} pages; errors {t.count(chr(10) + '!')}; overfull {t.count('Overfull')}; "
          f"undefined refs {len(set(re.findall(r'Reference `([^\\']+)\\' on page', t)))}; undefined cites {len(set(re.findall(r'Citation `([^\\']+)\\'', t)))}")
    for line in t.splitlines():
        if line.startswith("!") or "undefined" in line:
            print("   ", line[:160])''',
}

COLLECT = '''out = f"{work}/results_out"
os.makedirs(out, exist_ok=True)   # keep the chain logs even when a run produced no result files
n = 0
for p in glob.glob(f"{work}/FYP/results/**/*", recursive=True):
    if os.path.isfile(p) and (p not in before or os.path.getmtime(p) > before[p]):
        dst = os.path.join(out, os.path.relpath(p, f"{work}/FYP/results"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst); n += 1
for i in range(len(JOBS)):
    shutil.copy2(f"{work}/chain_{JOBS[i]}.txt", os.path.join(out, f"chain_{JOBS[i]}_log.txt"))
shutil.rmtree(f"{work}/FYP", ignore_errors=True)
print(n, "result files collected")
for p in sorted(glob.glob(f"{out}/**/*", recursive=True)):
    if os.path.isfile(p): print(f"{os.path.getsize(p)/1e6:8.2f} MB  {os.path.relpath(p, out)}")'''


CELL_NO = [0]


def guarded(src):
    """Wrap a summary cell so an error in it can never stop the collect cell from saving the outputs."""
    body = "\n".join("    " + line for line in src.splitlines())
    return "try:\n" + body + "\nexcept Exception as e:\n    print('summary failed (outputs are still collected below):', repr(e))"


def cell(src, kind="code"):
    """Code cells start by printing a marker so that scripts/fetch_kaggle_notebook.py can put every line of the
    Kaggle execution log back into the cell that produced it."""
    if kind == "code":
        CELL_NO[0] += 1
        src = f'print("<<CELL {CELL_NO[0]}>>", flush=True)\n' + src
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


for name, nb in NOTEBOOKS.items():
    if a.only and name not in a.only.split(","):
        continue
    CELL_NO[0] = 0
    cells = [cell(f"# {nb['title']}\n\n{nb['intro']}\n\nRepository: `FYP` (private dataset `niftyvol-repo`, "
                  f"stage `{a.stage}`). Generated by `scripts/make_bp_notebooks.py`.", "markdown"),
             cell("## Setup", "markdown"), cell(SETUP.format(stage=a.stage)),
             cell("## Run the chains (chain i on T4 number i; stages in sequence)", "markdown"), cell(RUN.format(stages=json.dumps(nb.get("stages") or [nb["jobs"]], indent=1))),
             cell("## Logs", "markdown"), cell(LOGS),
             cell("## Results", "markdown"), cell(guarded(SUMMARY[nb["summary"]])),
             cell("## Collect outputs", "markdown"), cell(COLLECT)]
    ipynb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    d = ROOT / "kaggle" / "notebooks" / "basepaper" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.ipynb").write_text(json.dumps(ipynb, indent=1), encoding="utf-8")
    # pushed with `kaggle kernels push -p <dir>`: the CLI attaches the dataset (the MCP save call did not)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"viraj24092005/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": nb.get("gpu", True),
        "enable_internet": not nb.get("gpu", True),
        **({"machine_shape": "NvidiaTeslaT4"} if nb.get("gpu", True) else {}),
        "dataset_sources": ["viraj24092005/niftyvol-repo"], "competition_sources": [], "kernel_sources": []}, indent=1))
    print("wrote", d / f"{name}.ipynb")
